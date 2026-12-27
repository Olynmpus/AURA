"""Controlled training loop for the AURA causal binaural denoiser.

This module deliberately keeps training separate from dataset preparation and
model definition. The first experiment uses normalised complex-STFT coefficient
MSE and compares against an identity spectral-pass-through baseline.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from src.training.causal_denoiser import CausalBinauralDenoiser


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for a reproducible CPU training run."""

    epochs: int = 10
    batch_size: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 4
    min_delta: float = 0.0
    max_grad_norm: float = 1.0
    num_workers: int = 0
    num_threads: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if self.min_delta < 0:
            raise ValueError("min_delta cannot be negative")
        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.num_threads < 1:
            raise ValueError("num_threads must be at least 1")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _write_history(history: list[dict[str, float | int]], output_dir: Path) -> None:
    path = output_dir / "training_history.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    fieldnames = [
        "epoch",
        "train_mse",
        "validation_mse",
        "identity_validation_mse",
        "learning_rate",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, path)


def _validate_inputs(train_dataset, validation_dataset, normalizer) -> int:
    """Check train/validation interface consistency before allocating a model."""
    for label, dataset in (
        ("training", train_dataset),
        ("validation", validation_dataset),
    ):
        if not hasattr(dataset, "mixture_features") or not hasattr(
            dataset, "target_features"
        ):
            raise TypeError(f"{label} dataset is not a paired binaural dataset")
        if not hasattr(dataset, "config"):
            raise TypeError(f"{label} dataset does not expose its STFT config")
        if len(dataset) == 0:
            raise ValueError(f"{label} dataset is empty")
        if dataset.mixture_features.shape != dataset.target_features.shape:
            raise ValueError(f"{label} mixture and target shapes do not match")

    train_config = train_dataset.config
    validation_config = validation_dataset.config
    config_fields = ("sample_rate", "n_fft", "hop_length", "features_per_frame")
    for field in config_fields:
        if getattr(train_config, field) != getattr(validation_config, field):
            raise ValueError(f"Training and validation STFT settings differ: {field}")

    feature_dim = int(train_dataset.mixture_features.shape[-1])
    if feature_dim != int(train_config.features_per_frame):
        raise ValueError("Dataset feature dimension disagrees with STFT config")
    if int(validation_dataset.mixture_features.shape[-1]) != feature_dim:
        raise ValueError("Training and validation feature dimensions differ")

    if normalizer.mean is None or normalizer.std is None:
        raise ValueError("Feature normaliser has not been fitted")
    if np.asarray(normalizer.mean).shape != (feature_dim,):
        raise ValueError("Normaliser mean does not match the feature dimension")
    if np.asarray(normalizer.std).shape != (feature_dim,):
        raise ValueError("Normaliser standard deviation does not match feature dimension")
    if not np.isfinite(normalizer.mean).all() or not np.isfinite(normalizer.std).all():
        raise ValueError("Normaliser contains non-finite values")
    if np.any(np.asarray(normalizer.std) <= 0):
        raise ValueError("Normaliser standard deviations must be positive")

    return feature_dim


def _mse_over_loader(
    model: nn.Module | None,
    loader: DataLoader,
) -> float:
    """Return element-weighted MSE; model=None evaluates identity pass-through."""
    squared_error = 0.0
    element_count = 0
    for batch in loader:
        mixture = batch["mixture_features"]
        target = batch["target_features"]
        prediction = mixture if model is None else model(mixture)
        difference = prediction - target
        squared_error += float(torch.sum(difference * difference).item())
        element_count += difference.numel()

    if element_count == 0:
        raise ValueError("Cannot evaluate an empty data loader")
    return squared_error / element_count


def _split_summary(dataset) -> dict[str, int]:
    metadata = dataset.metadata
    return {
        "scenes": int(len(dataset)),
        "utterances": int(metadata["speech_utterance_id"].nunique()),
        "speakers": int(metadata["speaker_id"].nunique()),
    }


def train_causal_denoiser(
    train_dataset,
    validation_dataset,
    normalizer,
    output_dir: str | Path,
    config: TrainingConfig | None = None,
    *,
    verbose: bool = True,
) -> tuple[CausalBinauralDenoiser, list[dict[str, float | int]], dict[str, Any]]:
    """Train, validate, checkpoint and return the best validation model.

    The datasets must already contain features normalised using statistics
    fitted on training mixture features only. Validation is never used to fit
    the normaliser or update model parameters.
    """
    config = config or TrainingConfig()
    feature_dim = _validate_inputs(train_dataset, validation_dataset, normalizer)

    if train_dataset.config.name != validation_dataset.config.name:
        raise ValueError("Training and validation STFT configuration names differ")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _set_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = torch.device("cpu")

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=False,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )

    stft = train_dataset.config
    model_config = {
        "input_dim": feature_dim,
        "hidden_dim": 128,
        "latent_dim": 64,
        "dilations": [1, 2, 4],
        "kernel_size": 3,
    }
    model = CausalBinauralDenoiser(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    identity_validation_mse = _mse_over_loader(None, validation_loader)
    best_validation_mse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    early_stopped = False

    if verbose:
        print(f"Device: {device}; CPU threads: {config.num_threads}")
        print(f"STFT: {stft.name}; feature dimension: {feature_dim}")
        print(
            "Scenes: "
            f"train={len(train_dataset)}, validation={len(validation_dataset)}"
        )
        print(f"Identity validation spectral MSE: {identity_validation_mse:.8f}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_squared_error = 0.0
        train_element_count = 0

        for batch in train_loader:
            mixture = batch["mixture_features"].to(device)
            target = batch["target_features"].to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(mixture)
            loss = F.mse_loss(prediction, target, reduction="mean")
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}"
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=config.max_grad_norm
            )
            optimizer.step()

            train_squared_error += float(loss.detach().item()) * target.numel()
            train_element_count += target.numel()

        if train_element_count == 0:
            raise ValueError("Training data loader produced no batches")
        train_mse = train_squared_error / train_element_count

        model.eval()
        with torch.no_grad():
            validation_mse = _mse_over_loader(model, validation_loader)

        learning_rate = float(optimizer.param_groups[0]["lr"])
        record: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "identity_validation_mse": identity_validation_mse,
            "learning_rate": learning_rate,
        }
        history.append(record)
        _write_history(history, output_dir)

        improved = validation_mse < best_validation_mse - config.min_delta
        if improved:
            best_validation_mse = validation_mse
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "training_config": asdict(config),
            "stft_config": {
                "name": stft.name,
                "sample_rate": int(stft.sample_rate),
                "n_fft": int(stft.n_fft),
                "hop_length": int(stft.hop_length),
                "frequency_bins": int(stft.frequency_bins),
                "features_per_frame": int(stft.features_per_frame),
            },
            "normalizer_mean": torch.as_tensor(
                np.asarray(normalizer.mean), dtype=torch.float32
            ),
            "normalizer_std": torch.as_tensor(
                np.asarray(normalizer.std), dtype=torch.float32
            ),
            "validation_mse": float(validation_mse),
            "identity_validation_mse": float(identity_validation_mse),
        }
        _atomic_torch_save(checkpoint, output_dir / "last_checkpoint.pt")
        if improved:
            _atomic_torch_save(checkpoint, output_dir / "best_model.pt")

        if verbose:
            print(
                f"Epoch {epoch:02d}/{config.epochs}: "
                f"train_mse={train_mse:.8f} "
                f"validation_mse={validation_mse:.8f} "
                f"best={best_validation_mse:.8f}"
            )

        if epochs_without_improvement >= config.patience:
            early_stopped = True
            if verbose:
                print(
                    f"Early stopping: validation MSE did not improve for "
                    f"{config.patience} consecutive epochs."
                )
            break

    if best_state is None:
        raise RuntimeError("Training completed without producing a model checkpoint")

    model.load_state_dict(best_state)
    model.eval()

    relative_improvement = (
        100.0 * (identity_validation_mse - best_validation_mse)
        / identity_validation_mse
        if identity_validation_mse > 0
        else 0.0
    )
    summary: dict[str, Any] = {
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_mse": float(best_validation_mse),
        "identity_validation_mse": float(identity_validation_mse),
        "relative_improvement_vs_identity_percent": float(relative_improvement),
        "better_than_identity_baseline": bool(
            best_validation_mse < identity_validation_mse
        ),
        "early_stopped": early_stopped,
        "model_parameters": int(sum(p.numel() for p in model.parameters())),
        "receptive_field_frames": int(model.receptive_field_frames),
        "train_split": _split_summary(train_dataset),
        "validation_split": _split_summary(validation_dataset),
        "stft_config": checkpoint["stft_config"],
        "model_config": model_config,
        "training_config": asdict(config),
        "output_dir": str(output_dir),
        "objective": "mean squared error on normalised binaural complex-STFT coefficients",
        "limitations": [
            "Validation utterances are held out, but speakers overlap between splits.",
            "No explicit ITD, ILD, IACC, perceptual, or waveform loss is used.",
            "A lower spectral MSE does not establish perceptual or spatial benefit.",
        ],
    }
    _atomic_json_dump(summary, output_dir / "experiment_summary.json")

    if verbose:
        print("\n===== TRAINING SUMMARY =====")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation MSE: {best_validation_mse:.8f}")
        print(f"Identity baseline MSE: {identity_validation_mse:.8f}")
        print(
            "Better than identity baseline: "
            f"{summary['better_than_identity_baseline']}"
        )
        print(f"Saved outputs: {output_dir}")

    return model, history, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AURA causal binaural spectral denoiser."
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", choices=("A", "B", "C"), default="B")
    parser.add_argument(
        "--epochs",
        type=int,
        default=2,
        help="Default is a short end-to-end smoke run, not a final experiment.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to outputs/day03/causal_denoiser_<CONFIG>.",
    )
    args = parser.parse_args()

    from src.training.paired_dataset import prepare_paired_day02_datasets

    project_root = args.project_root.resolve()
    train_dataset, validation_dataset, normalizer = (
        prepare_paired_day02_datasets(project_root=project_root, config=args.config)
    )
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = project_root / "outputs/day03" / f"causal_denoiser_{args.config}"
    elif not output_dir.is_absolute():
        output_dir = project_root / output_dir

    training_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        num_threads=args.num_threads,
        seed=args.seed,
    )
    train_causal_denoiser(
        train_dataset,
        validation_dataset,
        normalizer,
        output_dir,
        training_config,
    )


if __name__ == "__main__":
    main()
