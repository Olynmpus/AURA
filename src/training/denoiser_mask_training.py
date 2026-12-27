"""Training entry point for AURA's shared-mask binaural denoiser (v2)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.training.causal_mask_denoiser import CausalBinauralMaskDenoiser
from src.training.paired_dataset import prepare_paired_day02_datasets


@dataclass(frozen=True)
class MaskTrainingConfig:
    epochs: int = 20
    batch_size: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    patience: int = 5
    min_delta: float = 0.0
    num_threads: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimiser settings")
        if self.max_grad_norm <= 0 or self.patience <= 0:
            raise ValueError("max_grad_norm and patience must be positive")
        if self.num_threads <= 0:
            raise ValueError("num_threads must be positive")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _write_history(history: list[dict[str, float | int]], output_dir: Path) -> None:
    path = output_dir / "training_history.csv"
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields = [
        "epoch", "train_mse", "validation_mse", "identity_validation_mse",
        "train_mask_mean", "validation_mask_mean", "learning_rate",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    os.replace(temporary, path)


def _split_summary(dataset) -> dict[str, int]:
    metadata = dataset.metadata
    return {
        "scenes": int(len(dataset)),
        "utterances": int(metadata["speech_utterance_id"].nunique()),
        "speakers": int(metadata["speaker_id"].nunique()),
    }


def _evaluate(model, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    squared_error = 0.0
    element_count = 0
    mask_sum = 0.0
    mask_count = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            mixture = batch["mixture_features"].to(device)
            target = batch["target_features"].to(device)
            prediction, mask = model(mixture, return_mask=True)
            difference = prediction - target
            squared_error += float(torch.sum(difference * difference).item())
            element_count += difference.numel()
            mask_sum += float(mask.sum().item())
            mask_count += mask.numel()
    if element_count == 0 or mask_count == 0:
        raise ValueError("Cannot evaluate an empty loader")
    return squared_error / element_count, mask_sum / mask_count


def train_causal_mask_denoiser(
    train_dataset,
    validation_dataset,
    normalizer,
    output_dir: str | Path,
    config: MaskTrainingConfig | None = None,
    *,
    verbose: bool = True,
) -> tuple[CausalBinauralMaskDenoiser, list[dict[str, float | int]], dict[str, Any]]:
    """Train v2 with normalised complex-STFT MSE and a shared real mask.

    This objective is intentionally the same coefficient-wise MSE used in
    baseline_v1, allowing the architectural constraint to be the main changed
    variable in this first controlled comparison.
    """
    config = config or MaskTrainingConfig()
    if len(train_dataset) == 0 or len(validation_dataset) == 0:
        raise ValueError("Training and validation datasets must be non-empty")
    if train_dataset.mixture_features.shape != train_dataset.target_features.shape:
        raise ValueError("Training mixture and target shapes differ")
    if validation_dataset.mixture_features.shape != validation_dataset.target_features.shape:
        raise ValueError("Validation mixture and target shapes differ")
    if train_dataset.config.name != validation_dataset.config.name:
        raise ValueError("Training and validation STFT configurations differ")

    feature_dim = int(train_dataset.mixture_features.shape[-1])
    if feature_dim != int(train_dataset.config.features_per_frame):
        raise ValueError("Feature dimension does not match the STFT configuration")
    if normalizer.mean is None or normalizer.std is None:
        raise ValueError("Normaliser has not been fitted")
    mean = np.asarray(normalizer.mean, dtype=np.float32)
    std = np.asarray(normalizer.std, dtype=np.float32)
    if mean.shape != (feature_dim,) or std.shape != (feature_dim,):
        raise ValueError("Normaliser dimensions do not match dataset features")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid normaliser statistics")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    device = torch.device("cpu")

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=0, pin_memory=False, generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=config.batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    stft = train_dataset.config
    model_config = {
        "input_dim": feature_dim,
        "frequency_bins": int(stft.frequency_bins),
        "hidden_dim": 128,
        "latent_dim": 64,
        "dilations": (1, 2, 4),
        "kernel_size": 3,
        "min_mask": 0.0,
        "initial_mask": 0.95,
    }
    model = CausalBinauralMaskDenoiser(
        **model_config,
        normalizer_mean=mean,
        normalizer_std=std,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = nn.MSELoss(reduction="sum")

    # Identity baseline uses the same normalised tensors and loss aggregation.
    identity_error = 0.0
    identity_count = 0
    with torch.inference_mode():
        for batch in validation_loader:
            difference = batch["mixture_features"] - batch["target_features"]
            identity_error += float(torch.sum(difference * difference).item())
            identity_count += difference.numel()
    identity_mse = identity_error / identity_count

    history: list[dict[str, float | int]] = []
    best_validation = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state: dict[str, torch.Tensor] | None = None
    early_stopped = False

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        total_elements = 0
        total_mask = 0.0
        total_mask_elements = 0
        for batch in train_loader:
            mixture = batch["mixture_features"].to(device)
            target = batch["target_features"].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction, mask = model(mixture, return_mask=True)
            loss_sum = criterion(prediction, target)
            loss = loss_sum / target.numel()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()

            total_loss += float(loss_sum.detach().item())
            total_elements += target.numel()
            total_mask += float(mask.detach().sum().item())
            total_mask_elements += mask.numel()

        train_mse = total_loss / total_elements
        train_mask_mean = total_mask / total_mask_elements
        validation_mse, validation_mask_mean = _evaluate(
            model, validation_loader, device
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "identity_validation_mse": identity_mse,
            "train_mask_mean": train_mask_mean,
            "validation_mask_mean": validation_mask_mean,
            "learning_rate": current_lr,
        })
        _write_history(history, output_dir)

        improved = validation_mse < best_validation - config.min_delta
        if improved:
            best_validation = validation_mse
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
            "normalizer_mean": torch.as_tensor(mean.copy()),
            "normalizer_std": torch.as_tensor(std.copy()),
            "validation_mse": float(validation_mse),
            "identity_validation_mse": float(identity_mse),
            "mask_constraint": (
                "one real non-negative time-frequency mask shared across both ears; "
                "applied to raw complex mixture coefficients"
            ),
        }
        _atomic_torch_save(checkpoint, output_dir / "last_checkpoint.pt")
        if improved:
            _atomic_torch_save(checkpoint, output_dir / "best_model.pt")

        if verbose:
            print(
                f"Epoch {epoch:02d}/{config.epochs}: "
                f"train_mse={train_mse:.8f} "
                f"validation_mse={validation_mse:.8f} "
                f"mask_mean={validation_mask_mean:.4f} "
                f"best={best_validation:.8f}"
            )

        if epochs_without_improvement >= config.patience:
            early_stopped = True
            if verbose:
                print(f"Early stopping after {config.patience} epochs without improvement")
            break

    if best_state is None:
        raise RuntimeError("Training finished without a best checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    summary = {
        "experiment": "baseline_v2_shared_binaural_real_mask",
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_validation_mse": float(best_validation),
        "identity_validation_mse": float(identity_mse),
        "relative_improvement_vs_identity_percent": float(
            100.0 * (identity_mse - best_validation) / identity_mse
        ) if identity_mse > 0 else 0.0,
        "better_than_identity_baseline": bool(best_validation < identity_mse),
        "early_stopped": early_stopped,
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "receptive_field_frames": int(model.receptive_field_frames),
        "context_frames": int(model.context_frames),
        "train_split": _split_summary(train_dataset),
        "validation_split": _split_summary(validation_dataset),
        "model_config": model_config,
        "stft_config": checkpoint["stft_config"],
        "training_config": asdict(config),
        "mask_constraint": checkpoint["mask_constraint"],
        "limitations": [
            "The shared real mask preserves the interaural complex ratio at each time-frequency bin during masking, but this does not guarantee waveform-level spatial preservation.",
            "The mixture itself may contain spatial interference; preserving mixture cues is not identical to recovering clean-speech cues.",
            "The objective is normalised complex-STFT MSE; intelligibility and perceptual benefits require separate evaluation.",
            "Validation utterances are held out but speakers overlap with training.",
        ],
    }
    _atomic_write_json(summary, output_dir / "experiment_summary.json")
    if verbose:
        print("\n===== MASK DENOISER TRAINING SUMMARY =====")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation MSE: {best_validation:.8f}")
        print(f"Identity baseline MSE: {identity_mse:.8f}")
        print(f"Parameters: {summary['model_parameters']}")
        print(f"Saved outputs: {output_dir.resolve()}")
    return model, history, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--config", choices=("A", "B", "C"), default="B")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    train_dataset, validation_dataset, normalizer = prepare_paired_day02_datasets(
        project_root=root, config=args.config
    )
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = root / "outputs/day04" / f"causal_mask_denoiser_{args.config}"
    elif not output_dir.is_absolute():
        output_dir = root / output_dir

    config = MaskTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        num_threads=args.num_threads,
        seed=args.seed,
    )
    print(f"Device: cpu; CPU threads: {config.num_threads}")
    print(
        f"STFT: {args.config}; feature dimension: "
        f"{train_dataset.config.features_per_frame}"
    )
    print(f"Scenes: train={len(train_dataset)}, validation={len(validation_dataset)}")
    train_causal_mask_denoiser(
        train_dataset, validation_dataset, normalizer, output_dir, config
    )


if __name__ == "__main__":
    main()
