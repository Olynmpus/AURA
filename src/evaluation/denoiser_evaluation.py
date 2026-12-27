"""Evaluate AURA's causal binaural denoiser on held-out Day 2 scenes.

The evaluator reuses AURA's existing speech, signal-quality and spatial
metrics. It does not modify the training or feature-extraction pipelines.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.evaluation.signal_quality import calculate_signal_quality
from src.evaluation.spatial_metrics import calculate_spatial_metrics
from src.features.streaming.config import get_streaming_config
from src.features.streaming.reconstruction import StreamingISTFT
from src.features.streaming.stft import StreamingSTFT
from src.training.causal_denoiser import CausalBinauralDenoiser

SAMPLE_RATE = 16_000
METADATA_PATH = Path("outputs/day01/datasets_v2/scene_metadata.csv")
SPLIT_PATH = Path("outputs/day02/data_split.csv")
AUDIO_DIR = Path("outputs/day01/datasets_v2/audio")
DEFAULT_CHECKPOINT = Path("outputs/day03/causal_denoiser_B/best_model.pt")
DEFAULT_OUTPUT = Path("outputs/day03/causal_denoiser_B/evaluation")


def _load_binaural(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {sample_rate} Hz")
    if audio.ndim != 2 or audio.shape[1] != 2 or audio.shape[0] == 0:
        raise ValueError(f"{path}: expected non-empty stereo audio, got {audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError(f"{path}: audio contains non-finite values")
    return np.ascontiguousarray(audio.T, dtype=np.float32)


def _load_validation_metadata(project_root: Path) -> pd.DataFrame:
    metadata_path = project_root / METADATA_PATH
    split_path = project_root / SPLIT_PATH
    if not metadata_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"Missing metadata or split file: {metadata_path}, {split_path}")

    metadata = pd.read_csv(metadata_path)
    split = pd.read_csv(split_path)
    required_meta = {"scene_id", "speech_utterance_id", "speaker_id"}
    required_split = required_meta | {"split"}
    if not required_meta.issubset(metadata.columns):
        raise ValueError(f"Metadata missing columns: {sorted(required_meta - set(metadata.columns))}")
    if not required_split.issubset(split.columns):
        raise ValueError(f"Split file missing columns: {sorted(required_split - set(split.columns))}")
    if metadata["scene_id"].duplicated().any() or split["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene_id found in metadata or split file")
    if set(metadata["scene_id"]) != set(split["scene_id"]):
        raise ValueError("Metadata and split scene IDs do not match")

    split_part = split[["scene_id", "speech_utterance_id", "speaker_id", "split"]].copy()
    merged = metadata.merge(
        split_part,
        on="scene_id",
        how="inner",
        suffixes=("_metadata", "_split"),
        validate="one_to_one",
    )
    for field in ("speech_utterance_id", "speaker_id"):
        left, right = f"{field}_metadata", f"{field}_split"
        if not (merged[left].astype(str) == merged[right].astype(str)).all():
            raise ValueError(f"{field} differs between metadata and split file")
        merged[field] = merged[left]
        merged = merged.drop(columns=[left, right])

    if not set(merged["split"].unique()).issubset({"train", "validation"}):
        raise ValueError("Unexpected split label")
    leakage = merged.groupby("speech_utterance_id")["split"].nunique()
    if (leakage > 1).any():
        raise ValueError("Utterance leakage detected across training and validation")
    validation = merged.loc[merged["split"] == "validation"].reset_index(drop=True)
    if validation.empty:
        raise ValueError("No validation scenes found")
    return validation


def _load_checkpoint(checkpoint_path: Path, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    required = {
        "model_state_dict", "model_config", "stft_config",
        "normalizer_mean", "normalizer_std",
    }
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {sorted(missing)}")

    stft = get_streaming_config(checkpoint["stft_config"]["name"])
    for field in ("sample_rate", "n_fft", "hop_length", "features_per_frame"):
        if int(checkpoint["stft_config"][field]) != int(getattr(stft, field)):
            raise ValueError(f"Checkpoint STFT configuration mismatch for {field}")
    model_config = dict(checkpoint["model_config"])
    model = CausalBinauralDenoiser(**model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = checkpoint["normalizer_mean"].detach().cpu().numpy().astype(np.float32)
    std = checkpoint["normalizer_std"].detach().cpu().numpy().astype(np.float32)
    expected = (stft.features_per_frame,)
    if mean.shape != expected or std.shape != expected:
        raise ValueError(f"Checkpoint normaliser shape must be {expected}")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Checkpoint normaliser contains invalid values")
    if model.input_dim != stft.features_per_frame:
        raise ValueError("Model input dimension does not match checkpoint STFT config")
    return checkpoint, model, stft, mean, std


def _reconstruct_features(features: np.ndarray, stft_config) -> np.ndarray:
    """Invert feature frames with the matching streaming overlap-add engine."""
    synthesiser = StreamingISTFT(stft_config)
    body = synthesiser.push(np.asarray(features, dtype=np.float32))
    tail = synthesiser.flush()
    if body.shape[0] != 2 or tail.shape[0] != 2:
        raise RuntimeError("Unexpected reconstruction channel count")
    return np.concatenate((body, tail), axis=1)


def _trim_common_interval(
    clean: np.ndarray,
    mixture: np.ndarray,
    processed: np.ndarray,
    start_guard: int,
    end_guard: int,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Align waveforms and exclude model warm-up and Hann-window tail edges."""
    arrays = [np.asarray(x) for x in (clean, mixture, processed)]
    if any(x.ndim != 2 or x.shape[0] != 2 for x in arrays):
        raise ValueError("Expected all binaural signals to have shape (2, samples)")
    length = min(x.shape[1] for x in arrays)
    start = int(start_guard)
    stop = length - int(end_guard)
    if start < 0 or end_guard < 0 or stop <= start:
        raise ValueError("Invalid waveform edge guards")
    if stop - start < sample_rate:
        raise ValueError("Aligned evaluation interval is shorter than one second")
    return tuple(x[:, start:stop] for x in arrays) + (start, stop)


def _add_speech_metrics(
    row: dict[str, Any], clean: np.ndarray, mixture: np.ndarray, processed: np.ndarray
) -> None:
    """Evaluate each ear independently using the existing mono metric API."""
    from src.evaluation.speech_metrics import evaluate_speech_pair

    metric_names = (
        "stoi", "estoi", "visqol_moslqo", "visqol_vnsim",
        "visqol_exponential_moslqo", "pesq_moslqo",
    )
    for condition, signal in (("mixture", mixture), ("processed", processed)):
        ear_scores: dict[str, dict[str, float]] = {}
        for channel, ear in enumerate(("left", "right")):
            try:
                scores = evaluate_speech_pair(clean[channel], signal[channel], SAMPLE_RATE).to_dict()
                ear_scores[ear] = scores
                for metric, value in scores.items():
                    row[f"{condition}_{ear}_{metric}"] = float(value)
            except Exception as exc:  # Keep other ears/scenes evaluable; preserve the reason.
                row[f"{condition}_{ear}_speech_metrics_error"] = f"{type(exc).__name__}: {exc}"
        for metric in metric_names:
            values = [ear_scores[ear][metric] for ear in ("left", "right") if ear in ear_scores]
            row[f"{condition}_mean_{metric}"] = float(np.mean(values)) if len(values) == 2 else np.nan


def _add_spatial_metrics(row: dict[str, Any], clean: np.ndarray, mixture: np.ndarray, processed: np.ndarray) -> None:
    values = {
        "clean": calculate_spatial_metrics(clean, SAMPLE_RATE),
        "mixture": calculate_spatial_metrics(mixture, SAMPLE_RATE),
        "processed": calculate_spatial_metrics(processed, SAMPLE_RATE),
    }
    for condition, metrics in values.items():
        for name, value in metrics.items():
            row[f"{condition}_{name}"] = float(value)
    for name, unit in (("itd_us", "us"), ("ild_db", "db"), ("iacc", "")):
        clean_value = values["clean"][name]
        for condition in ("mixture", "processed"):
            difference = float(values[condition][name] - clean_value)
            row[f"{condition}_{name}_error"] = difference
            row[f"{condition}_{name}_absolute_error"] = abs(difference)


def _evaluate_scene(
    project_root: Path,
    row: pd.Series,
    model: CausalBinauralDenoiser,
    stft_config,
    normalizer_mean: np.ndarray,
    normalizer_std: np.ndarray,
    device: torch.device,
    include_speech_metrics: bool,
    save_audio_dir: Path | None,
) -> tuple[dict[str, Any], np.ndarray]:
    audio_dir = project_root / AUDIO_DIR
    scene_id = str(row["scene_id"])
    mixture = _load_binaural(audio_dir / f"{scene_id}_mixture.wav")
    clean = _load_binaural(audio_dir / f"{scene_id}_speech.wav")
    if mixture.shape != clean.shape:
        raise ValueError(f"{scene_id}: mixture and clean target shapes differ")

    features = StreamingSTFT(stft_config).push(mixture)
    if features.shape[0] == 0:
        raise ValueError(f"{scene_id}: insufficient audio for one STFT frame")
    normalised_mixture = (features - normalizer_mean) / normalizer_std
    tensor = torch.from_numpy(np.ascontiguousarray(normalised_mixture)).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction_tensor, latent_tensor = model(tensor, return_latent=True)
    predicted_normalised = prediction_tensor.squeeze(0).cpu().numpy().astype(np.float32)
    latent = latent_tensor.squeeze(0).cpu().numpy().astype(np.float32)
    if predicted_normalised.shape != normalised_mixture.shape:
        raise RuntimeError(f"{scene_id}: model output shape differs from input feature shape")

    # Crucial: restore the exact training-mixture normaliser before ISTFT.
    predicted_features = predicted_normalised * normalizer_std + normalizer_mean
    processed = _reconstruct_features(predicted_features, stft_config)
    # Discard model warm-up frames: with no prior stream state, the first
    # context_frames outputs include zero-padded temporal history. Add the
    # overlap tail of the final warm-up frame so none of its OLA contribution
    # remains in the measured interval. The final edge only needs one hop of
    # guard for the low-weight Hann boundary.
    start_guard = (
        model.context_frames * stft_config.hop_length
        + stft_config.n_fft - stft_config.hop_length
    )
    end_guard = stft_config.hop_length
    clean_eval, mixture_eval, processed_eval, start, stop = _trim_common_interval(
        clean, mixture, processed, start_guard=start_guard, end_guard=end_guard
    )

    target_features = StreamingSTFT(stft_config).push(clean)
    if target_features.shape != features.shape:
        raise ValueError(f"{scene_id}: clean and mixture feature frames are misaligned")
    normalised_target = (target_features - normalizer_mean) / normalizer_std
    identity_mse = float(np.mean((normalised_mixture - normalised_target) ** 2))
    model_mse = float(np.mean((predicted_normalised - normalised_target) ** 2))

    row_out: dict[str, Any] = row.to_dict()
    row_out.update({
        "evaluation_start_sample": start,
        "evaluation_stop_sample_exclusive": stop,
        "startup_warmup_guard_samples": start_guard,
        "end_boundary_guard_samples": end_guard,
        "evaluation_samples": int(stop - start),
        "evaluation_duration_seconds": float((stop - start) / SAMPLE_RATE),
        "mixture_peak_abs": float(np.max(np.abs(mixture_eval))),
        "clean_peak_abs": float(np.max(np.abs(clean_eval))),
        "processed_peak_abs": float(np.max(np.abs(processed_eval))),
        "identity_normalised_spectral_mse": identity_mse,
        "model_normalised_spectral_mse": model_mse,
        "spectral_mse_relative_reduction_percent": (
            float(100.0 * (identity_mse - model_mse) / identity_mse)
            if identity_mse > 0 else np.nan
        ),
    })

    for condition, signal in (("mixture", mixture_eval), ("processed", processed_eval)):
        quality = calculate_signal_quality(clean_eval, signal)
        for name, value in quality.items():
            if name == "si_sdr_per_channel_db":
                row_out[f"{condition}_{name}"] = json.dumps(value)
            elif value is None:
                row_out[f"{condition}_{name}"] = np.nan
            elif np.isscalar(value):
                row_out[f"{condition}_{name}"] = float(value)

    _add_spatial_metrics(row_out, clean_eval, mixture_eval, processed_eval)
    if include_speech_metrics:
        _add_speech_metrics(row_out, clean_eval, mixture_eval, processed_eval)

    if save_audio_dir is not None:
        save_audio_dir.mkdir(parents=True, exist_ok=True)
        sf.write(save_audio_dir / f"{scene_id}_processed.wav", processed.T, SAMPLE_RATE, subtype="FLOAT")

    return row_out, latent


def _write_utterance_summary(scene_results: pd.DataFrame, output_path: Path) -> None:
    metric_columns = [
        column for column in scene_results.select_dtypes(include=[np.number]).columns
        if column.startswith(("mixture_", "processed_", "identity_", "model_"))
    ]
    grouped = scene_results.groupby("speech_utterance_id", dropna=False)
    summary = grouped["scene_id"].agg(scene_count="count").reset_index()
    if "speaker_id" in scene_results.columns:
        speakers = grouped["speaker_id"].first().reset_index()
        summary = summary.merge(speakers, on="speech_utterance_id", how="left")
    means = grouped[metric_columns].mean(numeric_only=True).add_suffix("_mean").reset_index()
    stds = grouped[metric_columns].std(numeric_only=True, ddof=0).add_suffix("_std").reset_index()
    summary = summary.merge(means, on="speech_utterance_id", how="left")
    summary = summary.merge(stds, on="speech_utterance_id", how="left")
    summary.to_csv(output_path, index=False)


def run_evaluation(
    project_root: str | Path = Path("."),
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    output_dir: str | Path = DEFAULT_OUTPUT,
    include_speech_metrics: bool = True,
    save_audio: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    device = torch.device("cpu")
    checkpoint, model, stft_config, mean, std = _load_checkpoint(checkpoint_path, device)
    validation = _load_validation_metadata(root)
    audio_output = output_dir / "audio" if save_audio else None

    scene_rows: list[dict[str, Any]] = []
    latent_states: dict[str, np.ndarray] = {}
    for _, metadata_row in validation.iterrows():
        result, latent = _evaluate_scene(
            root, metadata_row, model, stft_config, mean, std, device,
            include_speech_metrics, audio_output,
        )
        scene_rows.append(result)
        latent_states[str(metadata_row["scene_id"])] = latent
        print(
            f"{metadata_row['scene_id']}: "
            f"spectral MSE {result['identity_normalised_spectral_mse']:.5f} -> "
            f"{result['model_normalised_spectral_mse']:.5f}; "
            f"ITD error {result['processed_itd_us_absolute_error']:.1f} us; "
            f"ILD error {result['processed_ild_db_absolute_error']:.3f} dB"
        )

    scene_results = pd.DataFrame(scene_rows)
    scenes_path = output_dir / "scene_metrics.csv"
    utterances_path = output_dir / "utterance_summary.csv"
    scene_results.to_csv(scenes_path, index=False)
    _write_utterance_summary(scene_results, utterances_path)
    latent_path = output_dir / "latent_states.npz"
    np.savez_compressed(latent_path, **latent_states)

    metric_columns = [
        column for column in scene_results.select_dtypes(include=[np.number]).columns
        if column.startswith(("mixture_", "processed_", "identity_", "model_"))
    ]
    aggregate = {}
    for column in metric_columns:
        finite_values = scene_results[column].replace([np.inf, -np.inf], np.nan).dropna()
        if finite_values.empty:
            continue
        aggregate[column] = {
            "mean": float(finite_values.mean()),
            "std": float(finite_values.std(ddof=0)),
        }
    summary = {
        "checkpoint": str(checkpoint_path),
        "stft_config": checkpoint["stft_config"],
        "model_config": checkpoint["model_config"],
        "validation_scenes": int(len(scene_results)),
        "unique_validation_utterances": int(scene_results["speech_utterance_id"].nunique()),
        "unique_validation_speakers": int(scene_results["speaker_id"].nunique()),
        "speaker_independent_validation": False,
        "speech_metrics_included": bool(include_speech_metrics),
        "saved_processed_audio": bool(save_audio),
        "startup_warmup_guard_samples": int(
            model.context_frames * stft_config.hop_length
            + stft_config.n_fft - stft_config.hop_length
        ),
        "end_boundary_guard_samples": int(stft_config.hop_length),
        "aggregate_scene_metrics": aggregate,
        "limitations": [
            "Validation contains held-out utterances but speakers overlap with training.",
            "Scene-level observations are not independent when scenes reuse an utterance.",
            "Speech metrics are calculated per ear; no binaural downmix is used.",
            "STFT reconstruction omits the final incomplete input region and trims one hop at each edge.",
            "Objective metrics do not establish clinical benefit or listener preference.",
        ],
    }
    summary_path = output_dir / "evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")

    print("\n===== EVALUATION COMPLETE =====")
    print(f"Scene results: {scenes_path}")
    print(f"Utterance summary: {utterances_path}")
    print(f"Latent states: {latent_path}")
    print(f"Summary: {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-speech-metrics", action="store_true")
    parser.add_argument("--save-audio", action="store_true")
    args = parser.parse_args()
    run_evaluation(
        project_root=args.project_root,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        include_speech_metrics=not args.skip_speech_metrics,
        save_audio=args.save_audio,
    )


if __name__ == "__main__":
    main()
