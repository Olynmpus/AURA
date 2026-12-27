"""Extract matched AURA baseline_v1/v2 latent states for all Day 1 scenes.

This is a representational-analysis utility, not a denoising benchmark. It runs
both frozen checkpoints on the same noisy binaural mixture scenes and saves
frame-level latent sequences, v2 masks, condition metadata, and descriptive
latent-dynamics summaries. It does not train or modify either checkpoint.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from src.features.streaming.stft import StreamingSTFT
from src.features.streaming.config import get_streaming_config
from src.training.causal_denoiser import CausalBinauralDenoiser
from src.training.causal_mask_denoiser import CausalBinauralMaskDenoiser

DEFAULT_V1 = Path("outputs/day03/causal_denoiser_B/best_model.pt")
DEFAULT_V2 = Path("outputs/day04/causal_mask_denoiser_B/best_model.pt")
DEFAULT_OUTPUT = Path("outputs/day05/latent_analysis_B")
METADATA = Path("outputs/day01/datasets_v2/scene_metadata.csv")
SPLIT = Path("outputs/day02/data_split.csv")
AUDIO_DIR = Path("outputs/day01/datasets_v2/audio")
SAMPLE_RATE = 16_000


def _load_scene_table(root: Path) -> pd.DataFrame:
    metadata_path = root / METADATA
    split_path = root / SPLIT
    if not metadata_path.is_file() or not split_path.is_file():
        raise FileNotFoundError(f"Missing metadata or split file: {metadata_path}, {split_path}")
    metadata = pd.read_csv(metadata_path)
    split = pd.read_csv(split_path)
    required = {"scene_id", "speech_utterance_id", "speaker_id"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Metadata missing columns: {sorted(required - set(metadata.columns))}")
    if not (required | {"split"}).issubset(split.columns):
        raise ValueError("Split file must include scene_id, speech_utterance_id, speaker_id, split")
    if metadata["scene_id"].duplicated().any() or split["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene IDs in metadata or split")
    if set(metadata.scene_id.astype(str)) != set(split.scene_id.astype(str)):
        raise ValueError("Metadata and split scene IDs do not match")
    split_part = split[["scene_id", "speech_utterance_id", "speaker_id", "split"]].copy()
    merged = metadata.merge(
        split_part,
        on="scene_id",
        how="left",
        suffixes=("_meta", "_split"),
        validate="one_to_one",
    )
    for field in ("speech_utterance_id", "speaker_id"):
        a, b = f"{field}_meta", f"{field}_split"
        if not (merged[a].astype(str) == merged[b].astype(str)).all():
            raise ValueError(f"{field} mismatch between metadata and split")
        merged[field] = merged[a]
        merged.drop(columns=[a, b], inplace=True)
    if merged["split"].isna().any() or not set(merged["split"].unique()).issubset({"train", "validation"}):
        raise ValueError("Invalid or missing split labels")
    leak = merged.groupby("speech_utterance_id")["split"].nunique()
    if (leak > 1).any():
        raise ValueError("Utterance leakage detected")
    return merged.sort_values("scene_id").reset_index(drop=True)


def _load_audio(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE or audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
        raise ValueError(f"{path}: expected non-empty 16 kHz stereo audio; got sr={sr}, shape={audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Non-finite samples in {path}")
    return np.ascontiguousarray(audio.T)


def _load_model(checkpoint_path: Path, kind: str, device: torch.device):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    required = {"model_state_dict", "model_config", "stft_config", "normalizer_mean", "normalizer_std"}
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(f"{checkpoint_path} missing checkpoint fields: {sorted(missing)}")
    stft = get_streaming_config(checkpoint["stft_config"]["name"])
    for key in ("sample_rate", "n_fft", "hop_length", "features_per_frame"):
        if int(checkpoint["stft_config"][key]) != int(getattr(stft, key)):
            raise ValueError(f"{checkpoint_path}: STFT mismatch for {key}")
    config = dict(checkpoint["model_config"])
    if kind == "v1":
        model = CausalBinauralDenoiser(**config)
    elif kind == "v2":
        model = CausalBinauralMaskDenoiser(**config)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    mean = checkpoint["normalizer_mean"].detach().cpu().numpy().astype(np.float32)
    std = checkpoint["normalizer_std"].detach().cpu().numpy().astype(np.float32)
    expected = (stft.features_per_frame,)
    if mean.shape != expected or std.shape != expected or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"{checkpoint_path}: invalid normaliser arrays")
    if model.input_dim != stft.features_per_frame:
        raise ValueError(f"{checkpoint_path}: model/STFT feature dimensions disagree")
    return checkpoint, model, stft, mean, std


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Exact linear CKA using feature-space matrices, avoiding N x N kernels."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        raise ValueError("CKA inputs must be 2-D with matching sample counts >= 2")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = x.T @ y
    xx = x.T @ x
    yy = y.T @ y
    denom = np.linalg.norm(xx, "fro") * np.linalg.norm(yy, "fro")
    return float(np.sum(cross * cross) / denom) if denom > 0 else float("nan")


def _latent_summary(z: np.ndarray) -> dict[str, float]:
    z = np.asarray(z, dtype=np.float32)
    norms = np.linalg.norm(z, axis=1)
    if len(z) > 1:
        delta = np.diff(z, axis=0)
        delta_norm = np.linalg.norm(delta, axis=1)
        denom = np.linalg.norm(z[:-1], axis=1) * np.linalg.norm(z[1:], axis=1)
        valid = denom > 1e-12
        cosine = np.sum(z[:-1] * z[1:], axis=1)[valid] / denom[valid]
    else:
        delta_norm = np.array([], dtype=np.float32)
        cosine = np.array([], dtype=np.float32)
    return {
        "latent_frames": int(z.shape[0]),
        "latent_dim": int(z.shape[1]),
        "latent_mean_norm": float(norms.mean()),
        "latent_std_norm": float(norms.std()),
        "latent_feature_temporal_std_mean": float(z.std(axis=0).mean()),
        "latent_temporal_delta_norm_mean": float(delta_norm.mean()) if len(delta_norm) else 0.0,
        "latent_temporal_delta_norm_std": float(delta_norm.std()) if len(delta_norm) else 0.0,
        "latent_adjacent_frame_cosine_mean": float(cosine.mean()) if len(cosine) else float("nan"),
    }


def _pairwise_condition_comparisons(
    table: pd.DataFrame,
    latents: dict[str, np.ndarray],
    model_name: str,
) -> list[dict[str, Any]]:
    """Compare aligned trajectories for repeated versions of the same utterance."""
    rows: list[dict[str, Any]] = []
    for utterance, group in table.groupby("speech_utterance_id", sort=True):
        records = group.to_dict("records")
        for a, b in combinations(records, 2):
            za = latents[str(a["scene_id"])]
            zb = latents[str(b["scene_id"])]
            if za.shape != zb.shape:
                raise ValueError(f"Frame alignment differs for {a['scene_id']} and {b['scene_id']}")
            na = np.linalg.norm(za, axis=1)
            nb = np.linalg.norm(zb, axis=1)
            denom = na * nb
            valid = denom > 1e-12
            cosine = np.sum(za * zb, axis=1)[valid] / denom[valid]
            displacement = np.linalg.norm(za - zb, axis=1)
            base = {
                "model": model_name,
                "speech_utterance_id": str(utterance),
                "scene_a": str(a["scene_id"]),
                "scene_b": str(b["scene_id"]),
                "split": str(a["split"]),
                "speech_azimuth_a_deg": a.get("speech_azimuth_deg", np.nan),
                "speech_azimuth_b_deg": b.get("speech_azimuth_deg", np.nan),
                "target_snr_a_db": a.get("target_snr_db", np.nan),
                "target_snr_b_db": b.get("target_snr_db", np.nan),
                "mean_frame_cosine_similarity": float(cosine.mean()) if len(cosine) else np.nan,
                "mean_frame_l2_displacement": float(displacement.mean()),
                "rms_frame_l2_displacement": float(np.sqrt(np.mean(displacement ** 2))),
                "linear_cka": _linear_cka(za, zb),
            }
            for key in ("speech_azimuth_deg", "target_snr_db"):
                va, vb = a.get(key, np.nan), b.get(key, np.nan)
                try:
                    base[f"delta_{key}"] = float(vb) - float(va)
                except (TypeError, ValueError):
                    base[f"delta_{key}"] = np.nan
            rows.append(base)
    return rows


def run_extraction(
    project_root: str | Path = Path("."),
    v1_checkpoint: str | Path = DEFAULT_V1,
    v2_checkpoint: str | Path = DEFAULT_V2,
    output_dir: str | Path = DEFAULT_OUTPUT,
    num_threads: int = 2,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    out = Path(output_dir)
    if not out.is_absolute():
        out = root / out
    out.mkdir(parents=True, exist_ok=True)
    v1_path = Path(v1_checkpoint)
    v2_path = Path(v2_checkpoint)
    if not v1_path.is_absolute():
        v1_path = root / v1_path
    if not v2_path.is_absolute():
        v2_path = root / v2_path

    torch.set_num_threads(num_threads)
    device = torch.device("cpu")
    v1_ckpt, v1_model, v1_stft, v1_mean, v1_std = _load_model(v1_path, "v1", device)
    v2_ckpt, v2_model, v2_stft, v2_mean, v2_std = _load_model(v2_path, "v2", device)
    for key in ("sample_rate", "n_fft", "hop_length", "features_per_frame"):
        if getattr(v1_stft, key) != getattr(v2_stft, key):
            raise ValueError(f"V1/V2 STFT configurations differ for {key}")
    if v1_stft.name != v2_stft.name:
        raise ValueError("V1 and V2 checkpoints must use the same named STFT configuration")

    table = _load_scene_table(root)
    audio_dir = root / AUDIO_DIR
    z1: dict[str, np.ndarray] = {}
    z2: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, Any]] = []
    frame_index_rows: list[dict[str, Any]] = []

    print(f"Extracting matched latent states for {len(table)} scenes; device=cpu; threads={num_threads}")
    for _, row in table.iterrows():
        scene_id = str(row["scene_id"])
        audio = _load_audio(audio_dir / f"{scene_id}_mixture.wav")
        features = StreamingSTFT(v1_stft).push(audio)
        if features.shape[0] == 0:
            raise ValueError(f"{scene_id}: no complete STFT frames")
        x1 = (features - v1_mean) / v1_std
        x2 = (features - v2_mean) / v2_std
        t1 = torch.from_numpy(np.ascontiguousarray(x1)).unsqueeze(0).to(device)
        t2 = torch.from_numpy(np.ascontiguousarray(x2)).unsqueeze(0).to(device)
        with torch.inference_mode():
            _, latent1 = v1_model(t1, return_latent=True)
            _, latent2, mask2 = v2_model(t2, return_latent=True, return_mask=True)
        a = latent1.squeeze(0).cpu().numpy().astype(np.float32)
        b = latent2.squeeze(0).cpu().numpy().astype(np.float32)
        mask = mask2.squeeze(0).cpu().numpy().astype(np.float32)
        if a.shape[0] != b.shape[0] or a.shape[0] != features.shape[0]:
            raise RuntimeError(f"{scene_id}: latent frame counts are not aligned")
        if a.shape[1] != 64 or b.shape[1] != 64:
            raise RuntimeError(f"{scene_id}: expected 64-D latents; got {a.shape}, {b.shape}")
        if mask.shape != (features.shape[0], v2_stft.frequency_bins):
            raise RuntimeError(f"{scene_id}: unexpected mask shape {mask.shape}")
        z1[scene_id] = a
        z2[scene_id] = b
        masks[scene_id] = mask

        meta = row.to_dict()
        record: dict[str, Any] = {
            "scene_id": scene_id,
            "speech_utterance_id": str(row["speech_utterance_id"]),
            "speaker_id": str(row["speaker_id"]),
            "split": str(row["split"]),
        }
        for key in ("speech_azimuth_deg", "noise_azimuth_deg", "target_snr_db", "measured_binaural_snr_db"):
            if key in row.index:
                record[key] = row[key]
        record.update({f"v1_{k}": v for k, v in _latent_summary(a).items()})
        record.update({f"v2_{k}": v for k, v in _latent_summary(b).items()})
        record.update({
            "v2_mask_mean": float(mask.mean()),
            "v2_mask_std": float(mask.std()),
            "v2_mask_min": float(mask.min()),
            "v2_mask_p10": float(np.percentile(mask, 10)),
            "v2_mask_median": float(np.percentile(mask, 50)),
            "v2_mask_p90": float(np.percentile(mask, 90)),
            "v2_mask_max": float(mask.max()),
            "v2_mask_fraction_below_0_25": float(np.mean(mask < 0.25)),
        })
        summary_rows.append(record)
        frame_index_rows.extend({"scene_id": scene_id, "frame_index": i, "frame_center_seconds": (i * v1_stft.hop_length + 0.5 * v1_stft.n_fft) / v1_stft.sample_rate} for i in range(a.shape[0]))
        print(f"{scene_id}: frames={a.shape[0]}, v1_latent={a.shape[1]}, v2_latent={b.shape[1]}, mask_mean={mask.mean():.4f}")

    np.savez_compressed(out / "latent_states_v1.npz", **z1)
    np.savez_compressed(out / "latent_states_v2.npz", **z2)
    np.savez_compressed(out / "mask_states_v2.npz", **masks)
    table.to_csv(out / "scene_manifest.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "scene_latent_summary.csv", index=False)
    pd.DataFrame(frame_index_rows).to_csv(out / "frame_index.csv", index=False)

    pair_rows = []
    pair_rows.extend(_pairwise_condition_comparisons(table, z1, "v1"))
    pair_rows.extend(_pairwise_condition_comparisons(table, z2, "v2"))
    pd.DataFrame(pair_rows).to_csv(out / "within_utterance_condition_comparisons.csv", index=False)

    all_ids = table["scene_id"].astype(str).tolist()
    val_ids = table.loc[table["split"] == "validation", "scene_id"].astype(str).tolist()
    all_x1 = np.concatenate([z1[s] for s in all_ids], axis=0)
    all_x2 = np.concatenate([z2[s] for s in all_ids], axis=0)
    val_x1 = np.concatenate([z1[s] for s in val_ids], axis=0)
    val_x2 = np.concatenate([z2[s] for s in val_ids], axis=0)
    cka = {
        "v1_vs_v2_linear_cka_all_scenes_frames_pooled": _linear_cka(all_x1, all_x2),
        "v1_vs_v2_linear_cka_validation_frames_pooled": _linear_cka(val_x1, val_x2),
        "note": "Frame observations are temporally correlated; these CKA values are descriptive, not independent-sample inferential statistics.",
    }
    with (out / "cross_model_cka.json").open("w", encoding="utf-8") as f:
        json.dump(cka, f, indent=2, allow_nan=False)

    run_info = {
        "v1_checkpoint": str(v1_path),
        "v2_checkpoint": str(v2_path),
        "stft_config": {
            "name": v1_stft.name,
            "sample_rate": v1_stft.sample_rate,
            "n_fft": v1_stft.n_fft,
            "hop_length": v1_stft.hop_length,
            "features_per_frame": v1_stft.features_per_frame,
            "frame_count_per_four_second_scene": int(next(iter(z1.values())).shape[0]),
        },
        "scene_count": len(table),
        "validation_scene_count": int((table.split == "validation").sum()),
        "unique_utterance_count": int(table.speech_utterance_id.nunique()),
        "unique_speaker_count": int(table.speaker_id.nunique()),
        "v1_latent_dim": int(next(iter(z1.values())).shape[1]),
        "v2_latent_dim": int(next(iter(z2.values())).shape[1]),
        "v2_latent_definition": "joint latent after shared ear encoders, symmetric fusion, and causal temporal blocks; fusion is invariant to exchanging the two encoded ear vectors and does not explicitly encode signed ear order",
        "v1_latent_definition": "joint binaural encoder latent after causal temporal blocks",
        "primary_purpose": "characterise latent-state responses to auditory scene conditions; not optimise denoising",
        "cross_model_linear_cka": cka,
        "limitations": [
            "Scenes reuse source utterances and are not independent observations.",
            "Speakers overlap between training and validation splits.",
            "V1 and V2 latent coordinates have different learned bases; compare representational geometry, not raw coordinate values.",
            "V2 fusion [mean, absolute difference, product] is invariant to exchanging the two encoded ear vectors, so it has no explicit signed ear-order term. Because normalisation statistics are feature-specific, swapping raw waveform channels before normalisation is not necessarily an exact invariance.",
        ],
    }
    with (out / "extraction_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, allow_nan=False)
    print(f"\nLatent extraction complete: {out}")
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--v1-checkpoint", type=Path, default=DEFAULT_V1)
    parser.add_argument("--v2-checkpoint", type=Path, default=DEFAULT_V2)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--num-threads", type=int, default=2)
    args = parser.parse_args()
    run_extraction(
        project_root=args.project_root,
        v1_checkpoint=args.v1_checkpoint,
        v2_checkpoint=args.v2_checkpoint,
        output_dir=args.output_dir,
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    main()
