#!/usr/bin/env python3
"""Independent verification of AURA Day 06 pilot_mixtures_v2.

Reopens the saved speech, noise and mixture WAVs; independently reconstructs
mixtures using the manifest's common noise gain; rebuilds the operational
active-speech mask from the original clean mono utterance; and recalculates
active/full-clip binaural and per-ear SNR.

Run from the AURA repository root:
    python scripts/day06/verify_day06_pilot_v2.py

Outputs are written under:
    outputs/day06/pilot_mixtures_v2/qa_independent/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

SAMPLE_RATE = 16_000
N_SAMPLES = 64_000
DEFAULT_PILOT = Path("outputs/day06/pilot_mixtures_v2")
DEFAULT_TOLERANCE_DB = 0.02
DEFAULT_RECONSTRUCTION_TOL = 2e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def active_mask_from_clean_speech(
    clean_mono: np.ndarray,
    *,
    sample_rate: int,
    frame_ms: float,
    threshold_db: float,
    expected_samples: int,
) -> np.ndarray:
    """Independently rebuild the v2 operational 20-ms RMS mask."""
    x = np.asarray(clean_mono, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Original clean speech must be non-empty, finite and mono.")
    frame_n = int(round(sample_rate * frame_ms / 1000.0))
    if frame_n <= 0:
        raise ValueError(f"Invalid active frame length: {frame_ms} ms")
    frame_count = int(np.ceil(x.size / frame_n))
    padded = np.pad(x, (0, frame_count * frame_n - x.size))
    frames = padded.reshape(frame_count, frame_n)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 0:
        raise ValueError("Clean speech has zero frame RMS.")
    threshold = peak * (10.0 ** (threshold_db / 20.0))
    frame_mask = rms >= threshold
    sample_mask = np.repeat(frame_mask, frame_n)[: x.size]
    if sample_mask.size < expected_samples:
        sample_mask = np.pad(
            sample_mask, (0, expected_samples - sample_mask.size), constant_values=False
        )
    else:
        sample_mask = sample_mask[:expected_samples]
    if not np.any(sample_mask):
        raise ValueError("Independent active mask contains no active samples.")
    return sample_mask.astype(bool)


def read_binaural(path: Path, *, label: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{label}: expected {SAMPLE_RATE} Hz, found {sr} Hz ({path}).")
    if audio.shape != (N_SAMPLES, 2):
        raise ValueError(
            f"{label}: expected {(N_SAMPLES, 2)} samples/channels, got {audio.shape} ({path})."
        )
    if not np.isfinite(audio).all():
        raise ValueError(f"{label}: non-finite audio ({path}).")
    return np.asarray(audio.T, dtype=np.float64)


def snr_metrics(speech: np.ndarray, noise: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    s = np.asarray(speech, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    if s.shape != n.shape or s.ndim != 2 or s.shape[0] != 2:
        raise ValueError("SNR signals must have matching (2, samples) shapes.")
    if mask is not None:
        s = s[:, mask]
        n = n[:, mask]
    if s.shape[1] == 0:
        raise ValueError("No samples selected for SNR calculation.")
    sp = float(np.mean(s * s))
    npow = float(np.mean(n * n))
    if sp <= 0 or npow <= 0:
        raise ValueError("SNR calculation encountered zero signal/noise power.")
    result = {"binaural": float(10.0 * np.log10(sp / npow))}
    for i, ear in enumerate(("left", "right")):
        ep = float(np.mean(s[i] * s[i]))
        en = float(np.mean(n[i] * n[i]))
        result[ear] = float(10.0 * np.log10(ep / en)) if ep > 0 and en > 0 else float("nan")
    return result


def resolve_output_file(pilot_root: Path, relative: str, field: str) -> Path:
    path = (pilot_root / str(relative)).resolve()
    root = pilot_root.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Manifest path escapes pilot directory in {field}: {relative}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {field}: {path}")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="AURA repository root")
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT, help="Pilot directory")
    parser.add_argument("--snr-tolerance-db", type=float, default=DEFAULT_TOLERANCE_DB)
    parser.add_argument("--reconstruction-tolerance", type=float, default=DEFAULT_RECONSTRUCTION_TOL)
    parser.add_argument("--force", action="store_true", help="Replace prior QA output directory")
    args = parser.parse_args()

    repo = args.root.resolve()
    pilot_root = args.pilot if args.pilot.is_absolute() else repo / args.pilot
    pilot_root = pilot_root.resolve()
    manifest_path = pilot_root / "pilot_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Pilot manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path)
    required = {
        "condition_id", "dataset", "target_active_speech_snr_db",
        "measured_active_speech_binaural_snr_db", "measured_active_speech_left_snr_db",
        "measured_active_speech_right_snr_db", "measured_full_clip_binaural_snr_db",
        "measured_full_clip_left_snr_db", "measured_full_clip_right_snr_db",
        "active_frame_ms", "active_threshold_db_re_peak_frame_rms", "active_mask_samples",
        "noise_common_gain", "speech_source_path", "speech_source_sha256",
        "speech_reference_file", "noise_reference_file", "mixture_file",
        "mixture_peak_abs", "mixture_peak_exceeds_unity", "sample_rate_hz", "duration_s",
    }
    missing = sorted(required - set(manifest.columns))
    if missing:
        raise ValueError(f"Pilot manifest missing required columns: {missing}")
    if manifest.empty:
        raise ValueError("Pilot manifest is empty.")
    if len(manifest) != 450:
        raise ValueError(f"Expected the 450-condition v2 pilot, found {len(manifest)} rows.")
    dataset_counts = manifest["dataset"].astype(str).str.upper().value_counts().to_dict()
    if dataset_counts.get("DEMAND", 0) != 375 or dataset_counts.get("WHAM", 0) != 75:
        raise ValueError(f"Expected 375 DEMAND and 75 WHAM conditions, found {dataset_counts}.")
    expected_targets = {-6.0, 0.0, 6.0}
    actual_targets = set(pd.to_numeric(manifest["target_active_speech_snr_db"]).astype(float).unique())
    if actual_targets != expected_targets:
        raise ValueError(f"Expected active SNR targets {sorted(expected_targets)}, found {sorted(actual_targets)}.")
    if manifest["condition_id"].duplicated().any():
        raise ValueError("Duplicate condition_id values in pilot manifest.")

    # Rebuild each speech-direction mask once using the original clean mono source.
    masks: dict[tuple[str, float, float], np.ndarray] = {}
    clean_hashes: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for idx, row in manifest.iterrows():
        cid = str(row["condition_id"])
        try:
            speech_source = Path(str(row["speech_source_path"]))
            if not speech_source.is_absolute():
                speech_source = repo / speech_source
            speech_source = speech_source.resolve()
            if not speech_source.is_file():
                raise FileNotFoundError(f"Original clean speech not found: {speech_source}")
            source_key = str(speech_source)
            actual_speech_hash = clean_hashes.get(source_key)
            if actual_speech_hash is None:
                actual_speech_hash = sha256_file(speech_source)
                clean_hashes[source_key] = actual_speech_hash
            expected_speech_hash = str(row["speech_source_sha256"])
            if expected_speech_hash and expected_speech_hash.lower() != "nan":
                if actual_speech_hash.lower() != expected_speech_hash.lower():
                    raise ValueError("Original speech SHA256 does not match pilot manifest.")

            mask_key = (
                source_key,
                float(row["active_frame_ms"]),
                float(row["active_threshold_db_re_peak_frame_rms"]),
            )
            mask = masks.get(mask_key)
            if mask is None:
                clean, clean_sr = sf.read(speech_source, dtype="float32")
                if clean_sr != SAMPLE_RATE or clean.ndim != 1:
                    raise ValueError(
                        f"Original clean speech must be 16 kHz mono; got sr={clean_sr}, shape={clean.shape}."
                    )
                if clean.size > N_SAMPLES:
                    raise ValueError("Original clean speech exceeds the four-second pilot duration.")
                mask = active_mask_from_clean_speech(
                    clean,
                    sample_rate=SAMPLE_RATE,
                    frame_ms=mask_key[1],
                    threshold_db=mask_key[2],
                    expected_samples=N_SAMPLES,
                )
                masks[mask_key] = mask

            stored_mask_n = int(row["active_mask_samples"])
            if int(mask.sum()) != stored_mask_n:
                raise ValueError(
                    f"Active-mask sample count mismatch: independently={int(mask.sum())}, manifest={stored_mask_n}."
                )

            speech_path = resolve_output_file(pilot_root, row["speech_reference_file"], "speech reference")
            noise_path = resolve_output_file(pilot_root, row["noise_reference_file"], "noise reference")
            mix_path = resolve_output_file(pilot_root, row["mixture_file"], "mixture")
            speech = read_binaural(speech_path, label="speech reference")
            noise_unscaled = read_binaural(noise_path, label="noise reference")
            mixture = read_binaural(mix_path, label="mixture")

            gain = float(row["noise_common_gain"])
            if not np.isfinite(gain) or gain <= 0:
                raise ValueError(f"Invalid common noise gain: {gain}")
            noise_scaled = noise_unscaled * gain
            reconstructed = speech + noise_scaled
            residual = float(np.max(np.abs(mixture - reconstructed)))
            if residual > args.reconstruction_tolerance:
                raise ValueError(
                    f"Mixture reconstruction residual {residual:.3g} exceeds "
                    f"{args.reconstruction_tolerance:.3g}."
                )

            active = snr_metrics(speech, noise_scaled, mask)
            full = snr_metrics(speech, noise_scaled, None)
            target = float(row["target_active_speech_snr_db"])
            active_error = active["binaural"] - target
            if abs(active_error) > args.snr_tolerance_db:
                raise ValueError(
                    f"Independent active SNR error {active_error:.4f} dB exceeds tolerance."
                )

            # Compare independent measurements to the values recorded by the generator.
            metric_pairs = [
                (active["binaural"], "measured_active_speech_binaural_snr_db"),
                (active["left"], "measured_active_speech_left_snr_db"),
                (active["right"], "measured_active_speech_right_snr_db"),
                (full["binaural"], "measured_full_clip_binaural_snr_db"),
                (full["left"], "measured_full_clip_left_snr_db"),
                (full["right"], "measured_full_clip_right_snr_db"),
            ]
            metric_diffs = {}
            for actual, field in metric_pairs:
                recorded = float(row[field])
                diff = actual - recorded
                metric_diffs[f"{field}_recalc_minus_recorded_db"] = diff
                if abs(diff) > 0.02:
                    raise ValueError(f"Independent {field} differs by {diff:.4f} dB.")

            peak = float(np.max(np.abs(mixture)))
            recorded_peak = float(row["mixture_peak_abs"])
            peak_diff = abs(peak - recorded_peak)
            if peak_diff > 2e-6:
                raise ValueError(f"Peak amplitude differs from manifest by {peak_diff:.3g}.")
            exceeds_unity = peak > 1.0
            if exceeds_unity != bool(row["mixture_peak_exceeds_unity"]):
                raise ValueError("Unity-peak flag differs from recomputed mixture peak.")

            rows.append({
                "condition_id": cid,
                "dataset": str(row["dataset"]),
                "target_active_speech_snr_db": target,
                "independent_active_binaural_snr_db": active["binaural"],
                "independent_active_left_snr_db": active["left"],
                "independent_active_right_snr_db": active["right"],
                "independent_full_binaural_snr_db": full["binaural"],
                "independent_full_left_snr_db": full["left"],
                "independent_full_right_snr_db": full["right"],
                "active_snr_error_db": active_error,
                "mixture_reconstruction_max_abs_residual": residual,
                "mixture_peak_abs_recomputed": peak,
                "mixture_exceeds_unity": exceeds_unity,
                "active_mask_samples_recomputed": int(mask.sum()),
                **metric_diffs,
                "status": "PASS",
            })
        except Exception as exc:
            failures.append(f"{cid}: {type(exc).__name__}: {exc}")
            rows.append({"condition_id": cid, "dataset": str(row.get("dataset", "")), "status": "FAIL", "error": str(exc)})

        if (idx + 1) % 50 == 0 or idx + 1 == len(manifest):
            print(f"Independently checked {idx + 1}/{len(manifest)} mixtures")

    result = pd.DataFrame(rows)
    out_dir = pilot_root / "qa_independent"
    if out_dir.exists() and not args.force:
        raise FileExistsError(f"QA output already exists: {out_dir}. Use --force to replace it.")
    out_dir.mkdir(parents=True, exist_ok=args.force)
    result.to_csv(out_dir / "independent_verification.csv", index=False)

    passed = int((result["status"] == "PASS").sum())
    failed = int((result["status"] == "FAIL").sum())
    pass_df = result[result["status"] == "PASS"].copy()
    summary: dict[str, Any] = {
        "pilot": str(pilot_root),
        "manifest_rows": int(len(manifest)),
        "verified_pass": passed,
        "verified_fail": failed,
        "snr_tolerance_db": float(args.snr_tolerance_db),
        "mixture_reconstruction_tolerance": float(args.reconstruction_tolerance),
        "maximum_absolute_active_snr_error_db": (
            float(pass_df["active_snr_error_db"].abs().max()) if passed else None
        ),
        "maximum_mixture_reconstruction_residual": (
            float(pass_df["mixture_reconstruction_max_abs_residual"].max()) if passed else None
        ),
        "mixtures_exceeding_unity_peak": (
            int(pass_df["mixture_exceeds_unity"].sum()) if passed else None
        ),
        "status": "PASS" if failed == 0 and passed == len(manifest) else "FAIL",
        "failures": failures[:100],
        "note": (
            "Independent verification reopens the saved float WAVs, reconstructs the mixture from saved references "
            "and manifest common gain, rebuilds the active mask from the original clean mono speech, and independently "
            "recalculates active/full-clip binaural and per-ear SNR."
        ),
    }
    with (out_dir / "independent_verification_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nINDEPENDENT VERIFICATION", summary["status"])
    print(f"Passed: {passed}/{len(manifest)}")
    print(f"Failed: {failed}")
    print(f"Maximum |active SNR error|: {summary['maximum_absolute_active_snr_error_db']}")
    print(f"Maximum reconstruction residual: {summary['maximum_mixture_reconstruction_residual']}")
    print(f"Results: {out_dir}")
    if failures:
        print("\nFirst failures:")
        for failure in failures[:20]:
            print(" -", failure)
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
