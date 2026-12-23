"""Extract AURA features from the controlled SNR sensitivity dataset.

This script reads the SNR stimuli and manifest and writes all outputs
inside the SNR sensitivity directory. It does not modify the original
voice-quality verification results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import parselmouth
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.voice_quality_features import extract_voice_quality_features
from src.features.voicing import detect_voiced_regions


FEATURE_FIELDS = [
    "f0_mean_hz",
    "f0_median_hz",
    "f0_std_hz",
    "f0_range_hz",
    "hnr_db",
    "h1_h2_db",
    "spectral_tilt_db_per_octave",
    "cpp",
    "praat_cpps",
    "jitter_local",
    "shimmer_local",
    "praat_hnr_db",
    "praat_jitter_local",
    "praat_shimmer_local",
    "channel_count",
    "sample_rate",
]


def json_safe(value):
    """Convert NumPy values into JSON-compatible Python values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    return value


def load_manifest(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"Manifest contains no records: {path}")

    required = {
        "signal_id",
        "snr_target_db",
        "replicate",
        "random_seed",
        "sample_rate",
        "duration_seconds",
        "sample_count",
        "measured_snr_db",
    }

    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    ids = [row["signal_id"] for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate signal IDs.")

    return rows


def extract_one(
    signal: np.ndarray,
    sample_rate: int,
) -> tuple[dict, dict]:
    """Run the existing AURA feature extractor and voicing detector."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError(
            f"Expected mono waveform; received shape {signal.shape}"
        )

    features = extract_voice_quality_features(
        signal,
        sample_rate=sample_rate,
    )

    detection = detect_voiced_regions(
        signal,
        sample_rate=sample_rate,
    )

    voiced_mask = detection["voiced_mask"]
    frame_count = int(len(voiced_mask))
    voiced_count = int(detection["voiced_frame_count"])

    voicing = {
        "voiced_frame_count": voiced_count,
        "total_frame_count": frame_count,
        "voiced_frame_proportion": (
            voiced_count / frame_count if frame_count else None
        ),
        "region_count": len(detection["regions"]),
        "voiced_duration_seconds": float(
            sum(
                region["duration_seconds"]
                for region in detection["regions"]
            )
        ),
        "regions": detection["regions"],
        "mean_periodicity": (
            float(np.mean(detection["periodicity"]))
            if len(detection["periodicity"])
            else None
        ),
        "mean_voiced_periodicity": (
            float(np.mean(detection["periodicity"][voiced_mask]))
            if voiced_count
            else None
        ),
    }

    return json_safe(features), json_safe(voicing)


def main():
    parser = argparse.ArgumentParser(
        description="Extract AURA features from the SNR sensitivity dataset."
    )

    parser.add_argument(
        "--input-dir",
        default="research/voice_quality_verification/results/snr_sensitivity",
        help="Directory containing the SNR stimuli and manifest.",
    )

    args = parser.parse_args()

    output_dir = Path(args.input_dir).resolve()

    npz_path = output_dir / "snr_sensitivity_stimuli.npz"
    manifest_path = output_dir / "snr_sensitivity_manifest.csv"

    if not npz_path.exists():
        raise FileNotFoundError(npz_path)

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = load_manifest(manifest_path)

    print(f"Loading stimuli: {npz_path}")
    print(f"Manifest records: {len(manifest)}")

    rows = []
    detailed_results = []

    with np.load(npz_path, allow_pickle=False) as archive:
        available_ids = set(archive.files)
        expected_ids = {row["signal_id"] for row in manifest}

        missing_ids = expected_ids - available_ids
        extra_ids = available_ids - expected_ids

        if missing_ids:
            raise ValueError(
                f"Missing waveforms for IDs: {sorted(missing_ids)}"
            )

        if extra_ids:
            print(
                f"Warning: {len(extra_ids)} waveform keys "
                "are not present in the manifest."
            )

        for index, metadata in enumerate(manifest, start=1):
            signal_id = metadata["signal_id"]
            sample_rate = int(metadata["sample_rate"])
            expected_samples = int(metadata["sample_count"])

            signal = np.asarray(archive[signal_id])

            if signal.ndim != 1:
                raise ValueError(
                    f"{signal_id}: expected mono waveform, "
                    f"received shape {signal.shape}"
                )

            if signal.size != expected_samples:
                raise ValueError(
                    f"{signal_id}: expected {expected_samples} samples, "
                    f"received {signal.size}"
                )

            if not np.all(np.isfinite(signal)):
                raise ValueError(
                    f"{signal_id}: waveform contains non-finite values."
                )

            if signal_rate := sample_rate:
                if signal_rate <= 0:
                    raise ValueError(
                        f"{signal_id}: invalid sample rate."
                    )

            features, voicing = extract_one(signal, sample_rate)

            row = {
                **metadata,
                "signal_id": signal_id,
                "sample_rate": sample_rate,
                "sample_count": int(signal.size),
                "experiment": "snr_sensitivity",
            }

            for field in FEATURE_FIELDS:
                row[field] = features.get(field)

            row["harmonic_amplitudes"] = json.dumps(
                features.get("harmonic_amplitudes"),
                allow_nan=False,
            )

            for key, value in features.items():
                if key.endswith("_per_channel"):
                    row[key] = json.dumps(value, allow_nan=False)

            row["voiced_frame_count"] = voicing["voiced_frame_count"]
            row["total_frame_count"] = voicing["total_frame_count"]
            row["voiced_frame_proportion"] = (
                voicing["voiced_frame_proportion"]
            )
            row["region_count"] = voicing["region_count"]
            row["voiced_duration_seconds"] = (
                voicing["voiced_duration_seconds"]
            )
            row["mean_periodicity"] = voicing["mean_periodicity"]
            row["mean_voiced_periodicity"] = (
                voicing["mean_voiced_periodicity"]
            )
            row["voicing_regions"] = json.dumps(
                voicing["regions"],
                allow_nan=False,
            )

            rows.append(row)

            detailed_results.append({
                "metadata": metadata,
                "features": features,
                "voicing": voicing,
            })

            print(
                f"[{index:03d}/{len(manifest):03d}] "
                f"{signal_id}: "
                f"voiced={voicing['voiced_frame_proportion']}"
            )

    csv_path = output_dir / "snr_sensitivity_results.csv"

    fieldnames = list(rows[0].keys())

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "snr_sensitivity_detailed_results.json"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            detailed_results,
            handle,
            indent=2,
            allow_nan=False,
        )

    run_metadata = {
        "experiment": "AURA controlled SNR sensitivity",
        "extraction_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "stimulus_count": len(rows),
        "sample_rate_hz": sorted({
            int(row["sample_rate"]) for row in manifest
        }),
        "replicates_per_condition": 10,
        "feature_extractor": "extract_voice_quality_features",
        "voicing_detector": "detect_voiced_regions",
        "outputs": [
            csv_path.name,
            json_path.name,
        ],
        "cepstral_measure": {
            "name": "Praat CPPS",
            "method": "PowerCepstrogram: Get CPPS",
            "parselmouth_version": parselmouth.__version__,
            "praat_version": parselmouth.PRAAT_VERSION,
            "pitch_floor_hz": 60.0,
            "time_step_seconds": 0.002,
            "maximum_frequency_hz": 5000.0,
            "pre_emphasis_from_hz": 50.0,
            "subtract_trend_before_smoothing": False,
            "time_averaging_window_seconds": 0.010,
            "quefrency_averaging_window_seconds": 0.001,
            "peak_search_pitch_range_hz": [60.0, 330.0],
            "tolerance": 0.05,
            "interpolation": "Parabolic",
            "trend_line_quefrency_range_seconds": [0.001, 0.0],
            "trend_type": "Straight",
            "fit_method": "Robust",
        },
    }

    metadata_path = (
        output_dir / "snr_sensitivity_run_metadata.json"
    )

    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2)

    print("\nSNR sensitivity extraction completed.")
    print(f"Results CSV: {csv_path}")
    print(f"Detailed JSON: {json_path}")
    print(f"Run metadata: {metadata_path}")
    print(f"Signals processed: {len(rows)}")


if __name__ == "__main__":
    main()
