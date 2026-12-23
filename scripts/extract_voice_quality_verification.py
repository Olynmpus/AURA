
"""
AURA Voice Quality Features
Initial Technical Verification — Feature Extraction

Loads the validated synthetic signals and extracts:
- AURA voice-quality features
- Praat comparison measurements
- Per-channel measurements
- Voicing detection information

The production feature extraction algorithms are not modified.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.features.voice_quality_features import (
    extract_voice_quality_features,
)
from src.features.voicing import detect_voiced_regions


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    ROOT
    / "research"
    / "voice_quality_verification"
    / "results"
)

SAMPLE_RATE = 16000


def json_safe(value):
    """Convert NumPy values into JSON-compatible Python values."""

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    return value


def extract_signal_features(
    signal: np.ndarray,
) -> tuple[dict, list]:
    """Extract features and channel-specific voicing information."""

    features = extract_voice_quality_features(
        signal,
        sample_rate=SAMPLE_RATE,
    )

    channels = (
        signal[np.newaxis, :]
        if signal.ndim == 1
        else signal
    )

    voicing = []

    for channel_index, channel in enumerate(channels):

        detection = detect_voiced_regions(
            channel,
            sample_rate=SAMPLE_RATE,
        )

        regions = detection["regions"]

        voicing.append({
            "channel": channel_index + 1,
            "voiced_frame_count": int(
                detection["voiced_frame_count"]
            ),
            "region_count": len(regions),
            "voiced_duration_seconds": float(
                sum(
                    region["duration_seconds"]
                    for region in regions
                )
            ),
            "regions": regions,
        })

    return json_safe(features), json_safe(voicing)


def make_result_row(
    metadata: dict,
    features: dict,
    voicing: list,
) -> dict:
    """Combine input metadata and extracted measurements."""

    row = {
        "signal_id": metadata["signal_id"],
        "experiment": metadata["experiment"],
        "condition": metadata["condition"],
        "sample_rate": metadata["sample_rate"],
        "duration_seconds": metadata["duration_seconds"],
        "sample_count": metadata["sample_count"],
        "input_parameters": json.dumps(
            metadata["parameters"]
        ),
        "voicing_per_channel": json.dumps(voicing),
    }

    if "measured_snr_db" in metadata:
        row["measured_snr_db"] = metadata["measured_snr_db"]

    for key, value in features.items():

        if isinstance(value, (list, dict)):
            row[key] = json.dumps(value)

        else:
            row[key] = value

    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write result records to CSV."""

    if not rows:
        return

    fieldnames = list(dict.fromkeys(
        key
        for row in rows
        for key in row
    ))

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def main() -> None:

    signal_path = RESULTS_DIR / "synthetic_signals.npz"
    metadata_path = RESULTS_DIR / "experiment_metadata.json"

    if not signal_path.exists():
        raise FileNotFoundError(signal_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)

    archive = np.load(signal_path)

    result_rows = []
    detailed_results = []

    print("\nAURA VOICE QUALITY FEATURE EXTRACTION")
    print("=" * 60)

    try:
        for index, record in enumerate(metadata["experiments"], start=1):

            signal_id = record["signal_id"]
            signal = archive[signal_id]

            print(
                f"[{index:02d}/{len(metadata['experiments'])}] "
                f"{signal_id}",
                end=" ... ",
                flush=True,
            )

            features, voicing = extract_signal_features(signal)

            row = make_result_row(
                record,
                features,
                voicing,
            )

            result_rows.append(row)

            detailed_results.append({
                "input": record,
                "features": features,
                "voicing": voicing,
            })

            print("complete")

    finally:
        archive.close()

    # Combined dataset
    write_csv(
        RESULTS_DIR / "all_results.csv",
        result_rows,
    )

    # Experiment-specific datasets
    for experiment, filename in [
        ("Experiment 1", "experiment_1_results.csv"),
        ("Experiment 2", "experiment_2_results.csv"),
    ]:

        experiment_rows = [
            row
            for row in result_rows
            if row["experiment"] == experiment
        ]

        write_csv(
            RESULTS_DIR / filename,
            experiment_rows,
        )

    # Full structured results
    with open(
        RESULTS_DIR / "detailed_results.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            detailed_results,
            file,
            indent=2,
        )

    print("\nEXTRACTION SUMMARY")
    print("=" * 60)
    print(f"Signals processed: {len(result_rows)}")
    print("Experiment 1:", sum(
        row["experiment"] == "Experiment 1"
        for row in result_rows
    ))
    print("Experiment 2:", sum(
        row["experiment"] == "Experiment 2"
        for row in result_rows
    ))

    print("\nOutput files:")
    print("  all_results.csv")
    print("  experiment_1_results.csv")
    print("  experiment_2_results.csv")
    print("  detailed_results.json")

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
