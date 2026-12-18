"""Validate the AURA Day 1 binaural dataset."""

import csv
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import soundfile as sf

from src.audio.scene_generator import calculate_binaural_snr


DEFAULT_ROOT = Path("outputs/day01/datasets")

EXPECTED_AZIMUTHS = {-60, -30, 0, 30, 60}
EXPECTED_SNRS = {-12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12}

EXPECTED_RATE = 16000
EXPECTED_SAMPLES = 64000
TOLERANCE_DB = 0.05

def main(root=DEFAULT_ROOT):
    root = Path(root)
    audio_dir = root / "audio"
    manifest = root / "scene_metadata.csv"
    errors = []

    if not manifest.exists():
        raise FileNotFoundError(manifest)

    with manifest.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    print("AURA Day 1 dataset validation")
    print("-----------------------------")
    print(f"Metadata records: {len(rows)}")

    if len(rows) != 55:
        errors.append(f"Expected 55 records, found {len(rows)}")

    scene_ids = [row["scene_id"] for row in rows]

    if len(set(scene_ids)) != len(scene_ids):
        errors.append("Duplicate scene IDs found")

    conditions = Counter(
        (
            int(row["speech_azimuth_deg"]),
            int(row["target_snr_db"]),
        )
        for row in rows
    )

    expected_conditions = {
        (azimuth, snr)
        for azimuth in EXPECTED_AZIMUTHS
        for snr in EXPECTED_SNRS
    }

    if set(conditions) != expected_conditions:
        errors.append("Missing or unexpected experimental conditions")

    if any(count != 1 for count in conditions.values()):
        errors.append("Experimental conditions are not uniquely balanced")

    speakers = Counter()
    verified_files = 0
    verified_mixtures = 0
    snr_errors = []

    for row in rows:
        scene_id = row["scene_id"]
        speakers[row["speaker_id"]] += 1

        paths = {
            kind: audio_dir / f"{scene_id}_{kind}.wav"
            for kind in ("speech", "noise", "mixture")
        }

        audio = {}

        for kind, path in paths.items():
            if not path.exists():
                errors.append(f"Missing file: {path}")
                continue

            try:
                signal, rate = sf.read(
                    path,
                    dtype="float32",
                    always_2d=True,
                )
            except Exception as exc:
                errors.append(f"Cannot decode {path}: {exc}")
                continue

            if rate != EXPECTED_RATE:
                errors.append(f"Incorrect sample rate: {path}")

            if signal.shape != (EXPECTED_SAMPLES, 2):
                errors.append(
                    f"Incorrect shape {signal.shape}: {path}"
                )

            if not np.all(np.isfinite(signal)):
                errors.append(f"Non-finite samples: {path}")

            audio[kind] = signal.T
            verified_files += 1

        if len(audio) != 3:
            continue

        speech = audio["speech"]
        noise = audio["noise"]
        mixture = audio["mixture"]

        reconstructed = speech + noise

        if not np.allclose(
            mixture,
            reconstructed,
            atol=1e-6,
            rtol=1e-5,
        ):
            errors.append(f"Mixture mismatch: {scene_id}")
        else:
            verified_mixtures += 1

        try:
            measured, left, right = calculate_binaural_snr(
                speech,
                noise,
            )

            target = float(row["target_snr_db"])

            if abs(measured - target) > TOLERANCE_DB:
                errors.append(
                    f"{scene_id}: binaural SNR {measured:.3f} "
                    f"dB differs from target {target:.1f} dB"
                )

            recorded = float(row["measured_binaural_snr_db"])

            if abs(measured - recorded) > TOLERANCE_DB:
                errors.append(
                    f"{scene_id}: metadata SNR does not match audio"
                )

            snr_errors.append(abs(measured - target))

        except Exception as exc:
            errors.append(f"SNR validation failed for {scene_id}: {exc}")

    expected_speaker_count = 5

    if len(speakers) != expected_speaker_count:
        errors.append(
            f"Expected 5 speakers, found {len(speakers)}"
        )

    if any(count != 11 for count in speakers.values()):
        errors.append(
            f"Expected 11 scenes per speaker, found {dict(speakers)}"
        )

    print(f"Unique speakers:  {len(speakers)}")
    print(f"Verified files:   {verified_files}")
    print(f"Verified mixtures: {verified_mixtures}")

    if verified_files != 165:
        errors.append(
            f"Expected 165 verified audio files, found {verified_files}"
        )

    if verified_mixtures != 55:
        errors.append(
            f"Expected 55 verified mixtures, found {verified_mixtures}"
        )

    if snr_errors:
        print(f"Maximum SNR error: {max(snr_errors):.5f} dB")

    print(f"Errors:           {len(errors)}")

    for error in errors:
        print(f"ERROR: {error}")

    if errors:
        raise SystemExit("Dataset validation FAILED.")

    print("\nDATASET VALIDATION PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Validate an AURA dataset."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_ROOT,
    )
    args = parser.parse_args()
    main(args.dataset_dir)
