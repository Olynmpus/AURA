"""Run a small real-speech smoke test for AURA speech metrics."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from src.evaluation.speech_metrics import evaluate_speech_pair
from src.evaluation.benchmark.noise_generation import mix_at_snr


def load_reference(path: str, expected_rate: int = 16000) -> np.ndarray:
    signal, sample_rate = sf.read(path, dtype="float64")

    if signal.ndim != 1:
        raise ValueError(f"Expected mono audio: {path}")

    if sample_rate != expected_rate:
        raise ValueError(
            f"Expected {expected_rate} Hz, received {sample_rate} Hz: {path}"
        )

    if not np.all(np.isfinite(signal)):
        raise ValueError(f"Non-finite audio samples: {path}")

    if np.max(np.abs(signal)) <= 1e-12:
        raise ValueError(f"Silent recording: {path}")

    return signal


def run_pilot(
    manifest_path: Path,
    output_dir: Path,
    snr_levels: list[float],
    noise_types: list[str],
    replicates: int,
    base_seed: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(encoding="utf-8", newline="") as handle:
        recordings = list(csv.DictReader(handle))

    results = []
    failures = []
    started = time.perf_counter()

    total = len(recordings) * len(noise_types) * len(snr_levels) * replicates
    completed = 0

    for recording in recordings:
        reference = load_reference(recording["audio_path"])

        for noise_type in noise_types:
            for snr_db in snr_levels:
                for replicate in range(replicates):
                    completed += 1

                    # Deterministic seed for every unique condition.
                    seed = (
                        base_seed
                        + int(recording["speaker_id"]) * 100000
                        + int(recording["utterance_id"].split("-")[-1]) * 100
                        + int(snr_db * 10)
                        + replicate
                        + (0 if noise_type == "white" else 50000000)
                    )

                    row = {
                        "speaker_id": recording["speaker_id"],
                        "utterance_id": recording["utterance_id"],
                        "noise_type": noise_type,
                        "requested_snr_db": snr_db,
                        "replicate": replicate,
                        "seed": seed,
                        "duration_seconds": recording["duration_seconds"],
                    }

                    try:
                        mixture = mix_at_snr(
                            reference=reference,
                            snr_db=snr_db,
                            noise_type=noise_type,
                            seed=seed,
                        )

                        scores = evaluate_speech_pair(
                            mixture.reference,
                            mixture.mixture,
                            sample_rate=16000,
                        )

                        row.update(scores.to_dict())
                        row["measured_snr_db"] = mixture.measured_snr_db
                        row["common_gain"] = mixture.common_gain
                        row["status"] = "success"
                        row["error"] = ""

                    except Exception as exc:
                        row.update({
                            "measured_snr_db": None,
                            "common_gain": None,
                            "stoi": None,
                            "estoi": None,
                            "visqol_moslqo": None,
                            "pesq_moslqo": None,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        })

                        failures.append({
                            "utterance_id": recording["utterance_id"],
                            "noise_type": noise_type,
                            "snr_db": snr_db,
                            "replicate": replicate,
                            "error": row["error"],
                        })

                    results.append(row)

                    print(
                        f"[{completed}/{total}] "
                        f"{recording['utterance_id']} | "
                        f"{noise_type} | {snr_db:+g} dB | "
                        f"{row['status']}"
                    )

    elapsed = time.perf_counter() - started

    results_path = output_dir / "pilot_results.csv"
    audit_path = output_dir / "pilot_audit.json"

    fields = list(results[0].keys()) if results else []

    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    audit = {
        "benchmark": "AURA speech metrics pilot",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "sample_rate": 16000,
        "noise_types": noise_types,
        "snr_levels_db": snr_levels,
        "replicates": replicates,
        "base_seed": base_seed,
        "planned_evaluations": total,
        "completed_evaluations": len(results),
        "successful_evaluations": sum(
            row["status"] == "success" for row in results
        ),
        "failed_evaluations": len(failures),
        "elapsed_seconds": round(elapsed, 3),
        "mean_seconds_per_evaluation": round(
            elapsed / len(results), 3
        ) if results else None,
        "failures": failures,
        "results_file": results_path.name,
    }

    audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("\nPILOT SUMMARY")
    print(json.dumps(audit, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "data/experiments/speech_benchmark/speech_manifest.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/experiments/speech_benchmark/pilot"),
    )
    parser.add_argument(
        "--snr",
        type=float,
        nargs="+",
        default=[20, 0],
    )
    parser.add_argument(
        "--noise",
        nargs="+",
        choices=["white", "pink"],
        default=["white", "pink"],
    )
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261223)

    args = parser.parse_args()

    run_pilot(
        manifest_path=args.manifest,
        output_dir=args.output,
        snr_levels=args.snr,
        noise_types=args.noise,
        replicates=args.replicates,
        base_seed=args.seed,
    )


if __name__ == "__main__":
    main()
