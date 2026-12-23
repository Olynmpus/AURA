#!/usr/bin/env python3
"""
AURA controlled SNR sensitivity experiment
===========================================

This script has two explicit stages:

1. generate
   Creates additional idealised noisy stimuli from the original clean reference
   waveform. This is stimulus generation only; it does NOT run AURA.

2. analyse
   Reads a CSV exported AFTER the new stimuli have been processed by the AURA
   pipeline. It summarises those new measurements separately from the historical
   experiment results and produces feature-vs-SNR plots.

Historical results are read-only inputs and are never overwritten or merged into
the new experimental measurements.

Expected AURA output CSV columns include:
    signal_id, f0_mean_hz, hnr_db, jitter_local, shimmer_local,
    praat_hnr_db, praat_jitter_local, praat_shimmer_local

The signal_id must match the identifiers in signal_manifest.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SNR = [30, 25, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2, 1, 0]
REPLICATES = 10
FS = 16000
SEED_BASE = 20261224


def measured_snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    """Power-ratio SNR in dB, calculated from the known clean signal and noise."""
    ps = np.mean(np.square(clean, dtype=np.float64))
    pn = np.mean(np.square(noise, dtype=np.float64))
    if pn <= 0:
        return float("inf")
    return float(10.0 * np.log10(ps / pn))


def generate(args: argparse.Namespace) -> None:
    source = Path(args.source_npz)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with np.load(source) as archive:
        if args.reference_key not in archive:
            raise KeyError(
                f"{args.reference_key!r} not found. Available keys: {list(archive.keys())}"
            )
        clean = np.asarray(archive[args.reference_key], dtype=np.float64).squeeze()

    if clean.ndim != 1:
        raise ValueError(f"Reference must be mono; received shape {clean.shape}")
    if len(clean) == 0:
        raise ValueError("Reference waveform is empty.")

    fs = args.sample_rate
    clean_rms = float(np.sqrt(np.mean(clean ** 2)))
    if clean_rms == 0:
        raise ValueError("Reference waveform has zero RMS.")

    snr_levels = [int(x) for x in args.snr]
    signals: dict[str, np.ndarray] = {"SNR_CLEAN_REFERENCE": clean.astype(np.float32)}
    rows = [{
        "signal_id": "SNR_CLEAN_REFERENCE",
        "snr_target_db": "clean",
        "replicate": 0,
        "random_seed": "",
        "sample_rate": fs,
        "duration_seconds": len(clean) / fs,
        "sample_count": len(clean),
        "measured_snr_db": "",
        "reference_key": args.reference_key,
    }]

    for snr in snr_levels:
        target_noise_rms = clean_rms / (10.0 ** (snr / 20.0))
        for rep in range(1, args.replicates + 1):
            seed = args.seed_base + snr * 100 + rep
            rng = np.random.default_rng(seed)
            noise = rng.normal(0.0, 1.0, size=clean.shape)
            noise *= target_noise_rms / np.sqrt(np.mean(noise ** 2))
            noisy = clean + noise

            sid = f"SNR_P{snr:02d}DB_R{rep:02d}"
            signals[sid] = noisy.astype(np.float32)
            rows.append({
                "signal_id": sid,
                "snr_target_db": snr,
                "replicate": rep,
                "random_seed": seed,
                "sample_rate": fs,
                "duration_seconds": len(clean) / fs,
                "sample_count": len(clean),
                "measured_snr_db": measured_snr_db(clean, noise),
                "reference_key": args.reference_key,
            })

    npz_path = output / "snr_sensitivity_stimuli.npz"
    manifest_path = output / "snr_sensitivity_manifest.csv"
    metadata_path = output / "snr_sensitivity_metadata.json"
    np.savez_compressed(npz_path, **signals)
    pd.DataFrame(rows).to_csv(manifest_path, index=False)

    metadata = {
        "stage": "stimulus_generation_only",
        "aura_pipeline_executed": False,
        "reference_archive": str(source),
        "reference_key": args.reference_key,
        "sample_rate_hz": fs,
        "duration_seconds": len(clean) / fs,
        "snr_definition": "10*log10(mean(clean^2)/mean(added_noise^2))",
        "noise_type": "independent zero-mean Gaussian white noise",
        "target_snr_db": snr_levels,
        "replicates_per_snr": args.replicates,
        "seed_base": args.seed_base,
        "signal_count": len(signals),
        "warning": (
            "These are stimuli, not AURA results. No feature extraction or "
            "sensitivity threshold has been calculated by this stage."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Generated {len(signals)} stimuli.")
    print(f"Waveforms: {npz_path}")
    print(f"Manifest:  {manifest_path}")
    print("AURA has NOT been run by this command.")


def analyse(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    new = pd.read_csv(args.aura_results)

    required = {"signal_id", "snr_target_db"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Manifest must contain {sorted(required)}")
    if "signal_id" not in new.columns:
        raise ValueError("AURA results CSV must contain signal_id.")

    # Only match newly generated SNR stimulus identifiers. Historical E1_* rows
    # are deliberately not accepted as new measurements.
    if new["signal_id"].astype(str).str.startswith("E1_").any():
        raise ValueError(
            "The supplied AURA results include historical E1_* rows. "
            "Export the newly processed SNR_* rows separately."
        )

    # The manifest is authoritative for stimulus metadata.
    # Remove duplicated metadata from AURA results before merging.
    duplicate_columns = [
        column
        for column in manifest.columns
        if column != "signal_id" and column in new.columns
    ]

    new_features = new.drop(columns=duplicate_columns)

    merged = manifest.merge(
        new_features,
        on="signal_id",
        how="left",
        validate="one_to_one",
    )
    snr = pd.to_numeric(merged["snr_target_db"], errors="coerce")
    measured_cols = [
        "f0_mean_hz", "hnr_db", "jitter_local", "shimmer_local",
        "praat_hnr_db", "praat_jitter_local", "praat_shimmer_local",
    ]
    available = [c for c in measured_cols if c in merged.columns]
    if not available:
        raise ValueError(f"No recognised AURA feature columns. Expected one of {measured_cols}")

    # New-only data, including the clean reference, is saved separately.
    merged.to_csv(out / "new_snr_aura_measurements_joined.csv", index=False)

    valid = merged.loc[snr.notna()].copy()
    valid["snr_target_db"] = pd.to_numeric(valid["snr_target_db"], errors="coerce")
    summary = (
        valid.groupby("snr_target_db")[available]
        .agg(["count", "mean", "std", "median", "min", "max"])
    )
    summary.to_csv(out / "new_snr_sensitivity_summary.csv")

    # Replicate-level plots, one per feature; no historical data is included.
    import matplotlib.pyplot as plt

    for feature in available:
        plot_data = valid[["snr_target_db", feature]].copy()
        plot_data[feature] = pd.to_numeric(plot_data[feature], errors="coerce")
        plot_data = plot_data.dropna()
        if plot_data.empty:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.scatter(plot_data["snr_target_db"], plot_data[feature], alpha=0.75)
        means = plot_data.groupby("snr_target_db")[feature].mean().sort_index()
        ax.plot(means.index, means.values, marker="o")
        ax.set_xlabel("Target SNR (dB)")
        ax.set_ylabel(feature)
        ax.set_title(f"New AURA measurements: {feature} vs SNR")
        ax.invert_xaxis()
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / f"new_snr_{feature}.png", dpi=160)
        plt.close(fig)

    print(f"Analysed {len(valid)} new SNR stimulus rows.")
    print(f"Summary: {out / 'new_snr_sensitivity_summary.csv'}")
    print("Historical results were not read, changed, or replaced.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    pgen = sub.add_parser("generate", help="Generate stimuli only; does not run AURA.")
    pgen.add_argument("--source-npz", required=True, help="Original synthetic_signals.npz")
    pgen.add_argument("--reference-key", default="E1_NOISE_CLEAN")
    pgen.add_argument("--output-dir", default="snr_sensitivity_stimuli")
    pgen.add_argument("--sample-rate", type=int, default=FS)
    pgen.add_argument("--snr", nargs="+", type=int, default=DEFAULT_SNR)
    pgen.add_argument("--replicates", type=int, default=REPLICATES)
    pgen.add_argument("--seed-base", type=int, default=SEED_BASE)
    pgen.set_defaults(func=generate)

    pana = sub.add_parser("analyse", help="Summarise a separate CSV exported by AURA.")
    pana.add_argument("--manifest", required=True)
    pana.add_argument("--aura-results", required=True)
    pana.add_argument("--output-dir", default="snr_sensitivity_analysis")
    pana.set_defaults(func=analyse)
    return parser


if __name__ == "__main__":
    parser = build_parser()
    arguments = parser.parse_args()
    arguments.func(arguments)
