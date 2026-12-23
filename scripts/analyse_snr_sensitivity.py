
#!/usr/bin/env python3
"""
AURA controlled SNR sensitivity analysis.

Reads the existing stimulus manifest and AURA extraction results.
Does not modify the source files or historical verification results.

Outputs:
- joined_measurements.csv
- replicate_deviations_from_clean.csv
- snr_summary.csv
- feature_availability.csv
- publication-quality plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t


FEATURES = [
    "f0_mean_hz",
    "hnr_db",
    "jitter_local",
    "shimmer_local",
    "praat_hnr_db",
    "praat_jitter_local",
    "praat_shimmer_local",
]

VOICING_FEATURES = [
    "voiced_frame_proportion",
    "mean_periodicity",
    "mean_voiced_periodicity",
    "voiced_duration_seconds",
    "region_count",
]


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def confidence_interval(values):
    values = pd.Series(values).dropna().astype(float)
    n = len(values)

    if n < 2:
        return np.nan, np.nan

    mean = values.mean()
    sem = values.std(ddof=1) / np.sqrt(n)
    margin = t.ppf(0.975, n - 1) * sem

    return mean - margin, mean + margin


def load_data(manifest_path, results_path):
    manifest = pd.read_csv(manifest_path)
    results = pd.read_csv(results_path)

    for frame, name in [
        (manifest, "manifest"),
        (results, "AURA results"),
    ]:
        if "signal_id" not in frame.columns:
            raise ValueError(f"{name} is missing signal_id.")

        if frame["signal_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate signal IDs.")

    if not {"snr_target_db", "signal_id"}.issubset(manifest.columns):
        raise ValueError("Manifest is missing required columns.")

    if results["signal_id"].astype(str).str.startswith("E1_").any():
        raise ValueError("Historical E1 results are not accepted.")

    # Manifest is authoritative for stimulus metadata.
    duplicated = [
        c for c in manifest.columns
        if c != "signal_id" and c in results.columns
    ]

    results = results.drop(columns=duplicated)

    merged = manifest.merge(
        results,
        on="signal_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        missing = merged.loc[unmatched, "signal_id"].tolist()
        raise ValueError(
            f"Some manifest stimuli have no AURA results: {missing[:10]}"
        )

    merged = merged.drop(columns="_merge")

    clean = merged[
        merged["snr_target_db"].astype(str).str.lower() == "clean"
    ]

    noisy = merged[
        numeric(merged["snr_target_db"]).notna()
    ].copy()

    if len(clean) != 1:
        raise ValueError(
            f"Expected exactly one clean reference; found {len(clean)}."
        )

    if noisy.empty:
        raise ValueError("No numeric SNR conditions found.")

    return merged, clean.iloc[0], noisy


def calculate_deviations(noisy, clean):
    data = noisy.copy()

    for feature in FEATURES:
        if feature not in data.columns:
            continue

        baseline = pd.to_numeric(
            pd.Series([clean[feature]]), errors="coerce"
        ).iloc[0]

        values = numeric(data[feature])

        data[f"{feature}_clean_reference"] = baseline
        data[f"{feature}_delta"] = values - baseline
        data[f"{feature}_absolute_delta"] = (
            values - baseline
        ).abs()

        # Percentage changes are omitted when the clean baseline
        # is zero or too close to zero.
        if pd.notna(baseline) and abs(baseline) > 1e-8:
            data[f"{feature}_percentage_delta"] = (
                (values - baseline) / abs(baseline)
            ) * 100
        else:
            data[f"{feature}_percentage_delta"] = np.nan

    return data


def build_summary(data):
    data = data.copy()
    data["snr_target_db"] = numeric(data["snr_target_db"])

    rows = []

    for snr, group in data.groupby("snr_target_db"):
        row = {
            "snr_target_db": snr,
            "replicate_count": len(group),
        }

        for feature in FEATURES + VOICING_FEATURES:
            if feature not in group.columns:
                continue

            values = numeric(group[feature]).dropna()
            n = len(values)

            row[f"{feature}_n"] = n
            row[f"{feature}_availability_pct"] = (
                100 * n / len(group) if len(group) else np.nan
            )
            row[f"{feature}_mean"] = values.mean()
            row[f"{feature}_sd"] = values.std(ddof=1)
            row[f"{feature}_median"] = values.median()
            row[f"{feature}_min"] = values.min()
            row[f"{feature}_max"] = values.max()

            low, high = confidence_interval(values)
            row[f"{feature}_ci95_low"] = low
            row[f"{feature}_ci95_high"] = high

        # Voicing retention and feature extraction success.
        if "voiced_frame_proportion" in group.columns:
            proportions = numeric(
                group["voiced_frame_proportion"]
            )
            row["voicing_detection_failure_count"] = (
                proportions.fillna(0).eq(0).sum()
            )

        if "f0_mean_hz" in group.columns:
            row["f0_unavailable_count"] = (
                numeric(group["f0_mean_hz"]).isna().sum()
            )

        if "hnr_db" in group.columns:
            row["hnr_unavailable_count"] = (
                numeric(group["hnr_db"]).isna().sum()
            )

        rows.append(row)

    return pd.DataFrame(rows).sort_values("snr_target_db")


def plot_feature(summary, feature, output):
    mean_col = f"{feature}_mean"
    low_col = f"{feature}_ci95_low"
    high_col = f"{feature}_ci95_high"

    if mean_col not in summary.columns:
        return

    plot = summary.dropna(subset=[mean_col]).copy()

    if plot.empty:
        return

    x = plot["snr_target_db"].to_numpy()
    y = plot[mean_col].to_numpy()

    low = plot[low_col].to_numpy()
    high = plot[high_col].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(x, y, marker="o", linewidth=1.8)
    ax.fill_between(
        x, low, high,
        alpha=0.2,
        where=np.isfinite(low) & np.isfinite(high),
    )

    ax.set_xlabel("Target SNR (dB)")
    ax.set_ylabel(feature)
    ax.set_title(f"{feature}: measurement response to SNR")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_voicing(summary, output):
    feature = "voiced_frame_proportion"
    column = f"{feature}_mean"

    if column not in summary.columns:
        return

    plot = summary.dropna(subset=[column])

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        plot["snr_target_db"],
        plot[column] * 100,
        marker="o",
    )

    ax.set_xlabel("Target SNR (dB)")
    ax.set_ylabel("Voiced frames retained (%)")
    ax.set_title("AURA voicing retention across SNR conditions")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main(args):
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    merged, clean, noisy = load_data(
        args.manifest,
        args.aura_results,
    )

    deviations = calculate_deviations(noisy, clean)
    summary = build_summary(noisy)

    merged.to_csv(
        output / "joined_measurements.csv",
        index=False,
    )

    deviations.to_csv(
        output / "replicate_deviations_from_clean.csv",
        index=False,
    )

    summary.to_csv(
        output / "snr_summary.csv",
        index=False,
    )

    # Separate, easily readable feature availability table.
    availability_columns = [
        "snr_target_db",
        "replicate_count",
    ]

    for feature in FEATURES + VOICING_FEATURES:
        column = f"{feature}_availability_pct"
        if column in summary.columns:
            availability_columns.append(column)

    summary[availability_columns].to_csv(
        output / "feature_availability.csv",
        index=False,
    )

    for feature in FEATURES + VOICING_FEATURES:
        plot_feature(
            summary,
            feature,
            output / f"{feature}_snr_response.png",
        )

    plot_voicing(
        summary,
        output / "voicing_retention_snr.png",
    )

    print("\nSNR sensitivity analysis completed.")
    print(f"Clean reference F0: {clean.get('f0_mean_hz')}")
    print(f"Noisy stimulus rows: {len(noisy)}")
    print(f"SNR conditions: {noisy['snr_target_db'].nunique()}")
    print(f"Output directory: {output}")
    print("\nGenerated:")
    print("- joined_measurements.csv")
    print("- replicate_deviations_from_clean.csv")
    print("- snr_summary.csv")
    print("- feature_availability.csv")
    print("- feature response plots")
    print("- voicing_retention_snr.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detailed AURA SNR sensitivity analysis"
    )

    parser.add_argument("--manifest", required=True)
    parser.add_argument("--aura-results", required=True)
    parser.add_argument(
        "--output-dir",
        default="research/voice_quality_verification/results/"
                "snr_sensitivity/analysis_v2",
    )

    main(parser.parse_args())
