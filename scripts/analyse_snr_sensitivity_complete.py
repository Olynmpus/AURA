
#!/usr/bin/env python3
"""
Comprehensive AURA SNR sensitivity analysis.

Reads existing SNR sensitivity manifest and AURA extraction results.
Does not regenerate stimuli or modify original experiment data.

Outputs:
    joined_measurements.csv
    replicate_deviations_from_clean.csv
    snr_summary.csv
    feature_availability.csv
    harmonic_amplitudes_long.csv
    aura_praat_comparison.csv
    analysis_metadata.json
    metric_response_plots/
    metric_availability_plots/
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy import stats


SCALAR_FEATURES = [
    "f0_mean_hz",
    "f0_median_hz",
    "f0_std_hz",
    "f0_range_hz",
    "hnr_db",
    "h1_h2_db",
    "spectral_tilt_db_per_octave",
    "cpp",
    "jitter_local",
    "shimmer_local",
    "praat_hnr_db",
    "praat_jitter_local",
    "praat_shimmer_local",
    "voiced_frame_count",
    "total_frame_count",
    "voiced_frame_proportion",
    "region_count",
    "voiced_duration_seconds",
    "mean_periodicity",
    "mean_voiced_periodicity",
    "cpp",
    "praat_cpps",
    "jitter_local",
]

AURA_PRAAT_PAIRS = [
    ("hnr_db", "praat_hnr_db", "HNR"),
    ("jitter_local", "praat_jitter_local", "Jitter"),
    ("shimmer_local", "praat_shimmer_local", "Shimmer"),
]

HARMONIC_COLUMN = "harmonic_amplitudes"
EXPECTED_HARMONICS = 5

METADATA_COLUMNS = {
    "signal_id",
    "snr_target_db",
    "replicate",
    "random_seed",
    "sample_rate",
    "duration_seconds",
    "sample_count",
    "measured_snr_db",
    "reference_key",
    "experiment",
    "channel_count",
    "voicing_regions",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Comprehensive AURA SNR sensitivity analysis."
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to SNR sensitivity manifest CSV.",
    )

    parser.add_argument(
        "--aura-results",
        required=True,
        help="Path to AURA SNR extraction results CSV.",
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "research/voice_quality_verification/results/"
            "snr_sensitivity/analysis_complete"
        ),
        help="Output directory.",
    )

    return parser.parse_args()


def parse_harmonics(value):
    """Parse a stored harmonic-amplitude list safely."""

    if pd.isna(value):
        return [np.nan] * EXPECTED_HARMONICS

    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return [np.nan] * EXPECTED_HARMONICS

    if not isinstance(parsed, (list, tuple)):
        return [np.nan] * EXPECTED_HARMONICS

    values = []

    for item in parsed[:EXPECTED_HARMONICS]:
        try:
            number = float(item)
            values.append(number if math.isfinite(number) else np.nan)
        except (TypeError, ValueError):
            values.append(np.nan)

    while len(values) < EXPECTED_HARMONICS:
        values.append(np.nan)

    return values


def load_data(manifest_path, results_path):
    manifest = pd.read_csv(manifest_path)
    results = pd.read_csv(results_path)

    for name, frame in [
        ("manifest", manifest),
        ("AURA results", results),
    ]:
        if "signal_id" not in frame.columns:
            raise ValueError(f"{name} has no signal_id column.")

        if frame["signal_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate signal IDs.")

    if len(manifest) != 141:
        raise ValueError(
            f"Expected 141 manifest rows, found {len(manifest)}."
        )

    if len(results) != 141:
        raise ValueError(
            f"Expected 141 AURA result rows, found {len(results)}."
        )

    missing_ids = set(manifest["signal_id"]) - set(results["signal_id"])
    extra_ids = set(results["signal_id"]) - set(manifest["signal_id"])

    if missing_ids or extra_ids:
        raise ValueError(
            f"Signal ID mismatch. Missing: {missing_ids}; "
            f"Unexpected: {extra_ids}"
        )

    duplicate_columns = [
        col
        for col in manifest.columns
        if col != "signal_id" and col in results.columns
    ]

    results_features = results.drop(columns=duplicate_columns)

    data = manifest.merge(
        results_features,
        on="signal_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (data["_merge"] == "both").all():
        raise ValueError("Some manifest records were not matched.")

    data = data.drop(columns=["_merge"])

    clean_mask = data["snr_target_db"].astype(str).str.lower() == "clean"

    if clean_mask.sum() != 1:
        raise ValueError(
            f"Expected exactly one clean reference; found {clean_mask.sum()}."
        )

    noisy_mask = ~clean_mask

    if noisy_mask.sum() != 140:
        raise ValueError(
            f"Expected 140 noisy records; found {noisy_mask.sum()}."
        )

    data.loc[noisy_mask, "snr_numeric"] = pd.to_numeric(
        data.loc[noisy_mask, "snr_target_db"],
        errors="coerce",
    )

    if data.loc[noisy_mask, "snr_numeric"].isna().any():
        raise ValueError("Could not convert all noisy SNR values to numbers.")

    data.loc[clean_mask, "snr_numeric"] = np.nan

    data["is_clean_reference"] = clean_mask

    return data, clean_mask


def add_harmonic_columns(data):
    parsed = data[HARMONIC_COLUMN].apply(parse_harmonics)

    for i in range(EXPECTED_HARMONICS):
        data[f"harmonic_h{i + 1}_amplitude"] = parsed.apply(
            lambda values: values[i]
        )

    return data


def get_feature_columns(data):
    available = [
        col for col in SCALAR_FEATURES
        if col in data.columns
    ]

    for col in available:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    harmonic_columns = [
        f"harmonic_h{i}_amplitude"
        for i in range(1, EXPECTED_HARMONICS + 1)
    ]

    for col in harmonic_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return available + harmonic_columns


def calculate_confidence_interval(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    n = len(values)

    if n == 0:
        return np.nan, np.nan

    if n == 1:
        return np.nan, np.nan

    mean = values.mean()
    standard_error = stats.sem(values)

    critical = stats.t.ppf(0.975, df=n - 1)

    return (
        mean - critical * standard_error,
        mean + critical * standard_error,
    )


def build_deviations(data, clean_mask, feature_columns):
    clean = data.loc[clean_mask].iloc[0]
    noisy = data.loc[~clean_mask].copy()

    for feature in feature_columns:
        clean_value = clean[feature]

        noisy[f"{feature}_clean_reference"] = clean_value

        noisy[f"{feature}_delta"] = (
            noisy[feature] - clean_value
        )

        noisy[f"{feature}_absolute_delta"] = (
            noisy[f"{feature}_delta"].abs()
        )

        if pd.notna(clean_value) and abs(float(clean_value)) > 1e-12:
            noisy[f"{feature}_percentage_delta"] = (
                noisy[f"{feature}_delta"] / clean_value
            ) * 100
        else:
            noisy[f"{feature}_percentage_delta"] = np.nan

    return noisy


def build_summary(data, feature_columns):
    noisy = data.loc[~data["is_clean_reference"]].copy()

    records = []

    for snr, group in noisy.groupby("snr_numeric", sort=True):
        record = {
            "snr_target_db": snr,
            "replicate_count": len(group),
        }

        for feature in feature_columns:
            values = pd.to_numeric(
                group[feature],
                errors="coerce",
            ).dropna()

            n = len(values)

            record[f"{feature}_n"] = n
            record[f"{feature}_availability_pct"] = (
                100 * n / len(group)
            )

            record[f"{feature}_mean"] = (
                values.mean() if n else np.nan
            )

            record[f"{feature}_sd"] = (
                values.std(ddof=1) if n > 1 else np.nan
            )

            record[f"{feature}_median"] = (
                values.median() if n else np.nan
            )

            record[f"{feature}_min"] = (
                values.min() if n else np.nan
            )

            record[f"{feature}_max"] = (
                values.max() if n else np.nan
            )

            low, high = calculate_confidence_interval(values)

            record[f"{feature}_ci95_low"] = low
            record[f"{feature}_ci95_high"] = high

        record["zero_voiced_frame_count"] = int(
            (group["voiced_frame_proportion"] == 0).sum()
        )

        records.append(record)

    return pd.DataFrame(records)


def build_availability(data, feature_columns):
    noisy = data.loc[~data["is_clean_reference"]].copy()

    records = []

    for snr, group in noisy.groupby("snr_numeric", sort=True):
        record = {
            "snr_target_db": snr,
            "replicate_count": len(group),
        }

        for feature in feature_columns:
            valid = pd.to_numeric(
                group[feature],
                errors="coerce",
            ).notna().sum()

            record[f"{feature}_available_count"] = int(valid)

            record[f"{feature}_availability_pct"] = (
                100 * valid / len(group)
            )

        records.append(record)

    return pd.DataFrame(records)


def build_harmonic_long(data):
    rows = []

    for _, row in data.iterrows():
        if row["is_clean_reference"]:
            snr = "clean"
        else:
            snr = row["snr_numeric"]

        for harmonic in range(1, EXPECTED_HARMONICS + 1):
            column = f"harmonic_h{harmonic}_amplitude"

            rows.append({
                "signal_id": row["signal_id"],
                "snr_target_db": snr,
                "replicate": row.get("replicate", np.nan),
                "harmonic": harmonic,
                "amplitude": row[column],
            })

    return pd.DataFrame(rows)


def build_praat_comparison(data):
    noisy = data.loc[~data["is_clean_reference"]].copy()

    rows = []

    for aura_feature, praat_feature, label in AURA_PRAAT_PAIRS:
        if aura_feature not in noisy.columns:
            continue

        if praat_feature not in noisy.columns:
            continue

        for snr, group in noisy.groupby("snr_numeric", sort=True):
            aura = pd.to_numeric(
                group[aura_feature],
                errors="coerce",
            )

            praat = pd.to_numeric(
                group[praat_feature],
                errors="coerce",
            )

            paired = pd.DataFrame({
                "aura": aura,
                "praat": praat,
            }).dropna()

            differences = paired["aura"] - paired["praat"]

            rows.append({
                "metric": label,
                "snr_target_db": snr,
                "paired_count": len(paired),
                "aura_mean": paired["aura"].mean(),
                "praat_mean": paired["praat"].mean(),
                "mean_aura_minus_praat": differences.mean(),
                "sd_difference": differences.std(ddof=1),
                "median_difference": differences.median(),
            })

    return pd.DataFrame(rows)


def plot_metric_response(summary, feature, output_dir):
    mean_col = f"{feature}_mean"
    low_col = f"{feature}_ci95_low"
    high_col = f"{feature}_ci95_high"

    if mean_col not in summary.columns:
        return

    valid = summary.dropna(subset=[mean_col])

    if valid.empty:
        return

    x = valid["snr_target_db"].to_numpy(dtype=float)
    y = valid[mean_col].to_numpy(dtype=float)

    low = valid[low_col].to_numpy(dtype=float)
    high = valid[high_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(x, y, marker="o", linewidth=1.8)

    if feature == "praat_cpps":
        ax.axhline(
            15.849195,
            linestyle="--",
            linewidth=1.2,
            label="Clean reference (15.849 dB)",
        )
        ax.legend()
        
    valid_ci = np.isfinite(low) & np.isfinite(high)

    if valid_ci.any():
        ax.fill_between(
            x[valid_ci],
            low[valid_ci],
            high[valid_ci],
            alpha=0.2,
        )

    labels = {
        "praat_cpps": "Praat CPPS (dB)",
        "cpp": "AURA custom CPP",
        "hnr_db": "AURA HNR (dB)",
        "praat_hnr_db": "Praat HNR (dB)",
        "f0_mean_hz": "Mean F0 (Hz)",
        "f0_std_hz": "F0 standard deviation (Hz)",
        "jitter_local": "AURA local jitter",
        "shimmer_local": "AURA local shimmer",
    }

    label = labels.get(feature, feature)

    ax.set_title(f"{label}: response to input SNR")
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel(label)


    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()


    fig.tight_layout()

    fig.savefig(
        output_dir / f"{feature}_snr_response.png",
        dpi=160,
    )

    plt.close(fig)


def plot_availability(availability, feature_columns, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))

    x = availability["snr_target_db"].to_numpy(dtype=float)

    for feature in feature_columns:
        column = f"{feature}_availability_pct"

        if column not in availability.columns:
            continue

        y = availability[column].to_numpy(dtype=float)

        ax.plot(
            x,
            y,
            marker="o",
            linewidth=1.2,
            label=feature,
        )

    ax.set_title("Feature availability across SNR conditions")
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Available measurements (%)")
    ax.set_ylim(-5, 105)
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)

    ax.legend(
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "all_feature_availability.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_harmonics(harmonic_long, output_dir):
    grouped = (
        harmonic_long[
            harmonic_long["snr_target_db"] != "clean"
        ]
        .groupby(["snr_target_db", "harmonic"])["amplitude"]
        .agg(["mean", "std"])
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    for harmonic in range(1, EXPECTED_HARMONICS + 1):
        subset = grouped[grouped["harmonic"] == harmonic]

        ax.plot(
            subset["snr_target_db"].astype(float),
            subset["mean"],
            marker="o",
            label=f"H{harmonic}",
        )

    ax.set_title("Individual harmonic amplitudes across SNR")
    ax.set_xlabel("Input SNR (dB)")
    ax.set_ylabel("Harmonic amplitude")
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "harmonic_amplitudes_snr_response.png",
        dpi=160,
    )

    plt.close(fig)


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    response_dir = output_dir / "metric_response_plots"
    availability_dir = output_dir / "metric_availability_plots"

    output_dir.mkdir(parents=True, exist_ok=True)
    response_dir.mkdir(parents=True, exist_ok=True)
    availability_dir.mkdir(parents=True, exist_ok=True)

    print("Loading manifest and AURA results...")

    data, clean_mask = load_data(
        args.manifest,
        args.aura_results,
    )

    data = add_harmonic_columns(data)

    feature_columns = get_feature_columns(data)

    if "harmonic_amplitudes" not in data.columns:
        raise ValueError("Harmonic amplitude column is missing.")

    print("Signals loaded:", len(data))
    print("Clean reference:", int(clean_mask.sum()))
    print("Noisy records:", int((~clean_mask).sum()))
    print("Metrics included:", len(feature_columns))

    print("\nBuilding clean-reference deviations...")

    deviations = build_deviations(
        data,
        clean_mask,
        feature_columns,
    )

    print("Building SNR summary...")

    summary = build_summary(
        data,
        feature_columns,
    )

    print("Building feature availability...")

    availability = build_availability(
        data,
        feature_columns,
    )

    print("Building harmonic analysis...")

    harmonic_long = build_harmonic_long(data)

    print("Building AURA-Praat comparisons...")

    praat_comparison = build_praat_comparison(data)

    data.to_csv(
        output_dir / "joined_measurements.csv",
        index=False,
    )

    deviations.to_csv(
        output_dir / "replicate_deviations_from_clean.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "snr_summary.csv",
        index=False,
    )

    availability.to_csv(
        output_dir / "feature_availability.csv",
        index=False,
    )

    harmonic_long.to_csv(
        output_dir / "harmonic_amplitudes_long.csv",
        index=False,
    )

    praat_comparison.to_csv(
        output_dir / "aura_praat_comparison.csv",
        index=False,
    )

    print("Generating metric response plots...")

    for feature in feature_columns:
        plot_metric_response(
            summary,
            feature,
            response_dir,
        )

    print("Generating availability plots...")

    plot_availability(
        availability,
        feature_columns,
        availability_dir,
    )

    plot_harmonics(
        harmonic_long,
        response_dir,
    )

    metadata = {
        "analysis": "Comprehensive AURA SNR sensitivity analysis",
        "input_manifest": str(args.manifest),
        "input_results": str(args.aura_results),
        "output_directory": str(output_dir),
        "total_signals": len(data),
        "clean_reference_count": int(clean_mask.sum()),
        "noisy_signal_count": int((~clean_mask).sum()),
        "snr_conditions": sorted(
            data.loc[~clean_mask, "snr_numeric"].unique().tolist()
        ),
        "replicates_per_snr": 10,
        "scalar_and_voicing_metrics": SCALAR_FEATURES,
        "included_features": feature_columns,
        "harmonic_count": EXPECTED_HARMONICS,
        "harmonic_analysis": (
            "Five harmonic amplitudes analysed independently."
        ),
        "aura_praat_pairs": [
            {
                "aura": aura,
                "praat": praat,
                "label": label,
            }
            for aura, praat, label in AURA_PRAAT_PAIRS
        ],
        "confidence_interval": (
            "Two-sided 95% Student t interval across replicates."
        ),
        "percentage_change_rule": (
            "Not calculated when clean reference absolute value "
            "is less than or equal to 1e-12."
        ),
        "limitations": [
            "Synthetic 150 Hz harmonic-rich source.",
            "Additive white noise.",
            "Ten noise realisations per SNR condition.",
            "Mono signals only.",
            "Confidence intervals describe noise realisations, "
            "not human participants.",
            "CPP is the custom AURA implementation, not standard CPPS.",
        ],
    }

    with open(
        output_dir / "analysis_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nComprehensive SNR analysis completed.")
    print("Output directory:", output_dir)
    print("Metrics analysed:", len(feature_columns))
    print("Harmonics analysed:", EXPECTED_HARMONICS)

    print("\nGenerated:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print("-", path.relative_to(output_dir))


if __name__ == "__main__":
    main()
