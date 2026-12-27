"""Validate the downloaded SADIE II D1 and H10 HRIR datasets.

Run from the AURA project root:
    python scripts/day06/validate_hrir_renderer.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.audio.hrir import load_sofa_hrir, render_mono_hrir


PROFILE_FILES = {
    "D1": "D1_48K_24bit_256tap_FIR_SOFA.sofa",
    "H10": "H10_48K_24bit_256tap_FIR_SOFA.sofa",
}
DIRECTIONS = (-60, -30, 0, 30, 60)


def find_profile_file(root: Path, profile: str) -> Path:
    matches = list(root.rglob(PROFILE_FILES[profile]))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {PROFILE_FILES[profile]} under {root}; "
            f"found {len(matches)}."
        )
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root", type=Path, default=Path.cwd(),
        help="AURA project root (default: current directory).",
    )
    parser.add_argument("--profiles", nargs="+", choices=("D1", "H10"), default=("D1", "H10"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/day06/hrir_validation"))
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    sofa_root = project_root / "data/external/SADIE_II/raw"
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for profile in args.profiles:
        path = find_profile_file(sofa_root, profile)
        db = load_sofa_hrir(
            path,
            target_sample_rate=args.sample_rate,
            profile=profile,
        )
        print("\n" + "=" * 76)
        print(f"Profile: {profile}")
        print(f"File: {path}")
        print(f"Measurements: {db.measurement_count}")
        print(f"Original rate: {db.original_sample_rate:g} Hz")
        print(f"Working rate: {db.sample_rate} Hz")
        print(f"Original taps: {db.original_tap_count}")
        print(f"Working taps: {db.tap_count}")
        print(f"Data.Delay max absolute value: {np.max(np.abs(db.sofa_delay)):.9g}")

        for aura_azimuth in DIRECTIONS:
            measurement = db.lookup(
                aura_azimuth,
                elevation_deg=0.0,
                radius_m=1.2,
                tolerance_deg=0.01,
            )
            left, right = measurement.hrir
            left_peak = int(np.argmax(np.abs(left)))
            right_peak = int(np.argmax(np.abs(right)))
            left_energy = float(np.sum(left.astype(np.float64) ** 2))
            right_energy = float(np.sum(right.astype(np.float64) ** 2))
            ild_db = float(10.0 * np.log10((left_energy + 1e-30) / (right_energy + 1e-30)))
            peak_delta_samples = right_peak - left_peak
            peak_delta_us = peak_delta_samples / db.sample_rate * 1e6

            # An impulse at time zero should reproduce the selected filters
            # exactly and retain their full tail and interaural timing.
            impulse = np.zeros(64, dtype=np.float32)
            impulse[0] = 1.0
            rendered = render_mono_hrir(
                impulse,
                db,
                aura_azimuth,
                elevation_deg=0.0,
                radius_m=1.2,
            )
            expected_shape = (2, impulse.size + db.tap_count - 1)
            if rendered.shape != expected_shape:
                raise RuntimeError(
                    f"Unexpected impulse-render shape {rendered.shape}; expected {expected_shape}."
                )
            np.testing.assert_allclose(rendered[:, :db.tap_count], measurement.hrir, rtol=2e-5, atol=2e-7)
            if np.max(np.abs(rendered[:, db.tap_count:])) > 2e-7:
                raise RuntimeError("Unexpected energy after HRIR response tail.")

            rows.append({
                "profile": profile,
                "sofa_file": path.name,
                "measurement_index": measurement.index,
                "aura_azimuth_deg": aura_azimuth,
                "sofa_azimuth_deg": measurement.sofa_azimuth_deg,
                "elevation_deg": measurement.elevation_deg,
                "radius_m": measurement.radius_m,
                "sample_rate_hz": db.sample_rate,
                "hrir_taps": db.tap_count,
                "left_peak_sample": left_peak,
                "right_peak_sample": right_peak,
                "right_minus_left_peak_us": round(peak_delta_us, 3),
                "left_right_energy_ild_db": round(ild_db, 4),
                "impulse_render_valid": True,
            })
            print(
                f"AURA {aura_azimuth:+4d} deg | index {measurement.index:4d} | "
                f"L/R peaks {left_peak:3d}/{right_peak:3d} | "
                f"peak delta {peak_delta_us:+8.2f} us | "
                f"L/R energy ILD {ild_db:+7.2f} dB | impulse OK"
            )

    report_path = output_dir / "hrir_validation.csv"
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nValidation passed. Report: {report_path}")


if __name__ == "__main__":
    main()
