"""Build the Day 06 DEMAND pilot noise bank and manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.noise.demand_bank import (  # noqa: E402
    DEFAULT_CHANNELS,
    DEFAULT_ENVIRONMENTS,
    build_demand_noise_bank,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a compact, reproducible Day 06 DEMAND noise bank."
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--environments", nargs="+", default=list(DEFAULT_ENVIRONMENTS),
        help="DEMAND environment IDs to include.",
    )
    parser.add_argument(
        "--channels", nargs="+", type=int, default=list(DEFAULT_CHANNELS),
        help="DEMAND microphone channels. Default: 6 11.",
    )
    parser.add_argument("--segments-per-recording", type=int, default=5)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--edge-margin", type=float, default=10.0)
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing generated noise bank. Original DEMAND files are untouched.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_demand_noise_bank(
        project_root=args.project_root,
        output_dir=args.output_dir,
        environments=args.environments,
        channels=args.channels,
        segments_per_recording=args.segments_per_recording,
        segment_duration_seconds=args.duration,
        edge_margin_seconds=args.edge_margin,
        overwrite=args.overwrite,
    )
    print("AURA Day 06 DEMAND noise bank built")
    print("----------------------------------")
    print(f"Environments: {len(summary['selected_environments'])}")
    print(f"Channels: {summary['selected_channels']}")
    print(f"Source recordings: {summary['source_recordings_created']}")
    print(f"Pilot segments: {summary['segments_created']}")
    print(f"Missing source entries: {len(summary['missing_sources'])}")
    print("Bank:", summary["bank_root"])
    print("Summary:", Path(summary["bank_root"]) / "build_summary.json")
    if summary["missing_sources"]:
        print("Missing sources:")
        for item in summary["missing_sources"]:
            print(" -", item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
