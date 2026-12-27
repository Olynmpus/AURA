#!/usr/bin/env python3
"""Inventory locally acquired noise sources and write a CSV manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.noise.manifest import scan_audio_sources, write_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Folder containing extracted audio")
    parser.add_argument("--dataset", required=True, choices=["DEMAND", "WHAM", "MUSAN", "FSD50K"])
    parser.add_argument("--licence-id", required=True)
    parser.add_argument("--source-url", default="")
    parser.add_argument("--attribution", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--category", default="")
    parser.add_argument("--sha256", action="store_true", help="Calculate content hashes (slower)")
    parser.add_argument("--output", default="data/manifests/noise_sources.csv")
    args = parser.parse_args()

    rows = scan_audio_sources(
        args.root,
        dataset=args.dataset,
        licence_id=args.licence_id,
        source_url=args.source_url,
        attribution=args.attribution,
        split=args.split,
        category=args.category,
        hash_files=args.sha256,
    )
    count = write_manifest(rows, args.output)
    print(f"Audio files inventoried: {count}")
    print(f"Manifest: {Path(args.output).resolve()}")
    if not count:
        print("WARNING: no supported audio files found (.wav, .flac, .ogg, .aif, .aiff)")
        return 2

    semantics: dict[str, int] = {}
    rates: dict[str, int] = {}
    for row in rows:
        semantics[str(row["audio_semantics"])] = semantics.get(str(row["audio_semantics"]), 0) + 1
        rates[str(row["sample_rate"])] = rates.get(str(row["sample_rate"]), 0) + 1
    print("Channel semantics:", semantics)
    print("Sample rates:", rates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
