#!/usr/bin/env python3
"""Build a labelled, four-second AURA Day 06 noise library from DEMAND + WHAM.

This script does not alter source recordings. DEMAND mono WAVs are copied byte-for-byte.
WHAM stereo WAVs are cropped to one reproducible four-second section per recording,
with left/right channels preserved and no independent channel gain or spatial rendering.

Run from the AURA project root:
    python scripts/day06/build_combined_noise_library.py
or pass --root /path/to/AURA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
CLIP_SECONDS = 4.0
CLIP_FRAMES = int(SAMPLE_RATE * CLIP_SECONDS)
DEFAULT_SEED = 20261227


def normalise_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def find_value(row: dict[str, str], *candidates: str) -> str:
    indexed = {normalise_key(k): (v or "") for k, v in row.items()}
    for candidate in candidates:
        value = indexed.get(normalise_key(candidate), "")
        if value != "":
            return value
    return ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._") or "unnamed"


def load_wham_metadata(root: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Index selected-dev metadata by (file-id, WAV basename)."""
    metadata_dir = root / "data/external/WHAM/metadata"
    rows: list[dict[str, str]] = []
    for name in ("dev_listening_manifest.csv", "dev_extraction_manifest.csv", "dev_metadata.csv"):
        rows.extend(read_csv_rows(metadata_dir / name))

    index: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        file_id = find_value(row, "file-id", "file_id", "fileid")
        source_file = find_value(row, "file", "filename", "source_file", "basename", "archive_member")
        if not file_id or not source_file:
            continue
        index[(file_id, Path(source_file).name)] = row
    return index


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError("No source recordings were found; refusing to write an empty manifest.")
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="AURA project root (default: current directory)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"WHAM crop-position seed (default: {DEFAULT_SEED})")
    parser.add_argument("--output", type=Path, default=Path("data/processed/day06/combined_noise_library_v1"), help="Output directory, relative to project root unless absolute")
    args = parser.parse_args()

    root = args.root.resolve()
    demand_root = root / "data/processed/day06/noise_bank/audio"
    wham_root = root / "data/external/WHAM/raw/selected_dev"
    output_root = args.output if args.output.is_absolute() else root / args.output

    print(f"AURA root:   {root}")
    print(f"DEMAND root: {demand_root}")
    print(f"WHAM root:   {wham_root}")
    print(f"Output:      {output_root}")

    if not demand_root.is_dir():
        raise FileNotFoundError(f"DEMAND noise-bank directory not found: {demand_root}")
    if not wham_root.is_dir():
        raise FileNotFoundError(f"WHAM selected-dev directory not found: {wham_root}")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory already exists and is not empty: {output_root}\n"
            "Move it aside or choose a new --output directory. Source data will not be overwritten."
        )

    demand_files = sorted(p for p in demand_root.rglob("*.wav") if p.is_file())
    wham_files = sorted(p for p in wham_root.rglob("*.wav") if p.is_file())
    if not demand_files:
        raise RuntimeError(f"No DEMAND WAV files found under {demand_root}")
    if not wham_files:
        raise RuntimeError(f"No WHAM WAV files found under {wham_root}")

    output_audio_demand = output_root / "audio/DEMAND"
    output_audio_wham = output_root / "audio/WHAM"
    output_audio_demand.mkdir(parents=True, exist_ok=True)
    output_audio_wham.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)

    print(f"\nDEMAND candidates: {len(demand_files)}")
    for number, source in enumerate(demand_files, start=1):
        info = sf.info(str(source))
        if info.samplerate != SAMPLE_RATE:
            raise ValueError(f"DEMAND sample-rate mismatch ({info.samplerate} Hz): {source}")
        if info.channels != 1:
            raise ValueError(f"DEMAND sample must remain mono; found {info.channels} channels: {source}")
        if abs(info.duration - CLIP_SECONDS) > (1 / SAMPLE_RATE):
            raise ValueError(f"DEMAND clip is not four seconds ({info.duration:.6f}s): {source}")

        # Expected structure: audio/<ENVIRONMENT>/<CHANNEL>/<SEGMENT>.wav
        channel = source.parent.name
        environment = source.parent.parent.name
        destination_name = safe_name(f"{environment}_{channel}_{source.stem}") + source.suffix.lower()
        destination = output_audio_demand / destination_name
        shutil.copy2(source, destination)  # byte-for-byte copy; no audio processing

        manifest.append({
            "sample_id": f"DEMAND_{safe_name(environment)}_{safe_name(channel)}_{safe_name(source.stem)}",
            "dataset": "DEMAND",
            "recording_modality": "mono_environmental_recording",
            "noise_environment": environment,
            "source_channel": channel,
            "source_file": source.relative_to(root).as_posix(),
            "library_file": destination.relative_to(root).as_posix(),
            "sample_rate_hz": info.samplerate,
            "channels": info.channels,
            "duration_s": round(info.duration, 6),
            "segment_start_s": 0.0,
            "segment_duration_s": CLIP_SECONDS,
            "crop_seed": "",
            "spatial_handling": "Mono source; apply selected SADIE HRIR only during controlled mixture generation.",
            "wham_noise_band_code": "",
            "wham_mic_spacing_m": "",
            "wham_reverberation": "",
            "wham_location": "",
            "wham_day": "",
            "licence_note": "DEMAND source; retain attribution and check the accompanying licence record.",
            "source_sha256": sha256_file(source),
        })
        if number % 25 == 0 or number == len(demand_files):
            print(f"  DEMAND copied {number}/{len(demand_files)}")

    wham_metadata = load_wham_metadata(root)
    print(f"\nWHAM candidates: {len(wham_files)}")
    for number, source in enumerate(wham_files, start=1):
        info = sf.info(str(source))
        if info.samplerate != SAMPLE_RATE:
            raise ValueError(f"WHAM sample-rate mismatch ({info.samplerate} Hz): {source}")
        if info.channels != 2:
            raise ValueError(f"WHAM recording must remain stereo; found {info.channels} channels: {source}")
        if info.frames < CLIP_FRAMES:
            raise ValueError(f"WHAM recording shorter than four seconds: {source}")

        file_id = source.parent.name
        metadata = wham_metadata.get((file_id, source.name), {})
        max_start = info.frames - CLIP_FRAMES
        start_frame = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        stop_frame = start_frame + CLIP_FRAMES
        start_seconds = start_frame / SAMPLE_RATE

        # Keep both original channels and use one identical time interval.
        audio, read_rate = sf.read(
            str(source), start=start_frame, stop=stop_frame,
            dtype="float64", always_2d=True,
        )
        if read_rate != SAMPLE_RATE or audio.shape != (CLIP_FRAMES, 2):
            raise RuntimeError(f"Unexpected WHAM crop shape/rate for {source}: {audio.shape}, {read_rate}")
        if not np.isfinite(audio).all():
            raise ValueError(f"Non-finite samples found in WHAM recording: {source}")

        destination_name = safe_name(f"{file_id}_{source.stem}_4s") + ".wav"
        destination = output_audio_wham / destination_name
        sf.write(str(destination), audio, SAMPLE_RATE, format="WAV", subtype=info.subtype)
        out_info = sf.info(str(destination))
        if out_info.channels != 2 or out_info.samplerate != SAMPLE_RATE or out_info.frames != CLIP_FRAMES:
            raise RuntimeError(f"WHAM output validation failed: {destination}")

        manifest.append({
            "sample_id": f"WHAM_{safe_name(file_id)}_{safe_name(source.stem)}",
            "dataset": "WHAM",
            "recording_modality": "native_binaural_stereo_recording",
            "noise_environment": "WHAM_recorded_environment",
            "source_channel": "stereo_L_R_preserved",
            "source_file": source.relative_to(root).as_posix(),
            "library_file": destination.relative_to(root).as_posix(),
            "sample_rate_hz": SAMPLE_RATE,
            "channels": 2,
            "duration_s": CLIP_SECONDS,
            "segment_start_s": round(start_seconds, 6),
            "segment_duration_s": CLIP_SECONDS,
            "crop_seed": args.seed,
            "spatial_handling": "Preserve native stereo; do not collapse to mono or apply SADIE HRIR.",
            "wham_noise_band_code": find_value(metadata, "noise-band", "noise_band"),
            "wham_mic_spacing_m": find_value(metadata, "l-to-r-width", "l_to_r_width"),
            "wham_reverberation": find_value(metadata, "reverberation"),
            "wham_location": find_value(metadata, "location"),
            "wham_day": find_value(metadata, "day"),
            "licence_note": "WHAM; CC BY-NC 4.0 (non-commercial use).",
            "source_sha256": sha256_file(source),
        })
        if number % 10 == 0 or number == len(wham_files):
            print(f"  WHAM cropped and validated {number}/{len(wham_files)}")

    # Keep dataset groups visible and in deterministic order.
    manifest.sort(key=lambda row: (row["dataset"], row["sample_id"]))
    manifest_path = output_root / "combined_noise_manifest.csv"
    write_manifest(manifest_path, manifest)

    counts: dict[str, int] = {}
    modality_counts: dict[str, int] = {}
    for row in manifest:
        counts[row["dataset"]] = counts.get(row["dataset"], 0) + 1
        modality_counts[row["recording_modality"]] = modality_counts.get(row["recording_modality"], 0) + 1

    summary = {
        "project": "AURA Day 06",
        "library": "combined_noise_library_v1",
        "sample_rate_hz": SAMPLE_RATE,
        "clip_duration_s": CLIP_SECONDS,
        "random_seed_for_wham_crop_positions": args.seed,
        "total_samples": len(manifest),
        "samples_by_dataset": counts,
        "samples_by_recording_modality": modality_counts,
        "demand_handling": "Original mono four-second WAVs copied unchanged; retain mono until SADIE spatial rendering.",
        "wham_handling": "One seeded four-second crop per selected recording; native stereo L/R preserved; no HRIR rendering or independent channel gain.",
        "source_audio_modified": False,
        "manifest": manifest_path.relative_to(root).as_posix(),
        "important_note": "This is a combined, labelled source library, not a claim that DEMAND and WHAM are acoustically interchangeable or statistically balanced.",
    }
    summary_path = output_root / "library_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nCOMBINED LIBRARY COMPLETE")
    print(f"Total samples: {len(manifest)}")
    for dataset, count in sorted(counts.items()):
        print(f"  {dataset}: {count}")
    print(f"Manifest: {manifest_path}")
    print(f"Summary:  {summary_path}")
    print("Original source recordings were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
