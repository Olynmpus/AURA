#!/usr/bin/env python3
"""Create the full Day 06 condition manifest without generating audio.

Default design: one clean speech utterance x all 147 noise-library clips,
5 speech azimuths, 5 DEMAND noise azimuths (DEMAND only), and 9 SNR values.
Expected: 24,750 DEMAND + 1,665 WHAM = 26,415 conditions per utterance.

The script is design-only: it checks every source clip and the SADIE D1 measured
azimuth lookups, then writes a small CSV and JSON. It does NOT create mixture
WAVs. Run only after the v2 pilot passes independent verification and listening QA.

Run from the AURA repository root:
    python scripts/day06/prepare_day06_full_design.py

Choose another unique speech utterance if needed:
    python scripts/day06/prepare_day06_full_design.py --speech-utterance-id 1272-135031-0011
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.audio.hrir.loader import load_sofa_hrir

SR = 16_000
N_SAMPLES = 64_000
SPEECH_AZIMUTHS = (-60, -30, 0, 30, 60)
DEMAND_NOISE_AZIMUTHS = (-60, -30, 0, 30, 60)
TARGET_SNRS_DB = (18, 12, 6, 3, 0, -3, -6, -8, -14)
HRIR_PROFILE = "D1"
HRIR_RADIUS_M = 1.2
LIBRARY_ROOT = Path("data/processed/day06/combined_noise_library_v1")
SPEECH_METADATA = Path("outputs/day01/datasets_v2/scene_metadata.csv")
HRIR_PATH = Path("data/external/SADIE_II/raw/D1_HRIR_SOFA/D1_HRIR_SOFA/D1_48K_24bit_256tap_FIR_SOFA.sofa")
OUTPUT = Path("outputs/day06/full_design_v1")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe(value: Any) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_") or "unnamed"


def angle_tag(v: int) -> str:
    return f"m{abs(v)}" if v < 0 else f"p{v}"


def snr_tag(v: int) -> str:
    return f"m{abs(v)}" if v < 0 else f"p{v}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--speech-utterance-id", default="1272-135031-0011")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    library_root = root / LIBRARY_ROOT
    library_path = library_root / "combined_noise_manifest.csv"
    speech_meta_path = root / SPEECH_METADATA
    hrir_path = root / HRIR_PATH
    out = args.output if args.output.is_absolute() else root / args.output
    out = out.resolve()

    for p in (library_path, speech_meta_path, hrir_path):
        if not p.is_file():
            raise FileNotFoundError(p)

    library = pd.read_csv(library_path)
    required = {"sample_id", "dataset", "recording_modality", "noise_environment", "source_channel", "source_file", "library_file", "channels", "sample_rate_hz", "duration_s", "source_sha256"}
    missing = sorted(required - set(library.columns))
    if missing:
        raise ValueError(f"Combined library manifest missing columns: {missing}")
    if len(library) != 147 or library["sample_id"].duplicated().any():
        raise ValueError(f"Expected 147 unique library samples, found {len(library)} rows.")

    counts = library["dataset"].astype(str).str.upper().value_counts().to_dict()
    if counts.get("DEMAND") != 110 or counts.get("WHAM") != 37:
        raise ValueError(f"Expected 110 DEMAND and 37 WHAM samples; found {counts}.")

    # Verify the real materialised source clips and channel modality before creating design rows.
    for _, sample in library.iterrows():
        path = Path(str(sample["library_file"]))
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            raise FileNotFoundError(f"Library clip missing: {path}")
        info = sf.info(path)
        dataset = str(sample["dataset"]).upper()
        expected_channels = 1 if dataset == "DEMAND" else 2
        if info.samplerate != SR or info.channels != expected_channels or info.frames != N_SAMPLES:
            raise ValueError(
                f"Invalid {dataset} library sample {sample['sample_id']}: "
                f"sr={info.samplerate}, channels={info.channels}, frames={info.frames}."
            )

    speech_meta = pd.read_csv(speech_meta_path)
    matches = speech_meta[speech_meta["speech_utterance_id"].astype(str) == str(args.speech_utterance_id)]
    if matches.empty:
        raise ValueError(f"Speech utterance ID not present in Day 01 metadata: {args.speech_utterance_id}")
    speech_row = matches.iloc[0]
    speech_path = Path(str(speech_row["speech_source_path"]))
    if not speech_path.is_absolute():
        speech_path = root / speech_path
    if not speech_path.is_file():
        raise FileNotFoundError(speech_path)
    speech, speech_sr = sf.read(speech_path, dtype="float32")
    if speech_sr != SR or speech.ndim != 1 or speech.size == 0 or speech.size > N_SAMPLES:
        raise ValueError(f"Expected non-empty mono 16 kHz speech no longer than 4s; got sr={speech_sr}, shape={speech.shape}.")
    if not np.isfinite(speech).all():
        raise ValueError("Clean speech contains non-finite values.")

    db = load_sofa_hrir(hrir_path, target_sample_rate=SR, profile=HRIR_PROFILE)
    # Ensure each measured direction exists at the required elevation/radius.
    for az in SPEECH_AZIMUTHS:
        db.lookup(float(az), elevation_deg=0.0, radius_m=HRIR_RADIUS_M)
    for az in DEMAND_NOISE_AZIMUTHS:
        db.lookup(float(az), elevation_deg=0.0, radius_m=HRIR_RADIUS_M)

    if out.exists() and not args.force:
        raise FileExistsError(f"Output exists: {out}. Choose another --output or use --force.")
    out.mkdir(parents=True, exist_ok=args.force)

    rows: list[dict[str, Any]] = []
    for _, sample in library.iterrows():
        dataset = str(sample["dataset"]).upper()
        noise_azimuths: tuple[int | None, ...] = DEMAND_NOISE_AZIMUTHS if dataset == "DEMAND" else (None,)
        for speech_az in SPEECH_AZIMUTHS:
            for noise_az in noise_azimuths:
                for snr in TARGET_SNRS_DB:
                    sid = safe(sample["sample_id"])
                    cid = (
                        f"{dataset}_{sid}__saz_{angle_tag(speech_az)}__"
                        f"naz_{angle_tag(noise_az) if noise_az is not None else 'native'}__snr_{snr_tag(snr)}"
                    )
                    rows.append({
                        "condition_id": cid,
                        "dataset": dataset,
                        "sample_id": sample["sample_id"],
                        "recording_modality": sample["recording_modality"],
                        "noise_environment": sample["noise_environment"],
                        "source_channel": sample["source_channel"],
                        "library_file": sample["library_file"],
                        "library_clip_source_sha256": sample["source_sha256"],
                        "speech_utterance_id": str(speech_row["speech_utterance_id"]),
                        "speaker_id": str(speech_row["speaker_id"]),
                        "speech_source_path": str(speech_path.relative_to(root)),
                        "speech_source_sha256": sha256_file(speech_path),
                        "speech_original_duration_s": float(speech.size / SR),
                        "speech_padding_s": float((N_SAMPLES - speech.size) / SR),
                        "speech_azimuth_deg": speech_az,
                        "noise_azimuth_deg": noise_az,
                        "noise_spatial_handling": "SADIE D1 HRIR" if dataset == "DEMAND" else "Native stereo preserved; no noise azimuth",
                        "hrir_profile_for_speech": HRIR_PROFILE,
                        "hrir_profile_for_noise": HRIR_PROFILE if dataset == "DEMAND" else None,
                        "hrir_radius_m": HRIR_RADIUS_M,
                        "target_active_speech_snr_db": snr,
                        "sample_rate_hz": SR,
                        "duration_s": 4.0,
                    })

    design = pd.DataFrame(rows)
    expected_demand = 110 * len(SPEECH_AZIMUTHS) * len(DEMAND_NOISE_AZIMUTHS) * len(TARGET_SNRS_DB)
    expected_wham = 37 * len(SPEECH_AZIMUTHS) * len(TARGET_SNRS_DB)
    expected_total = expected_demand + expected_wham
    if len(design) != expected_total or design["condition_id"].duplicated().any():
        raise AssertionError(f"Condition matrix invalid: rows={len(design)}, expected={expected_total}.")

    design.to_csv(out / "full_condition_manifest.csv", index=False)
    summary = {
        "project": "AURA Day 06",
        "design": "full_noise_library_v1",
        "design_only_no_audio_generated": True,
        "speech_utterance_id": str(speech_row["speech_utterance_id"]),
        "speaker_id": str(speech_row["speaker_id"]),
        "speech_duration_s": float(speech.size / SR),
        "speech_padding_s": float((N_SAMPLES - speech.size) / SR),
        "noise_library_samples": int(len(library)),
        "samples_by_dataset": {k: int(v) for k, v in counts.items()},
        "speech_azimuths_deg": list(SPEECH_AZIMUTHS),
        "demand_noise_azimuths_deg": list(DEMAND_NOISE_AZIMUTHS),
        "wham_noise_azimuth": None,
        "target_active_speech_snr_db": list(TARGET_SNRS_DB),
        "hrir_profile": HRIR_PROFILE,
        "hrir_radius_m": HRIR_RADIUS_M,
        "conditions_per_speech_utterance": int(len(design)),
        "demand_conditions": int(expected_demand),
        "wham_conditions": int(expected_wham),
        "manifest": "full_condition_manifest.csv",
        "audio_generated": False,
        "estimated_float_wav_audio_bytes_only": int(expected_total * (N_SAMPLES * 2 * 4 + 44)),
        "method_note": "This is a condition manifest for one speech utterance. Additional utterances multiply the condition count; do not treat repeated clips from the same source recording as independent noise sources for data splitting.",
    }
    with (out / "full_design_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("FULL DESIGN MANIFEST READY (NO AUDIO GENERATED)")
    print(f"Speech utterance: {speech_row['speech_utterance_id']}")
    print(f"DEMAND conditions: {expected_demand}")
    print(f"WHAM conditions:   {expected_wham}")
    print(f"Total:             {expected_total}")
    print(f"Estimated FLOAT WAV audio alone: {summary['estimated_float_wav_audio_bytes_only'] / 1e9:.2f} GB")
    print(f"Manifest: {out / 'full_condition_manifest.csv'}")
    print(f"Summary:  {out / 'full_design_summary.json'}")
    print("No mixture audio was created; existing data and checkpoints were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
