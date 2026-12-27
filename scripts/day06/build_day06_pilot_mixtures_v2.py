#!/usr/bin/env python3
"""Build AURA Day 06 pilot v2 with active-speech SNR calibration.

This is a new output version; pilot_mixtures_v1 is retained unchanged.
Pilot v2 calibrates the requested SNR over a documented active-speech mask.

The pilot deliberately keeps the DEMAND and WHAM processing arms separate:
- DEMAND mono noise is rendered with the validated SADIE D1 HRIR database.
- WHAM native stereo is preserved and receives one common gain across L/R.

No source files, Day 01 outputs, model checkpoints, or combined noise-library
files are modified. Outputs are created in a new directory and never silently
overwrite an existing pilot.

Run from the AURA repository root:
    python scripts/day06/build_day06_pilot_mixtures_v2.py

Optional:
    python scripts/day06/build_day06_pilot_mixtures.py --seed 20261227
    python scripts/day06/build_day06_pilot_mixtures_v2.py --output outputs/day06/pilot_mixtures_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf

from src.audio.hrir.loader import load_sofa_hrir
from src.audio.hrir.renderer import render_mono_hrir
from src.audio.scene_generator import calculate_binaural_snr

SAMPLE_RATE = 16_000
DURATION_SECONDS = 4.0
N_SAMPLES = int(SAMPLE_RATE * DURATION_SECONDS)
SPEECH_AZIMUTHS = (-60, -30, 0, 30, 60)
DEMAND_NOISE_AZIMUTHS = (-60, -30, 0, 30, 60)
TARGET_SNRS_DB = (-6.0, 0.0, 6.0)
PILOT_SAMPLE_COUNT_PER_ARM = 5
ACTIVE_FRAME_MS = 20
ACTIVE_THRESHOLD_DB = -40.0
HRIR_RADIUS_M = 1.2
HRIR_PROFILE = "D1"

DEFAULT_LIBRARY = Path("data/processed/day06/combined_noise_library_v1")
DEFAULT_DAY01_METADATA = Path("outputs/day01/datasets_v2/scene_metadata.csv")
DEFAULT_HRIR = Path(
    "data/external/SADIE_II/raw/D1_HRIR_SOFA/D1_HRIR_SOFA/"
    "D1_48K_24bit_256tap_FIR_SOFA.sofa"
)
DEFAULT_OUTPUT = Path("outputs/day06/pilot_mixtures_v2")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text)
    return text.strip("_") or "unnamed"


def angle_tag(value: int) -> str:
    return f"m{abs(value)}" if value < 0 else f"p{value}"


def snr_tag(value: float) -> str:
    if float(value).is_integer():
        number = str(int(value))
    else:
        number = f"{value:g}".replace(".", "p")
    return f"m{number[1:]}" if number.startswith("-") else f"p{number.lstrip('+')}"


def json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_binaural(path: Path, audio: np.ndarray) -> None:
    """Write channel-first (2, samples) audio as float WAV without clipping."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim != 2 or data.shape[0] != 2:
        raise ValueError(f"Expected binaural shape (2, samples), got {data.shape}.")
    if data.shape[1] != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} samples, got {data.shape[1]}.")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite samples found before writing {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    # FLOAT subtype preserves values above +/-1.0; no clipping is applied.
    sf.write(path, data.T, SAMPLE_RATE, subtype="FLOAT")


def fit_to_pilot_duration(audio: np.ndarray) -> np.ndarray:
    """Right-pad or right-trim channel-first audio to exactly four seconds."""
    data = np.asarray(audio, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Expected (channels, samples), got {data.shape}.")
    if data.shape[1] < N_SAMPLES:
        data = np.pad(data, ((0, 0), (0, N_SAMPLES - data.shape[1])))
    elif data.shape[1] > N_SAMPLES:
        data = data[:, :N_SAMPLES]
    return np.asarray(data, dtype=np.float32)


def make_active_mask(mono_speech: np.ndarray) -> np.ndarray:
    """Build a reproducible 20 ms frame-level active-speech mask.

    Frames are active when RMS exceeds -40 dB relative to the maximum frame
    RMS of the original clean utterance. The mask is then expanded to samples.
    This is an operational pilot measure, not a standards-certified VAD.
    """
    speech = np.asarray(mono_speech, dtype=np.float64)
    frame_samples = int(round(SAMPLE_RATE * ACTIVE_FRAME_MS / 1000.0))
    frame_count = int(np.ceil(speech.size / frame_samples))
    padded = np.pad(speech, (0, frame_count * frame_samples - speech.size))
    frames = padded.reshape(frame_count, frame_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 0:
        raise ValueError("Clean speech source is silent.")
    threshold = peak * (10.0 ** (ACTIVE_THRESHOLD_DB / 20.0))
    active_frames = rms >= threshold
    mask = np.repeat(active_frames, frame_samples)[: speech.size]
    if mask.size < N_SAMPLES:
        mask = np.pad(mask, (0, N_SAMPLES - mask.size), constant_values=False)
    else:
        mask = mask[:N_SAMPLES]
    if not np.any(mask):
        raise ValueError("Active-speech detector found no active frames.")
    return mask


def snr_on_mask(speech: np.ndarray, noise: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    selected_speech = np.asarray(speech, dtype=np.float32)[:, mask]
    selected_noise = np.asarray(noise, dtype=np.float32)[:, mask]
    return calculate_binaural_snr(selected_speech, selected_noise)


def scale_binaural_noise_to_active_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    active_mask: np.ndarray,
    target_snr_db: float,
) -> np.ndarray:
    """Apply one common L/R gain to meet target SNR over active speech samples.

    The active mask selects the same time samples in both channels. The gain is
    then applied to the complete noise clip, preserving its temporal and
    interaural relationships. No ear-specific scaling is performed.
    """
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    mask = np.asarray(active_mask, dtype=bool)
    if speech.ndim != 2 or speech.shape[0] != 2 or noise.shape != speech.shape:
        raise ValueError("Speech and noise must have matching (2, samples) shapes.")
    if mask.ndim != 1 or mask.size != speech.shape[1] or not np.any(mask):
        raise ValueError("Active mask must match the audio length and contain active samples.")
    if not np.all(np.isfinite(speech)) or not np.all(np.isfinite(noise)):
        raise ValueError("Speech or noise contains non-finite values.")

    speech_active = speech[:, mask]
    noise_active = noise[:, mask]
    speech_power = float(np.mean(speech_active * speech_active))
    noise_power = float(np.mean(noise_active * noise_active))
    if speech_power <= 0.0 or noise_power <= 0.0:
        raise ValueError("Active speech and noise must both have non-zero power.")

    target_noise_power = speech_power / (10.0 ** (float(target_snr_db) / 10.0))
    common_gain = np.sqrt(target_noise_power / noise_power)
    return np.asarray(noise * common_gain, dtype=np.float32)


def read_mono_noise(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, found {sample_rate} Hz.")
    if audio.shape[1] != 1:
        raise ValueError(f"DEMAND sample must be mono; {path} has {audio.shape[1]} channels.")
    mono = audio[:, 0]
    if mono.size != N_SAMPLES:
        raise ValueError(f"{path}: expected {N_SAMPLES} samples, found {mono.size}.")
    if not np.isfinite(mono).all() or float(np.max(np.abs(mono))) <= 1e-8:
        raise ValueError(f"{path}: invalid or silent audio.")
    return mono


def read_native_stereo(path: Path) -> np.ndarray:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, found {sample_rate} Hz.")
    if audio.shape[1] != 2:
        raise ValueError(f"WHAM sample must be stereo; {path} has {audio.shape[1]} channels.")
    if audio.shape[0] != N_SAMPLES:
        raise ValueError(f"{path}: expected {N_SAMPLES} frames, found {audio.shape[0]}.")
    if not np.isfinite(audio).all() or float(np.max(np.abs(audio))) <= 1e-8:
        raise ValueError(f"{path}: invalid or silent audio.")
    # soundfile returns (samples, channels); preserve the native L/R order.
    return np.asarray(audio.T, dtype=np.float32)


def choose_pilot_samples(library: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "sample_id", "dataset", "noise_environment", "source_channel",
        "source_file", "library_file", "channels", "sample_rate_hz",
        "duration_s", "source_sha256",
    }
    missing = sorted(required - set(library.columns))
    if missing:
        raise ValueError(f"Combined library manifest missing columns: {missing}")

    rng = np.random.default_rng(seed)
    demand = library[library["dataset"].astype(str).str.upper() == "DEMAND"].copy()
    wham = library[library["dataset"].astype(str).str.upper() == "WHAM"].copy()

    environments = sorted(demand["noise_environment"].dropna().astype(str).unique())
    if len(environments) < PILOT_SAMPLE_COUNT_PER_ARM:
        raise ValueError("Need at least five distinct DEMAND environments for the pilot.")
    selected_environments = list(
        rng.choice(environments, size=PILOT_SAMPLE_COUNT_PER_ARM, replace=False)
    )

    demand_rows: list[pd.Series] = []
    # Balance the two selected central DEMAND microphones across five environments.
    first_channel = str(rng.choice(["ch06", "ch11"]))
    second_channel = "ch11" if first_channel == "ch06" else "ch06"
    for index, environment in enumerate(selected_environments):
        channel = first_channel if index % 2 == 0 else second_channel
        candidates = demand[
            (demand["noise_environment"].astype(str) == environment)
            & (demand["source_channel"].astype(str) == channel)
        ]
        if candidates.empty:
            raise ValueError(
                f"No DEMAND candidate for environment={environment!r}, channel={channel!r}."
            )
        row_index = int(rng.integers(0, len(candidates)))
        demand_rows.append(candidates.iloc[row_index])

    if len(wham) < PILOT_SAMPLE_COUNT_PER_ARM:
        raise ValueError("Need at least five WHAM samples for the pilot.")
    chosen_indices = rng.choice(wham.index.to_numpy(), size=PILOT_SAMPLE_COUNT_PER_ARM, replace=False)
    wham_rows = [wham.loc[index] for index in chosen_indices]

    selected = pd.DataFrame(demand_rows + wham_rows).reset_index(drop=True)
    selected.insert(0, "pilot_selection_order", np.arange(1, len(selected) + 1))
    if selected["sample_id"].duplicated().any():
        raise ValueError("Pilot selection contains duplicate sample IDs.")
    return selected, selected[selected["dataset"].astype(str).str.upper() == "DEMAND"].copy()


def resolve_repo_path(root: Path, value: str | Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="AURA repository root.")
    parser.add_argument("--seed", type=int, default=20261227, help="Pilot selection seed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="New output directory.")
    args = parser.parse_args()

    root = args.root.resolve()
    library_root = root / DEFAULT_LIBRARY
    library_manifest = library_root / "combined_noise_manifest.csv"
    speech_metadata_path = root / DEFAULT_DAY01_METADATA
    hrir_path = root / DEFAULT_HRIR
    output_root = args.output if args.output.is_absolute() else root / args.output
    output_root = output_root.resolve()

    print(f"AURA root:       {root}")
    print(f"Noise library:   {library_root}")
    print(f"Speech metadata: {speech_metadata_path}")
    print(f"HRIR profile:    {HRIR_PROFILE} ({hrir_path})")
    print(f"Output:          {output_root}")

    for required_path in (library_manifest, speech_metadata_path, hrir_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required input not found: {required_path}")
    if output_root.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_root}\n"
            "Choose a new --output path. Existing results will not be overwritten."
        )

    library = pd.read_csv(library_manifest)
    if len(library) != 147:
        raise ValueError(f"Expected 147 combined-library rows, found {len(library)}.")
    selected, selected_demand = choose_pilot_samples(library, args.seed)
    selected_wham = selected[selected["dataset"].astype(str).str.upper() == "WHAM"]

    speech_metadata = pd.read_csv(speech_metadata_path)
    if speech_metadata.empty:
        raise ValueError("Day 01 speech metadata is empty.")
    # Use the first clean source identified in Day 01 metadata (utterance 1272-135031-0011).
    speech_row = speech_metadata.iloc[0]
    speech_source = resolve_repo_path(root, speech_row["speech_source_path"])
    if not speech_source.is_file():
        raise FileNotFoundError(f"Clean speech source not found: {speech_source}")
    speech_mono, speech_sr = sf.read(speech_source, dtype="float32")
    if speech_sr != SAMPLE_RATE or speech_mono.ndim != 1:
        raise ValueError(
            f"Expected 16 kHz mono clean speech; got sr={speech_sr}, shape={speech_mono.shape}."
        )
    if speech_mono.size == 0 or not np.isfinite(speech_mono).all():
        raise ValueError("Clean speech source is empty or contains non-finite values.")
    if speech_mono.size > N_SAMPLES:
        raise ValueError("Clean speech is longer than the four-second pilot duration.")
    clean_speech_padded = np.pad(speech_mono, (0, N_SAMPLES - speech_mono.size)).astype(np.float32)
    active_mask = make_active_mask(speech_mono)

    print(f"Selected DEMAND samples: {len(selected_demand)} across {selected_demand['noise_environment'].nunique()} environments")
    print(f"Selected WHAM samples:   {len(selected_wham)}")
    print(f"Speech utterance:        {speech_row['speech_utterance_id']} ({speech_mono.size / SAMPLE_RATE:.3f} s; padded, not stretched)")
    print(f"Active speech frames:    {int(active_mask.sum())} samples ({active_mask.mean() * 100:.1f}% of clip)")

    database = load_sofa_hrir(hrir_path, target_sample_rate=SAMPLE_RATE, profile=HRIR_PROFILE)

    # Create the output only after all initial input validation has passed.
    output_root.mkdir(parents=True, exist_ok=False)
    speech_dir = output_root / "audio" / "speech"
    demand_noise_dir = output_root / "audio" / "noise" / "DEMAND"
    wham_noise_dir = output_root / "audio" / "noise" / "WHAM"
    mixture_dir = output_root / "audio" / "mixtures"
    for directory in (speech_dir, demand_noise_dir, wham_noise_dir, mixture_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Render clean speech once per measured speech direction.
    speech_rendered: dict[int, np.ndarray] = {}
    speech_reference_paths: dict[int, str] = {}
    for speech_azimuth in SPEECH_AZIMUTHS:
        rendered = render_mono_hrir(
            clean_speech_padded,
            database,
            float(speech_azimuth),
            elevation_deg=0.0,
            radius_m=HRIR_RADIUS_M,
        )
        rendered = fit_to_pilot_duration(rendered)
        speech_rendered[speech_azimuth] = rendered
        relative = Path("audio") / "speech" / f"speech_az_{angle_tag(speech_azimuth)}.wav"
        write_binaural(output_root / relative, rendered)
        speech_reference_paths[speech_azimuth] = relative.as_posix()

    # Prepare unscaled noise references. DEMAND receives D1 HRIR at five azimuths;
    # WHAM remains native L/R, without an assigned noise azimuth or HRIR rendering.
    noise_references: dict[tuple[str, str, int | None], tuple[np.ndarray, str]] = {}
    for _, row in selected.iterrows():
        dataset = str(row["dataset"]).upper()
        sample_id = str(row["sample_id"])
        source_path = resolve_repo_path(root, row["library_file"])
        if not source_path.is_file():
            raise FileNotFoundError(f"Selected noise sample not found: {source_path}")
        if dataset == "DEMAND":
            mono = read_mono_noise(source_path)
            for noise_azimuth in DEMAND_NOISE_AZIMUTHS:
                rendered_noise = render_mono_hrir(
                    mono,
                    database,
                    float(noise_azimuth),
                    elevation_deg=0.0,
                    radius_m=HRIR_RADIUS_M,
                )
                rendered_noise = fit_to_pilot_duration(rendered_noise)
                relative = (
                    Path("audio") / "noise" / "DEMAND" / safe_name(sample_id)
                    / f"noise_az_{angle_tag(noise_azimuth)}.wav"
                )
                write_binaural(output_root / relative, rendered_noise)
                noise_references[(dataset, sample_id, noise_azimuth)] = (rendered_noise, relative.as_posix())
        elif dataset == "WHAM":
            native_stereo = read_native_stereo(source_path)
            relative = (
                Path("audio") / "noise" / "WHAM" / safe_name(sample_id)
                / "native_stereo.wav"
            )
            write_binaural(output_root / relative, native_stereo)
            noise_references[(dataset, sample_id, None)] = (native_stereo, relative.as_posix())
        else:
            raise ValueError(f"Unexpected dataset in pilot selection: {dataset}")

    # Build the complete pilot condition grid.
    manifest_rows: list[dict[str, Any]] = []
    total_conditions = (
        len(selected_demand) * len(SPEECH_AZIMUTHS) * len(DEMAND_NOISE_AZIMUTHS) * len(TARGET_SNRS_DB)
        + len(selected_wham) * len(SPEECH_AZIMUTHS) * len(TARGET_SNRS_DB)
    )
    condition_count = 0

    for _, row in selected.iterrows():
        dataset = str(row["dataset"]).upper()
        sample_id = str(row["sample_id"])
        sample_slug = safe_name(sample_id)
        source_path = resolve_repo_path(root, row["library_file"])
        library_clip_digest = sha256_file(source_path)
        expected_digest = str(row["source_sha256"])
        original_source_path = resolve_repo_path(root, row["source_file"])
        if original_source_path.is_file():
            source_digest = sha256_file(original_source_path)
            if expected_digest and expected_digest.lower() != "nan" and source_digest.lower() != expected_digest.lower():
                raise ValueError(f"Original source SHA256 mismatch for {sample_id}.")
        else:
            # Some source paths may intentionally refer to external archive members
            # that are not materialised locally; retain the manifest's source digest.
            source_digest = expected_digest

        noise_azimuths: tuple[int | None, ...] = (
            DEMAND_NOISE_AZIMUTHS if dataset == "DEMAND" else (None,)
        )
        for speech_azimuth in SPEECH_AZIMUTHS:
            speech_binaural = speech_rendered[speech_azimuth]
            speech_reference = speech_reference_paths[speech_azimuth]
            for noise_azimuth in noise_azimuths:
                noise_binaural, noise_reference_rel = noise_references[
                    (dataset, sample_id, noise_azimuth)
                ]
                for target_snr_db in TARGET_SNRS_DB:
                    # The nominal target is active-speech SNR. One common gain
                    # is calibrated on the active samples and applied to both
                    # complete noise channels without changing their L/R relation.
                    scaled_noise = scale_binaural_noise_to_active_snr(
                        speech_binaural, noise_binaural, active_mask, float(target_snr_db)
                    )
                    full_binaural, full_left, full_right = calculate_binaural_snr(
                        speech_binaural, scaled_noise
                    )
                    active_binaural, active_left, active_right = snr_on_mask(
                        speech_binaural, scaled_noise, active_mask
                    )
                    if abs(active_binaural - target_snr_db) > 0.02:
                        raise AssertionError(
                            f"Active SNR target mismatch for {sample_id}: "
                            f"target={target_snr_db}, measured={active_binaural:.4f}"
                        )

                    mixture = np.asarray(speech_binaural + scaled_noise, dtype=np.float32)
                    peak = float(np.max(np.abs(mixture)))
                    condition_id = (
                        f"{dataset}_{sample_slug}__saz_{angle_tag(speech_azimuth)}__"
                        f"naz_{angle_tag(noise_azimuth) if noise_azimuth is not None else 'native'}__"
                        f"snr_{snr_tag(float(target_snr_db))}"
                    )
                    mixture_relative = Path("audio") / "mixtures" / f"{condition_id}.wav"
                    write_binaural(output_root / mixture_relative, mixture)
                    condition_count += 1

                    actual_noise_gain = float(
                        np.sqrt(
                            np.mean(scaled_noise.astype(np.float64) ** 2)
                            / np.mean(noise_binaural.astype(np.float64) ** 2)
                        )
                    )
                    record: dict[str, Any] = {
                        "condition_id": condition_id,
                        "dataset": dataset,
                        "recording_modality": row["recording_modality"],
                        "sample_id": sample_id,
                        "noise_environment": row["noise_environment"],
                        "source_channel": row["source_channel"],
                        "source_file": row["source_file"],
                        "library_file": row["library_file"],
                        "source_sha256": source_digest,
                        "library_clip_sha256": library_clip_digest,
                        "licence_note": row.get("licence_note", None),
                        "speech_utterance_id": speech_row["speech_utterance_id"],
                        "speaker_id": speech_row["speaker_id"],
                        "speech_source_path": str(speech_source.relative_to(root)),
                        "speech_source_sha256": sha256_file(speech_source),
                        "speech_azimuth_deg": speech_azimuth,
                        "noise_azimuth_deg": noise_azimuth,
                        "noise_spatial_handling": (
                            "SADIE D1 measured HRIR rendering of mono DEMAND source"
                            if dataset == "DEMAND"
                            else "Native WHAM stereo preserved; no HRIR rendering or noise azimuth assignment"
                        ),
                        "hrir_profile": HRIR_PROFILE,
                        "hrir_sofa_file": str(DEFAULT_HRIR),
                        "hrir_radius_m": HRIR_RADIUS_M,
                        "target_active_speech_snr_db": float(target_snr_db),
                        "measured_active_speech_binaural_snr_db": active_binaural,
                        "measured_active_speech_left_snr_db": active_left,
                        "measured_active_speech_right_snr_db": active_right,
                        "measured_full_clip_binaural_snr_db": full_binaural,
                        "measured_full_clip_left_snr_db": full_left,
                        "measured_full_clip_right_snr_db": full_right,
                        "active_frame_ms": ACTIVE_FRAME_MS,
                        "active_threshold_db_re_peak_frame_rms": ACTIVE_THRESHOLD_DB,
                        "active_mask_samples": int(active_mask.sum()),
                        "active_mask_fraction": float(active_mask.mean()),
                        "snr_calibration_region": "active_speech_mask",
                        "noise_common_gain": actual_noise_gain,
                        "sample_rate_hz": SAMPLE_RATE,
                        "duration_s": DURATION_SECONDS,
                        "num_samples": N_SAMPLES,
                        "mixture_peak_abs": peak,
                        "mixture_peak_exceeds_unity": bool(peak > 1.0),
                        "audio_subtype": "FLOAT",
                        "speech_reference_file": speech_reference,
                        "noise_reference_file": noise_reference_rel,
                        "mixture_file": mixture_relative.as_posix(),
                        "wham_noise_band_code": row.get("wham_noise_band_code", None),
                        "wham_mic_spacing_m": row.get("wham_mic_spacing_m", None),
                        "wham_reverberation": row.get("wham_reverberation", None),
                        "wham_location": row.get("wham_location", None),
                        "wham_day": row.get("wham_day", None),
                    }
                    manifest_rows.append(record)

                    if condition_count % 50 == 0 or condition_count == total_conditions:
                        print(f"Generated {condition_count}/{total_conditions} mixtures")

    pilot_manifest = pd.DataFrame(manifest_rows)
    if len(pilot_manifest) != total_conditions:
        raise AssertionError(f"Expected {total_conditions} conditions, got {len(pilot_manifest)}.")
    if pilot_manifest["condition_id"].duplicated().any():
        raise AssertionError("Duplicate condition IDs generated.")

    pilot_manifest.to_csv(output_root / "pilot_manifest.csv", index=False)
    selected.to_csv(output_root / "pilot_selection.csv", index=False)

    # Verify every written mixture is readable, stereo, 16 kHz, four seconds, finite.
    audio_errors: list[str] = []
    for relative in pilot_manifest["mixture_file"]:
        path = output_root / relative
        try:
            info = sf.info(path)
            if info.samplerate != SAMPLE_RATE or info.channels != 2 or info.frames != N_SAMPLES:
                audio_errors.append(
                    f"{relative}: sr={info.samplerate}, channels={info.channels}, frames={info.frames}"
                )
            samples, _ = sf.read(path, dtype="float32", always_2d=True)
            if not np.isfinite(samples).all():
                audio_errors.append(f"{relative}: non-finite samples")
        except Exception as exc:  # validation is intentionally exhaustive for the small pilot
            audio_errors.append(f"{relative}: {type(exc).__name__}: {exc}")
    if audio_errors:
        raise RuntimeError("Pilot audio validation failed:\n" + "\n".join(audio_errors[:20]))

    dataset_counts = pilot_manifest["dataset"].value_counts().to_dict()
    summary = {
        "project": "AURA Day 06",
        "pilot": "pilot_mixtures_v2",
        "seed": int(args.seed),
        "sample_rate_hz": SAMPLE_RATE,
        "duration_s": DURATION_SECONDS,
        "num_samples_per_clip": N_SAMPLES,
        "speech_utterance_id": str(speech_row["speech_utterance_id"]),
        "speaker_id": str(speech_row["speaker_id"]),
        "speech_original_duration_s": float(speech_mono.size / SAMPLE_RATE),
        "speech_padding_s": float((N_SAMPLES - speech_mono.size) / SAMPLE_RATE),
        "speech_padding_method": "right-pad with silence; no time stretching or looping",
        "speech_azimuths_deg": list(SPEECH_AZIMUTHS),
        "demand_noise_azimuths_deg": list(DEMAND_NOISE_AZIMUTHS),
        "wham_noise_azimuth": None,
        "target_snrs_db": list(TARGET_SNRS_DB),
        "hrir_profile": HRIR_PROFILE,
        "hrir_radius_m": HRIR_RADIUS_M,
        "active_speech_method": (
            f"{ACTIVE_FRAME_MS} ms frame RMS threshold at {ACTIVE_THRESHOLD_DB} dB relative to peak frame RMS; "
            "operational pilot measure, not standards-certified VAD"
        ),
        "total_mixtures": int(len(pilot_manifest)),
        "mixtures_by_dataset": {key: int(value) for key, value in dataset_counts.items()},
        "selected_noise_samples": int(len(selected)),
        "selected_demand_environments": sorted(selected_demand["noise_environment"].astype(str).unique().tolist()),
        "selected_wham_samples": int(len(selected_wham)),
        "audio_format": "WAV FLOAT (32-bit); unclipped mixtures are retained even if peak exceeds unity",
        "noise_handling": {
            "DEMAND": "Mono sources independently rendered to binaural with SADIE D1 HRIR for each noise azimuth.",
            "WHAM": "Native stereo L/R retained; a single common gain is applied to both channels; no HRIR and no noise azimuth.",
        },
        "snr_target_definition": (
            "Average binaural SNR over samples selected by the documented active-speech mask: "
            "20 ms frames whose RMS is at least -40 dB relative to the peak frame RMS of the original clean utterance."
        ),
        "snr_calibration_method": (
            "A single common gain is calculated from active-speech power and noise power over the same active time samples, "
            "then applied to the complete noise clip in both channels. No ear-specific gain is applied."
        ),
        "full_clip_snr_definition": "SNR measured over the complete four-second clip; recorded as a secondary diagnostic, not used as the target.",
        "mixture_count_by_design": {
            "DEMAND": int(len(selected_demand) * len(SPEECH_AZIMUTHS) * len(DEMAND_NOISE_AZIMUTHS) * len(TARGET_SNRS_DB)),
            "WHAM": int(len(selected_wham) * len(SPEECH_AZIMUTHS) * len(TARGET_SNRS_DB)),
        },
        "validation": {
            "all_mixtures_readable": True,
            "all_mixtures_stereo": True,
            "all_mixtures_16khz": True,
            "all_mixtures_four_seconds": True,
            "all_samples_finite": True,
            "active_speech_snr_tolerance_db": 0.02,
            "all_active_speech_snr_checks_passed": True,
            "source_audio_modified": False,
            "day01_outputs_modified": False,
            "model_checkpoints_modified": False,
        },
        "files": {
            "manifest": "pilot_manifest.csv",
            "selection": "pilot_selection.csv",
            "audio_root": "audio/",
        },
    }
    with (output_root / "pilot_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, default=json_safe)

    print("\nPILOT COMPLETE")
    print(f"Total mixtures: {len(pilot_manifest)}")
    print(f"  DEMAND: {dataset_counts.get('DEMAND', 0)}")
    print(f"  WHAM:   {dataset_counts.get('WHAM', 0)}")
    print(f"Manifest: {output_root / 'pilot_manifest.csv'}")
    print(f"Selection: {output_root / 'pilot_selection.csv'}")
    print(f"Summary: {output_root / 'pilot_summary.json'}")
    print("All mixture WAVs validated: 16 kHz, stereo, four seconds, finite FLOAT audio.")
    print("Primary SNR target: active-speech binaural SNR; full-clip SNR retained as a secondary measure.")
    print("Original source recordings, Day 01 outputs and model checkpoints were not modified.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
