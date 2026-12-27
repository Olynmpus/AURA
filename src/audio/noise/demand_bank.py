"""Build a compact, provenance-preserving pilot noise bank from DEMAND.

The bank references the original DEMAND mono microphone recordings and stores
only deterministic excerpts for listening and pilot work. It does not render
binaural audio, calibrate microphones, or apply SNR scaling.
"""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = (6, 11)
DEFAULT_ENVIRONMENTS = (
    "DKITCHEN",
    "DWASHING",
    "NFIELD",
    "OHALLWAY",
    "OMEETING",
    "OOFFICE",
    "PCAFETER",
    "PRESTO",
    "PSTATION",
    "STRAFFIC",
    "TBUS",
)

# Descriptive labels are working categories, not claims that each recording
# contains only one sound class or a known number of talkers.
ENVIRONMENT_INFO = {
    "DKITCHEN": ("domestic", "Kitchen environment"),
    "DWASHING": ("mechanical_domestic", "Washing-machine environment"),
    "NFIELD": ("outdoor", "Outdoor field environment"),
    "OHALLWAY": ("public_indoor", "Office hallway environment"),
    "OMEETING": ("conversation_environment", "Meeting-room environment"),
    "OOFFICE": ("workplace", "Office environment"),
    "PCAFETER": ("crowd_public", "Cafeteria environment"),
    "PRESTO": ("crowd_public", "Restaurant environment"),
    "PSTATION": ("transport_public", "Station environment"),
    "STRAFFIC": ("transport_road", "Street-traffic environment"),
    "TBUS": ("transport_vehicle", "Bus environment"),
}


def demand_microphone_geometry() -> list[dict[str, object]]:
    """Return the 16 DEMAND microphone coordinates from arraypos.m.

    Coordinates are the two-dimensional array-layout coordinates in metres.
    They are not a world-coordinate orientation or an ear-coordinate system.
    """
    d1 = float(np.sqrt(0.05**2 - 0.025**2))
    positions = [
        (0.0, 0.0),
        (0.0, 0.05),
        (0.0, 0.10),
        (0.0, 0.15),
        (d1, 0.025),
        (d1, 0.075),
        (d1, 0.125),
        (d1, 0.175),
        (2 * d1, 0.0),
        (2 * d1, 0.05),
        (2 * d1, 0.10),
        (2 * d1, 0.15),
        (3 * d1, 0.025),
        (3 * d1, 0.075),
        (3 * d1, 0.125),
        (3 * d1, 0.175),
    ]
    centre_x = 1.5 * d1
    centre_y = 0.0875
    rows = []
    for index, (x, y) in enumerate(positions, start=1):
        distance = float(np.hypot(x - centre_x, y - centre_y))
        role = "reference_candidate" if index == 6 else (
            "secondary_candidate" if index == 11 else "retained_array_channel"
        )
        rows.append(
            {
                "channel_number": index,
                "channel_name": f"ch{index:02d}",
                "x_m": x,
                "y_m": y,
                "x_mm": x * 1000.0,
                "y_mm": y * 1000.0,
                "array_centre_x_m": centre_x,
                "array_centre_y_m": centre_y,
                "distance_from_array_centre_m": distance,
                "distance_from_array_centre_mm": distance * 1000.0,
                "selection_role": role,
                "coordinate_source": "DEMAND scripts/arraypos.m",
                "channel_order_source": "DEMAND scripts/ich2wav.m; channels=1:16",
            }
        )
    return rows


def _find_channel_file(environment_dir: Path, channel: int) -> Path:
    expected = f"ch{channel:02d}.wav"
    matches = sorted(p for p in environment_dir.rglob(expected) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one {expected} in {environment_dir}; found {len(matches)}"
        )
    return matches[0]


def _audio_stats(audio: np.ndarray) -> dict[str, float]:
    x = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return {
        "dc_offset": float(np.mean(x)),
        "rms": rms,
        "rms_dbfs": float(20.0 * np.log10(max(rms, 1e-20))),
        "peak": peak,
        "clipped_fraction": float(np.mean(np.abs(x) >= 0.999)),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_demand_noise_bank(
    project_root: str | Path,
    output_dir: str | Path | None = None,
    *,
    environments: Sequence[str] = DEFAULT_ENVIRONMENTS,
    channels: Sequence[int] = DEFAULT_CHANNELS,
    sample_rate: int = SAMPLE_RATE,
    segment_duration_seconds: float = 4.0,
    segments_per_recording: int = 5,
    edge_margin_seconds: float = 10.0,
    overwrite: bool = False,
) -> dict[str, object]:
    """Create source/segment manifests and small PCM excerpts for pilot listening.

    Segment starts are evenly spaced between the requested edge margins. The
    audio is not peak-normalised, RMS-normalised, denoised, or SNR-scaled.
    Original source files remain untouched.
    """
    root = Path(project_root).resolve()
    source_root = root / "data/external/DEMAND/raw"
    bank_root = (
        Path(output_dir).resolve()
        if output_dir is not None
        else root / "data/processed/day06/noise_bank"
    )
    audio_root = bank_root / "audio"
    manifest_root = bank_root / "manifests"

    if not source_root.is_dir():
        raise FileNotFoundError(f"DEMAND raw directory not found: {source_root}")
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"This pilot expects {SAMPLE_RATE} Hz DEMAND recordings")
    if segment_duration_seconds <= 0 or segments_per_recording < 1:
        raise ValueError("Segment duration and segment count must be positive")
    if edge_margin_seconds < 0:
        raise ValueError("Edge margin cannot be negative")
    if not channels or any(int(ch) < 1 or int(ch) > 16 for ch in channels):
        raise ValueError("DEMAND channels must be selected from 1 through 16")

    if bank_root.exists() and any(bank_root.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Noise bank already exists and is not empty: {bank_root}. "
                "Use --overwrite to replace generated bank contents."
            )
        shutil.rmtree(bank_root)

    source_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    missing: list[str] = []
    sample_count = int(round(segment_duration_seconds * sample_rate))

    for environment in environments:
        environment = str(environment).upper()
        environment_dir = source_root / environment
        if not environment_dir.is_dir():
            missing.append(f"environment:{environment}")
            continue
        category, description = ENVIRONMENT_INFO.get(
            environment, ("unclassified", "DEMAND environment")
        )

        for channel in channels:
            channel = int(channel)
            try:
                source_path = _find_channel_file(environment_dir, channel)
            except FileNotFoundError as exc:
                missing.append(str(exc))
                continue

            info = sf.info(source_path)
            if info.samplerate != sample_rate:
                raise ValueError(
                    f"Unexpected sample rate for {source_path}: {info.samplerate}"
                )
            if info.channels != 1:
                raise ValueError(
                    f"Expected mono DEMAND channel file, got {info.channels}: {source_path}"
                )

            audio, actual_rate = sf.read(source_path, dtype="float32")
            if actual_rate != sample_rate or audio.ndim != 1:
                raise ValueError(f"Unexpected audio format: {source_path}")
            if not np.all(np.isfinite(audio)):
                raise ValueError(f"Non-finite samples found: {source_path}")

            duration = len(audio) / float(sample_rate)
            latest_start = duration - segment_duration_seconds - edge_margin_seconds
            earliest_start = edge_margin_seconds
            if latest_start < earliest_start:
                raise ValueError(
                    f"Recording too short for margins and segment: {source_path}"
                )

            source_id = f"DEMAND-{environment}-CH{channel:02d}"
            source_stats = _audio_stats(audio)
            try:
                source_rel = source_path.resolve().relative_to(root).as_posix()
            except ValueError:
                source_rel = str(source_path.resolve())

            source_rows.append(
                {
                    "source_id": source_id,
                    "dataset": "DEMAND",
                    "environment_id": environment,
                    "environment_category": category,
                    "environment_description": description,
                    "channel_number": channel,
                    "channel_name": f"ch{channel:02d}",
                    "source_path": source_rel,
                    "sample_rate": sample_rate,
                    "channels": 1,
                    "samples": len(audio),
                    "duration_seconds": duration,
                    "source_rms": source_stats["rms"],
                    "source_rms_dbfs": source_stats["rms_dbfs"],
                    "source_peak": source_stats["peak"],
                    "source_dc_offset": source_stats["dc_offset"],
                    "source_clipped_fraction": source_stats["clipped_fraction"],
                    "channel_selection_note": (
                        "Central-array reference candidate; not an ear recording."
                        if channel == 6
                        else "Secondary central-array candidate; not an ear recording."
                        if channel == 11
                        else "Selected DEMAND array channel; not an ear recording."
                    ),
                    "licence_reference": "DEMAND dataset licence; see acquisition register",
                }
            )

            if segments_per_recording == 1:
                starts = np.array([(earliest_start + latest_start) / 2.0])
            else:
                starts = np.linspace(
                    earliest_start, latest_start, segments_per_recording
                )

            for segment_index, start_seconds in enumerate(starts, start=1):
                start_sample = int(round(float(start_seconds) * sample_rate))
                stop_sample = start_sample + sample_count
                segment = audio[start_sample:stop_sample]
                if len(segment) != sample_count:
                    raise RuntimeError(
                        f"Incorrect segment length extracted from {source_path}"
                    )
                if float(np.mean(segment.astype(np.float64) ** 2)) <= 1e-14:
                    raise ValueError(
                        f"Near-silent pilot segment: {source_path} at {start_seconds:.3f}s"
                    )

                segment_id = f"{source_id}-SEG{segment_index:02d}"
                output_path = (
                    audio_root / environment / f"ch{channel:02d}" / f"{segment_id}.wav"
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                # Preserve the source subtype; do not normalise the waveform.
                sf.write(output_path, segment, sample_rate, subtype=info.subtype)
                stats = _audio_stats(segment)
                try:
                    output_rel = output_path.resolve().relative_to(root).as_posix()
                except ValueError:
                    output_rel = str(output_path.resolve())

                segment_rows.append(
                    {
                        "segment_id": segment_id,
                        "source_id": source_id,
                        "dataset": "DEMAND",
                        "environment_id": environment,
                        "environment_category": category,
                        "channel_number": channel,
                        "channel_name": f"ch{channel:02d}",
                        "source_path": source_rel,
                        "segment_path": output_rel,
                        "sample_rate": sample_rate,
                        "start_sample": start_sample,
                        "start_seconds": start_sample / sample_rate,
                        "duration_seconds": segment_duration_seconds,
                        "samples": sample_count,
                        "rms": stats["rms"],
                        "rms_dbfs": stats["rms_dbfs"],
                        "peak": stats["peak"],
                        "dc_offset": stats["dc_offset"],
                        "clipped_fraction": stats["clipped_fraction"],
                        "normalisation_applied": False,
                        "snr_scaled": False,
                        "spatially_rendered": False,
                    }
                )

    if not source_rows:
        raise RuntimeError(
            "No DEMAND source recordings were added. Check environment/channel paths. "
            + "; ".join(missing)
        )

    geometry_rows = demand_microphone_geometry()
    _write_csv(manifest_root / "microphone_geometry.csv", geometry_rows)
    _write_csv(manifest_root / "noise_sources.csv", source_rows)
    _write_csv(manifest_root / "noise_segments.csv", segment_rows)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "DEMAND",
        "source_root": source_root.relative_to(root).as_posix(),
        "bank_root": bank_root.relative_to(root).as_posix()
        if bank_root.is_relative_to(root)
        else str(bank_root),
        "sample_rate": sample_rate,
        "segment_duration_seconds": segment_duration_seconds,
        "segments_per_recording": segments_per_recording,
        "edge_margin_seconds": edge_margin_seconds,
        "selected_environments": list(environments),
        "selected_channels": [int(ch) for ch in channels],
        "source_recordings_created": len(source_rows),
        "segments_created": len(segment_rows),
        "missing_sources": missing,
        "audio_policy": "No normalisation, no SNR scaling, no spatial rendering.",
        "channel_policy": "DEMAND microphone channels remain independent mono sources.",
        "source_audio_modified": False,
    }
    bank_root.mkdir(parents=True, exist_ok=True)
    (bank_root / "build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    return summary
