"""Create source inventories for external noise recordings."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import Iterable

import soundfile as sf

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".aiff", ".aif"}

DEMAND_ENVIRONMENTS = {
    "DKITCHEN": ("domestic", "Kitchen during food preparation"),
    "DLIVING": ("domestic", "Living room"),
    "DWASHING": ("domestic", "Washroom with washing machine"),
    "OHALLWAY": ("office", "Office building hallway"),
    "OMEETING": ("office", "Meeting room"),
    "OOFFICE": ("office", "Small office"),
    "PCAFETER": ("public", "Busy office cafeteria"),
    "PRESTO": ("public", "University restaurant"),
    "PSTATION": ("public_transport", "Busy subway station"),
    "TBUS": ("transport", "Public transit bus"),
    "TCAR": ("transport", "Private passenger vehicle"),
    "TMETRO": ("transport", "Metro train"),
    "STRAFFIC": ("street", "Busy traffic intersection"),
    "SPSQUARE": ("street", "Public town square"),
    "SCAFE": ("street", "Outdoor cafe terrace"),
    "NFIELD": ("nature_activity", "Sports field with nearby activity"),
    "NRIVER": ("nature", "Running water / creek"),
    "NPARK": ("nature", "City park"),
}

MANIFEST_FIELDS = [
    "dataset", "source_id", "relative_path", "category", "environment",
    "audio_semantics", "channel_count", "sample_rate", "duration_seconds",
    "subtype", "split", "licence_id", "source_url", "attribution",
    "file_size_bytes", "sha256", "array_group_id", "notes",
]


def _demand_environment(path: Path) -> tuple[str, str, str] | None:
    text = "_".join(path.parts).upper()
    for code, (category, description) in DEMAND_ENVIRONMENTS.items():
        if code in text:
            return code, category, description
    return None


def _audio_semantics(dataset: str, channels: int) -> str:
    name = dataset.upper()
    if name == "WHAM" and channels == 2:
        return "recorded_binaural_stereo"
    if name == "DEMAND":
        return "single_microphone_array_channel"
    if channels == 1:
        return "mono_recording"
    if channels == 2:
        return "stereo_semantics_unverified"
    return "multichannel_semantics_unverified"


def _array_group_id(relative_path: Path) -> str:
    stem = relative_path.stem
    stem = re.sub(r"(?i)([_-]?(?:ch|mic|channel)?[_-]?\d{1,2})$", "", stem)
    return str(relative_path.parent / stem).replace("\\", "/")


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def scan_audio_sources(
    root: str | Path,
    *,
    dataset: str,
    licence_id: str,
    source_url: str = "",
    attribution: str = "",
    split: str = "",
    category: str = "",
    hash_files: bool = False,
) -> list[dict[str, str | int | float]]:
    """Inventory audio files without loading their waveform data.

    For DEMAND, each released single-channel WAV is inventoried separately.
    The common environment name is used as a provisional array group. Exact
    microphone ordering/geometry must be established from DEMAND.pdf before
    treating those channels as a calibrated array.
    """
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(base)

    rows: list[dict[str, str | int | float]] = []
    paths = sorted(
        p for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
    )

    for path in paths:
        info = sf.info(str(path))
        relative = path.relative_to(base)
        demand = _demand_environment(relative) if dataset.upper() == "DEMAND" else None
        environment = demand[0] if demand else ""
        inferred_category = demand[1] if demand else category
        subtype = demand[2] if demand else ""
        rel_text = relative.as_posix()
        split_value = split
        if not split_value and dataset.upper() == "WHAM":
            first = relative.parts[0].lower() if relative.parts else ""
            if first in {"tr", "cv", "tt"}:
                split_value = {"tr": "train", "cv": "validation", "tt": "test"}[first]

        group_id = _array_group_id(relative) if dataset.upper() == "DEMAND" else ""
        rows.append({
            "dataset": dataset,
            "source_id": f"{dataset}:{rel_text}",
            "relative_path": rel_text,
            "category": inferred_category,
            "environment": environment,
            "audio_semantics": _audio_semantics(dataset, int(info.channels)),
            "channel_count": int(info.channels),
            "sample_rate": int(info.samplerate),
            "duration_seconds": round(float(info.duration), 6),
            "subtype": str(info.subtype),
            "split": split_value,
            "licence_id": licence_id,
            "source_url": source_url,
            "attribution": attribution,
            "file_size_bytes": int(path.stat().st_size),
            "sha256": _sha256(path) if hash_files else "",
            "array_group_id": group_id,
            "notes": "",
        })
    return rows


def write_manifest(rows: Iterable[dict], output_path: str | Path) -> int:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    materialised = list(rows)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialised)
    return len(materialised)
