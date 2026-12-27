from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import pytest

from src.audio.noise.demand_bank import (
    build_demand_noise_bank,
    demand_microphone_geometry,
)


def _make_source(path: Path, *, sample_rate: int = 16000, duration: float = 12.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sample_rate * duration), dtype=np.float32) / sample_rate
    x = (0.12 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 1300 * t))
    sf.write(path, x, sample_rate, subtype="PCM_16")
    return x


def test_geometry_has_all_channels_and_central_candidates():
    rows = demand_microphone_geometry()
    assert len(rows) == 16
    by_channel = {row["channel_number"]: row for row in rows}
    assert by_channel[6]["selection_role"] == "reference_candidate"
    assert by_channel[11]["selection_role"] == "secondary_candidate"
    assert by_channel[6]["distance_from_array_centre_mm"] == pytest.approx(25.0)
    assert by_channel[11]["distance_from_array_centre_mm"] == pytest.approx(25.0)


def test_builds_deterministic_segments_without_normalising(tmp_path):
    root = tmp_path
    source_root = root / "data/external/DEMAND/raw/DKITCHEN"
    _make_source(source_root / "ch06.wav")
    _make_source(source_root / "ch11.wav")
    original, _ = sf.read(source_root / "ch06.wav", dtype="float32")

    summary = build_demand_noise_bank(
        root,
        environments=("DKITCHEN",),
        channels=(6, 11),
        segment_duration_seconds=4.0,
        segments_per_recording=3,
        edge_margin_seconds=1.0,
    )

    bank = root / "data/processed/day06/noise_bank"
    sources = pd.read_csv(bank / "manifests/noise_sources.csv")
    segments = pd.read_csv(bank / "manifests/noise_segments.csv")
    geometry = pd.read_csv(bank / "manifests/microphone_geometry.csv")

    assert summary["source_recordings_created"] == 2
    assert summary["segments_created"] == 6
    assert len(sources) == 2
    assert len(segments) == 6
    assert len(geometry) == 16
    assert set(segments["channel_number"]) == {6, 11}
    assert not segments["normalisation_applied"].any()
    assert not segments["snr_scaled"].any()
    assert not segments["spatially_rendered"].any()

    first = segments.iloc[0]
    output_path = root / first["segment_path"]
    extracted, fs = sf.read(output_path, dtype="float32")
    expected_start = int(first["start_sample"])
    expected = original[expected_start:expected_start + int(4 * fs)]
    assert fs == 16000
    assert len(extracted) == len(expected)
    assert np.max(np.abs(extracted - expected)) < 1e-7


def test_rejects_existing_bank_without_overwrite(tmp_path):
    source_root = tmp_path / "data/external/DEMAND/raw/DKITCHEN"
    _make_source(source_root / "ch06.wav")
    bank = tmp_path / "data/processed/day06/noise_bank"
    bank.mkdir(parents=True)
    (bank / "keep.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        build_demand_noise_bank(
            tmp_path,
            environments=("DKITCHEN",),
            channels=(6,),
            segments_per_recording=1,
            edge_margin_seconds=1.0,
        )
    assert (bank / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_missing_channel_is_reported_and_other_channel_builds(tmp_path):
    source_root = tmp_path / "data/external/DEMAND/raw/DKITCHEN"
    _make_source(source_root / "ch06.wav")

    summary = build_demand_noise_bank(
        tmp_path,
        environments=("DKITCHEN",),
        channels=(6, 11),
        segments_per_recording=1,
        edge_margin_seconds=1.0,
    )
    assert summary["source_recordings_created"] == 1
    assert summary["segments_created"] == 1
    assert len(summary["missing_sources"]) == 1


def test_rejects_wrong_sample_rate(tmp_path):
    source_root = tmp_path / "data/external/DEMAND/raw/DKITCHEN"
    _make_source(source_root / "ch06.wav", sample_rate=8000)

    with pytest.raises(ValueError, match="Unexpected sample rate"):
        build_demand_noise_bank(
            tmp_path,
            environments=("DKITCHEN",),
            channels=(6,),
            segments_per_recording=1,
            edge_margin_seconds=1.0,
        )
