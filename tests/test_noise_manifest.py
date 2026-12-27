from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.noise.manifest import scan_audio_sources, write_manifest


def test_demand_inventory_records_mono_array_channels_as_distinct_sources(tmp_path: Path):
    root = tmp_path / "DEMAND" / "raw" / "DKITCHEN"
    root.mkdir(parents=True)
    signal = np.zeros(1600, dtype=np.float32)
    sf.write(root / "ch01.wav", signal, 16000)
    sf.write(root / "ch02.wav", signal, 16000)

    rows = scan_audio_sources(
        tmp_path / "DEMAND",
        dataset="DEMAND",
        licence_id="CC-BY-SA-3.0-PROVISIONAL",
    )

    assert len(rows) == 2
    assert {row["environment"] for row in rows} == {"DKITCHEN"}
    assert {row["category"] for row in rows} == {"domestic"}
    assert {row["audio_semantics"] for row in rows} == {"single_microphone_array_channel"}
    assert len({row["array_group_id"] for row in rows}) == 1


def test_wham_stereo_is_labelled_as_recorded_binaural(tmp_path: Path):
    root = tmp_path / "WHAM" / "tr"
    root.mkdir(parents=True)
    signal = np.zeros((1600, 2), dtype=np.float32)
    sf.write(root / "noise_001.wav", signal, 16000)

    rows = scan_audio_sources(
        tmp_path / "WHAM",
        dataset="WHAM",
        licence_id="CC-BY-NC-4.0",
    )

    assert len(rows) == 1
    assert rows[0]["audio_semantics"] == "recorded_binaural_stereo"
    assert rows[0]["split"] == "train"
    assert rows[0]["channel_count"] == 2


def test_manifest_writer_creates_header_and_rows(tmp_path: Path):
    source = tmp_path / "file.wav"
    sf.write(source, np.zeros(100, dtype=np.float32), 16000)
    rows = scan_audio_sources(
        tmp_path,
        dataset="MUSAN",
        licence_id="CC-BY-4.0",
        category="noise",
    )
    out = tmp_path / "manifest.csv"
    count = write_manifest(rows, out)

    assert count == 1
    text = out.read_text(encoding="utf-8")
    assert "source_id" in text.splitlines()[0]
    assert "MUSAN:file.wav" in text
