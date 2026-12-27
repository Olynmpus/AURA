from pathlib import Path

import numpy as np
import soundfile as sf
import pytest

from src.audio.noise.audio_io import extract_segment, load_audio


def test_load_audio_preserves_stereo_channel_order(tmp_path: Path):
    path = tmp_path / "stereo.wav"
    left = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    right = np.linspace(0.4, -0.4, 1600, dtype=np.float32)
    sf.write(path, np.column_stack([left, right]), 16000, subtype="FLOAT")

    result = load_audio(path)

    assert result.audio.shape == (2, 1600)
    np.testing.assert_allclose(result.audio[0], left, atol=1e-6)
    np.testing.assert_allclose(result.audio[1], right, atol=1e-6)
    assert result.original_channels == 2
    assert result.channel_policy == "preserve"


def test_mono_downmix_requires_explicit_policy(tmp_path: Path):
    path = tmp_path / "stereo.wav"
    signal = np.array([[0.2, -0.2], [0.6, 0.2], [0.0, 0.4]], dtype=np.float32)
    sf.write(path, signal, 16000, subtype="FLOAT")

    result = load_audio(path, channel_policy="mono_average")
    assert result.audio.shape == (1, 3)
    np.testing.assert_allclose(result.audio[0], signal.mean(axis=1), atol=1e-6)


def test_select_channel(tmp_path: Path):
    path = tmp_path / "three.wav"
    signal = np.column_stack([
        np.ones(100, dtype=np.float32) * 0.1,
        np.ones(100, dtype=np.float32) * 0.2,
        np.ones(100, dtype=np.float32) * 0.3,
    ])
    sf.write(path, signal, 16000, subtype="FLOAT")

    result = load_audio(path, channel_policy="select", channel_index=2)
    assert result.audio.shape == (1, 100)
    np.testing.assert_allclose(result.audio, 0.3, atol=1e-6)


def test_resampling_preserves_channel_count(tmp_path: Path):
    path = tmp_path / "stereo_48k.wav"
    signal = np.zeros((4800, 2), dtype=np.float32)
    sf.write(path, signal, 48000, subtype="FLOAT")

    result = load_audio(path, target_sample_rate=16000)
    assert result.audio.shape == (2, 1600)
    assert result.sample_rate == 16000
    assert result.original_sample_rate == 48000


def test_extract_segment_is_deterministic_and_reports_offset():
    audio = np.vstack([np.arange(1000), np.arange(1000) * -1]).astype(np.float32)
    a, offset_a, padded_a = extract_segment(audio, 100, 2.0, seed=17)
    b, offset_b, padded_b = extract_segment(audio, 100, 2.0, seed=17)

    np.testing.assert_array_equal(a, b)
    assert offset_a == offset_b
    assert a.shape == (2, 200)
    assert not padded_a and not padded_b


def test_extract_segment_rejects_short_audio_unless_padding_is_explicit():
    audio = np.ones((1, 50), dtype=np.float32)
    with pytest.raises(ValueError, match="too short"):
        extract_segment(audio, 100, 1.0)

    segment, offset, padded = extract_segment(audio, 100, 1.0, pad_if_short=True)
    assert segment.shape == (1, 100)
    assert np.all(segment[:, 50:] == 0)
    assert offset == 0.0
    assert padded


def test_extract_segment_rejects_out_of_range_start():
    audio = np.ones((1, 500), dtype=np.float32)
    with pytest.raises(ValueError, match="insufficient audio"):
        extract_segment(audio, 100, 2.0, start_seconds=4.0)
