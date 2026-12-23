import numpy as np
import pytest

from src.features.modulation_features import extract_modulation_features


SAMPLE_RATE = 16000


def make_signal(
    duration=4.0,
    modulation_hz=4.0,
    modulation_depth=0.8,
):
    time = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
    envelope = 1 + modulation_depth * np.sin(
        2 * np.pi * modulation_hz * time
    )
    carrier = np.sin(2 * np.pi * 1000 * time)
    return envelope * carrier


def test_extracts_expected_modulation_features():
    signal = make_signal()

    result = extract_modulation_features(signal)

    assert result["modulation_depth"] > 0
    assert 0 < result["modulation_index"] < 1
    assert result["dominant_modulation_rate_hz"] == pytest.approx(
        4.0, abs=0.5
    )
    assert result["modulation_bandwidth_hz"] >= 0
    assert result["envelope_variability"] > 0


def test_unmodulated_signal_has_low_modulation_index():
    time = np.arange(4 * SAMPLE_RATE) / SAMPLE_RATE
    signal = np.sin(2 * np.pi * 1000 * time)

    result = extract_modulation_features(signal)

    assert result["modulation_index"] < 0.05


def test_amplitude_scaling_preserves_modulation_index():
    signal = make_signal()

    original = extract_modulation_features(signal)
    scaled = extract_modulation_features(0.5 * signal)

    assert scaled["modulation_index"] == pytest.approx(
        original["modulation_index"], rel=0.05
    )


def test_different_modulation_rates_are_detected():
    signal = make_signal(modulation_hz=8.0)

    result = extract_modulation_features(signal)

    assert result["dominant_modulation_rate_hz"] == pytest.approx(
        8.0, abs=0.5
    )


def test_binaural_audio_returns_channel_features():
    left = make_signal(modulation_hz=4.0)
    right = make_signal(modulation_hz=8.0)

    result = extract_modulation_features(np.stack([left, right]))

    assert result["channel_count"] == 2
    assert len(result["modulation_index_per_channel"]) == 2
    assert result["modulation_index_per_channel"][0] == pytest.approx(
        result["modulation_index_per_channel"][1], rel=0.05
    )
    assert result["dominant_modulation_rate_hz_per_channel"][0] == pytest.approx(
        4.0, abs=0.5
    )
    assert result["dominant_modulation_rate_hz_per_channel"][1] == pytest.approx(
        8.0, abs=0.5
    )


def test_silence_returns_undefined_features():
    result = extract_modulation_features(np.zeros(SAMPLE_RATE * 4))

    assert result["modulation_index"] is None
    assert result["dominant_modulation_rate_hz"] is None


def test_non_finite_audio_raises_error():
    signal = make_signal()
    signal[100] = np.nan

    with pytest.raises(ValueError, match="finite"):
        extract_modulation_features(signal)


def test_empty_audio_raises_error():
    with pytest.raises(ValueError, match="empty"):
        extract_modulation_features(np.array([]))


def test_invalid_frequency_range_raises_error():
    signal = make_signal()

    with pytest.raises(ValueError, match="exceed minimum"):
        extract_modulation_features(
            signal,
            min_modulation_hz=10,
            max_modulation_hz=5,
        )


def test_invalid_sample_rate_raises_error():
    signal = make_signal()

    with pytest.raises(ValueError, match="positive"):
        extract_modulation_features(signal, sample_rate=0)
