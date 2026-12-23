import numpy as np
import pytest

from src.features.voicing import detect_voiced_regions


SAMPLE_RATE = 16000


def make_tone(frequency=150, duration=2.0):
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE
    return 0.2 * np.sin(2 * np.pi * frequency * t)


def test_detects_continuous_voiced_signal():
    result = detect_voiced_regions(make_tone())

    assert result["voiced_frame_count"] > 0
    assert len(result["regions"]) >= 1
    assert np.median(result["f0_hz"][result["voiced_mask"]]) == pytest.approx(
        150, abs=5
    )


def test_silence_has_no_voiced_frames():
    result = detect_voiced_regions(np.zeros(SAMPLE_RATE * 2))

    assert result["voiced_frame_count"] == 0
    assert result["regions"] == []


def test_detects_separate_voiced_regions():
    tone = make_tone()
    silence = np.zeros(SAMPLE_RATE // 2)

    signal = np.concatenate([tone, silence, tone])
    result = detect_voiced_regions(signal)

    assert len(result["regions"]) >= 2


def test_rejects_signal_outside_f0_range():
    signal = make_tone(frequency=800)

    result = detect_voiced_regions(signal, fmin=60, fmax=400)

    assert result["voiced_frame_count"] == 0


def test_voiced_mask_matches_f0_length():
    result = detect_voiced_regions(make_tone())

    assert len(result["voiced_mask"]) == len(result["f0_hz"])
    assert len(result["periodicity"]) == len(result["f0_hz"])


def test_invalid_audio_dimensions_raise_error():
    with pytest.raises(ValueError, match="mono"):
        detect_voiced_regions(np.zeros((2, SAMPLE_RATE)))


def test_empty_audio_raises_error():
    with pytest.raises(ValueError, match="empty"):
        detect_voiced_regions(np.array([]))


def test_non_finite_audio_raises_error():
    signal = make_tone()
    signal[100] = np.nan

    with pytest.raises(ValueError, match="finite"):
        detect_voiced_regions(signal)
