"""Tests for AURA's reference-based speech metrics."""

import numpy as np
import pytest

from src.evaluation.speech_metrics import (
    SAMPLE_RATE,
    evaluate_speech_pair,
)


def make_test_speech(
    duration: float = 3.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Create a deterministic, voiced speech-like test waveform."""

    rng = np.random.default_rng(20261223)
    t = np.arange(int(duration * sample_rate)) / sample_rate

    f0 = 125.0 + 12.0 * np.sin(2 * np.pi * 0.6 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate

    signal = np.zeros_like(t)

    for harmonic in range(1, 9):
        signal += (
            np.sin(harmonic * phase)
            * np.exp(-0.38 * (harmonic - 1))
        )

    envelope = 0.25 + 0.75 * np.abs(
        np.sin(2 * np.pi * 2.1 * t)
    ) ** 1.5

    signal *= envelope
    signal += 0.015 * rng.standard_normal(t.size)

    signal /= np.max(np.abs(signal))

    return (0.8 * signal).astype(np.float64)


def make_noisy_speech(
    reference: np.ndarray,
    snr_db: float = 25.0,
) -> np.ndarray:
    """Add reproducible white noise at a specified SNR."""

    rng = np.random.default_rng(20261224)
    noise = rng.standard_normal(reference.size)

    signal_rms = np.sqrt(np.mean(reference**2))
    noise_rms = np.sqrt(np.mean(noise**2))
    target_noise_rms = signal_rms / (10 ** (snr_db / 20))

    degraded = reference + noise * (target_noise_rms / noise_rms)

    return degraded.astype(np.float64)


def test_rejects_wrong_sample_rate():
    speech = make_test_speech()

    with pytest.raises(ValueError, match="16000 Hz"):
        evaluate_speech_pair(speech, speech, sample_rate=48_000)


def test_rejects_stereo_input():
    speech = make_test_speech()
    stereo = np.column_stack((speech, speech))

    with pytest.raises(ValueError, match="mono"):
        evaluate_speech_pair(stereo, speech)


def test_rejects_mismatched_lengths():
    reference = make_test_speech()
    processed = reference[:-100]

    with pytest.raises(ValueError, match="identical lengths"):
        evaluate_speech_pair(reference, processed)


def test_rejects_non_finite_samples():
    reference = make_test_speech()
    processed = reference.copy()
    processed[100] = np.nan

    with pytest.raises(ValueError, match="NaN or infinite"):
        evaluate_speech_pair(reference, processed)


def test_rejects_silent_reference():
    reference = np.zeros(SAMPLE_RATE * 3)
    processed = make_test_speech()

    with pytest.raises(ValueError, match="silent"):
        evaluate_speech_pair(reference, processed)


def test_rejects_out_of_range_audio():
    reference = make_test_speech()
    processed = reference * 2.0

    with pytest.raises(ValueError, match="normalised"):
        evaluate_speech_pair(reference, processed)


def test_rejects_too_short_audio():
    reference = make_test_speech(duration=0.5)

    with pytest.raises(ValueError, match="at least 1.0 seconds"):
        evaluate_speech_pair(reference, reference)


def test_all_six_metrics_run_on_speech_pair():
    """Integration smoke test using the installed metric packages."""

    reference = make_test_speech()
    processed = make_noisy_speech(reference, snr_db=25.0)

    scores = evaluate_speech_pair(reference, processed)
    result = scores.to_dict()

    assert set(result) == {
        "stoi",
        "estoi",
        "visqol_moslqo",
        "visqol_vnsim",
        "visqol_exponential_moslqo",
        "pesq_moslqo",
    }

    assert all(np.isfinite(value) for value in result.values())

    assert 0.0 <= scores.stoi <= 1.0
    assert 0.0 <= scores.estoi <= 1.0
    assert 1.0 <= scores.visqol_moslqo <= 5.0
    assert 0.0 <= scores.visqol_vnsim <= 1.0
    assert 1.0 <= scores.visqol_exponential_moslqo <= 5.0
    assert 1.0 <= scores.pesq_moslqo <= 4.5


def test_identical_speech_gives_high_stoi():
    """Identity check for STOI and ESTOI."""

    reference = make_test_speech()
    scores = evaluate_speech_pair(reference, reference.copy())

    assert scores.stoi > 0.95
    assert scores.estoi > 0.95
    assert scores.visqol_vnsim > 0.95
