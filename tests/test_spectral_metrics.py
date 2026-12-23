import numpy as np
import pytest

from src.evaluation.spectral_metrics import calculate_spectral_metrics


SAMPLE_RATE = 16000
DURATION = 1.0


def make_binaural_tone(left_frequency=1000, right_frequency=1000):
    samples = int(SAMPLE_RATE * DURATION)
    time = np.arange(samples) / SAMPLE_RATE

    return np.array([
        np.sin(2 * np.pi * left_frequency * time),
        np.sin(2 * np.pi * right_frequency * time),
    ])


def test_identical_signals_have_zero_spectral_distortion():
    reference = make_binaural_tone()

    result = calculate_spectral_metrics(reference, reference.copy())

    for channel in ("left", "right", "mean"):
        assert result[channel]["spectral_convergence"] == pytest.approx(0.0)
        assert result[channel]["log_spectral_distance_db"] == pytest.approx(0.0)
        assert result[channel]["magnitude_mae"] == pytest.approx(0.0)


def test_identical_signals_have_zero_band_energy_difference():
    reference = make_binaural_tone()

    result = calculate_spectral_metrics(reference, reference.copy())

    assert result["left"]["band_energy_difference_db"]["500_2000_hz"] == pytest.approx(0.0)
    assert result["right"]["band_energy_difference_db"]["500_2000_hz"] == pytest.approx(0.0)


def test_gain_change_is_detected():
    reference = make_binaural_tone()
    processed = 2.0 * reference

    result = calculate_spectral_metrics(reference, processed)

    assert result["mean"]["spectral_convergence"] > 0
    assert result["mean"]["log_spectral_distance_db"] > 0
    assert result["mean"]["magnitude_mae"] > 0
    assert result["mean"]["band_energy_difference_db"]["500_2000_hz"] == pytest.approx(
        6.0206, abs=0.01
    )


def test_frequency_change_is_detected():
    reference = make_binaural_tone(1000, 1000)
    processed = make_binaural_tone(3000, 3000)

    result = calculate_spectral_metrics(reference, processed)

    assert result["mean"]["spectral_convergence"] > 0
    assert result["mean"]["log_spectral_distance_db"] > 0

    assert result["mean"]["reference_spectral_centroid_hz"] != pytest.approx(
        result["mean"]["processed_spectral_centroid_hz"]
    )


def test_left_and_right_channels_are_evaluated_independently():
    reference = make_binaural_tone(1000, 3000)
    processed = make_binaural_tone(1000, 4000)

    result = calculate_spectral_metrics(reference, processed)

    assert result["left"]["spectral_convergence"] == pytest.approx(0.0)
    assert result["right"]["spectral_convergence"] > 0


def test_silent_signals_are_handled():
    reference = np.zeros((2, SAMPLE_RATE))
    processed = np.zeros_like(reference)

    result = calculate_spectral_metrics(reference, processed)

    for channel in ("left", "right", "mean"):
        assert result[channel]["spectral_convergence"] is None
        assert result[channel]["log_spectral_distance_db"] == pytest.approx(0.0)
        assert result[channel]["magnitude_mae"] == pytest.approx(0.0)
        assert result[channel]["reference_spectral_centroid_hz"] is None
        assert result[channel]["processed_spectral_centroid_hz"] is None
        assert result[channel]["reference_spectral_rolloff_hz"] is None
        assert result[channel]["processed_spectral_rolloff_hz"] is None


def test_silent_reference_is_handled():
    reference = np.zeros((2, SAMPLE_RATE))
    processed = make_binaural_tone()

    result = calculate_spectral_metrics(reference, processed)

    assert result["left"]["spectral_convergence"] is None
    assert result["left"]["magnitude_mae"] > 0
    assert np.isfinite(result["left"]["log_spectral_distance_db"])


def test_mismatched_shapes_are_rejected():
    reference = np.ones((2, 1000))
    processed = np.ones((2, 500))

    with pytest.raises(ValueError, match="matching shapes"):
        calculate_spectral_metrics(reference, processed)


def test_invalid_dimensions_are_rejected():
    reference = np.ones((1000,))
    processed = np.ones((1000,))

    with pytest.raises(ValueError, match="shape"):
        calculate_spectral_metrics(reference, processed)


def test_non_finite_values_are_rejected():
    reference = make_binaural_tone()
    processed = reference.copy()
    processed[0, 10] = np.nan

    with pytest.raises(ValueError, match="finite"):
        calculate_spectral_metrics(reference, processed)


def test_invalid_sample_rate_is_rejected():
    reference = make_binaural_tone()

    with pytest.raises(ValueError, match="16000"):
        calculate_spectral_metrics(reference, reference, sample_rate=44100)


def test_empty_audio_is_rejected():
    reference = np.empty((2, 0))

    with pytest.raises(ValueError, match="empty"):
        calculate_spectral_metrics(reference, reference)
