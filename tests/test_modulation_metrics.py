import numpy as np
import pytest

from src.evaluation.modulation_metrics import calculate_modulation_metrics


SAMPLE_RATE = 16000


def make_modulated_signal(
    duration=4.0,
    modulation_hz=4.0,
    modulation_depth=0.8,
    amplitude=0.5,
):
    time = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE

    envelope = 1.0 + modulation_depth * np.sin(
        2 * np.pi * modulation_hz * time
    )

    carrier = np.sin(2 * np.pi * 1000 * time)

    return amplitude * envelope * carrier


def test_identical_signals_have_high_correlation_and_low_distance():
    signal = make_modulated_signal()

    result = calculate_modulation_metrics(signal, signal)

    assert result["modulation_spectrum_correlation"] == pytest.approx(
        1.0,
        abs=1e-6,
    )
    assert result["modulation_spectrum_distance_db"] == pytest.approx(
        0.0,
        abs=1e-6,
    )


def test_amplitude_scaling_preserves_spectrum_correlation():
    reference = make_modulated_signal()
    processed = 0.5 * reference

    result = calculate_modulation_metrics(reference, processed)

    assert result["modulation_spectrum_correlation"] == pytest.approx(
        1.0,
        abs=1e-5,
    )
    assert result["modulation_spectrum_distance_db"] > 0


def test_changed_modulation_rate_changes_spectrum():
    reference = make_modulated_signal(modulation_hz=4.0)
    processed = make_modulated_signal(modulation_hz=8.0)

    result = calculate_modulation_metrics(reference, processed)

    assert result["modulation_spectrum_correlation"] < 0.9
    assert result["modulation_spectrum_distance_db"] > 0


def test_binaural_signals_return_channel_and_mean_metrics():
    left = make_modulated_signal(modulation_hz=4.0)
    right = make_modulated_signal(modulation_hz=6.0)

    reference = np.stack([left, right])
    processed = reference.copy()

    result = calculate_modulation_metrics(reference, processed)

    assert result["channel_count"] == 2
    assert len(
        result["modulation_spectrum_correlation_per_channel"]
    ) == 2
    assert len(
        result["modulation_spectrum_distance_db_per_channel"]
    ) == 2
    assert result["modulation_spectrum_correlation"] == pytest.approx(1.0)


def test_silent_processed_signal_returns_undefined_correlation():
    reference = make_modulated_signal()
    processed = np.zeros_like(reference)

    result = calculate_modulation_metrics(reference, processed)

    assert result["modulation_spectrum_correlation"] is None
    assert result["modulation_spectrum_distance_db"] > 0


def test_short_signal_raises_value_error():
    reference = make_modulated_signal(duration=1.0)

    with pytest.raises(ValueError, match="too short"):
        calculate_modulation_metrics(reference, reference)


def test_mismatched_shapes_raise_value_error():
    reference = make_modulated_signal()
    processed = reference[:-100]

    with pytest.raises(ValueError, match="matching shapes"):
        calculate_modulation_metrics(reference, processed)


def test_non_finite_values_raise_value_error():
    reference = make_modulated_signal()
    processed = reference.copy()
    processed[100] = np.nan

    with pytest.raises(ValueError, match="finite"):
        calculate_modulation_metrics(reference, processed)


def test_invalid_frequency_range_raises_value_error():
    reference = make_modulated_signal()

    with pytest.raises(ValueError, match="exceed minimum"):
        calculate_modulation_metrics(
            reference,
            reference,
            min_modulation_hz=10.0,
            max_modulation_hz=5.0,
        )


def test_invalid_sample_rate_raises_value_error():
    reference = make_modulated_signal()

    with pytest.raises(ValueError, match="positive"):
        calculate_modulation_metrics(
            reference,
            reference,
            sample_rate=0,
        )
