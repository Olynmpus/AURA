import numpy as np
import pytest

from src.evaluation.temporal_metrics import calculate_temporal_metrics


def make_signal(duration=1.0, sample_rate=16000):
    t = np.arange(int(duration * sample_rate)) / sample_rate
    envelope = 0.5 + 0.4 * np.sin(2 * np.pi * 2 * t)
    return envelope * np.sin(2 * np.pi * 440 * t)


def test_identical_signals():
    signal = make_signal()

    result = calculate_temporal_metrics(signal, signal)

    assert result["envelope_correlation"] == pytest.approx(1.0)
    assert result["envelope_nrmse"] == pytest.approx(0.0)


def test_amplitude_scaling_preserves_envelope_correlation():
    reference = make_signal()
    processed = reference * 0.5

    result = calculate_temporal_metrics(reference, processed)

    assert result["envelope_correlation"] == pytest.approx(1.0)
    assert result["envelope_nrmse"] > 0


def test_temporal_envelope_change_is_detected():
    reference = make_signal()

    t = np.arange(len(reference)) / 16000
    altered_envelope = 0.5 + 0.4 * np.sin(2 * np.pi * 5 * t)
    processed = altered_envelope * np.sin(2 * np.pi * 440 * t)

    result = calculate_temporal_metrics(reference, processed)

    assert result["envelope_correlation"] < 0.9
    assert result["envelope_nrmse"] > 0.1


def test_binaural_signals():
    signal = make_signal()
    reference = np.stack([signal, signal])
    processed = np.stack([signal, signal * 0.8])

    result = calculate_temporal_metrics(reference, processed)

    assert result["channel_count"] == 2
    assert len(result["envelope_correlation_per_channel"]) == 2
    assert len(result["envelope_nrmse_per_channel"]) == 2
    assert result["envelope_correlation_per_channel"][0] == pytest.approx(1.0)


def test_constant_envelope_returns_none_correlation():
    reference = np.ones(16000)
    processed = np.ones(16000) * 0.5

    result = calculate_temporal_metrics(reference, processed)

    assert result["envelope_correlation"] is None
    assert result["envelope_nrmse"] == pytest.approx(0.5)


def test_short_signal_is_supported():
    reference = np.ones(100)
    processed = reference.copy()

    result = calculate_temporal_metrics(reference, processed)

    assert result["envelope_nrmse"] == pytest.approx(0.0)


def test_mismatched_shapes_raise_error():
    with pytest.raises(ValueError):
        calculate_temporal_metrics(
            np.ones(16000),
            np.ones(8000),
        )


def test_non_finite_signal_raises_error():
    reference = np.ones(16000)
    processed = reference.copy()
    processed[100] = np.nan

    with pytest.raises(ValueError):
        calculate_temporal_metrics(reference, processed)


def test_invalid_sample_rate_raises_error():
    signal = make_signal()

    with pytest.raises(ValueError):
        calculate_temporal_metrics(signal, signal, sample_rate=0)


def test_invalid_window_raises_error():
    signal = make_signal()

    with pytest.raises(ValueError):
        calculate_temporal_metrics(signal, signal, window_ms=0)
