
import numpy as np
import pytest

from src.evaluation.signal_quality import calculate_signal_quality


def test_identical_signals_have_zero_reconstruction_error():
    reference = np.sin(np.linspace(0, 10, 1000))

    result = calculate_signal_quality(reference, reference.copy())

    assert result["rmse"] == pytest.approx(0.0)
    assert result["mae"] == pytest.approx(0.0)
    assert result["level_difference_db"] == pytest.approx(0.0)
    assert result["error_snr_db"] == float("inf")
    assert result["si_sdr_db"] == float("inf")


def test_gain_change_is_detected():
    reference = np.sin(np.linspace(0, 10, 1000))
    processed = 2.0 * reference

    result = calculate_signal_quality(reference, processed)

    assert result["level_difference_db"] == pytest.approx(6.0206, abs=0.001)
    assert result["rmse"] > 0
    assert result["si_sdr_db"] == float("inf")


def test_si_sdr_is_scale_invariant():
    rng = np.random.default_rng(42)
    reference = rng.normal(size=2000)
    noise = rng.normal(scale=0.1, size=2000)

    estimate_a = reference + noise
    estimate_b = 3.0 * estimate_a

    result_a = calculate_signal_quality(reference, estimate_a)
    result_b = calculate_signal_quality(reference, estimate_b)

    assert result_a["si_sdr_db"] == pytest.approx(
        result_b["si_sdr_db"], abs=1e-10
    )


def test_binaural_signals_return_two_channel_scores():
    reference = np.array([
        np.sin(np.linspace(0, 10, 1000)),
        np.cos(np.linspace(0, 10, 1000)),
    ])

    processed = reference * 0.9

    result = calculate_signal_quality(reference, processed)

    assert result["channel_count"] == 2
    assert len(result["si_sdr_per_channel_db"]) == 2
    assert result["si_sdr_db"] == pytest.approx(float("inf"))


def test_silent_processed_signal_is_handled():
    reference = np.sin(np.linspace(0, 10, 1000))
    processed = np.zeros_like(reference)

    result = calculate_signal_quality(reference, processed)

    assert result["processed_rms"] == 0.0
    assert result["level_difference_db"] == float("-inf")
    assert result["si_sdr_db"] == float("-inf")


def test_mismatched_shapes_are_rejected():
    reference = np.ones(1000)
    processed = np.ones(500)

    with pytest.raises(ValueError, match="matching shapes"):
        calculate_signal_quality(reference, processed)


def test_invalid_dimensions_are_rejected():
    reference = np.ones((2, 3, 4))
    processed = np.ones((2, 3, 4))

    with pytest.raises(ValueError, match="shape"):
        calculate_signal_quality(reference, processed)


def test_non_finite_values_are_rejected():
    reference = np.ones(1000)
    processed = np.ones(1000)
    processed[10] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        calculate_signal_quality(reference, processed)


def test_silent_reference_is_rejected():
    reference = np.zeros(1000)
    processed = np.ones(1000)

    with pytest.raises(ValueError, match="non-zero energy"):
        calculate_signal_quality(reference, processed)


def test_silent_reference_channel_returns_none_si_sdr():
    reference = np.array([
        np.zeros(1000),
        np.sin(np.linspace(0, 10, 1000)),
    ])

    processed = np.array([
        np.zeros(1000),
        np.sin(np.linspace(0, 10, 1000)),
    ])

    result = calculate_signal_quality(reference, processed)

    assert result["si_sdr_per_channel_db"][0] is None
    assert result["si_sdr_per_channel_db"][1] == float("inf")
