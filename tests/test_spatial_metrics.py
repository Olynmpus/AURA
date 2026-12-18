import numpy as np
import pytest

from src.evaluation.spatial_metrics import (
    calculate_ild,
    calculate_iacc,
    calculate_spatial_metrics,
    estimate_itd,
)


def test_centre_source_has_zero_itd_and_ild():
    signal = np.random.default_rng(42).normal(size=16000)
    audio = np.stack([signal, signal])

    metrics = calculate_spatial_metrics(audio)

    assert metrics["itd_us"] == pytest.approx(0, abs=1)
    assert metrics["ild_db"] == pytest.approx(0, abs=0.01)
    assert metrics["iacc"] == pytest.approx(1.0, abs=0.001)


def test_delayed_left_channel_produces_positive_itd():
    rng = np.random.default_rng(42)
    right = rng.normal(size=16000)
    left = np.pad(right[:-10], (10, 0))

    audio = np.stack([left, right])

    result = estimate_itd(audio)

    assert result["itd_us"] == pytest.approx(625, abs=10)


def test_delayed_right_channel_produces_negative_itd():
    rng = np.random.default_rng(42)
    left = rng.normal(size=16000)
    right = np.pad(left[:-8], (8, 0))

    audio = np.stack([left, right])

    result = estimate_itd(audio)

    assert result["itd_us"] == pytest.approx(-500, abs=10)


def test_ild_reflects_right_channel_level():
    signal = np.ones(1000)
    audio = np.stack([signal, signal * 2])

    result = calculate_ild(audio)

    assert result["ild_db"] == pytest.approx(6.0206, abs=0.001)


def test_iacc_is_bounded():
    rng = np.random.default_rng(42)
    audio = rng.normal(size=(2, 16000))

    result = calculate_iacc(audio)

    assert 0.0 <= result <= 1.0


def test_spatial_metrics_reject_invalid_shape():
    with pytest.raises(ValueError):
        calculate_spatial_metrics(np.ones(1000))
