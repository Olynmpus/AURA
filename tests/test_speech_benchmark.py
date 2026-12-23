"""Tests for reproducible AURA speech benchmark noise generation."""

import numpy as np
import pytest

from src.evaluation.benchmark.noise_generation import (
    generate_noise,
    measure_snr_db,
    mix_at_snr,
)


def make_reference():
    rng = np.random.default_rng(12345)
    t = np.arange(48000) / 16000

    signal = (
        np.sin(2 * np.pi * 130 * t)
        + 0.4 * np.sin(2 * np.pi * 260 * t)
        + 0.2 * np.sin(2 * np.pi * 390 * t)
    )

    signal += 0.02 * rng.standard_normal(t.size)
    return (0.25 * signal / np.max(np.abs(signal))).astype(np.float64)


@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_noise_is_deterministic(noise_type):
    first = generate_noise(16000, noise_type, seed=100)
    second = generate_noise(16000, noise_type, seed=100)

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_noise_has_unit_rms(noise_type):
    noise = generate_noise(16000, noise_type, seed=100)

    assert np.sqrt(np.mean(noise**2)) == pytest.approx(1.0)


@pytest.mark.parametrize("snr_db", [30, 20, 10, 5, 0, -5])
@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_requested_snr_is_achieved(snr_db, noise_type):
    result = mix_at_snr(
        make_reference(),
        snr_db=snr_db,
        noise_type=noise_type,
        seed=123,
    )

    assert result.measured_snr_db == pytest.approx(
        snr_db, abs=1e-9
    )


@pytest.mark.parametrize("noise_type", ["white", "pink"])
def test_common_gain_preserves_snr(noise_type):
    result = mix_at_snr(
        make_reference(),
        snr_db=-5,
        noise_type=noise_type,
        seed=123,
    )

    assert result.common_gain <= 1.0
    assert np.max(np.abs(result.mixture)) <= 0.99 + 1e-12
    assert result.measured_snr_db == pytest.approx(-5, abs=1e-9)


def test_snr_measurement():
    reference = np.ones(1000)
    noise = np.ones(1000) * 0.1

    assert measure_snr_db(reference, noise) == pytest.approx(20.0)


def test_rejects_stereo_reference():
    with pytest.raises(ValueError, match="mono"):
        mix_at_snr(np.ones((100, 2)), 20, "white", 1)


def test_rejects_silent_reference():
    with pytest.raises(ValueError, match="silent"):
        mix_at_snr(np.zeros(1000), 20, "white", 1)


def test_rejects_invalid_noise_type():
    with pytest.raises(ValueError, match="Unsupported"):
        generate_noise(1000, "brown", seed=1)


def test_rejects_non_finite_snr():
    with pytest.raises(ValueError, match="finite"):
        mix_at_snr(make_reference(), np.nan, "white", 1)
