import numpy as np
import pytest

from src.audio.mixing import (
    calculate_snr,
    fit_duration,
    generate_noise,
    mix_speech_noise,
    scale_noise_to_snr,
)


def test_fit_duration_crops_signal():
    signal = np.ones(32000, dtype=np.float32)

    result = fit_duration(signal, 16000, 1.0)

    assert len(result) == 16000


def test_fit_duration_pads_signal():
    signal = np.ones(8000, dtype=np.float32)

    result = fit_duration(signal, 16000, 1.0)

    assert len(result) == 16000
    assert np.all(result[:8000] == 1.0)
    assert np.all(result[8000:] == 0.0)


def test_noise_generation_is_reproducible():
    a = generate_noise(16000, seed=123)
    b = generate_noise(16000, seed=123)

    np.testing.assert_array_equal(a, b)


def test_band_limited_noise_generation():
    noise = generate_noise(
        16000,
        noise_type="band_limited",
    )

    assert noise.shape == (16000,)
    assert np.all(np.isfinite(noise))


@pytest.mark.parametrize("target_snr", [-5, 0, 5, 10, 20])
def test_noise_scaling_achieves_target_snr(target_snr):
    rng = np.random.default_rng(42)

    speech = rng.normal(size=16000).astype(np.float32)
    noise = rng.normal(size=16000).astype(np.float32)

    scaled = scale_noise_to_snr(
        speech,
        noise,
        target_snr,
    )

    measured = calculate_snr(speech, scaled)

    assert measured == pytest.approx(
        target_snr,
        abs=0.01,
    )


def test_mixture_retains_ground_truth_components():
    rng = np.random.default_rng(42)

    speech = rng.normal(size=16000).astype(np.float32)
    noise = rng.normal(size=16000).astype(np.float32)

    result = mix_speech_noise(speech, noise, 5)

    np.testing.assert_allclose(
        result["mixture"],
        result["speech"] + result["noise"],
    )

    assert result["input_snr_db"] == pytest.approx(
        5.0,
        abs=0.01,
    )


def test_mixing_rejects_unequal_lengths():
    speech = np.ones(100, dtype=np.float32)
    noise = np.ones(200, dtype=np.float32)

    with pytest.raises(ValueError):
        mix_speech_noise(speech, noise, 5)
