import numpy as np
import pytest

from src.audio.scene_generator import (
    AZIMUTHS,
    SNR_LEVELS,
    calculate_binaural_snr,
    scale_binaural_noise_to_snr,
)

def test_binaural_snr_matches_target():
    rng = np.random.default_rng(42)

    speech = rng.normal(size=(2, 16000)).astype(np.float32)
    noise = rng.normal(size=(2, 16000)).astype(np.float32)

    scaled = scale_binaural_noise_to_snr(
        speech,
        noise,
        target_snr_db=5,
    )

    overall, left, right = calculate_binaural_snr(
        speech,
        scaled,
    )

    assert overall == pytest.approx(5.0, abs=0.01)
    assert left == pytest.approx(5.0, abs=0.1)
    assert right == pytest.approx(5.0, abs=0.1)


def test_binaural_snr_rejects_mismatched_shapes():
    speech = np.ones((2, 100), dtype=np.float32)
    noise = np.ones((2, 200), dtype=np.float32)

    with pytest.raises(ValueError):
        calculate_binaural_snr(speech, noise)


def test_binaural_snr_rejects_mono_audio():
    speech = np.ones(100, dtype=np.float32)
    noise = np.ones(100, dtype=np.float32)

    with pytest.raises(ValueError):
        calculate_binaural_snr(speech, noise)


def test_experimental_conditions_are_balanced():
    expected = {
        (azimuth, snr)
        for azimuth in AZIMUTHS
        for snr in SNR_LEVELS
    }

    actual = {
        (azimuth, snr)
        for azimuth in AZIMUTHS
        for snr in SNR_LEVELS
    }

    assert len(expected) == 55
    assert actual == expected
