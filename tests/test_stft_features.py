import numpy as np
import pytest

from src.features.stft_features import (
    binaural_stft,
    features_to_complex_stft,
    binaural_istft,
    FEATURES_PER_FRAME,
    FREQUENCY_BINS,
)


def test_binaural_stft_output_shape():
    audio = np.random.default_rng(42).normal(
        0, 0.1, (2, 64000)
    ).astype(np.float32)

    features = binaural_stft(audio)

    assert features.shape == (251, FEATURES_PER_FRAME)
    assert features.dtype == np.float32


def test_stft_features_are_finite():
    audio = np.random.default_rng(42).normal(
        0, 0.1, (2, 64000)
    ).astype(np.float32)

    features = binaural_stft(audio)

    assert np.all(np.isfinite(features))


def test_complex_stft_roundtrip():
    audio = np.random.default_rng(42).normal(
        0, 0.1, (2, 64000)
    ).astype(np.float32)

    features = binaural_stft(audio)
    spectrum = features_to_complex_stft(features)

    assert spectrum.shape == (2, FREQUENCY_BINS, 251)

    reconstructed = binaural_istft(
        spectrum,
        original_length=audio.shape[1],
    )

    assert reconstructed.shape == audio.shape

    np.testing.assert_allclose(
        reconstructed,
        audio,
        atol=1e-5,
        rtol=1e-4,
    )


def test_invalid_audio_shape():
    with pytest.raises(ValueError):
        binaural_stft(np.zeros(64000))


def test_non_finite_audio_rejected():
    audio = np.zeros((2, 64000), dtype=np.float32)
    audio[0, 100] = np.nan

    with pytest.raises(ValueError):
        binaural_stft(audio)
