import numpy as np
import pytest

from src.features.streaming.config import (
    STFT_CONFIGS,
    get_streaming_config,
)
from src.features.streaming.stft import StreamingSTFT


@pytest.mark.parametrize("name,expected", [
    ("A", 1028),
    ("B", 516),
    ("C", 516),
])
def test_configuration_dimensions(name, expected):
    config = get_streaming_config(name)
    assert config.features_per_frame == expected


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_streaming_stft_dimensions(name):
    config = get_streaming_config(name)
    processor = StreamingSTFT(config)

    audio = np.random.default_rng(42).normal(
        0, 0.1, (2, config.n_fft + config.hop_length * 4)
    ).astype(np.float32)

    features = processor.push(audio)

    assert features.ndim == 2
    assert features.shape[1] == config.features_per_frame
    assert features.shape[0] > 0
    assert np.all(np.isfinite(features))


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_chunked_input_matches_single_block(name):
    config = get_streaming_config(name)
    rng = np.random.default_rng(123)

    audio = rng.normal(0, 0.1, (2, 4000)).astype(np.float32)

    whole = StreamingSTFT(config).push(audio)

    processor = StreamingSTFT(config)
    pieces = []

    for start in range(0, audio.shape[1], 137):
        pieces.append(processor.push(audio[:, start:start + 137]))

    chunked = np.concatenate(pieces, axis=0)

    np.testing.assert_allclose(whole, chunked, rtol=1e-6, atol=1e-6)


def test_invalid_channel_shape_rejected():
    processor = StreamingSTFT("B")

    with pytest.raises(ValueError):
        processor.push(np.zeros((1, 100), dtype=np.float32))


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        get_streaming_config("D")