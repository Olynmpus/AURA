import numpy as np
import pytest

from src.features.streaming.config import get_streaming_config
from src.features.streaming.stft import StreamingSTFT
from src.features.streaming.reconstruction import StreamingISTFT


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_streaming_identity_reconstruction(name):
    config = get_streaming_config(name)
    rng = np.random.default_rng(42)

    audio = rng.normal(0, 0.1, (2, 12000)).astype(np.float32)

    analyser = StreamingSTFT(config)
    synthesiser = StreamingISTFT(config)

    reconstructed = []

    for start in range(0, audio.shape[1], 173):
        block = audio[:, start:start + 173]
        features = analyser.push(block)

        if len(features):
            reconstructed.append(synthesiser.push(features))

    reconstructed.append(synthesiser.flush())

    output = np.concatenate(reconstructed, axis=1)

    assert output.shape[0] == 2
    assert np.all(np.isfinite(output))

    # Hann-window boundaries have very low overlap weights.
    # Exclude one hop at each edge when testing numerical identity.
    edge_guard = config.hop_length

    length = min(output.shape[1], audio.shape[1])

    np.testing.assert_allclose(
        output[:, edge_guard:length - edge_guard],
        audio[:, edge_guard:length - edge_guard],
        rtol=1e-4,
        atol=1e-4,
    )


def test_reconstruction_rejects_wrong_feature_dimension():
    synthesiser = StreamingISTFT("B")

    with pytest.raises(ValueError):
        synthesiser.push(np.zeros((1, 1028), dtype=np.float32))