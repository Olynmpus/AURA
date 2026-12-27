"""Overlap-add reconstruction for streaming binaural STFT frames."""

import numpy as np
from scipy.signal import get_window

from .config import get_streaming_config


class StreamingISTFT:
    """Reconstruct binaural audio incrementally from STFT features.

    Each input frame produces one hop of output. flush() returns the
    remaining overlap tail at the end of a recording.
    """

    def __init__(self, config="B"):
        self.config = get_streaming_config(config) if isinstance(
            config, str
        ) else config

        self.window = get_window(
            "hann", self.config.n_fft, fftbins=True
        ).astype(np.float32)

        self.reset()

    def reset(self):
        n_fft = self.config.n_fft
        self._audio_overlap = np.zeros((2, n_fft), dtype=np.float64)
        self._weight_overlap = np.zeros(n_fft, dtype=np.float64)

    def _decode_frame(self, features):
        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 1:
            raise ValueError("Expected one feature frame.")

        if features.size != self.config.features_per_frame:
            raise ValueError("Unexpected feature dimension.")

        if not np.all(np.isfinite(features)):
            raise ValueError("Features contain non-finite values.")

        components = features.reshape(
            2, self.config.frequency_bins, 2
        )

        spectrum = (
            components[..., 0] + 1j * components[..., 1]
        )

        return np.fft.irfft(
            spectrum, n=self.config.n_fft, axis=1
        ).astype(np.float64)

    def push(self, features):
        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2:
            raise ValueError("Expected features with shape (frames, features).")

        if features.shape[1] != self.config.features_per_frame:
            raise ValueError("Unexpected feature dimension.")

        output = []
        n_fft = self.config.n_fft
        hop = self.config.hop_length
        window = self.window.astype(np.float64)

        for feature_frame in features:
            frame = self._decode_frame(feature_frame)

            self._audio_overlap += frame * window[None, :]
            self._weight_overlap += window ** 2

            weights = self._weight_overlap[:hop]
            audio = self._audio_overlap[:, :hop].copy()

            valid = weights > 1e-10
            audio[:, valid] /= weights[valid][None, :]
            audio[:, ~valid] = 0.0

            output.append(audio.astype(np.float32))

            self._audio_overlap[:, :-hop] = self._audio_overlap[:, hop:]
            self._audio_overlap[:, -hop:] = 0.0

            self._weight_overlap[:-hop] = self._weight_overlap[hop:]
            self._weight_overlap[-hop:] = 0.0

        if not output:
            return np.zeros((2, 0), dtype=np.float32)

        return np.concatenate(output, axis=1)

    def flush(self):
        """Return the remaining overlap tail and reset the instance."""
        n_fft = self.config.n_fft
        hop = self.config.hop_length

        tail_length = n_fft - hop

        audio = self._audio_overlap[:, :tail_length].copy()
        weights = self._weight_overlap[:tail_length]

        valid = weights > 1e-10
        audio[:, valid] /= weights[valid][None, :]
        audio[:, ~valid] = 0.0

        tail = audio.astype(np.float32)

        self.reset()
        return tail