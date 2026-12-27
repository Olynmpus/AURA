"""Stateful causal STFT for continuous binaural audio."""

import numpy as np
from scipy.signal import get_window

from .config import get_streaming_config


class StreamingSTFT:
    """Convert successive binaural audio blocks into STFT feature frames.

    Input:
        (2, samples), with channel 0 = left and channel 1 = right.

    Output:
        (frames, features_per_frame).

    Frames use trailing windows. No future samples are required.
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
        self._buffer = np.zeros((2, 0), dtype=np.float32)

    def push(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim != 2 or audio.shape[0] != 2:
            raise ValueError("Expected audio with shape (2, samples).")

        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains non-finite values.")

        if audio.shape[1] == 0:
            return np.zeros(
                (0, self.config.features_per_frame),
                dtype=np.float32,
            )

        self._buffer = np.concatenate(
            (self._buffer, audio), axis=1
        )

        frames = []
        n_fft = self.config.n_fft
        hop = self.config.hop_length

        while self._buffer.shape[1] >= n_fft:
            frame = self._buffer[:, :n_fft]

            spectrum = np.fft.rfft(
                frame * self.window[None, :],
                n=n_fft,
                axis=1,
            )

            components = np.stack(
                (spectrum.real, spectrum.imag), axis=-1
            )

            frames.append(
                components.reshape(-1).astype(np.float32)
            )

            self._buffer = self._buffer[:, hop:]

        if not frames:
            return np.zeros(
                (0, self.config.features_per_frame),
                dtype=np.float32,
            )

        return np.stack(frames, axis=0)