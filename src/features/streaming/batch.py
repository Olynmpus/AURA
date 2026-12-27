"""Whole-recording causal STFT extraction using the streaming implementation.

This is deliberately a thin wrapper around :class:`StreamingSTFT`. It ensures
that training-time feature extraction uses exactly the same framing, window,
FFT scaling, channel ordering, and startup behaviour as streaming inference.
"""

from __future__ import annotations

import numpy as np

from .config import StreamingSTFTConfig
from .stft import StreamingSTFT


def binaural_causal_stft(audio: np.ndarray, config: str | StreamingSTFTConfig = "B") -> np.ndarray:
    """Extract all complete causal STFT frames from one binaural recording.

    Args:
        audio: Float-compatible array with shape ``(2, samples)``. Channel 0
            is left and channel 1 is right.
        config: Streaming configuration name (A, B, or C), or a
            ``StreamingSTFTConfig`` instance.

    Returns:
        Float32 feature array with shape
        ``(frames, config.features_per_frame)``. As with ``StreamingSTFT``,
        only complete trailing windows are emitted; there is no end padding.
    """
    waveform = np.asarray(audio, dtype=np.float32)

    if waveform.ndim != 2 or waveform.shape[0] != 2:
        raise ValueError("Expected binaural audio with shape (2, samples).")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Audio contains non-finite values.")

    processor = StreamingSTFT(config)
    return processor.push(waveform)
