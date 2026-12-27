"""Channel-preserving audio loading and deterministic segment selection.

All returned audio arrays use channel-first layout: (channels, samples).
The loader never silently downmixes stereo or multichannel recordings.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf


ChannelPolicy = Literal["preserve", "mono_average", "select"]


@dataclass(frozen=True)
class AudioReadResult:
    audio: np.ndarray
    sample_rate: int
    original_channels: int
    original_sample_rate: int
    channel_policy: str
    source_path: str


def load_audio(
    path: str | Path,
    *,
    target_sample_rate: int | None = None,
    channel_policy: ChannelPolicy = "preserve",
    channel_index: int | None = None,
) -> AudioReadResult:
    """Load audio as float32, preserving channels unless explicitly requested.

    Parameters
    ----------
    path:
        Audio file understood by libsndfile (for example WAV, FLAC or OGG).
    target_sample_rate:
        Optional resampling rate. Resampling is applied independently to
        every channel, preserving the channel count and channel order.
    channel_policy:
        ``preserve`` returns all channels; ``mono_average`` explicitly
        downmixes; ``select`` selects one zero-based channel.
    channel_index:
        Required only for ``channel_policy='select'``.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    data, original_rate = sf.read(
        str(source),
        dtype="float32",
        always_2d=True,
    )  # samples x channels
    if data.size == 0 or data.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {source}")
    if not np.isfinite(data).all():
        raise ValueError(f"Audio contains NaN or infinite values: {source}")

    audio = np.asarray(data.T, dtype=np.float32)  # channels x samples
    original_channels = int(audio.shape[0])

    if channel_policy == "preserve":
        if channel_index is not None:
            raise ValueError("channel_index must not be set with preserve policy")
    elif channel_policy == "mono_average":
        if channel_index is not None:
            raise ValueError("channel_index must not be set with mono_average policy")
        audio = np.mean(audio, axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    elif channel_policy == "select":
        if channel_index is None:
            raise ValueError("channel_index is required with select policy")
        if channel_index < 0 or channel_index >= original_channels:
            raise IndexError(
                f"channel_index {channel_index} outside 0..{original_channels - 1}"
            )
        audio = audio[channel_index : channel_index + 1].copy()
    else:
        raise ValueError(f"Unsupported channel_policy: {channel_policy}")

    final_rate = int(original_rate)
    if target_sample_rate is not None:
        target_sample_rate = int(target_sample_rate)
        if target_sample_rate <= 0:
            raise ValueError("target_sample_rate must be positive")
        if target_sample_rate != original_rate:
            from scipy.signal import resample_poly

            divisor = gcd(target_sample_rate, int(original_rate))
            audio = resample_poly(
                audio,
                target_sample_rate // divisor,
                int(original_rate) // divisor,
                axis=1,
            ).astype(np.float32)
            final_rate = target_sample_rate

    if audio.ndim != 2 or audio.shape[0] < 1 or audio.shape[1] < 1:
        raise RuntimeError("Internal audio layout error; expected (channels, samples)")

    return AudioReadResult(
        audio=audio,
        sample_rate=final_rate,
        original_channels=original_channels,
        original_sample_rate=int(original_rate),
        channel_policy=channel_policy,
        source_path=str(source.resolve()),
    )


def extract_segment(
    audio: np.ndarray,
    sample_rate: int,
    duration_seconds: float,
    *,
    start_seconds: float | None = None,
    seed: int = 0,
    pad_if_short: bool = False,
) -> tuple[np.ndarray, float, bool]:
    """Extract a reproducible segment from channel-first audio.

    Returns ``(segment, actual_start_seconds, was_padded)``. If no start is
    supplied, a deterministic random offset is selected from ``seed``.
    Short recordings raise by default; padding is explicit and never loops
    the recording to fabricate additional independent material.
    """
    values = np.asarray(audio, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError("audio must have shape (channels, samples) and be non-empty")
    if not np.isfinite(values).all():
        raise ValueError("audio contains NaN or infinite values")
    if sample_rate <= 0 or duration_seconds <= 0:
        raise ValueError("sample_rate and duration_seconds must be positive")

    requested = int(round(sample_rate * duration_seconds))
    available = int(values.shape[1])
    if requested <= 0:
        raise ValueError("requested segment contains no samples")

    was_padded = False
    if available < requested:
        if not pad_if_short:
            raise ValueError(
                f"Recording is too short: {available / sample_rate:.3f}s < "
                f"{duration_seconds:.3f}s"
            )
        start = 0
        segment = np.pad(values, ((0, 0), (0, requested - available)))
        was_padded = True
        return segment.astype(np.float32), 0.0, was_padded

    max_start = available - requested
    if start_seconds is None:
        rng = np.random.default_rng(seed)
        start_sample = int(rng.integers(0, max_start + 1)) if max_start else 0
    else:
        if start_seconds < 0:
            raise ValueError("start_seconds cannot be negative")
        start_sample = int(round(start_seconds * sample_rate))
        if start_sample > max_start:
            raise ValueError(
                f"Requested start {start_seconds:.3f}s leaves insufficient audio; "
                f"maximum is {max_start / sample_rate:.3f}s"
            )

    segment = values[:, start_sample : start_sample + requested].copy()
    return segment.astype(np.float32), start_sample / sample_rate, was_padded


def audio_summary(audio: np.ndarray, sample_rate: int) -> dict[str, float | int]:
    """Return basic integrity and level information for channel-first audio."""
    values = np.asarray(audio, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        raise ValueError("audio must be a non-empty channel-first 2-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    peak = float(np.max(np.abs(values)))
    rms = float(np.sqrt(np.mean(values**2)))
    return {
        "channels": int(values.shape[0]),
        "samples": int(values.shape[1]),
        "sample_rate": int(sample_rate),
        "duration_seconds": float(values.shape[1] / sample_rate),
        "peak": peak,
        "rms": rms,
        "clipped_sample_count": int(np.count_nonzero(np.abs(values) >= 1.0)),
        "finite": int(np.isfinite(values).all()),
    }
