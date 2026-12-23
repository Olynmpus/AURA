"""Voiced-frame and voiced-region detection for AURA."""

from __future__ import annotations

import numpy as np
import librosa
from numpy.typing import ArrayLike


def detect_voiced_regions(
    audio: ArrayLike,
    sample_rate: int = 16000,
    fmin: float = 60.0,
    fmax: float = 400.0,
    frame_length: int = 2048,
    hop_length: int = 256,
    energy_threshold_db: float = -35.0,
    periodicity_threshold: float = 0.60,
) -> dict:
    """Detect voiced frames and return contiguous voiced regions."""

    signal = np.asarray(audio, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Audio must be mono.")

    if signal.size == 0:
        raise ValueError("Audio must not be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio must contain finite values.")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if fmin <= 0 or fmax <= fmin or fmax >= sample_rate / 2:
        raise ValueError("Invalid F0 frequency range.")

    if frame_length < 4 or hop_length < 1:
        raise ValueError("Invalid frame or hop length.")

    if not -100.0 <= energy_threshold_db < 0.0:
        raise ValueError("Invalid energy threshold.")

    if not 0.0 < periodicity_threshold <= 1.0:
        raise ValueError("Invalid periodicity threshold.")

    if np.max(np.abs(signal)) == 0:
        return {
            "voiced_mask": np.zeros(1 + signal.size // hop_length, dtype=bool),
            "f0_hz": np.full(1 + signal.size // hop_length, np.nan),
            "periodicity": np.zeros(1 + signal.size // hop_length),
            "energy": np.zeros(1 + signal.size // hop_length),
            "regions": [],
            "voiced_frame_count": 0,
        }

    f0 = librosa.yin(
        signal,
        fmin=fmin,
        fmax=sample_rate / 2 - 1,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    frames = librosa.util.frame(
        np.pad(
            signal,
            (frame_length // 2, frame_length // 2),
            mode="constant",
        ),
        frame_length=frame_length,
        hop_length=hop_length,
    )

    frames = frames[:, :len(f0)]

    window = np.hanning(frame_length)
    windowed = frames * window[:, np.newaxis]

    energy = np.sqrt(np.mean(frames ** 2, axis=0))
    maximum_energy = float(np.max(energy))

    energy_mask = energy >= (
        maximum_energy * 10.0 ** (energy_threshold_db / 20.0)
    )

    min_lag = max(1, int(sample_rate / fmax))
    max_lag = min(frame_length - 1, int(sample_rate / fmin))

    periodicity = np.zeros(len(f0), dtype=np.float64)

    for index in range(len(f0)):
        frame = windowed[:, index]
        frame_energy = float(np.dot(frame, frame))

        if frame_energy <= 1e-12:
            continue

        autocorrelation = np.correlate(frame, frame, mode="full")
        autocorrelation = autocorrelation[frame_length - 1:]
        autocorrelation /= autocorrelation[0]

        periodicity[index] = float(
            np.max(autocorrelation[min_lag:max_lag + 1])
        )

    voiced_mask = (
        energy_mask
        & (f0 >= fmin)
        & (f0 <= fmax)
        & (periodicity >= periodicity_threshold)
    )

    regions = []
    indices = np.flatnonzero(voiced_mask)

    if indices.size:
        groups = np.split(
            indices,
            np.where(np.diff(indices) > 1)[0] + 1,
        )

        for group in groups:
            start = max(0, int(group[0] * hop_length))
            end = min(
                signal.size,
                int((group[-1] + 1) * hop_length),
            )

            regions.append({
                "start_sample": start,
                "end_sample": end,
                "duration_seconds": (end - start) / sample_rate,
                "start_frame": int(group[0]),
                "end_frame": int(group[-1]),
            })

    return {
        "voiced_mask": voiced_mask,
        "f0_hz": f0,
        "periodicity": periodicity,
        "energy": energy,
        "regions": regions,
        "voiced_frame_count": int(np.sum(voiced_mask)),
    }
