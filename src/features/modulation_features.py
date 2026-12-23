"""Amplitude modulation feature extraction for AURA."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from src.evaluation.temporal_metrics import _calculate_rms_envelope


LOG_FLOOR = 1e-10


def _validate_audio(audio: ArrayLike) -> np.ndarray:
    """Validate mono or channel-first audio."""

    signal = np.asarray(audio, dtype=np.float64)

    if signal.ndim not in (1, 2):
        raise ValueError("Audio must be mono or channel-first.")

    if signal.size == 0:
        raise ValueError("Audio must not be empty.")

    if signal.ndim == 2 and signal.shape[0] < 1:
        raise ValueError("Audio must contain at least one channel.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio must contain finite values.")

    return signal


def _extract_channel_features(
    signal: np.ndarray,
    sample_rate: int,
    window_samples: int,
    hop_samples: int,
    min_modulation_hz: float,
    max_modulation_hz: float,
) -> dict:
    """Extract modulation features from one audio channel."""

    envelope = _calculate_rms_envelope(
        signal,
        window_samples,
        hop_samples,
    )

    envelope_mean = float(np.mean(envelope))

    if envelope_mean <= LOG_FLOOR:
        return {
            "modulation_depth": None,
            "modulation_index": None,
            "dominant_modulation_rate_hz": None,
            "modulation_bandwidth_hz": None,
            "envelope_variability": None,
        }

    lower = float(np.percentile(envelope, 5))
    upper = float(np.percentile(envelope, 95))

    modulation_depth = float(upper - lower)

    modulation_index = float(
        (upper - lower) / max(upper + lower, LOG_FLOOR)
    )

    centred = envelope - envelope_mean
    window = np.hanning(len(centred))

    spectrum = np.abs(np.fft.rfft(centred * window))
    frequencies = np.fft.rfftfreq(
        len(centred),
        d=hop_samples / sample_rate,
    )

    mask = (
        (frequencies >= min_modulation_hz)
        & (frequencies <= max_modulation_hz)
    )

    selected_frequencies = frequencies[mask]
    selected_spectrum = spectrum[mask]

    if selected_spectrum.size == 0 or np.max(selected_spectrum) <= LOG_FLOOR:
        dominant_rate = None
        bandwidth = None
    else:
        dominant_index = int(np.argmax(selected_spectrum))
        dominant_rate = float(selected_frequencies[dominant_index])

        power = selected_spectrum ** 2
        total_power = float(np.sum(power))

        if total_power <= LOG_FLOOR:
            bandwidth = None
        else:
            centroid = float(
                np.sum(selected_frequencies * power) / total_power
            )

            bandwidth = float(
                np.sqrt(
                    np.sum(
                        ((selected_frequencies - centroid) ** 2) * power
                    ) / total_power
                )
            )

    envelope_variability = float(
        np.std(envelope) / envelope_mean
    )

    return {
        "modulation_depth": modulation_depth,
        "modulation_index": modulation_index,
        "dominant_modulation_rate_hz": dominant_rate,
        "modulation_bandwidth_hz": bandwidth,
        "envelope_variability": envelope_variability,
    }


def extract_modulation_features(
    audio: ArrayLike,
    sample_rate: int = 16000,
    window_ms: float = 20.0,
    hop_ms: float = 10.0,
    min_modulation_hz: float = 0.5,
    max_modulation_hz: float = 20.0,
) -> dict:
    """Extract amplitude modulation features.

    Supports mono (samples,) and channel-first (channels, samples).

    Modulation depth uses the 5th and 95th envelope percentiles.
    Modulation index is the normalised percentile range.
    Modulation bandwidth is the power-weighted standard deviation
    of modulation frequencies within the selected frequency band.
    """

    signal = _validate_audio(audio)

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if window_ms <= 0 or hop_ms <= 0:
        raise ValueError("Window and hop must be positive.")

    if min_modulation_hz <= 0:
        raise ValueError("Minimum modulation frequency must be positive.")

    if max_modulation_hz <= min_modulation_hz:
        raise ValueError("Maximum modulation frequency must exceed minimum.")

    window_samples = int(round(sample_rate * window_ms / 1000))
    hop_samples = int(round(sample_rate * hop_ms / 1000))

    if window_samples < 1 or hop_samples < 1:
        raise ValueError("Window and hop must each be at least one sample.")

    if signal.ndim == 1:
        channels = signal[np.newaxis, :]
    else:
        channels = signal

    results = [
        _extract_channel_features(
            channel,
            sample_rate,
            window_samples,
            hop_samples,
            min_modulation_hz,
            max_modulation_hz,
        )
        for channel in channels
    ]

    output = {}

    for key in results[0]:
        values = [result[key] for result in results]
        valid = [value for value in values if value is not None]

        output[key] = (
            float(np.mean(valid)) if valid else None
        )
        output[f"{key}_per_channel"] = values

    output["channel_count"] = len(channels)
    output["window_ms"] = float(window_ms)
    output["hop_ms"] = float(hop_ms)

    return output
