"""Temporal envelope metrics for AURA."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from src.evaluation.signal_quality import _validate_signals


def _calculate_rms_envelope(
    signal: np.ndarray,
    window_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """Calculate a short-time RMS envelope."""

    if signal.size < window_samples:
        padded = np.pad(signal, (0, window_samples - signal.size))
        frames = padded[np.newaxis, :]
    else:
        starts = np.arange(
            0,
            signal.size - window_samples + 1,
            hop_samples,
        )
        frames = np.stack([
            signal[start:start + window_samples]
            for start in starts
        ])

    return np.sqrt(np.mean(frames ** 2, axis=1))


def _calculate_envelope_correlation(
    reference_envelope: np.ndarray,
    processed_envelope: np.ndarray,
) -> float | None:
    """Calculate Pearson correlation between temporal envelopes."""

    if (
        np.std(reference_envelope) == 0
        or np.std(processed_envelope) == 0
    ):
        return None

    return float(np.corrcoef(
        reference_envelope,
        processed_envelope,
    )[0, 1])


def _calculate_envelope_nrmse(
    reference_envelope: np.ndarray,
    processed_envelope: np.ndarray,
) -> float:
    """Calculate envelope RMSE normalised by reference envelope RMS."""

    reference_level = np.sqrt(np.mean(reference_envelope ** 2))

    if reference_level == 0:
        return float("nan")

    error = processed_envelope - reference_envelope

    return float(
        np.sqrt(np.mean(error ** 2)) / reference_level
    )


def calculate_temporal_metrics(
    reference: ArrayLike,
    processed: ArrayLike,
    sample_rate: int = 16000,
    window_ms: float = 20.0,
    hop_ms: float = 10.0,
) -> dict:
    """Calculate temporal RMS envelope similarity metrics.

    Supports mono signals with shape (samples,) and channel-first
    signals with shape (channels, samples).

    Returns envelope correlation and normalised RMSE per channel,
    together with their mean values.
    """

    reference_array, processed_array = _validate_signals(
        reference,
        processed,
    )

    if sample_rate <= 0 or window_ms <= 0 or hop_ms <= 0:
        raise ValueError("Sample rate, window and hop must be positive.")

    window_samples = int(round(sample_rate * window_ms / 1000))
    hop_samples = int(round(sample_rate * hop_ms / 1000))

    if window_samples < 1 or hop_samples < 1:
        raise ValueError("Window and hop must each be at least one sample.")

    if reference_array.ndim == 1:
        reference_channels = reference_array[np.newaxis, :]
        processed_channels = processed_array[np.newaxis, :]
    else:
        reference_channels = reference_array
        processed_channels = processed_array

    correlations = []
    nrmse_values = []

    for reference_channel, processed_channel in zip(
        reference_channels,
        processed_channels,
    ):
        reference_envelope = _calculate_rms_envelope(
            reference_channel,
            window_samples,
            hop_samples,
        )
        processed_envelope = _calculate_rms_envelope(
            processed_channel,
            window_samples,
            hop_samples,
        )

        correlations.append(
            _calculate_envelope_correlation(
                reference_envelope,
                processed_envelope,
            )
        )

        nrmse_values.append(
            _calculate_envelope_nrmse(
                reference_envelope,
                processed_envelope,
            )
        )

    valid_correlations = [
        value for value in correlations if value is not None
    ]

    mean_correlation = (
        float(np.mean(valid_correlations))
        if valid_correlations else None
    )

    return {
        "envelope_correlation": mean_correlation,
        "envelope_correlation_per_channel": correlations,
        "envelope_nrmse": float(np.mean(nrmse_values)),
        "envelope_nrmse_per_channel": nrmse_values,
        "window_ms": float(window_ms),
        "hop_ms": float(hop_ms),
        "channel_count": len(reference_channels),
    }
