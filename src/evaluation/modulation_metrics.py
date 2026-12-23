"""Modulation spectrum metrics for AURA."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from src.evaluation.signal_quality import _validate_signals
from src.evaluation.temporal_metrics import _calculate_rms_envelope


LOG_FLOOR = 1e-10
MIN_MODULATION_HZ = 0.5
MAX_MODULATION_HZ = 20.0
MIN_ANALYSIS_DURATION_SECONDS = 2.0


def _calculate_modulation_spectrum(
    envelope: np.ndarray,
    hop_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the magnitude modulation spectrum of an RMS envelope."""

    centred = envelope - np.mean(envelope)
    window = np.hanning(len(centred))

    spectrum = np.abs(np.fft.rfft(centred * window))

    # Normalise for window length while retaining modulation magnitude.
    spectrum = spectrum / max(np.sum(window), LOG_FLOOR)

    frequencies = np.fft.rfftfreq(
        len(centred),
        d=hop_seconds,
    )

    return frequencies, spectrum


def _calculate_spectrum_correlation(
    reference: np.ndarray,
    processed: np.ndarray,
) -> float | None:
    """Calculate Pearson correlation between modulation spectra."""

    if np.std(reference) <= LOG_FLOOR:
        return None

    if np.std(processed) <= LOG_FLOOR:
        return None

    return float(np.corrcoef(reference, processed)[0, 1])


def _calculate_spectrum_distance(
    reference: np.ndarray,
    processed: np.ndarray,
) -> float:
    """Calculate RMS log-magnitude modulation spectrum distance in dB."""

    reference_db = 20 * np.log10(
        np.maximum(reference, LOG_FLOOR)
    )
    processed_db = 20 * np.log10(
        np.maximum(processed, LOG_FLOOR)
    )

    return float(
        np.sqrt(np.mean((reference_db - processed_db) ** 2))
    )


def calculate_modulation_metrics(
    reference: ArrayLike,
    processed: ArrayLike,
    sample_rate: int = 16000,
    window_ms: float = 20.0,
    hop_ms: float = 10.0,
    min_modulation_hz: float = MIN_MODULATION_HZ,
    max_modulation_hz: float = MAX_MODULATION_HZ,
) -> dict:
    """Calculate modulation spectrum similarity metrics.

    Supports mono signals with shape (samples,) and channel-first
    signals with shape (channels, samples).

    Returns modulation spectrum correlation and log-magnitude
    distance for each channel and their mean values.
    """

    reference_array, processed_array = _validate_signals(
        reference,
        processed,
    )

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if window_ms <= 0 or hop_ms <= 0:
        raise ValueError("Window and hop must be positive.")

    if min_modulation_hz <= 0:
        raise ValueError("Minimum modulation frequency must be positive.")

    if max_modulation_hz <= min_modulation_hz:
        raise ValueError(
            "Maximum modulation frequency must exceed minimum frequency."
        )

    window_samples = int(round(sample_rate * window_ms / 1000))
    hop_samples = int(round(sample_rate * hop_ms / 1000))

    if window_samples < 1 or hop_samples < 1:
        raise ValueError("Window and hop must each be at least one sample.")

    hop_seconds = hop_samples / sample_rate
    envelope_sample_rate = 1.0 / hop_seconds
    modulation_nyquist = envelope_sample_rate / 2.0

    if max_modulation_hz > modulation_nyquist:
        raise ValueError(
            "Maximum modulation frequency exceeds envelope Nyquist frequency."
        )

    if reference_array.ndim == 1:
        reference_channels = reference_array[np.newaxis, :]
        processed_channels = processed_array[np.newaxis, :]
    else:
        reference_channels = reference_array
        processed_channels = processed_array

    correlations = []
    distances = []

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

        if reference_envelope.size != processed_envelope.size:
            raise ValueError("Envelope lengths must match.")

        analysis_duration = (
            (reference_envelope.size - 1) * hop_seconds
        )

        if analysis_duration < MIN_ANALYSIS_DURATION_SECONDS:
            raise ValueError(
                "Signal is too short for modulation analysis. "
                "At least 2 seconds of envelope data are required."
            )

        frequencies, reference_spectrum = (
            _calculate_modulation_spectrum(
                reference_envelope,
                hop_seconds,
            )
        )

        _, processed_spectrum = _calculate_modulation_spectrum(
            processed_envelope,
            hop_seconds,
        )

        frequency_mask = (
            (frequencies >= min_modulation_hz)
            & (frequencies <= max_modulation_hz)
        )

        reference_band = reference_spectrum[frequency_mask]
        processed_band = processed_spectrum[frequency_mask]

        if reference_band.size < 2:
            raise ValueError(
                "Insufficient modulation frequency resolution."
            )

        correlations.append(
            _calculate_spectrum_correlation(
                reference_band,
                processed_band,
            )
        )

        distances.append(
            _calculate_spectrum_distance(
                reference_band,
                processed_band,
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
        "modulation_spectrum_correlation": mean_correlation,
        "modulation_spectrum_correlation_per_channel": correlations,
        "modulation_spectrum_distance_db": float(np.mean(distances)),
        "modulation_spectrum_distance_db_per_channel": distances,
        "min_modulation_hz": float(min_modulation_hz),
        "max_modulation_hz": float(max_modulation_hz),
        "window_ms": float(window_ms),
        "hop_ms": float(hop_ms),
        "channel_count": len(reference_channels),
    }
