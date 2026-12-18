
"""Signal quality and reconstruction metrics for AURA.

Supports mono signals with shape (samples,) and channel-first
signals with shape (channels, samples).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_signals(
    reference: ArrayLike,
    processed: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert reference and processed audio signals."""

    reference_array = np.asarray(reference, dtype=np.float64)
    processed_array = np.asarray(processed, dtype=np.float64)

    if reference_array.ndim not in (1, 2):
        raise ValueError(
            "Signals must have shape (samples,) or (channels, samples)."
        )

    if processed_array.ndim != reference_array.ndim:
        raise ValueError("Reference and processed signals must have matching dimensions.")

    if reference_array.shape != processed_array.shape:
        raise ValueError("Reference and processed signals must have matching shapes.")

    if reference_array.size == 0:
        raise ValueError("Signals must not be empty.")

    if not np.all(np.isfinite(reference_array)):
        raise ValueError("Reference signal contains non-finite values.")

    if not np.all(np.isfinite(processed_array)):
        raise ValueError("Processed signal contains non-finite values.")

    if np.sum(reference_array ** 2) == 0:
        raise ValueError("Reference signal must contain non-zero energy.")

    return reference_array, processed_array


def _calculate_si_sdr(
    reference: np.ndarray,
    estimate: np.ndarray,
) -> float | None:
    """Calculate scale-invariant signal-to-distortion ratio.

    Signals are zero-mean centred before calculation.
    Returns None when the reference has no time-varying energy.
    """

    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)

    reference_energy = np.sum(reference ** 2)

    if reference_energy == 0:
        return None

    estimate_energy = np.sum(estimate ** 2)

    if estimate_energy == 0:
        return float("-inf")

    scale = np.dot(estimate, reference) / reference_energy
    target = scale * reference
    residual = estimate - target

    target_energy = np.sum(target ** 2)
    residual_energy = np.sum(residual ** 2)

    if residual_energy <= np.finfo(np.float64).eps * target_energy:
        return float("inf")

    if target_energy == 0:
        return float("-inf")

    return float(10.0 * np.log10(target_energy / residual_energy))


def calculate_signal_quality(
    reference: ArrayLike,
    processed: ArrayLike,
) -> dict:
    """Calculate signal quality metrics.

    Metrics are calculated across all samples and channels unless
    otherwise stated.

    Returns:
        Dictionary containing:
            rmse
            mae
            reference_rms
            processed_rms
            level_difference_db
            error_snr_db
            si_sdr_db
            si_sdr_per_channel_db
            channel_count
    """

    reference_array, processed_array = _validate_signals(
        reference,
        processed,
    )

    error = processed_array - reference_array

    reference_rms = float(np.sqrt(np.mean(reference_array ** 2)))
    processed_rms = float(np.sqrt(np.mean(processed_array ** 2)))

    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))

    if processed_rms == 0:
        level_difference_db = float("-inf")
    else:
        level_difference_db = float(
            20.0 * np.log10(processed_rms / reference_rms)
        )

    error_energy = np.sum(error ** 2)
    reference_energy = np.sum(reference_array ** 2)

    if error_energy == 0:
        error_snr_db = float("inf")
    else:
        error_snr_db = float(
            10.0 * np.log10(reference_energy / error_energy)
        )

    if reference_array.ndim == 1:
        reference_channels = reference_array[np.newaxis, :]
        processed_channels = processed_array[np.newaxis, :]
    else:
        reference_channels = reference_array
        processed_channels = processed_array

    per_channel_si_sdr = [
        _calculate_si_sdr(ref, est)
        for ref, est in zip(reference_channels, processed_channels)
    ]

    valid_scores = [
        score for score in per_channel_si_sdr
        if score is not None
    ]

    if not valid_scores:
        mean_si_sdr = None
    elif (
        float("inf") in valid_scores
        and float("-inf") in valid_scores
    ):
        mean_si_sdr = None
    else:
        mean_si_sdr = float(np.mean(valid_scores))

    return {
        "rmse": rmse,
        "mae": mae,
        "reference_rms": reference_rms,
        "processed_rms": processed_rms,
        "level_difference_db": level_difference_db,
        "error_snr_db": error_snr_db,
        "si_sdr_db": mean_si_sdr,
        "si_sdr_per_channel_db": per_channel_si_sdr,
        "channel_count": len(reference_channels),
    }
