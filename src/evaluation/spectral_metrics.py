"""Spectral characteristics and distortion metrics for binaural audio."""
# AURA spectral evaluation metrics
import numpy as np

from src.features.stft_features import (
    SAMPLE_RATE,
    N_FFT,
    binaural_stft,
    features_to_complex_stft,
)


LOG_FLOOR = 1e-10
ROLLOFF_PERCENTAGE = 0.85

BANDS = {
    "0_500_hz": (0, 500),
    "500_2000_hz": (500, 2000),
    "2000_4000_hz": (2000, 4000),
    "4000_8000_hz": (4000, 8000),
}


def _mean_defined(values):
    """Return the mean of defined values, or None."""
    valid = [value for value in values if value is not None]
    return float(np.mean(valid)) if valid else None


def _spectral_centroid(magnitude, frequencies):
    """Calculate mean spectral centroid in Hz."""
    totals = np.sum(magnitude, axis=0)
    valid = totals > LOG_FLOOR

    if not np.any(valid):
        return None

    centroids = (
        np.sum(frequencies[:, None] * magnitude[:, valid], axis=0)
        / totals[valid]
    )

    return float(np.mean(centroids))


def _spectral_rolloff(magnitude, frequencies):
    """Calculate mean 85% spectral rolloff frequency in Hz."""
    totals = np.sum(magnitude, axis=0)
    valid = totals > LOG_FLOOR

    if not np.any(valid):
        return None

    cumulative = np.cumsum(magnitude[:, valid], axis=0)
    thresholds = ROLLOFF_PERCENTAGE * totals[valid]

    indices = np.argmax(cumulative >= thresholds[None, :], axis=0)

    return float(np.mean(frequencies[indices]))


def _band_energy_difference(reference, processed, frequencies):
    """Calculate relative band energy difference in dB."""
    differences = {}

    for band_name, (low, high) in BANDS.items():
        mask = (frequencies >= low) & (frequencies < high)

        reference_energy = float(
            np.sum(reference[mask, :] ** 2)
        )
        processed_energy = float(
            np.sum(processed[mask, :] ** 2)
        )

        if reference_energy <= LOG_FLOOR:
            differences[band_name] = None
            continue

        differences[band_name] = float(
            10 * np.log10(
                max(processed_energy, LOG_FLOOR)
                / reference_energy
            )
        )

    return differences


def _calculate_channel_metrics(reference, processed, frequencies):
    """Calculate spectral metrics for one channel."""

    reference_mag = np.abs(reference)
    processed_mag = np.abs(processed)

    reference_norm = np.linalg.norm(reference_mag)

    if reference_norm <= LOG_FLOOR:
        spectral_convergence = None
    else:
        spectral_convergence = float(
            np.linalg.norm(reference_mag - processed_mag)
            / reference_norm
        )

    reference_log = 20 * np.log10(
        np.maximum(reference_mag, LOG_FLOOR)
    )
    processed_log = 20 * np.log10(
        np.maximum(processed_mag, LOG_FLOOR)
    )

    log_spectral_distance = float(
        np.sqrt(np.mean((reference_log - processed_log) ** 2))
    )

    magnitude_mae = float(
        np.mean(np.abs(reference_mag - processed_mag))
    )

    return {
        "spectral_convergence": spectral_convergence,
        "log_spectral_distance_db": log_spectral_distance,
        "magnitude_mae": magnitude_mae,
        "reference_spectral_centroid_hz": _spectral_centroid(
            reference_mag, frequencies
        ),
        "processed_spectral_centroid_hz": _spectral_centroid(
            processed_mag, frequencies
        ),
        "reference_spectral_rolloff_hz": _spectral_rolloff(
            reference_mag, frequencies
        ),
        "processed_spectral_rolloff_hz": _spectral_rolloff(
            processed_mag, frequencies
        ),
        "band_energy_difference_db": _band_energy_difference(
            reference_mag, processed_mag, frequencies
        ),
    }


def calculate_spectral_metrics(
    reference_audio,
    processed_audio,
    sample_rate=SAMPLE_RATE,
):
    """
    Calculate spectral distortion metrics for binaural audio.

    Parameters
    ----------
    reference_audio : np.ndarray
        Reference audio with shape (2, samples).
    processed_audio : np.ndarray
        Processed audio with shape (2, samples).
    sample_rate : int
        Sampling frequency. Must be 16000 Hz.

    Returns
    -------
    dict
        Spectral metrics for left, right and mean channels.
    """

    reference_audio = np.asarray(reference_audio, dtype=np.float64)
    processed_audio = np.asarray(processed_audio, dtype=np.float64)

    if reference_audio.ndim != 2 or reference_audio.shape[0] != 2:
        raise ValueError("reference_audio must have shape (2, samples)")

    if processed_audio.ndim != 2 or processed_audio.shape[0] != 2:
        raise ValueError("processed_audio must have shape (2, samples)")

    if reference_audio.shape != processed_audio.shape:
        raise ValueError("Reference and processed audio must have matching shapes")

    if reference_audio.shape[1] == 0:
        raise ValueError("Audio signals must not be empty")

    if not np.all(np.isfinite(reference_audio)):
        raise ValueError("reference_audio must contain finite values")

    if not np.all(np.isfinite(processed_audio)):
        raise ValueError("processed_audio must contain finite values")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"sample_rate must be {SAMPLE_RATE} Hz")

    reference_features = binaural_stft(reference_audio, sample_rate)
    processed_features = binaural_stft(processed_audio, sample_rate)

    reference_stft = features_to_complex_stft(reference_features)
    processed_stft = features_to_complex_stft(processed_features)

    if reference_stft.shape != processed_stft.shape:
        raise ValueError("Reference and processed STFT shapes must match")

    frequencies = np.fft.rfftfreq(N_FFT, d=1 / sample_rate)

    left = _calculate_channel_metrics(
        reference_stft[0],
        processed_stft[0],
        frequencies,
    )

    right = _calculate_channel_metrics(
        reference_stft[1],
        processed_stft[1],
        frequencies,
    )

    mean_metrics = {}

    for key in (
        "spectral_convergence",
        "log_spectral_distance_db",
        "magnitude_mae",
        "reference_spectral_centroid_hz",
        "processed_spectral_centroid_hz",
        "reference_spectral_rolloff_hz",
        "processed_spectral_rolloff_hz",
    ):
        mean_metrics[key] = _mean_defined([
            left[key],
            right[key],
        ])

    mean_metrics["band_energy_difference_db"] = {
        band: _mean_defined([
            left["band_energy_difference_db"][band],
            right["band_energy_difference_db"][band],
        ])
        for band in BANDS
    }

    return {
        "left": left,
        "right": right,
        "mean": mean_metrics,
    }
