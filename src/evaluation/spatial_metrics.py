"""Objective spatial measurements for binaural audio."""

import numpy as np


def _validate_binaural(audio):
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError("Expected audio with shape (2, samples).")

    if audio.shape[1] == 0:
        raise ValueError("Audio cannot be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite values.")

    return audio


def estimate_itd(audio, sample_rate=16000, max_lag_seconds=0.001):
    """
    Estimate interaural time difference using cross-correlation.

    Positive ITD means the left channel is delayed relative to
    the right channel (source on the right under the AURA convention).
    """
    audio = _validate_binaural(audio)

    if sample_rate <= 0 or max_lag_seconds <= 0:
        raise ValueError("Sample rate and maximum lag must be positive.")

    left, right = audio

    if np.std(left) == 0 or np.std(right) == 0:
        raise ValueError("Both channels must contain signal.")

    left = left - np.mean(left)
    right = right - np.mean(right)

    max_lag = int(round(max_lag_seconds * sample_rate))
    lags = np.arange(-max_lag, max_lag + 1)

    correlations = []

    for lag in lags:
        if lag < 0:
            x = left[-lag:]
            y = right[:len(right) + lag]
        elif lag > 0:
            x = left[:-lag]
            y = right[lag:]
        else:
            x = left
            y = right

        denominator = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))

        correlations.append(
            np.sum(x * y) / denominator if denominator > 0 else 0.0
        )

    correlations = np.asarray(correlations)
    magnitudes = np.abs(correlations)

    peak = int(np.argmax(magnitudes))
    estimated_lag = float(lags[peak])

    if 0 < peak < len(magnitudes) - 1:
        y1, y2, y3 = magnitudes[peak - 1:peak + 2]
        denominator = y1 - 2 * y2 + y3

        if abs(denominator) > 1e-12:
            offset = 0.5 * (y1 - y3) / denominator
            estimated_lag += float(np.clip(offset, -1.0, 1.0))

    # Correct the cross-correlation lag convention.
    estimated_lag = -estimated_lag

    itd_seconds = estimated_lag / sample_rate

    return {
        "itd_us": itd_seconds * 1e6,
        "itd_samples": estimated_lag,
        "peak_correlation": float(magnitudes[peak]),
    }

def calculate_ild(audio):
    """
    Calculate interaural level difference.

    Positive ILD means the right channel has greater RMS level.
    """
    audio = _validate_binaural(audio)

    left_rms = np.sqrt(np.mean(audio[0] ** 2))
    right_rms = np.sqrt(np.mean(audio[1] ** 2))

    if left_rms == 0 or right_rms == 0:
        raise ValueError("Both channels must have non-zero RMS level.")

    ild_db = 20.0 * np.log10(right_rms / left_rms)

    return {
        "ild_db": float(ild_db),
        "left_rms": float(left_rms),
        "right_rms": float(right_rms),
    }


def calculate_iacc(audio, sample_rate=16000, max_lag_seconds=0.001):
    """
    Calculate maximum absolute normalized interaural correlation
    within the specified lag window.
    """
    audio = _validate_binaural(audio)

    left, right = audio
    left = left - np.mean(left)
    right = right - np.mean(right)

    max_lag = int(round(max_lag_seconds * sample_rate))
    correlations = []

    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x = left[-lag:]
            y = right[:len(right) + lag]
        elif lag > 0:
            x = left[:-lag]
            y = right[lag:]
        else:
            x = left
            y = right

        denominator = np.sqrt(np.sum(x ** 2) * np.sum(y ** 2))

        if denominator > 0:
            correlations.append(
                np.sum(x * y) / denominator
            )

    if not correlations:
        raise ValueError("Unable to calculate IACC.")

    return float(np.max(np.abs(correlations)))


def calculate_spatial_metrics(audio, sample_rate=16000):
    """Calculate the principal spatial measurements."""
    itd = estimate_itd(audio, sample_rate)
    ild = calculate_ild(audio)
    iacc = calculate_iacc(audio, sample_rate)

    return {
        **itd,
        **ild,
        "iacc": iacc,
    }
