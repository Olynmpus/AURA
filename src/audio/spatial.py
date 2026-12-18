"""Simplified binaural rendering using controlled ITD and ILD cues."""

import numpy as np
from scipy.signal import butter, sosfilt



def fractional_delay(
    signal: np.ndarray,
    delay_samples: float,
) -> np.ndarray:
    """
    Apply a windowed-sinc fractional delay.

    Positive delay moves the signal later in time.
    Output length is preserved.

    Uses a Kaiser-windowed sinc FIR approximation.
    """
    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1:
        raise ValueError("Input signal must be mono.")

    if not np.isfinite(delay_samples):
        raise ValueError("Delay must be finite.")

    if len(signal) == 0:
        raise ValueError("Input signal cannot be empty.")

    delay_samples = float(delay_samples)

    # Use sufficient filter support for the requested delay.
    half_length = max(16, int(np.ceil(abs(delay_samples))) + 16)

    offsets = np.arange(
        -half_length,
        half_length + 1,
        dtype=np.float64,
    )

    window = np.kaiser(len(offsets), beta=8.6)

    kernel = np.sinc(offsets - delay_samples) * window

    # Preserve DC gain.
    kernel /= np.sum(kernel)

    # Full convolution followed by length-preserving extraction.
    filtered = np.convolve(signal, kernel, mode="full")

    start = half_length
    delayed = filtered[start:start + len(signal)]

    return delayed.astype(np.float32)

def render_binaural(
    mono: np.ndarray,
    sample_rate: int = 16000,
    azimuth_deg: float = 0.0,
    max_itd_seconds: float = 0.00065,
) -> np.ndarray:
    """
    Render a mono signal into two channels using simplified ITD and ILD.

    Convention:
        Positive azimuth = source to the listener's right.
        Negative azimuth = source to the listener's left.
        Channel 0 = left ear.
        Channel 1 = right ear.

    Returns:
        Float32 array with shape (2, samples).

    Note:
        This is a controlled experimental renderer, not a measured HRTF model.
    """
    mono = np.asarray(mono, dtype=np.float32)

    if mono.ndim != 1:
        raise ValueError("Input signal must be mono.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if not -90.0 <= azimuth_deg <= 90.0:
        raise ValueError("Azimuth must be between -90 and +90 degrees.")

    if len(mono) == 0:
        raise ValueError("Input signal cannot be empty.")

    angle = np.deg2rad(azimuth_deg)
    itd_seconds = max_itd_seconds * np.sin(angle)
    itd_samples = abs(itd_seconds) * sample_rate

    left = mono.copy()
    right = mono.copy()

    # A source on the right reaches the right ear first.
    if azimuth_deg > 0:
        left = fractional_delay(left, itd_samples)
    elif azimuth_deg < 0:
        right = fractional_delay(right, itd_samples)

    # Simplified frequency-dependent attenuation at the far ear.
    # This approximates head-shadow effects; it is not an HRTF.
    if abs(azimuth_deg) > 0:
        shadow_strength = abs(np.sin(angle))
        cutoff_hz = 8000.0 - (3000.0 * shadow_strength)
        cutoff_hz = min(cutoff_hz, sample_rate * 0.49)

        sos = butter(
            2,
            cutoff_hz,
            btype="lowpass",
            fs=sample_rate,
            output="sos",
        )

        if azimuth_deg > 0:
            left = sosfilt(sos, left).astype(np.float32)
        else:
            right = sosfilt(sos, right).astype(np.float32)

    return np.stack((left, right)).astype(np.float32)
