"""Causal mono-to-binaural convolution using measured HRIRs."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from .loader import HRIRDatabase


def render_mono_hrir(
    mono: np.ndarray,
    database: HRIRDatabase,
    aura_azimuth_deg: float,
    *,
    elevation_deg: float = 0.0,
    radius_m: float | None = None,
    tolerance_deg: float = 0.01,
) -> np.ndarray:
    """Render a mono source to binaural audio using one measured HRIR pair.

    Parameters
    ----------
    mono:
        Mono source waveform with shape (samples,).
    database:
        Loaded and (if needed) resampled SOFA HRIR database.
    aura_azimuth_deg:
        AURA convention: negative=left, positive=right.
    elevation_deg:
        SOFA elevation in degrees. Initial AURA conditions use 0 degrees.
    radius_m:
        Optional source radius for disambiguating repeated positions.

    Returns
    -------
    np.ndarray
        Float32 binaural waveform with shape (2, samples + taps - 1),
        ordered left then right. Full convolution is retained, including the
        natural HRIR onset and response tail. No ear-specific gain or peak
        alignment is applied.
    """
    source = np.asarray(mono)
    if source.ndim != 1:
        raise ValueError(f"Expected mono source shape (samples,), got {source.shape}.")
    if source.size == 0:
        raise ValueError("Mono source must not be empty.")
    if not np.all(np.isfinite(source)):
        raise ValueError("Mono source contains non-finite values.")

    source = np.asarray(source, dtype=np.float32)
    measurement = database.lookup(
        aura_azimuth_deg,
        elevation_deg=elevation_deg,
        radius_m=radius_m,
        tolerance_deg=tolerance_deg,
    )

    left = fftconvolve(source, measurement.hrir[0], mode="full")
    right = fftconvolve(source, measurement.hrir[1], mode="full")
    binaural = np.stack((left, right), axis=0)
    return np.asarray(binaural, dtype=np.float32)
