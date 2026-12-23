"""Reproducible noise generation for AURA speech metric benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

NoiseType = Literal["white", "pink"]


@dataclass(frozen=True)
class NoiseMixture:
    reference: NDArray[np.float64]
    mixture: NDArray[np.float64]
    noise: NDArray[np.float64]
    noise_type: str
    requested_snr_db: float
    measured_snr_db: float
    seed: int
    common_gain: float


def _validate_reference(reference: NDArray) -> NDArray[np.float64]:
    signal = np.asarray(reference, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Reference must be mono (one-dimensional).")

    if signal.size == 0:
        raise ValueError("Reference must not be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Reference contains NaN or infinite values.")

    rms = float(np.sqrt(np.mean(signal**2)))

    if rms <= 1e-12:
        raise ValueError("Reference must not be silent.")

    return signal


def _unit_rms(signal: NDArray[np.float64]) -> NDArray[np.float64]:
    rms = float(np.sqrt(np.mean(signal**2)))

    if rms <= 1e-12:
        raise ValueError("Generated noise has negligible energy.")

    return signal / rms


def generate_noise(
    length: int,
    noise_type: NoiseType,
    seed: int,
) -> NDArray[np.float64]:
    """Generate deterministic unit-RMS white or pink noise."""

    if length < 2:
        raise ValueError("Noise length must be at least two samples.")

    if noise_type not in ("white", "pink"):
        raise ValueError(f"Unsupported noise type: {noise_type}")

    rng = np.random.default_rng(seed)
    white = rng.standard_normal(length).astype(np.float64)

    if noise_type == "white":
        return _unit_rms(white)

    # Pink noise: power spectral density approximately proportional to 1/f.
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(length)

    shaping = np.zeros_like(frequencies)
    shaping[1:] = 1.0 / np.sqrt(frequencies[1:])

    pink = np.fft.irfft(spectrum * shaping, n=length)

    return _unit_rms(pink)


def measure_snr_db(
    reference: NDArray,
    noise: NDArray,
) -> float:
    """Measure SNR from the RMS powers of reference and noise."""

    reference = np.asarray(reference, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)

    if reference.shape != noise.shape:
        raise ValueError("Reference and noise must have identical shapes.")

    signal_rms = float(np.sqrt(np.mean(reference**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))

    if signal_rms <= 1e-12 or noise_rms <= 1e-12:
        raise ValueError("Cannot measure SNR with silent signals.")

    return float(20.0 * np.log10(signal_rms / noise_rms))


def mix_at_snr(
    reference: NDArray,
    snr_db: float,
    noise_type: NoiseType,
    seed: int,
) -> NoiseMixture:
    """Mix noise at a requested SNR without independent normalisation.

    If the mixture would exceed the permitted peak amplitude, the same
    gain is applied to reference, noise and mixture. This preserves SNR.
    """

    reference = _validate_reference(reference)

    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")

    noise = generate_noise(
        length=reference.size,
        noise_type=noise_type,
        seed=seed,
    )

    reference_rms = float(np.sqrt(np.mean(reference**2)))
    target_noise_rms = reference_rms / (10.0 ** (snr_db / 20.0))

    noise = noise * target_noise_rms
    mixture = reference + noise

    measured_snr = measure_snr_db(reference, noise)

    peak = float(
        max(
            np.max(np.abs(reference)),
            np.max(np.abs(noise)),
            np.max(np.abs(mixture)),
        )
    )

    common_gain = min(1.0, 0.99 / peak)

    reference = reference * common_gain
    noise = noise * common_gain
    mixture = mixture * common_gain

    return NoiseMixture(
        reference=reference.astype(np.float64),
        mixture=mixture.astype(np.float64),
        noise=noise.astype(np.float64),
        noise_type=noise_type,
        requested_snr_db=float(snr_db),
        measured_snr_db=measure_snr_db(reference, noise),
        seed=int(seed),
        common_gain=float(common_gain),
    )
