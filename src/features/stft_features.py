"""Complex STFT features for binaural auditory scenes."""

import numpy as np
from scipy.signal import stft, istft


SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 256
OVERLAP = N_FFT - HOP_LENGTH
FREQUENCY_BINS = N_FFT // 2 + 1
FEATURES_PER_FRAME = 2 * FREQUENCY_BINS * 2


def binaural_stft(audio, sample_rate=SAMPLE_RATE):
    """
    Convert binaural audio into a real-valued representation
    of its complex STFT.

    Input shape: (2, samples)
    Output shape: (frames, 1028)
    """
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim != 2 or audio.shape[0] != 2:
        raise ValueError("Expected binaural audio with shape (2, samples).")

    if audio.shape[1] == 0:
        raise ValueError("Audio cannot be empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains non-finite values.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    spectra = []

    for channel in range(2):
        _, _, spectrum = stft(
            audio[channel],
            fs=sample_rate,
            window="hann",
            nperseg=N_FFT,
            noverlap=OVERLAP,
            nfft=N_FFT,
            boundary="zeros",
            padded=True,
        )
        spectra.append(spectrum)

    spectra = np.stack(spectra, axis=0)

    # (ears, frequencies, frames, real/imaginary)
    components = np.stack(
        [spectra.real, spectra.imag],
        axis=-1,
    )

    # (frames, ears, frequencies, real/imaginary)
    components = components.transpose(2, 0, 1, 3)

    features = components.reshape(
        components.shape[0],
        FEATURES_PER_FRAME,
    )

    return features.astype(np.float32)


def features_to_complex_stft(features):
    """Convert model features back into complex STFT coefficients."""
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2:
        raise ValueError("Expected features with shape (frames, features).")

    if features.shape[1] != FEATURES_PER_FRAME:
        raise ValueError(
            f"Expected {FEATURES_PER_FRAME} features per frame."
        )

    if not np.all(np.isfinite(features)):
        raise ValueError("Features contain non-finite values.")

    components = features.reshape(
        features.shape[0],
        2,
        FREQUENCY_BINS,
        2,
    )

    components = components.transpose(1, 2, 0, 3)

    return (
        components[..., 0] + 1j * components[..., 1]
    ).astype(np.complex64)


def binaural_istft(
    spectrum,
    sample_rate=SAMPLE_RATE,
    original_length=None,
):
    """Reconstruct binaural waveforms from complex STFT coefficients."""
    spectrum = np.asarray(spectrum)

    expected_shape = (2, FREQUENCY_BINS)

    if spectrum.ndim != 3 or spectrum.shape[:2] != expected_shape:
        raise ValueError(
            "Expected complex STFT with shape (2, 257, frames)."
        )

    reconstructed = []

    for channel in range(2):
        _, waveform = istft(
            spectrum[channel],
            fs=sample_rate,
            window="hann",
            nperseg=N_FFT,
            noverlap=OVERLAP,
            nfft=N_FFT,
            input_onesided=True,
            boundary=True,
        )
        reconstructed.append(waveform)

    result = np.stack(reconstructed, axis=0)

    if original_length is not None:
        if original_length <= 0:
            raise ValueError("Original length must be positive.")

        result = result[:, :original_length]

        if result.shape[1] < original_length:
            result = np.pad(
                result,
                ((0, 0), (0, original_length - result.shape[1])),
            )

    return result.astype(np.float32)
