"""Audio preparation and controlled speech/noise mixing."""

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def load_mono(path, target_rate=16000):
    """Load audio, convert to mono and resample if required."""
    audio, sample_rate = sf.read(path, dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if audio.ndim != 1 or len(audio) == 0:
        raise ValueError("Audio must be a non-empty mono signal.")

    if sample_rate != target_rate:
        from scipy.signal import resample_poly
        from math import gcd

        divisor = gcd(target_rate, sample_rate)
        audio = resample_poly(
            audio,
            target_rate // divisor,
            sample_rate // divisor,
        ).astype(np.float32)

    return audio.astype(np.float32)


def fit_duration(audio, sample_rate=16000, duration_seconds=4.0):
    """Crop or zero-pad audio to a fixed duration."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim != 1:
        raise ValueError("Audio must be mono.")

    target_length = int(sample_rate * duration_seconds)

    if target_length <= 0:
        raise ValueError("Duration must be positive.")

    if len(audio) >= target_length:
        return audio[:target_length].copy()

    return np.pad(
        audio,
        (0, target_length - len(audio)),
    ).astype(np.float32)


def generate_noise(
    length,
    sample_rate=16000,
    noise_type="white",
    seed=42,
):
    """Generate reproducible white or band-limited noise."""
    if length <= 0:
        raise ValueError("Length must be positive.")

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(length).astype(np.float32)

    if noise_type == "white":
        pass
    elif noise_type == "band_limited":
        sos = butter(
            4,
            [200, 6000],
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        noise = sosfilt(sos, noise).astype(np.float32)
    else:
        raise ValueError(
            "noise_type must be 'white' or 'band_limited'."
        )

    peak = np.max(np.abs(noise))

    if peak == 0:
        raise ValueError("Generated noise has zero amplitude.")

    return (noise / peak).astype(np.float32)


def scale_noise_to_snr(speech, noise, snr_db):
    """Scale noise to achieve a specified input signal-to-noise ratio."""
    speech = np.asarray(speech, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)

    if speech.ndim != 1 or noise.ndim != 1:
        raise ValueError("Speech and noise must be mono.")

    if speech.shape != noise.shape:
        raise ValueError("Speech and noise must have equal lengths.")

    speech_power = np.mean(speech.astype(np.float64) ** 2)
    noise_power = np.mean(noise.astype(np.float64) ** 2)

    if speech_power <= 0 or noise_power <= 0:
        raise ValueError("Speech and noise must have non-zero power.")

    target_noise_power = (
        speech_power / (10.0 ** (snr_db / 10.0))
    )

    scale = np.sqrt(target_noise_power / noise_power)

    return (noise * scale).astype(np.float32)


def calculate_snr(speech, noise):
    """Calculate signal-to-noise ratio in dB."""
    speech_power = np.mean(
        np.asarray(speech, dtype=np.float64) ** 2
    )
    noise_power = np.mean(
        np.asarray(noise, dtype=np.float64) ** 2
    )

    if speech_power <= 0 or noise_power <= 0:
        raise ValueError("Signals must have non-zero power.")

    return float(10.0 * np.log10(speech_power / noise_power))


def mix_speech_noise(speech, noise, snr_db):
    """Return speech, scaled noise and their unclipped mixture."""
    speech = np.asarray(speech, dtype=np.float32)
    scaled_noise = scale_noise_to_snr(
        speech,
        noise,
        snr_db,
    )

    mixture = speech + scaled_noise

    return {
        "speech": speech,
        "noise": scaled_noise,
        "mixture": mixture.astype(np.float32),
        "input_snr_db": calculate_snr(speech, scaled_noise),
    }
