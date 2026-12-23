"""Voice-quality feature extraction for AURA."""

from __future__ import annotations
import parselmouth
import numpy as np
import librosa
from numpy.typing import ArrayLike
from scipy.signal import find_peaks, butter, sosfiltfilt, correlate
from src.features.voicing import detect_voiced_regions

LOG_FLOOR = 1e-10


def _validate_audio(audio: ArrayLike) -> np.ndarray:
    signal = np.asarray(audio, dtype=np.float64)

    if signal.ndim not in (1, 2):
        raise ValueError("Audio must be mono or channel-first.")

    if signal.size == 0:
        raise ValueError("Audio must not be empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Audio must contain finite values.")

    return signal


def _db(value: float) -> float:
    return float(20.0 * np.log10(max(abs(value), LOG_FLOOR)))


def _estimate_f0(
    signal: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    return librosa.yin(
        signal,
        fmin=fmin,
        fmax=fmax,
        sr=sample_rate,
        frame_length=frame_length,
        hop_length=hop_length,
    )


def _estimate_hnr(signal: np.ndarray, sample_rate: int) -> float | None:
    """Estimate HNR using autocorrelation of the voiced signal."""

    if np.std(signal) <= LOG_FLOOR:
        return None

    correlation = correlate(
        signal,
        signal,
        mode="full",
        method="fft",
    )
    correlation = correlation[len(signal) - 1:]

    if correlation[0] <= LOG_FLOOR:
        return None

    correlation = correlation / correlation[0]

    min_lag = max(1, int(sample_rate / 500))
    max_lag = min(len(correlation) - 1, int(sample_rate / 60))

    if max_lag <= min_lag:
        return None

    peak = float(np.max(correlation[min_lag:max_lag + 1]))
    peak = np.clip(peak, 0.0, 0.999999)

    if peak <= 0:
        return 0.0

    return float(10.0 * np.log10(peak / max(1.0 - peak, LOG_FLOOR)))


def _cycle_features(
    signal: np.ndarray,
    sample_rate: int,
    f0: float,
) -> tuple[float | None, float | None]:
    """Estimate local jitter and shimmer from detected waveform cycles."""

    if f0 <= 0:
        return None, None

    low = max(40.0, f0 * 0.65)
    high = min(sample_rate * 0.45, f0 * 1.5)

    if high <= low:
        return None, None

    sos = butter(
        3,
        [low, high],
        btype="bandpass",
        fs=sample_rate,
        output="sos",
    )

    try:
        filtered = sosfiltfilt(sos, signal)
    except ValueError:
        return None, None

    # Exclude filter-edge transients before detecting cycles.
    edge_samples = max(
        int(0.02 * sample_rate),
        int(3 * sample_rate / f0),
    )

    if len(filtered) <= 2 * edge_samples:
        return None, None

    filtered = filtered[edge_samples:-edge_samples]

    minimum_distance = max(1, int(sample_rate / (f0 * 1.5)))

    peaks, _ = find_peaks(
        filtered,
        distance=minimum_distance,
        prominence=max(np.std(filtered) * 0.1, LOG_FLOOR),
    )

    if len(peaks) < 4:
        return None, None

    periods = np.diff(peaks).astype(np.float64)
    amplitudes = filtered[peaks[:-1]]

    valid = periods > 0
    periods = periods[valid]
    amplitudes = np.abs(amplitudes[valid])

    if len(periods) < 3 or np.mean(periods) <= 0:
        return None, None

    jitter = float(
        np.mean(np.abs(np.diff(periods))) / np.mean(periods)
    )

    mean_amplitude = float(np.mean(amplitudes))

    if len(amplitudes) < 3 or mean_amplitude <= LOG_FLOOR:
        shimmer = None
    else:
        shimmer = float(
            np.mean(np.abs(np.diff(amplitudes))) / mean_amplitude
        )

    return jitter, shimmer


def _harmonic_features(
    signal: np.ndarray,
    sample_rate: int,
    f0: float,
) -> dict:
    """Estimate harmonic amplitudes and spectral descriptors."""

    window = np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(signal * window))
    frequencies = np.fft.rfftfreq(len(signal), 1.0 / sample_rate)

    harmonic_amplitudes = []

    for harmonic in range(1, 6):
        target = harmonic * f0

        if target >= sample_rate / 2:
            harmonic_amplitudes.append(None)
            continue

        mask = np.abs(frequencies - target) <= max(10.0, f0 * 0.08)

        if not np.any(mask):
            harmonic_amplitudes.append(None)
        else:
            harmonic_amplitudes.append(float(np.max(spectrum[mask])))

    h1 = harmonic_amplitudes[0]
    h2 = harmonic_amplitudes[1]

    h1_h2 = (
        _db(h1 / h2)
        if h1 is not None and h2 is not None and h2 > LOG_FLOOR
        else None
    )

    valid_harmonics = [
        (index + 1, value)
        for index, value in enumerate(harmonic_amplitudes)
        if value is not None and value > LOG_FLOOR
    ]

    if len(valid_harmonics) >= 2:
        harmonic_numbers = np.array(
            [item[0] for item in valid_harmonics], dtype=np.float64
        )
        harmonic_levels = np.array(
            [_db(item[1]) for item in valid_harmonics], dtype=np.float64
        )
        spectral_tilt = float(
            np.polyfit(np.log2(harmonic_numbers), harmonic_levels, 1)[0]
        )
    else:
        spectral_tilt = None

    return {
        "harmonic_amplitudes": harmonic_amplitudes,
        "h1_h2_db": h1_h2,
        "spectral_tilt_db_per_octave": spectral_tilt,
    }


def _estimate_cpp(signal: np.ndarray, sample_rate: int) -> float | None:
    """Estimate cepstral peak prominence using a log-spectrum cepstrum."""

    if np.std(signal) <= LOG_FLOOR:
        return None

    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    log_spectrum = np.log(np.maximum(spectrum, LOG_FLOOR))

    cepstrum = np.fft.irfft(log_spectrum)

    minimum_quefrency = int(sample_rate / 400)
    maximum_quefrency = int(sample_rate / 60)

    maximum_quefrency = min(maximum_quefrency, len(cepstrum) - 1)

    if maximum_quefrency <= minimum_quefrency:
        return None

    region = cepstrum[minimum_quefrency:maximum_quefrency + 1]

    if region.size == 0:
        return None

    peak = float(np.max(region))
    baseline = float(np.median(region))

    return float(peak - baseline)



def _estimate_cpp_praat(
    signal: np.ndarray,
    sample_rate: int,
) -> float | None:
    """Estimate smoothed cepstral peak prominence using Praat CPPS3."""

    minimum_duration = 6.0 / 60.0

    if signal.size < int(sample_rate * minimum_duration):
        return None

    if not np.all(np.isfinite(signal)) or np.std(signal) <= LOG_FLOOR:
        return None

    try:
        sound = parselmouth.Sound(
            signal.astype(np.float64),
            sampling_frequency=sample_rate,
        )

        power_cepstrogram = parselmouth.praat.call(
            sound,
            "To PowerCepstrogram",
            60.0,       # Pitch floor (Hz)
            0.002,      # Time step (s)
            5000.0,     # Maximum frequency (Hz)
            50.0,       # Pre-emphasis from (Hz)
        )

        cpps = parselmouth.praat.call(
            power_cepstrogram,
            "Get CPPS",
            False,          # Subtract trend before smoothing
            0.010,          # Time averaging window (s)
            0.001,          # Quefrency averaging window (s)
            60.0,           # Peak search pitch floor (Hz)
            330.0,          # Peak search pitch ceiling (Hz)
            0.05,           # Tolerance
            "Parabolic",    # Interpolation
            0.001,          # Trend line start quefrency (s)
            0.0,            # Trend line end (0 = end)
            "Straight",     # Trend type
            "Robust",       # Fit method
        )

        if np.isfinite(cpps):
            return float(cpps)

    except Exception:
        return None

    return None


def _praat_voice_quality_features(
    signal: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
) -> dict:
    """Extract voice-quality measurements using Praat."""

    result = {
        "praat_cpps": None,
        "praat_hnr_db": None,
        "praat_jitter_local": None,
        "praat_shimmer_local": None,
    }

    if signal.size < int(sample_rate * 0.10):
        return result

    try:
        sound = parselmouth.Sound(
            signal.astype(np.float64),
            sampling_frequency=sample_rate,
        )
    except Exception:
        return result

    cpps = _estimate_cpp_praat(signal, sample_rate)

    if cpps is not None:
        result["praat_cpps"] = cpps
        
    # Harmonics-to-noise ratio
    try:
        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=fmin,
            silence_threshold=0.1,
            periods_per_window=4.5,
        )

        hnr = parselmouth.praat.call(
            harmonicity,
            "Get mean",
            0,
            0,
        )

        if np.isfinite(hnr):
            result["praat_hnr_db"] = float(hnr)

    except Exception:
        pass

    # Point-process analysis for jitter and shimmer
    try:
        point_process = parselmouth.praat.call(
            sound,
            "To PointProcess (periodic, cc)",
            fmin,
            fmax,
        )

        jitter = parselmouth.praat.call(
            point_process,
            "Get jitter (local)",
            0,
            0,
            0.0001,
            0.02,
            1.3,
        )

        if np.isfinite(jitter):
            result["praat_jitter_local"] = float(jitter)

    except Exception:
        pass

    try:
        shimmer = parselmouth.praat.call(
            [sound, point_process],
            "Get shimmer (local)",
            0,
            0,
            0.0001,
            0.02,
            1.3,
            1.6,
        )

        if np.isfinite(shimmer):
            result["praat_shimmer_local"] = float(shimmer)

    except Exception:
        pass

    return result

def _extract_channel_features(
    signal: np.ndarray,
    sample_rate: int,
    fmin: float,
    fmax: float,
    frame_length: int,
    hop_length: int,
) -> dict:
    detection = detect_voiced_regions(
        signal,
        sample_rate=sample_rate,
        fmin=fmin,
        fmax=fmax,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    voiced = detection["f0_hz"][detection["voiced_mask"]]

    empty_result = {
        "f0_mean_hz": None,
        "f0_median_hz": None,
        "f0_std_hz": None,
        "f0_range_hz": None,
        "hnr_db": None,
        "harmonic_amplitudes": None,
        "h1_h2_db": None,
        "spectral_tilt_db_per_octave": None,
        "cpp": None,
        "jitter_local": None,
        "shimmer_local": None,
        "praat_hnr_db": None,
        "praat_jitter_local": None,
        "praat_shimmer_local": None,
        "praat_cpps": None,
    }

    if voiced.size == 0:
        return empty_result

    f0_mean = float(np.mean(voiced))

    # Use sufficiently long voiced regions for segment-level measures.
    valid_regions = []

    for region in detection["regions"]:
        if region["duration_seconds"] < 0.10:
            continue

        segment = signal[
            region["start_sample"]:region["end_sample"]
        ]

        if segment.size >= frame_length:
            valid_regions.append(segment)

    harmonic_results = []
    hnr_results = []
    cpp_results = []
    jitter_results = []
    shimmer_results = []
    praat_hnr_results = []
    praat_jitter_results = []
    praat_shimmer_results = []
    praat_cpps_results = []

    for segment in valid_regions:
        segment_f0 = float(np.median(
            _estimate_f0(
                segment,
                sample_rate,
                fmin,
                fmax,
                frame_length,
                hop_length,
            )
        ))

        if not np.isfinite(segment_f0):
            segment_f0 = f0_mean

        harmonic = _harmonic_features(
            segment, sample_rate, segment_f0
        )
        harmonic_results.append(harmonic)

        hnr = _estimate_hnr(segment, sample_rate)
        cpp = _estimate_cpp(segment, sample_rate)

        if hnr is not None:
            hnr_results.append(hnr)

        if cpp is not None:
            cpp_results.append(cpp)

        jitter, shimmer = _cycle_features(
            segment, sample_rate, segment_f0
        )

        if jitter is not None:
            jitter_results.append(jitter)

        if shimmer is not None:
            shimmer_results.append(shimmer)

        praat_features = _praat_voice_quality_features(
            segment,
            sample_rate,
            fmin,
            fmax,
        )

        if praat_features["praat_hnr_db"] is not None:
            praat_hnr_results.append(
                praat_features["praat_hnr_db"]
            )

        if praat_features["praat_jitter_local"] is not None:
            praat_jitter_results.append(
                praat_features["praat_jitter_local"]
            )

        if praat_features["praat_shimmer_local"] is not None:
            praat_shimmer_results.append(
                praat_features["praat_shimmer_local"]
            )

        if praat_features["praat_cpps"] is not None:
            praat_cpps_results.append(praat_features["praat_cpps"])


    def mean_or_none(values):
        return float(np.mean(values)) if values else None

    harmonic_amplitudes = None
    h1_h2_values = []
    tilt_values = []

    if harmonic_results:
        harmonic_amplitudes = []

        for index in range(5):
            values = [
                result["harmonic_amplitudes"][index]
                for result in harmonic_results
                if result["harmonic_amplitudes"][index] is not None
            ]

            harmonic_amplitudes.append(mean_or_none(values))

        h1_h2_values = [
            result["h1_h2_db"]
            for result in harmonic_results
            if result["h1_h2_db"] is not None
        ]

        tilt_values = [
            result["spectral_tilt_db_per_octave"]
            for result in harmonic_results
            if result["spectral_tilt_db_per_octave"] is not None
        ]

    return {
        "f0_mean_hz": f0_mean,
        "f0_median_hz": float(np.median(voiced)),
        "f0_std_hz": float(np.std(voiced)),
        "f0_range_hz": float(np.max(voiced) - np.min(voiced)),
        "hnr_db": mean_or_none(hnr_results),
        "harmonic_amplitudes": harmonic_amplitudes,
        "h1_h2_db": mean_or_none(h1_h2_values),
        "spectral_tilt_db_per_octave": mean_or_none(tilt_values),
        "cpp": mean_or_none(cpp_results),
        "jitter_local": mean_or_none(jitter_results),
        "shimmer_local": mean_or_none(shimmer_results),
        "praat_hnr_db": mean_or_none(praat_hnr_results),
        "praat_jitter_local": mean_or_none(praat_jitter_results),
        "praat_shimmer_local": mean_or_none(praat_shimmer_results),
        "praat_cpps": mean_or_none(praat_cpps_results),
    }


def extract_voice_quality_features(
    audio: ArrayLike,
    sample_rate: int = 16000,
    fmin: float = 60.0,
    fmax: float = 400.0,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> dict:
    """Extract voice-quality features from mono or channel-first audio."""

    signal = _validate_audio(audio)

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")

    if fmin <= 0 or fmax <= fmin or fmax >= sample_rate / 2:
        raise ValueError("Invalid F0 frequency range.")

    if frame_length < 4 or hop_length < 1:
        raise ValueError("Invalid frame or hop length.")

    if signal.ndim == 1:
        channels = signal[np.newaxis, :]
    else:
        channels = signal

    results = [
        _extract_channel_features(
            channel,
            sample_rate,
            fmin,
            fmax,
            frame_length,
            hop_length,
        )
        for channel in channels
    ]

    output = {}

    for key in results[0]:
        values = [result[key] for result in results]

        if key == "harmonic_amplitudes":
            output[key] = values[0] if len(values) == 1 else [
                (
                    float(np.mean([
                        channel[index]
                        for channel in values
                        if channel[index] is not None
                    ]))
                    if any(
                        channel[index] is not None
                        for channel in values
                    )
                    else None
                )
                for index in range(5)
            ]
            output[f"{key}_per_channel"] = values
            continue

        valid = [value for value in values if value is not None]

        output[key] = float(np.mean(valid)) if valid else None
        output[f"{key}_per_channel"] = values

    output["channel_count"] = len(channels)
    output["sample_rate"] = sample_rate

    return output
