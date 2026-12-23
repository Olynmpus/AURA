import numpy as np
import pytest

from src.features.voice_quality_features import extract_voice_quality_features


SAMPLE_RATE = 16000


def make_tone(frequency=150, duration=2.0, harmonics=False):
    t = np.arange(int(SAMPLE_RATE * duration)) / SAMPLE_RATE

    signal = np.sin(2 * np.pi * frequency * t)

    if harmonics:
        signal += 0.5 * np.sin(2 * np.pi * 2 * frequency * t)
        signal += 0.25 * np.sin(2 * np.pi * 3 * frequency * t)

    return 0.2 * signal


def test_estimates_fundamental_frequency():
    result = extract_voice_quality_features(make_tone(150))

    assert result["f0_mean_hz"] == pytest.approx(150, abs=5)
    assert result["f0_median_hz"] == pytest.approx(150, abs=5)


def test_extracts_f0_variability():
    result = extract_voice_quality_features(make_tone(150))

    assert result["f0_std_hz"] is not None
    assert result["f0_range_hz"] is not None


def test_extracts_harmonic_amplitudes():
    result = extract_voice_quality_features(
        make_tone(150, harmonics=True)
    )

    amplitudes = result["harmonic_amplitudes"]

    assert amplitudes[0] is not None
    assert amplitudes[1] is not None
    assert amplitudes[2] is not None
    assert amplitudes[0] > amplitudes[1] > amplitudes[2]


def test_extracts_h1_h2():
    result = extract_voice_quality_features(
        make_tone(150, harmonics=True)
    )

    assert result["h1_h2_db"] is not None


def test_extracts_spectral_tilt():
    result = extract_voice_quality_features(
        make_tone(150, harmonics=True)
    )

    assert result["spectral_tilt_db_per_octave"] is not None


def test_extracts_hnr():
    result = extract_voice_quality_features(make_tone(150))

    assert result["hnr_db"] is not None


def test_extracts_cpp():
    result = extract_voice_quality_features(make_tone(150))

    assert result["cpp"] is not None


def test_cycle_level_jitter_and_shimmer():
    result = extract_voice_quality_features(make_tone(150))

    assert result["jitter_local"] is not None
    assert result["shimmer_local"] is not None


def test_binaural_audio_returns_channel_features():
    left = make_tone(150)
    right = make_tone(200)

    result = extract_voice_quality_features(np.stack([left, right]))

    assert result["channel_count"] == 2
    assert result["f0_mean_hz_per_channel"][0] == pytest.approx(
        150, abs=5
    )
    assert result["f0_mean_hz_per_channel"][1] == pytest.approx(
        200, abs=5
    )


def test_silence_returns_undefined_features():
    result = extract_voice_quality_features(
        np.zeros(SAMPLE_RATE * 2)
    )

    assert result["f0_mean_hz"] is None
    assert result["hnr_db"] is None
    assert result["jitter_local"] is None


def test_non_finite_audio_raises_error():
    signal = make_tone()
    signal[100] = np.nan

    with pytest.raises(ValueError, match="finite"):
        extract_voice_quality_features(signal)


def test_empty_audio_raises_error():
    with pytest.raises(ValueError, match="empty"):
        extract_voice_quality_features(np.array([]))


def test_invalid_f0_range_raises_error():
    with pytest.raises(ValueError, match="F0 frequency range"):
        extract_voice_quality_features(
            make_tone(),
            fmin=400,
            fmax=60,
        )


def test_invalid_sample_rate_raises_error():
    with pytest.raises(ValueError, match="positive"):
        extract_voice_quality_features(
            make_tone(),
            sample_rate=0,
        )

def test_shimmer_increases_with_amplitude_modulation():
    sr = 16000
    duration = 2.0
    f0 = 150.0

    t = np.arange(int(sr * duration)) / sr

    stable = 0.2 * np.sin(2 * np.pi * f0 * t)

    envelope = 1.0 + 0.15 * np.sin(2 * np.pi * 3 * t)
    modulated = 0.2 * envelope * np.sin(2 * np.pi * f0 * t)

    stable_result = extract_voice_quality_features(stable, sr)
    modulated_result = extract_voice_quality_features(modulated, sr)

    assert modulated_result["shimmer_local"] > (
        stable_result["shimmer_local"] * 2
    )


def test_jitter_remains_stable_under_amplitude_modulation():
    sr = 16000
    duration = 2.0
    f0 = 150.0

    t = np.arange(int(sr * duration)) / sr

    stable = 0.2 * np.sin(2 * np.pi * f0 * t)

    envelope = 1.0 + 0.15 * np.sin(2 * np.pi * 3 * t)
    modulated = 0.2 * envelope * np.sin(2 * np.pi * f0 * t)

    stable_result = extract_voice_quality_features(stable, sr)
    modulated_result = extract_voice_quality_features(modulated, sr)

    assert abs(
        stable_result["jitter_local"] -
        modulated_result["jitter_local"]
    ) < 0.002

def test_extracts_praat_hnr():
    result = extract_voice_quality_features(make_tone(150))

    assert result["praat_hnr_db"] is not None
    assert np.isfinite(result["praat_hnr_db"])


def test_extracts_praat_jitter():
    result = extract_voice_quality_features(make_tone(150))

    assert result["praat_jitter_local"] is not None
    assert np.isfinite(result["praat_jitter_local"])


def test_extracts_praat_shimmer():
    result = extract_voice_quality_features(make_tone(150))

    assert result["praat_shimmer_local"] is not None
    assert np.isfinite(result["praat_shimmer_local"])


def test_praat_features_return_none_for_silence():
    result = extract_voice_quality_features(
        np.zeros(SAMPLE_RATE * 2)
    )

    assert result["praat_hnr_db"] is None
    assert result["praat_jitter_local"] is None
    assert result["praat_shimmer_local"] is None


def test_praat_features_support_stereo_audio():
    left = make_tone(150)
    right = make_tone(200)

    result = extract_voice_quality_features(
        np.stack([left, right])
    )

    assert result["praat_hnr_db_per_channel"][0] is not None
    assert result["praat_jitter_local_per_channel"][0] is not None
    assert result["praat_shimmer_local_per_channel"][0] is not None


@pytest.mark.parametrize("frequency", [100, 200, 250])
def test_f0_accuracy_across_frequency_range(frequency):
    result = extract_voice_quality_features(
        make_tone(frequency)
    )

    assert result["f0_mean_hz"] == pytest.approx(
        frequency, abs=5
    )
    assert result["f0_median_hz"] == pytest.approx(
        frequency, abs=5
    )


def test_f0_tracks_frequency_change():
    sr = SAMPLE_RATE
    duration = 1.0

    first = make_tone(150, duration)
    second = make_tone(220, duration)

    signal = np.concatenate([first, second])

    result = extract_voice_quality_features(signal)

    assert result["f0_mean_hz"] is not None
    assert result["f0_range_hz"] > 40
    assert result["f0_std_hz"] > 15


def test_harmonic_amplitudes_respond_to_harmonic_balance():
    sr = SAMPLE_RATE
    duration = 2.0
    f0 = 150.0

    t = np.arange(int(sr * duration)) / sr

    strong_second = 0.2 * (
        np.sin(2 * np.pi * f0 * t)
        + 0.8 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.4 * np.sin(2 * np.pi * 3 * f0 * t)
    )

    weak_second = 0.2 * (
        np.sin(2 * np.pi * f0 * t)
        + 0.2 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.1 * np.sin(2 * np.pi * 3 * f0 * t)
    )

    strong_result = extract_voice_quality_features(strong_second)
    weak_result = extract_voice_quality_features(weak_second)

    assert (
        strong_result["harmonic_amplitudes"][1]
        > weak_result["harmonic_amplitudes"][1]
    )

    assert strong_result["h1_h2_db"] < weak_result["h1_h2_db"]


def test_spectral_tilt_responds_to_harmonic_distribution():
    sr = SAMPLE_RATE
    duration = 2.0
    f0 = 150.0

    t = np.arange(int(sr * duration)) / sr

    bright_amplitudes = [1.0, 0.8, 0.6, 0.4, 0.2]
    dark_amplitudes = [1.0, 0.2, 0.08, 0.04, 0.02]

    bright = sum(
        amplitude * np.sin(
            2 * np.pi * harmonic * f0 * t
        )
        for harmonic, amplitude in enumerate(
            bright_amplitudes, start=1
        )
    )

    dark = sum(
        amplitude * np.sin(
            2 * np.pi * harmonic * f0 * t
        )
        for harmonic, amplitude in enumerate(
            dark_amplitudes, start=1
        )
    )

    bright_result = extract_voice_quality_features(bright)
    dark_result = extract_voice_quality_features(dark)

    assert bright_result["spectral_tilt_db_per_octave"] > (
        dark_result["spectral_tilt_db_per_octave"]
    )


def test_hnr_decreases_with_increasing_noise():
    rng = np.random.default_rng(42)

    clean = make_tone(150, duration=2.0)

    low_noise = clean + rng.normal(
        0, 0.01, size=clean.size
    )

    high_noise = clean + rng.normal(
        0, 0.08, size=clean.size
    )

    clean_result = extract_voice_quality_features(clean)
    low_result = extract_voice_quality_features(low_noise)
    high_result = extract_voice_quality_features(high_noise)

    assert clean_result["hnr_db"] is not None
    assert low_result["hnr_db"] is not None
    assert high_result["hnr_db"] is not None

    assert clean_result["hnr_db"] > low_result["hnr_db"]
    assert low_result["hnr_db"] > high_result["hnr_db"]


def test_cpp_decreases_with_increasing_noise():
    rng = np.random.default_rng(43)

    clean = make_tone(150, duration=2.0)

    low_noise = clean + rng.normal(
        0, 0.01, size=clean.size
    )

    high_noise = clean + rng.normal(
        0, 0.08, size=clean.size
    )

    clean_result = extract_voice_quality_features(clean)
    low_result = extract_voice_quality_features(low_noise)
    high_result = extract_voice_quality_features(high_noise)

    assert clean_result["cpp"] is not None
    assert low_result["cpp"] is not None
    assert high_result["cpp"] is not None

    assert clean_result["cpp"] > low_result["cpp"]
    assert low_result["cpp"] > high_result["cpp"]


def test_voice_features_are_stable_under_amplitude_scaling():
    signal = make_tone(150, duration=2.0)

    normal = extract_voice_quality_features(signal)
    reduced = extract_voice_quality_features(signal * 0.1)

    assert normal["f0_mean_hz"] == pytest.approx(
        reduced["f0_mean_hz"], abs=2
    )

    assert normal["hnr_db"] == pytest.approx(
        reduced["hnr_db"], abs=1
    )

    assert normal["jitter_local"] == pytest.approx(
        reduced["jitter_local"], abs=0.002
    )


def test_short_signal_does_not_crash():
    signal = make_tone(150, duration=0.05)

    result = extract_voice_quality_features(signal)

    assert isinstance(result, dict)
    assert result["channel_count"] == 1
    assert result["sample_rate"] == SAMPLE_RATE


def test_noise_only_signal_has_no_voiced_regions():
    rng = np.random.default_rng(44)

    signal = rng.normal(
        0, 0.05, size=2 * SAMPLE_RATE
    )

    result = extract_voice_quality_features(signal)

    assert result["f0_mean_hz"] is None
    assert result["jitter_local"] is None
    assert result["shimmer_local"] is None


def make_perturbed_tone(
    frequency=150,
    duration=2.0,
    jitter_std=0.01,
    shimmer_depth=0.0,
    seed=123,
):
    rng = np.random.default_rng(seed)
    sr = SAMPLE_RATE

    nominal_period = sr / frequency
    cycle_count = int(duration * frequency)

    periods = np.full(cycle_count, nominal_period)

    if jitter_std > 0:
        periods *= (
            1 + rng.normal(0, jitter_std, cycle_count)
        )

    amplitudes = np.ones(cycle_count)

    if shimmer_depth > 0:
        amplitudes += rng.normal(
            0, shimmer_depth, cycle_count
        )

    amplitudes = np.maximum(amplitudes, 0.1)

    signal = []

    for period, amplitude in zip(periods, amplitudes):
        samples = max(2, int(round(period)))

        phase = np.linspace(
            0, 2 * np.pi, samples, endpoint=False
        )

        signal.extend(
            0.2 * amplitude * np.sin(phase)
        )

    return np.asarray(signal, dtype=np.float64)


def test_jitter_increases_with_cycle_period_variation():
    stable = make_perturbed_tone(
        jitter_std=0,
        shimmer_depth=0,
    )

    perturbed = make_perturbed_tone(
        jitter_std=0.02,
        shimmer_depth=0,
    )

    stable_result = extract_voice_quality_features(stable)
    perturbed_result = extract_voice_quality_features(perturbed)

    assert stable_result["praat_jitter_local"] is not None
    assert perturbed_result["praat_jitter_local"] is not None

    assert perturbed_result["praat_jitter_local"] > (
        stable_result["praat_jitter_local"]
    )


def test_shimmer_increases_with_cycle_amplitude_variation():
    stable = make_perturbed_tone(
        jitter_std=0,
        shimmer_depth=0,
    )

    perturbed = make_perturbed_tone(
        jitter_std=0,
        shimmer_depth=0.08,
    )

    stable_result = extract_voice_quality_features(stable)
    perturbed_result = extract_voice_quality_features(perturbed)

    assert stable_result["praat_shimmer_local"] is not None
    assert perturbed_result["praat_shimmer_local"] is not None

    assert perturbed_result["praat_shimmer_local"] > (
        stable_result["praat_shimmer_local"]
    )


def test_smooth_amplitude_modulation_does_not_substantially_increase_praat_jitter():
    sr = SAMPLE_RATE
    duration = 2.0
    frequency = 150.0

    t = np.arange(int(sr * duration)) / sr

    stable = 0.2 * np.sin(2 * np.pi * frequency * t)

    envelope = 1.0 + 0.08 * np.sin(2 * np.pi * 2 * t)

    amplitude_modulated = (
        0.2 * envelope * np.sin(2 * np.pi * frequency * t)
    )

    stable_result = extract_voice_quality_features(stable)
    perturbed_result = extract_voice_quality_features(
        amplitude_modulated
    )

    assert stable_result["praat_jitter_local"] is not None
    assert perturbed_result["praat_jitter_local"] is not None

    assert perturbed_result["praat_jitter_local"] <= (
        stable_result["praat_jitter_local"] + 0.002
    )


def test_cycle_period_variation_does_not_dominate_praat_shimmer():
    stable = make_perturbed_tone(
        jitter_std=0,
        shimmer_depth=0,
    )

    perturbed = make_perturbed_tone(
        jitter_std=0.02,
        shimmer_depth=0,
    )

    stable_result = extract_voice_quality_features(stable)
    perturbed_result = extract_voice_quality_features(perturbed)

    assert perturbed_result["praat_shimmer_local"] <= (
        stable_result["praat_shimmer_local"] + 0.01
    )


def test_stereo_channels_preserve_different_harmonic_profiles():
    sr = SAMPLE_RATE
    duration = 2.0
    t = np.arange(int(sr * duration)) / sr

    channel_1 = 0.2 * (
        np.sin(2 * np.pi * 150 * t)
        + 0.8 * np.sin(2 * np.pi * 300 * t)
    )

    channel_2 = 0.2 * (
        np.sin(2 * np.pi * 150 * t)
        + 0.2 * np.sin(2 * np.pi * 300 * t)
    )

    stereo = np.vstack([channel_1, channel_2])

    result = extract_voice_quality_features(stereo)

    assert result["channel_count"] == 2

    assert len(result["h1_h2_db_per_channel"]) == 2

    assert (
        result["h1_h2_db_per_channel"][0]
        < result["h1_h2_db_per_channel"][1]
    )


def test_stereo_channels_preserve_different_noise_conditions():
    rng = np.random.default_rng(45)

    clean = make_tone(150, duration=2.0)

    noisy = clean + rng.normal(
        0, 0.08, size=clean.size
    )

    stereo = np.vstack([clean, noisy])

    result = extract_voice_quality_features(stereo)

    assert result["channel_count"] == 2

    assert result["hnr_db_per_channel"][0] > (
        result["hnr_db_per_channel"][1]
    )


def test_voicing_detector_identifies_sustained_tone():
    from src.features.voicing import detect_voiced_regions

    signal = make_tone(150, duration=2.0)

    result = detect_voiced_regions(signal)

    assert result["voiced_frame_count"] > 0
    assert len(result["regions"]) > 0
    assert result["f0_hz"].shape == result["voiced_mask"].shape


def test_voicing_detector_rejects_silence():
    from src.features.voicing import detect_voiced_regions

    signal = np.zeros(2 * SAMPLE_RATE)

    result = detect_voiced_regions(signal)

    assert result["voiced_frame_count"] == 0
    assert result["regions"] == []


def test_voicing_detector_rejects_noise_only():
    from src.features.voicing import detect_voiced_regions

    rng = np.random.default_rng(46)
    signal = rng.normal(0, 0.05, size=2 * SAMPLE_RATE)

    result = detect_voiced_regions(signal)

    assert result["voiced_frame_count"] == 0
    assert result["regions"] == []
