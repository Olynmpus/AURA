import numpy as np
import pytest

from src.audio.spatial import fractional_delay, render_binaural


def test_fractional_delay_preserves_length():
    signal = np.zeros(100, dtype=np.float32)
    signal[20] = 1.0

    delayed = fractional_delay(signal, 3.0)

    assert len(delayed) == len(signal)
    assert np.argmax(delayed) == 23


def test_centre_source_has_identical_channels():
    signal = np.random.default_rng(42).normal(size=16000).astype(np.float32)

    result = render_binaural(signal, azimuth_deg=0)

    assert result.shape == (2, 16000)
    np.testing.assert_allclose(result[0], result[1])


def test_right_source_has_left_ear_delay():
    signal = np.zeros(200, dtype=np.float32)
    signal[50] = 1.0

    result = render_binaural(
        signal,
        sample_rate=16000,
        azimuth_deg=90,
    )

    assert np.argmax(result[0]) > np.argmax(result[1])


def test_left_source_has_right_ear_delay():
    signal = np.zeros(200, dtype=np.float32)
    signal[50] = 1.0

    result = render_binaural(
        signal,
        sample_rate=16000,
        azimuth_deg=-90,
    )

    assert np.argmax(result[1]) > np.argmax(result[0])


def test_renderer_rejects_invalid_azimuth():
    signal = np.ones(100, dtype=np.float32)

    with pytest.raises(ValueError):
        render_binaural(signal, azimuth_deg=120)


def test_renderer_rejects_stereo_input():
    signal = np.ones((2, 100), dtype=np.float32)

    with pytest.raises(ValueError):
        render_binaural(signal)


def test_fractional_delay_preserves_sinusoidal_amplitude():
    sample_rate = 16000
    duration = 2.0
    delay = 5.2

    t = np.arange(int(sample_rate * duration)) / sample_rate

    for frequency in [1000, 4000, 7000]:
        signal = np.sin(2 * np.pi * frequency * t).astype(
            np.float32
        )

        delayed = fractional_delay(signal, delay)

        # Exclude filter boundary transients.
        start = 100
        end = -100

        original_rms = np.sqrt(
            np.mean(signal[start:end] ** 2)
        )

        delayed_rms = np.sqrt(
            np.mean(delayed[start:end] ** 2)
        )

        assert delayed_rms == pytest.approx(
            original_rms,
            rel=0.005,
        )


def test_fractional_delay_rejects_non_finite_delay():
    signal = np.ones(100, dtype=np.float32)

    with pytest.raises(ValueError):
        fractional_delay(signal, np.nan)
