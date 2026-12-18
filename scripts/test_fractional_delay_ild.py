import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfiltfilt

from src.audio.spatial import fractional_delay, render_binaural

SAMPLE_RATE = 16000
DURATION = 4
RNG_SEED = 42

BANDS = {
    "125-500": (125, 500),
    "500-2000": (500, 2000),
    "2000-4000": (2000, 4000),
    "4000-7500": (4000, 7500),
}

def make_broadband_noise():
    rng = np.random.default_rng(RNG_SEED)
    signal = rng.normal(
        0, 1, SAMPLE_RATE * DURATION
    ).astype(np.float32)

    sos = butter(
        4, [100, 7500],
        btype="bandpass",
        fs=SAMPLE_RATE,
        output="sos",
    )
    return sosfiltfilt(sos, signal).astype(np.float32)

def ild_db(left, right):
    left_rms = np.sqrt(np.mean(left ** 2))
    right_rms = np.sqrt(np.mean(right ** 2))
    return 20 * np.log10((right_rms + 1e-12) / (left_rms + 1e-12))

def band_ild(left, right, low, high):
    sos = butter(
        4, [low, high],
        btype="bandpass",
        fs=SAMPLE_RATE,
        output="sos",
    )
    left_band = sosfiltfilt(sos, left)
    right_band = sosfiltfilt(sos, right)
    return ild_db(left_band, right_band)

def main():
    mono = make_broadband_noise()
    results = []

    for azimuth in [30, 60, -30, -60]:
        angle = np.deg2rad(azimuth)
        delay = abs(0.00065 * np.sin(angle) * SAMPLE_RATE)
        shadow_strength = abs(np.sin(angle))
        cutoff = min(
            8000 - 3000 * shadow_strength,
            SAMPLE_RATE * 0.49,
        )

        # Reference: low-pass filtering without fractional delay.
        sos = butter(
            2, cutoff,
            btype="lowpass",
            fs=SAMPLE_RATE,
            output="sos",
        )
        filtered = sosfilt(sos, mono).astype(np.float32)

        # Fractional delay alone.
        delayed = fractional_delay(mono, delay)

        # Full renderer.
        rendered = render_binaural(
            mono,
            sample_rate=SAMPLE_RATE,
            azimuth_deg=azimuth,
        )

        if azimuth > 0:
            lowpass_left, lowpass_right = filtered, mono
            delay_left, delay_right = delayed, mono
        else:
            lowpass_left, lowpass_right = mono, filtered
            delay_left, delay_right = mono, delayed

        for band, (low, high) in BANDS.items():
            results.extend([
                {
                    "azimuth": azimuth,
                    "band": band,
                    "condition": "lowpass_only",
                    "ild_db": band_ild(
                        lowpass_left, lowpass_right, low, high
                    ),
                },
                {
                    "azimuth": azimuth,
                    "band": band,
                    "condition": "fractional_delay_only",
                    "ild_db": band_ild(
                        delay_left, delay_right, low, high
                    ),
                },
                {
                    "azimuth": azimuth,
                    "band": band,
                    "condition": "full_renderer",
                    "ild_db": band_ild(
                        rendered[0], rendered[1], low, high
                    ),
                },
            ])

    df = pd.DataFrame(results)
    print("\nFREQUENCY-BAND ILD (dB)")
    print(
        df.pivot_table(
            index=["azimuth", "band"],
            columns="condition",
            values="ild_db",
        ).round(3).to_string()
    )

    output = "outputs/day01/fractional_delay_ild_comparison.csv"
    df.to_csv(output, index=False)
    print(f"\nSaved: {output}")

if __name__ == "__main__":
    main()
