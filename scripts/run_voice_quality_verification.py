
"""
AURA Voice Quality Features
Initial Technical Verification — Synthetic Signal Generation

Stage 1:
    Generate controlled synthetic signals for Experiments 1 and 2.
    Save signals and experimental metadata for reproducibility.

No feature extraction is performed in this stage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SAMPLE_RATE = 16000
STANDARD_DURATION = 3.0
BASE_FREQUENCY = 150.0
RANDOM_SEED = 20261223

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "voice_quality_verification"
    / "results"
)

SIGNAL_FILE = OUTPUT_DIR / "synthetic_signals.npz"
METADATA_FILE = OUTPUT_DIR / "experiment_metadata.json"


# ---------------------------------------------------------
# Basic signal generation
# ---------------------------------------------------------

def make_tone(
    frequency: float,
    duration: float = STANDARD_DURATION,
    amplitude: float = 0.2,
) -> np.ndarray:
    """Generate a pure sinusoidal signal."""

    sample_count = round(SAMPLE_RATE * duration)
    time = np.arange(sample_count) / SAMPLE_RATE

    return amplitude * np.sin(
        2 * np.pi * frequency * time
    )


def make_harmonic_signal(
    amplitudes: list[float],
    frequency: float = BASE_FREQUENCY,
    duration: float = STANDARD_DURATION,
) -> np.ndarray:
    """Generate a signal with controlled harmonic amplitudes."""

    time = np.arange(
        round(SAMPLE_RATE * duration)
    ) / SAMPLE_RATE

    signal = np.zeros_like(time)

    for harmonic, amplitude in enumerate(
        amplitudes, start=1
    ):
        signal += amplitude * np.sin(
            2 * np.pi * harmonic * frequency * time
        )

    return 0.2 * signal


def add_noise_at_snr(
    signal: np.ndarray,
    snr_db: float,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Add Gaussian noise at a specified measured SNR."""

    rng = np.random.default_rng(seed)

    signal_rms = np.sqrt(np.mean(signal ** 2))

    noise = rng.normal(size=signal.shape)
    noise_rms = np.sqrt(np.mean(noise ** 2))

    target_noise_rms = (
        signal_rms / (10 ** (snr_db / 20))
    )

    noise *= target_noise_rms / noise_rms

    output = signal + noise

    measured_snr = 20 * np.log10(
        signal_rms / np.sqrt(np.mean(noise ** 2))
    )

    return output, float(measured_snr)


# ---------------------------------------------------------
# Perturbed periodic signals
# ---------------------------------------------------------

def make_perturbed_signal(
    frequency: float = BASE_FREQUENCY,
    duration: float = STANDARD_DURATION,
    jitter_cv: float = 0.0,
    shimmer_cv: float = 0.0,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, dict]:
    """
    Generate a continuous-phase signal with controlled
    cycle-period and cycle-amplitude variation.

    Jitter and shimmer inputs represent target coefficients
    of variation. Realised values are recorded separately.
    """

    rng = np.random.default_rng(seed)

    sample_count = round(SAMPLE_RATE * duration)
    nominal_period = SAMPLE_RATE / frequency

    cycle_count = int(round(duration * frequency))

    periods = nominal_period * (
        1 + rng.normal(0, jitter_cv, cycle_count)
    )

    periods = np.maximum(periods, nominal_period * 0.5)

    # Normalise total duration while preserving relative variation.
    periods *= sample_count / np.sum(periods)

    amplitudes = 1 + rng.normal(
        0, shimmer_cv, cycle_count
    )

    amplitudes = np.maximum(amplitudes, 0.1)
    amplitudes /= np.mean(amplitudes)

    boundaries = np.concatenate([
        [0.0],
        np.cumsum(periods),
    ])

    sample_positions = np.arange(sample_count)

    cycle_indices = np.searchsorted(
        boundaries[1:],
        sample_positions,
        side="right",
    )

    cycle_indices = np.minimum(
        cycle_indices,
        cycle_count - 1,
    )

    cycle_phase = (
        sample_positions - boundaries[cycle_indices]
    ) / periods[cycle_indices]

    phase = 2 * np.pi * cycle_phase

    cycle_midpoints = (
        boundaries[:-1] + boundaries[1:]
    ) / 2

    envelope = np.interp(
        sample_positions,
        cycle_midpoints,
        amplitudes,
        left=amplitudes[0],
        right=amplitudes[-1],
    )

    signal = 0.2 * envelope * np.sin(phase)

    actual_jitter_cv = float(
        np.std(periods) / np.mean(periods)
    )

    actual_shimmer_cv = float(
        np.std(amplitudes) / np.mean(amplitudes)
    )

    metadata = {
        "target_jitter_cv": jitter_cv,
        "actual_jitter_cv": actual_jitter_cv,
        "target_shimmer_cv": shimmer_cv,
        "actual_shimmer_cv": actual_shimmer_cv,
        "cycle_count": cycle_count,
    }

    return signal.astype(np.float64), metadata


# ---------------------------------------------------------
# Experiment assembly
# ---------------------------------------------------------

def generate_experiment_signals() -> tuple[dict, list]:
    """Generate all predefined experimental conditions."""

    signals = {}
    records = []

    def register(
        signal_id: str,
        experiment: str,
        condition: str,
        signal: np.ndarray,
        parameters: dict,
        additional_metadata: dict | None = None,
    ) -> None:

        signals[signal_id] = signal

        record = {
            "signal_id": signal_id,
            "experiment": experiment,
            "condition": condition,
            "sample_rate": SAMPLE_RATE,
            "sample_count": int(signal.shape[-1]),
            "duration_seconds": (
                signal.shape[-1] / SAMPLE_RATE
            ),
            "shape": list(signal.shape),
            "parameters": parameters,
        }

        if additional_metadata:
            record.update(additional_metadata)

        records.append(record)

    # -----------------------------------------------------
    # Experiment 1A: Fundamental frequency
    # -----------------------------------------------------

    for frequency in [100, 150, 200, 250]:

        signal = make_tone(frequency)

        register(
            f"E1_F0_{frequency}",
            "Experiment 1",
            "Fundamental frequency",
            signal,
            {"input_f0_hz": frequency},
        )

    # -----------------------------------------------------
    # Experiment 1B: Harmonic structure
    # -----------------------------------------------------

    harmonic_profiles = {
        "A": [1.00, 0.80, 0.60, 0.40, 0.20],
        "B": [1.00, 0.50, 0.25, 0.125, 0.063],
        "C": [1.00, 0.20, 0.10, 0.050, 0.025],
    }

    for profile, amplitudes in harmonic_profiles.items():

        signal = make_harmonic_signal(amplitudes)

        register(
            f"E1_HARMONIC_{profile}",
            "Experiment 1",
            "Harmonic structure",
            signal,
            {
                "input_f0_hz": BASE_FREQUENCY,
                "harmonic_amplitudes": amplitudes,
            },
        )

    # -----------------------------------------------------
    # Experiment 1C: Noise contamination
    # -----------------------------------------------------

    clean_signal = make_harmonic_signal(
        harmonic_profiles["A"]
    )

    register(
        "E1_NOISE_CLEAN",
        "Experiment 1",
        "Noise contamination",
        clean_signal,
        {"input_snr_db": None},
    )

    for index, snr in enumerate([20, 10, 5, 0]):

        noisy_signal, measured_snr = add_noise_at_snr(
            clean_signal,
            snr,
            RANDOM_SEED + index,
        )

        register(
            f"E1_NOISE_{snr}DB",
            "Experiment 1",
            "Noise contamination",
            noisy_signal,
            {"target_snr_db": snr},
            {"measured_snr_db": measured_snr},
        )

    # -----------------------------------------------------
    # Experiment 2A: Stable baseline
    # -----------------------------------------------------

    stable_signal, stable_metadata = make_perturbed_signal()

    register(
        "E2_BASELINE",
        "Experiment 2",
        "Stable periodic signal",
        stable_signal,
        {"input_f0_hz": BASE_FREQUENCY},
        stable_metadata,
    )

    # -----------------------------------------------------
    # Experiment 2B: Jitter
    # -----------------------------------------------------

    for index, jitter in enumerate([0.005, 0.01, 0.02]):

        signal, metadata = make_perturbed_signal(
            jitter_cv=jitter,
            seed=RANDOM_SEED + 10 + index,
        )

        register(
            f"E2_JITTER_{jitter:.3f}",
            "Experiment 2",
            "Period perturbation",
            signal,
            {"target_jitter_cv": jitter},
            metadata,
        )

    # -----------------------------------------------------
    # Experiment 2C: Shimmer
    # -----------------------------------------------------

    for index, shimmer in enumerate([0.02, 0.05, 0.10]):

        signal, metadata = make_perturbed_signal(
            shimmer_cv=shimmer,
            seed=RANDOM_SEED + 20 + index,
        )

        register(
            f"E2_SHIMMER_{shimmer:.2f}",
            "Experiment 2",
            "Amplitude perturbation",
            signal,
            {"target_shimmer_cv": shimmer},
            metadata,
        )

    # -----------------------------------------------------
    # Experiment 2D: Combined perturbation
    # -----------------------------------------------------

    signal, metadata = make_perturbed_signal(
        jitter_cv=0.01,
        shimmer_cv=0.05,
        seed=RANDOM_SEED + 30,
    )

    register(
        "E2_COMBINED",
        "Experiment 2",
        "Combined perturbation",
        signal,
        {
            "target_jitter_cv": 0.01,
            "target_shimmer_cv": 0.05,
        },
        metadata,
    )

    # -----------------------------------------------------
    # Experiment 2E: Amplitude variation
    # -----------------------------------------------------

    for scale in [1.0, 0.1, 0.01]:

        signal = stable_signal * scale

        register(
            f"E2_AMPLITUDE_{scale}",
            "Experiment 2",
            "Recording amplitude",
            signal,
            {"amplitude_scale": scale},
        )

    # Short-duration signal
    short_signal = make_tone(
        BASE_FREQUENCY,
        duration=0.05,
    )

    register(
        "E2_SHORT",
        "Experiment 2",
        "Short recording",
        short_signal,
        {"duration_seconds": 0.05},
    )

    # Stereo signal
    channel_1 = make_tone(150)
    channel_2 = make_tone(200)

    stereo_signal = np.vstack([
        channel_1,
        channel_2,
    ])

    register(
        "E2_STEREO",
        "Experiment 2",
        "Stereo recording",
        stereo_signal,
        {"channel_1_f0_hz": 150, "channel_2_f0_hz": 200},
    )

    return signals, records


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------

def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    signals, records = generate_experiment_signals()

    np.savez_compressed(
        SIGNAL_FILE,
        **signals,
    )

    metadata = {
        "project": "AURA Voice Quality Features",
        "purpose": "Initial synthetic technical verification",
        "sample_rate": SAMPLE_RATE,
        "standard_duration_seconds": STANDARD_DURATION,
        "random_seed": RANDOM_SEED,
        "signal_count": len(records),
        "experiments": records,
    }

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("\nAURA SYNTHETIC SIGNAL GENERATION")
    print("--------------------------------")
    print(f"Signals generated: {len(signals)}")
    print(f"Sampling rate: {SAMPLE_RATE} Hz")
    print(f"Signal archive: {SIGNAL_FILE}")
    print(f"Metadata file: {METADATA_FILE}")

    print("\nConditions by experiment:")

    for experiment in ["Experiment 1", "Experiment 2"]:

        count = sum(
            record["experiment"] == experiment
            for record in records
        )

        print(f"  {experiment}: {count} signals")

    print("\nGeneration complete.")


if __name__ == "__main__":
    main()
