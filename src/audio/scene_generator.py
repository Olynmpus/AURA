"""Generate reproducible, controlled binaural auditory scenes."""

import csv
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.mixing import (
    fit_duration,
    generate_noise,
    load_mono,
)
from src.audio.spatial import render_binaural


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = PROJECT_ROOT / "data/metadata/speech_subset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs/day01/datasets"

SAMPLE_RATE = 16000
DURATION_SECONDS = 4.0

AZIMUTHS = [-60, -30, 0, 30, 60]
SNR_LEVELS = [-12, -8, -6, -4, -2, 0, 2, 4, 6, 8, 12]
EXPECTED_SCENES = len(AZIMUTHS) * len(SNR_LEVELS)

def binaural_power(signal):
    """Calculate average power across both binaural channels."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 2 or signal.shape[0] != 2:
        raise ValueError("Expected binaural audio with shape (2, samples).")

    return float(np.mean(signal ** 2))


def calculate_binaural_snr(speech, noise):
    """Calculate overall and per-ear binaural SNR."""
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)

    if speech.shape != noise.shape or speech.ndim != 2:
        raise ValueError("Speech and noise must have matching binaural shapes.")

    speech_power = binaural_power(speech)
    noise_power = binaural_power(noise)

    if speech_power <= 0 or noise_power <= 0:
        raise ValueError("Speech and noise must have non-zero power.")

    overall = 10.0 * np.log10(speech_power / noise_power)

    per_ear = []
    for channel in range(2):
        sp = np.mean(speech[channel] ** 2)
        npow = np.mean(noise[channel] ** 2)

        if sp <= 0 or npow <= 0:
            per_ear.append(float("nan"))
        else:
            per_ear.append(float(10.0 * np.log10(sp / npow)))

    return float(overall), per_ear[0], per_ear[1]


def scale_binaural_noise_to_snr(speech, noise, target_snr_db):
    """Scale a binaural noise source to a target average binaural SNR."""
    speech_power = binaural_power(speech)
    noise_power = binaural_power(noise)

    if speech_power <= 0 or noise_power <= 0:
        raise ValueError("Speech and noise must have non-zero power.")

    target_noise_power = speech_power / (10.0 ** (target_snr_db / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)

    return (noise * scale).astype(np.float32)


def generate_scenes(
    manifest_path=MANIFEST_PATH,
    output_dir=OUTPUT_DIR,
    seed=42,
):
    """Generate a balanced set of 25 binaural speech/noise scenes."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open(encoding="utf-8") as file:
        recordings = list(csv.DictReader(file))

    if len(recordings) != 25:
        raise ValueError(
            f"Expected 25 speech recordings, found {len(recordings)}."
        )

    rng = random.Random(seed)

    # Group recordings by speaker to maintain balanced representation.
    speaker_groups = {}

    for recording in recordings:
        speaker_groups.setdefault(
            recording["speaker_id"], []
        ).append(recording)

    speaker_ids = sorted(speaker_groups)

    if len(speaker_ids) != 5:
        raise ValueError(
            f"Expected 5 speakers, found {len(speaker_ids)}."
        )

    for speaker in speaker_ids:
        rng.shuffle(speaker_groups[speaker])

    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    metadata = []

    for index in range(EXPECTED_SCENES):

        # Each azimuth is tested at every SNR level.
        azimuth_index = index // len(SNR_LEVELS)
        snr_index = index % len(SNR_LEVELS)

        speech_azimuth = AZIMUTHS[azimuth_index]
        noise_azimuth = -speech_azimuth
        target_snr = SNR_LEVELS[snr_index]

        # Rotate speakers evenly across all 55 conditions.
        speaker_index = index % len(speaker_ids)
        speaker_id = speaker_ids[speaker_index]

        speaker_recordings = speaker_groups[speaker_id]

        # Cycle through each speaker's five recordings.
        recording_index = (
            index // len(speaker_ids)
        ) % len(speaker_recordings)

        recording = speaker_recordings[recording_index]

        scene_seed = seed + index

        speech_path = PROJECT_ROOT / recording["audio_path"]
        speech = load_mono(speech_path, SAMPLE_RATE)
        speech = fit_duration(
            speech,
            SAMPLE_RATE,
            DURATION_SECONDS,
        )

        noise = generate_noise(
            length=len(speech),
            sample_rate=SAMPLE_RATE,
            noise_type="band_limited",
            seed=scene_seed,
        )

        # Render sources independently to preserve source-level ground truth.
        speech_binaural = render_binaural(
            speech,
            sample_rate=SAMPLE_RATE,
            azimuth_deg=speech_azimuth,
        )

        noise_binaural = render_binaural(
            noise,
            sample_rate=SAMPLE_RATE,
            azimuth_deg=noise_azimuth,
        )

        noise_binaural = scale_binaural_noise_to_snr(
            speech_binaural,
            noise_binaural,
            target_snr,
        )

        mixture = speech_binaural + noise_binaural

        measured_snr, left_snr, right_snr = calculate_binaural_snr(
            speech_binaural,
            noise_binaural,
        )

        scene_id = f"scene_{index + 1:03d}"

        # Store the two sources and the mixture separately.
        sf.write(
            audio_dir / f"{scene_id}_speech.wav",
            speech_binaural.T,
            SAMPLE_RATE,
            subtype="FLOAT",
        )
        sf.write(
            audio_dir / f"{scene_id}_noise.wav",
            noise_binaural.T,
            SAMPLE_RATE,
            subtype="FLOAT",
        )
        sf.write(
            audio_dir / f"{scene_id}_mixture.wav",
            mixture.T,
            SAMPLE_RATE,
            subtype="FLOAT",
        )

        metadata.append({
            "scene_id": scene_id,
            "speech_utterance_id": recording["utterance_id"],
            "speaker_id": recording["speaker_id"],
            "speech_source_path": recording["audio_path"],
            "sample_rate": SAMPLE_RATE,
            "duration_seconds": DURATION_SECONDS,
            "speech_azimuth_deg": speech_azimuth,
            "noise_azimuth_deg": noise_azimuth,
            "target_snr_db": target_snr,
            "measured_binaural_snr_db": round(measured_snr, 4),
            "measured_left_snr_db": round(left_snr, 4),
            "measured_right_snr_db": round(right_snr, 4),
            "noise_type": "band_limited_synthetic",
            "renderer": "simplified_itd_ild",
            "renderer_version": "2.0",
            "fractional_delay_method": "kaiser_windowed_sinc",
            "random_seed": scene_seed,
        })

    metadata_path = output_dir / "scene_metadata.csv"

    with metadata_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=metadata[0].keys(),
        )
        writer.writeheader()
        writer.writerows(metadata)

    print("AURA binaural scenes generated")
    print("------------------------------")
    print(f"Scenes:       {len(metadata)}")
    print(f"Audio files:  {len(metadata) * 3}")
    print(f"Sample rate:  {SAMPLE_RATE} Hz")
    print(f"Duration:     {DURATION_SECONDS} seconds")
    print(f"Metadata:     {metadata_path}")
    print(f"Audio:        {audio_dir}")

    return metadata


if __name__ == "__main__":
    generate_scenes()
