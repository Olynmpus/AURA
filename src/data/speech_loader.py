"""Select a reproducible subset of LibriSpeech recordings."""

from pathlib import Path
import csv
import random

import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CORPUS_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "librispeech"
    / "LibriSpeech"
    / "dev-clean-2"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "speech_subset.csv"
)


def load_transcripts(corpus_root: Path) -> dict:
    """Read LibriSpeech chapter transcription files."""
    transcripts = {}

    for transcript_file in corpus_root.rglob("*.trans.txt"):
        with transcript_file.open(
            "r", encoding="utf-8"
        ) as file:
            for line in file:
                parts = line.strip().split(" ", 1)

                if len(parts) == 2:
                    utterance_id, text = parts
                    transcripts[utterance_id] = text

    return transcripts


def prepare_subset(
    speakers_count: int = 5,
    recordings_per_speaker: int = 5,
    seed: int = 42,
    min_duration: float = 2.0,
    max_duration: float = 8.0,
) -> list:
    """Select recordings and save their metadata."""

    if not CORPUS_ROOT.exists():
        raise FileNotFoundError(
            f"LibriSpeech directory not found: {CORPUS_ROOT}"
        )

    transcripts = load_transcripts(CORPUS_ROOT)

    recordings = list(CORPUS_ROOT.rglob("*.flac"))

    if not recordings:
        raise RuntimeError("No FLAC recordings found.")

    candidates = {}

    for audio_path in recordings:
        speaker_id = audio_path.relative_to(
            CORPUS_ROOT
        ).parts[0]

        utterance_id = audio_path.stem

        if utterance_id not in transcripts:
            continue

        info = sf.info(str(audio_path))
        duration = info.duration

        if not min_duration <= duration <= max_duration:
            continue

        if info.channels != 1:
            continue

        candidates.setdefault(speaker_id, []).append({
            "speaker_id": speaker_id,
            "utterance_id": utterance_id,
            "audio_path": str(
                audio_path.relative_to(PROJECT_ROOT)
            ),
            "transcript": transcripts[utterance_id],
            "sample_rate": info.samplerate,
            "duration_seconds": round(duration, 4),
            "channels": info.channels,
        })

    eligible_speakers = sorted(
        speaker
        for speaker, items in candidates.items()
        if len(items) >= recordings_per_speaker
    )

    if len(eligible_speakers) < speakers_count:
        raise RuntimeError(
            "Not enough speakers with sufficient recordings."
        )

    rng = random.Random(seed)

    selected_speakers = sorted(
        rng.sample(eligible_speakers, speakers_count)
    )

    selected = []

    for speaker in selected_speakers:
        speaker_recordings = sorted(
            candidates[speaker],
            key=lambda item: item["utterance_id"],
        )

        chosen = rng.sample(
            speaker_recordings,
            recordings_per_speaker,
        )

        selected.extend(chosen)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=selected[0].keys(),
        )
        writer.writeheader()
        writer.writerows(selected)

    print("AURA speech subset prepared")
    print("---------------------------")
    print(f"Available recordings: {len(recordings)}")
    print(f"Eligible speakers:    {len(eligible_speakers)}")
    print(f"Selected speakers:    {selected_speakers}")
    print(f"Selected recordings:  {len(selected)}")
    print(f"Manifest:             {OUTPUT_PATH}")

    return selected


if __name__ == "__main__":
    prepare_subset()
