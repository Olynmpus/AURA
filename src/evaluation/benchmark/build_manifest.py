"""Build a reproducible speech benchmark manifest from LibriSpeech."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


EXPECTED_SAMPLE_RATE = 16000
MIN_DURATION_SECONDS = 1.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def collect_recordings(dataset_root: Path) -> tuple[dict, list]:
    """Read transcript files and validate corresponding audio files."""

    recordings_by_speaker: dict[str, list[dict]] = {}
    rejected = []

    transcript_files = sorted(dataset_root.rglob("*.trans.txt"))

    if not transcript_files:
        raise FileNotFoundError(
            f"No transcript files found under {dataset_root}"
        )

    for transcript_file in transcript_files:
        for line_number, line in enumerate(
            transcript_file.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            parts = line.split(maxsplit=1)

            if len(parts) != 2:
                rejected.append({
                    "transcript_file": str(transcript_file),
                    "line": line_number,
                    "reason": "Invalid transcript line",
                })
                continue

            utterance_id, transcript = parts
            audio_file = transcript_file.parent / f"{utterance_id}.flac"

            if not audio_file.is_file():
                rejected.append({
                    "utterance_id": utterance_id,
                    "reason": "Matching FLAC file not found",
                })
                continue

            try:
                info = sf.info(str(audio_file))
            except Exception as exc:
                rejected.append({
                    "utterance_id": utterance_id,
                    "reason": f"Audio metadata error: {exc}",
                })
                continue

            duration = info.frames / info.samplerate

            if info.samplerate != EXPECTED_SAMPLE_RATE:
                reason = "Unexpected sample rate"
            elif info.channels != 1:
                reason = "Audio is not mono"
            elif duration < MIN_DURATION_SECONDS:
                reason = "Recording shorter than minimum duration"
            else:
                reason = None

            if reason:
                rejected.append({
                    "utterance_id": utterance_id,
                    "reason": reason,
                })
                continue

            speaker_id = utterance_id.split("-")[0]

            recordings_by_speaker.setdefault(
                speaker_id, []
            ).append({
                "speaker_id": speaker_id,
                "utterance_id": utterance_id,
                "transcript": transcript,
                "audio_path": str(audio_file),
                "duration_seconds": round(duration, 6),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "frames": info.frames,
                "audio_sha256": sha256_file(audio_file),
            })

    return recordings_by_speaker, rejected


def build_manifest(
    dataset_root: Path,
    output_dir: Path,
    speaker_count: int = 3,
    utterances_per_speaker: int = 3,
    seed: int = 20261223,
) -> dict:
    recordings, rejected = collect_recordings(dataset_root)

    eligible = {
        speaker: sorted(items, key=lambda item: item["utterance_id"])
        for speaker, items in recordings.items()
        if len(items) >= utterances_per_speaker
    }

    if len(eligible) < speaker_count:
        raise RuntimeError(
            f"Only {len(eligible)} eligible speakers found; "
            f"{speaker_count} required."
        )

    rng = np.random.default_rng(seed)

    speaker_ids = sorted(eligible)
    selected_speakers = sorted(
        rng.choice(
            speaker_ids,
            size=speaker_count,
            replace=False,
        ).tolist()
    )

    selected = []

    for speaker_id in selected_speakers:
        candidates = eligible[speaker_id]

        indices = rng.choice(
            len(candidates),
            size=utterances_per_speaker,
            replace=False,
        )

        for index in sorted(indices):
            selected.append(candidates[int(index)])

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "speech_manifest.csv"
    audit_path = output_dir / "manifest_audit.json"

    fields = [
        "speaker_id",
        "utterance_id",
        "transcript",
        "audio_path",
        "duration_seconds",
        "sample_rate",
        "channels",
        "frames",
        "audio_sha256",
    ]

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)

    audit = {
        "dataset": "LibriSpeech dev-clean-2",
        "dataset_root": str(dataset_root.resolve()),
        "sample_rate": EXPECTED_SAMPLE_RATE,
        "minimum_duration_seconds": MIN_DURATION_SECONDS,
        "seed": seed,
        "requested_speakers": speaker_count,
        "requested_utterances_per_speaker": utterances_per_speaker,
        "selected_speakers": selected_speakers,
        "selected_recordings": len(selected),
        "eligible_speakers": len(eligible),
        "transcript_files_found": len(
            list(dataset_root.rglob("*.trans.txt"))
        ),
        "rejected_recordings": len(rejected),
        "rejection_reasons": rejected,
        "manifest_file": manifest_path.name,
    }

    audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/experiments/speech_benchmark"),
    )
    parser.add_argument("--speakers", type=int, default=3)
    parser.add_argument("--utterances", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261223)

    args = parser.parse_args()

    audit = build_manifest(
        dataset_root=args.dataset,
        output_dir=args.output,
        speaker_count=args.speakers,
        utterances_per_speaker=args.utterances,
        seed=args.seed,
    )

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
