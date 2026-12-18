from src.data.speech_loader import prepare_subset

if __name__ == "__main__":
    prepare_subset(
        speakers_count=5,
        recordings_per_speaker=5,
        seed=42,
        min_duration=2.0,
        max_duration=8.0,
    )
