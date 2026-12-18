from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path("outputs/day01/datasets_v2/scene_metadata.csv")
OUTPUT = Path("outputs/day02")
SEED = 42


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    metadata = pd.read_csv(SOURCE)

    required = {"scene_id", "speech_utterance_id", "speaker_id"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")

    rng = np.random.default_rng(SEED)
    validation_ids = []

    for speaker_id, group in metadata.groupby("speaker_id"):
        utterances = np.sort(group["speech_utterance_id"].unique())

        if len(utterances) < 2:
            raise ValueError(
                f"Insufficient utterances for speaker {speaker_id}"
            )

        selected = rng.choice(utterances, size=1, replace=False)
        validation_ids.extend(selected.tolist())

    validation_ids = set(validation_ids)

    split = metadata[
        ["scene_id", "speech_utterance_id", "speaker_id"]
    ].copy()

    split["split"] = split["speech_utterance_id"].apply(
        lambda x: "validation" if x in validation_ids else "train"
    )

    train_ids = set(
        split.loc[split["split"] == "train", "speech_utterance_id"]
    )
    val_ids = set(
        split.loc[split["split"] == "validation", "speech_utterance_id"]
    )

    assert train_ids.isdisjoint(val_ids)
    assert len(train_ids) == 20
    assert len(val_ids) == 5

    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / "data_split.csv"

    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. "
            "Inspect it before deciding whether to replace it."
        )

    split.to_csv(destination, index=False)

    print("DAY 2 DATA SPLIT")
    print("================")
    print(f"Random seed:       {SEED}")
    print(f"Training utterances:   {len(train_ids)}")
    print(f"Validation utterances: {len(val_ids)}")
    print(f"Training scenes:   {(split['split'] == 'train').sum()}")
    print(f"Validation scenes: {(split['split'] == 'validation').sum()}")
    print("\nSplit by speaker:")
    print(
        split.groupby(["speaker_id", "split"])["speech_utterance_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    print("\nUtterance overlap:", len(train_ids & val_ids))
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
