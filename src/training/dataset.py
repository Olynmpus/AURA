"""Load and prepare leakage-resistant binaural scene datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.features.stft_features import binaural_stft


SAMPLE_RATE = 16000
EXPECTED_FEATURES = 1028


class FeatureNormalizer:
    """Feature-wise normalisation fitted exclusively on training data."""

    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, features):
        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 3:
            raise ValueError(
                "Expected features with shape (scenes, frames, features)."
            )

        if not np.all(np.isfinite(features)):
            raise ValueError("Training features contain non-finite values.")

        flattened = features.reshape(-1, features.shape[-1])

        self.mean = flattened.mean(axis=0)
        self.std = flattened.std(axis=0)

        # Prevent division by zero for constant features.
        self.std = np.maximum(self.std, 1e-6)

        return self

    def transform(self, features):
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalizer must be fitted first.")

        features = np.asarray(features, dtype=np.float32)

        if features.shape[-1] != len(self.mean):
            raise ValueError("Feature dimension does not match normalizer.")

        normalized = (features - self.mean) / self.std

        return normalized.astype(np.float32)


class BinauralSceneDataset(Dataset):
    """PyTorch dataset containing normalized binaural scene features."""

    def __init__(self, features, metadata):
        if len(features) != len(metadata):
            raise ValueError("Feature and metadata counts do not match.")

        self.features = np.ascontiguousarray(
            features, dtype=np.float32
        )
        self.metadata = metadata.reset_index(drop=True)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return {
            "features": torch.from_numpy(self.features[index]),
            "scene_id": self.metadata.loc[index, "scene_id"],
            "utterance_id": self.metadata.loc[
                index, "speech_utterance_id"
            ],
        }


def _load_mixture_features(audio_path):
    """Load one mixture WAV and extract its binaural STFT features."""

    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Unexpected sample rate in {audio_path}: {sample_rate}"
        )

    if audio.shape[1] != 2:
        raise ValueError(
            f"Expected stereo binaural audio in {audio_path}."
        )

    return binaural_stft(audio.T, sample_rate)


def prepare_day02_datasets(project_root=Path(".")):
    """
    Load Day 2 scenes, fit normalisation on training scenes only,
    and return training and validation datasets.
    """

    project_root = Path(project_root).resolve()

    metadata_path = (
        project_root / "outputs/day01/datasets_v2/scene_metadata.csv"
    )
    split_path = project_root / "outputs/day02/data_split.csv"
    audio_dir = project_root / "outputs/day01/datasets_v2/audio"

    for path in (metadata_path, split_path, audio_dir):
        if not path.exists():
            raise FileNotFoundError(path)

    metadata = pd.read_csv(metadata_path)
    split = pd.read_csv(split_path)

    required = {
        "scene_id",
        "speech_utterance_id",
        "speaker_id",
    }

    if not required.issubset(metadata.columns):
        raise ValueError("Scene metadata is missing required columns.")

    if not required.union({"split"}).issubset(split.columns):
        raise ValueError("Split file is missing required columns.")

    if metadata["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene IDs in scene metadata.")

    if split["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene IDs in split file.")

    if set(metadata["scene_id"]) != set(split["scene_id"]):
        raise ValueError("Split scene IDs do not match dataset metadata.")

    merged = metadata.merge(
        split[["scene_id", "speech_utterance_id", "speaker_id", "split"]],
        on="scene_id",
        how="left",
        suffixes=("_metadata", "_split"),
        validate="one_to_one",
    )

    if not (
        merged["speech_utterance_id_metadata"]
        == merged["speech_utterance_id_split"]
    ).all():
        raise ValueError("Utterance IDs disagree between metadata and split.")

    if not (
        merged["speaker_id_metadata"] == merged["speaker_id_split"]
    ).all():
        raise ValueError("Speaker IDs disagree between metadata and split.")

    merged = merged.rename(columns={
        "speech_utterance_id_metadata": "speech_utterance_id",
        "speaker_id_metadata": "speaker_id",
    })

    if not set(merged["split"]).issubset({"train", "validation"}):
        raise ValueError("Unexpected split label.")

    train = merged[merged["split"] == "train"].copy()
    validation = merged[merged["split"] == "validation"].copy()

    train_utterances = set(train["speech_utterance_id"])
    validation_utterances = set(validation["speech_utterance_id"])

    if train_utterances.intersection(validation_utterances):
        raise ValueError("Utterance leakage detected.")

    def extract_scenes(frame):
        features = []

        for scene_id in frame["scene_id"]:
            path = audio_dir / f"{scene_id}_mixture.wav"
            features.append(_load_mixture_features(path))

        shapes = {item.shape for item in features}

        if len(shapes) != 1:
            raise ValueError("Scene feature shapes are inconsistent.")

        return np.stack(features).astype(np.float32)

    train_features = extract_scenes(train)
    validation_features = extract_scenes(validation)

    if train_features.shape[-1] != EXPECTED_FEATURES:
        raise ValueError("Unexpected feature dimension.")

    normalizer = FeatureNormalizer()
    normalizer.fit(train_features)

    train_normalized = normalizer.transform(train_features)
    validation_normalized = normalizer.transform(validation_features)

    train_dataset = BinauralSceneDataset(
        train_normalized, train
    )
    validation_dataset = BinauralSceneDataset(
        validation_normalized, validation
    )

    return train_dataset, validation_dataset, normalizer
