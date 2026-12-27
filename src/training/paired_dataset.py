"""Paired noisy-mixture / clean-speech dataset for AURA experiments.

This module is intentionally separate from ``dataset.py``. It uses the
streaming STFT implementation so training and streaming inference share the
same causal feature representation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.features.streaming.batch import binaural_causal_stft
from src.features.streaming.config import (
    StreamingSTFTConfig,
    get_streaming_config,
)
from src.training.dataset import FeatureNormalizer


SAMPLE_RATE = 16000
_REQUIRED_METADATA_COLUMNS = {
    "scene_id",
    "speech_utterance_id",
    "speaker_id",
}
_REQUIRED_SPLIT_COLUMNS = _REQUIRED_METADATA_COLUMNS | {"split"}
_VALID_SPLITS = {"train", "validation"}


def _resolve_config(config: str | StreamingSTFTConfig) -> StreamingSTFTConfig:
    if isinstance(config, str):
        resolved = get_streaming_config(config)
    elif isinstance(config, StreamingSTFTConfig):
        resolved = config
    else:
        raise TypeError("config must be a configuration name or StreamingSTFTConfig.")

    if resolved.sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"AURA paired scenes must use {SAMPLE_RATE} Hz; "
            f"configuration uses {resolved.sample_rate} Hz."
        )
    return resolved


def _load_binaural_audio(audio_path: Path) -> np.ndarray:
    """Load one 16 kHz, two-channel WAV and return shape (2, samples)."""
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)

    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Unexpected sample rate in {audio_path}: {sample_rate}; "
            f"expected {SAMPLE_RATE}."
        )
    if audio.shape[1] != 2:
        raise ValueError(
            f"Expected two binaural channels in {audio_path}; "
            f"found {audio.shape[1]}."
        )
    if audio.shape[0] == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Audio contains non-finite values: {audio_path}")

    return np.ascontiguousarray(audio.T, dtype=np.float32)


def _merge_and_validate_metadata(
    metadata: pd.DataFrame,
    split: pd.DataFrame,
) -> pd.DataFrame:
    """Validate one-to-one scene mapping and utterance-level split integrity."""
    missing_metadata = _REQUIRED_METADATA_COLUMNS - set(metadata.columns)
    missing_split = _REQUIRED_SPLIT_COLUMNS - set(split.columns)
    if missing_metadata:
        raise ValueError(
            f"Scene metadata is missing columns: {sorted(missing_metadata)}"
        )
    if missing_split:
        raise ValueError(
            f"Split file is missing columns: {sorted(missing_split)}"
        )

    if metadata["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene IDs in scene metadata.")
    if split["scene_id"].duplicated().any():
        raise ValueError("Duplicate scene IDs in split file.")

    metadata_scenes = set(metadata["scene_id"])
    split_scenes = set(split["scene_id"])
    if metadata_scenes != split_scenes:
        missing = sorted(metadata_scenes - split_scenes)
        unexpected = sorted(split_scenes - metadata_scenes)
        raise ValueError(
            "Split scene IDs do not match dataset metadata. "
            f"Missing from split: {missing}; unexpected in split: {unexpected}."
        )

    split_columns = split[
        ["scene_id", "speech_utterance_id", "speaker_id", "split"]
    ].rename(
        columns={
            "speech_utterance_id": "speech_utterance_id_split",
            "speaker_id": "speaker_id_split",
        }
    )

    merged = metadata.merge(
        split_columns,
        on="scene_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if not (
        merged["speech_utterance_id"] == merged["speech_utterance_id_split"]
    ).all():
        raise ValueError("Utterance IDs disagree between metadata and split file.")
    if not (merged["speaker_id"] == merged["speaker_id_split"]).all():
        raise ValueError("Speaker IDs disagree between metadata and split file.")

    merged = merged.drop(
        columns=["speech_utterance_id_split", "speaker_id_split"]
    )

    observed_splits = set(merged["split"].dropna().unique())
    if observed_splits != _VALID_SPLITS or merged["split"].isna().any():
        raise ValueError(
            "Expected exactly 'train' and 'validation' split labels; "
            f"found {sorted(observed_splits)}."
        )

    # A source utterance may create multiple acoustic scenes, but all those
    # scenes must stay in one split. Its speaker assignment must also be stable.
    split_counts = merged.groupby("speech_utterance_id")["split"].nunique()
    if (split_counts > 1).any():
        leaking_utterances = split_counts[split_counts > 1].index.tolist()
        raise ValueError(
            "Utterance leakage detected across train/validation: "
            f"{leaking_utterances}"
        )

    speaker_counts = merged.groupby("speech_utterance_id")["speaker_id"].nunique()
    if (speaker_counts > 1).any():
        raise ValueError("A speech utterance is assigned to multiple speakers.")

    return merged


def _extract_paired_scenes(
    frame: pd.DataFrame,
    audio_dir: Path,
    config: StreamingSTFTConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract aligned mixture and clean-speech features for selected scenes."""
    mixture_features = []
    target_features = []

    for scene_id in frame["scene_id"]:
        scene_id = str(scene_id)
        mixture_path = audio_dir / f"{scene_id}_mixture.wav"
        target_path = audio_dir / f"{scene_id}_speech.wav"

        mixture_audio = _load_binaural_audio(mixture_path)
        target_audio = _load_binaural_audio(target_path)

        if mixture_audio.shape != target_audio.shape:
            raise ValueError(
                f"Mixture/target audio lengths or channels do not match for "
                f"{scene_id}: {mixture_audio.shape} vs {target_audio.shape}."
            )

        mixture = binaural_causal_stft(mixture_audio, config)
        target = binaural_causal_stft(target_audio, config)

        if mixture.shape != target.shape:
            raise ValueError(
                f"Mixture/target feature shapes do not match for {scene_id}: "
                f"{mixture.shape} vs {target.shape}."
            )
        if mixture.shape[0] == 0:
            raise ValueError(
                f"Scene {scene_id} is too short to produce a complete STFT frame."
            )

        mixture_features.append(mixture)
        target_features.append(target)

    if not mixture_features:
        raise ValueError("Cannot construct a paired dataset from zero scenes.")

    mixture_shapes = {features.shape for features in mixture_features}
    target_shapes = {features.shape for features in target_features}
    if len(mixture_shapes) != 1 or len(target_shapes) != 1:
        raise ValueError(
            "Scene feature shapes are inconsistent. The current fixed-size "
            "dataset loader expects recordings with matching durations."
        )

    mixtures = np.stack(mixture_features).astype(np.float32, copy=False)
    targets = np.stack(target_features).astype(np.float32, copy=False)
    return mixtures, targets


class PairedBinauralSceneDataset(Dataset):
    """PyTorch dataset of normalised mixture features and clean targets."""

    def __init__(
        self,
        mixture_features: np.ndarray,
        target_features: np.ndarray,
        metadata: pd.DataFrame,
        config: StreamingSTFTConfig,
    ):
        mixtures = np.asarray(mixture_features, dtype=np.float32)
        targets = np.asarray(target_features, dtype=np.float32)

        if mixtures.ndim != 3 or targets.ndim != 3:
            raise ValueError(
                "Expected mixture and target arrays with shape "
                "(scenes, frames, features)."
            )
        if mixtures.shape != targets.shape:
            raise ValueError(
                f"Mixture/target feature arrays do not match: "
                f"{mixtures.shape} vs {targets.shape}."
            )
        if len(mixtures) != len(metadata):
            raise ValueError("Feature and metadata counts do not match.")
        if mixtures.shape[-1] != config.features_per_frame:
            raise ValueError("Feature dimension does not match STFT configuration.")
        if not np.all(np.isfinite(mixtures)) or not np.all(np.isfinite(targets)):
            raise ValueError("Feature arrays contain non-finite values.")

        self.mixture_features = np.ascontiguousarray(mixtures)
        self.target_features = np.ascontiguousarray(targets)
        self.metadata = metadata.reset_index(drop=True).copy()
        self.config = config

    def __len__(self) -> int:
        return len(self.mixture_features)

    def __getitem__(self, index: int) -> dict:
        row = self.metadata.iloc[index]
        return {
            "mixture_features": torch.from_numpy(self.mixture_features[index]),
            "target_features": torch.from_numpy(self.target_features[index]),
            "scene_id": str(row["scene_id"]),
            "utterance_id": str(row["speech_utterance_id"]),
            "speaker_id": str(row["speaker_id"]),
        }


def prepare_paired_day02_datasets(
    project_root: str | Path = Path("."),
    config: str | StreamingSTFTConfig = "B",
) -> tuple[
    PairedBinauralSceneDataset,
    PairedBinauralSceneDataset,
    FeatureNormalizer,
]:
    """Load paired Day 1 scenes and prepare train/validation datasets.

    The normaliser is fitted only on training mixture features. Those same
    statistics are applied to training mixtures, clean targets, validation
    mixtures, and validation targets. The existing offline dataset pipeline is
    not modified or used.
    """
    resolved_config = _resolve_config(config)
    root = Path(project_root).resolve()
    metadata_path = root / "outputs/day01/datasets_v2/scene_metadata.csv"
    split_path = root / "outputs/day02/data_split.csv"
    audio_dir = root / "outputs/day01/datasets_v2/audio"

    for path in (metadata_path, split_path, audio_dir):
        if not path.exists():
            raise FileNotFoundError(path)
    if not audio_dir.is_dir():
        raise NotADirectoryError(audio_dir)

    metadata = pd.read_csv(metadata_path)
    split = pd.read_csv(split_path)
    merged = _merge_and_validate_metadata(metadata, split)

    train_metadata = merged.loc[merged["split"] == "train"].reset_index(drop=True)
    validation_metadata = merged.loc[
        merged["split"] == "validation"
    ].reset_index(drop=True)

    train_mixtures, train_targets = _extract_paired_scenes(
        train_metadata, audio_dir, resolved_config
    )
    validation_mixtures, validation_targets = _extract_paired_scenes(
        validation_metadata, audio_dir, resolved_config
    )

    if train_mixtures.shape[-1] != resolved_config.features_per_frame:
        raise ValueError("Unexpected training feature dimension.")
    if validation_mixtures.shape[-1] != resolved_config.features_per_frame:
        raise ValueError("Unexpected validation feature dimension.")

    # Fit on training mixtures only. Do not fit on clean targets or validation.
    normalizer = FeatureNormalizer()
    normalizer.fit(train_mixtures)

    train_dataset = PairedBinauralSceneDataset(
        normalizer.transform(train_mixtures),
        normalizer.transform(train_targets),
        train_metadata,
        resolved_config,
    )
    validation_dataset = PairedBinauralSceneDataset(
        normalizer.transform(validation_mixtures),
        normalizer.transform(validation_targets),
        validation_metadata,
        resolved_config,
    )

    return train_dataset, validation_dataset, normalizer
