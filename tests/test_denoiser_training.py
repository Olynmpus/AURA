from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.features.streaming.config import get_streaming_config
from src.training.dataset import FeatureNormalizer
from src.training.denoiser_training import (
    TrainingConfig,
    _mse_over_loader,
    train_causal_denoiser,
)
from src.training.paired_dataset import PairedBinauralSceneDataset
from torch.utils.data import DataLoader


def _make_tiny_datasets():
    config = get_streaming_config("B")
    rng = np.random.default_rng(91)
    train_mixture = rng.normal(0.0, 0.5, (2, 7, 516)).astype(np.float32)
    train_target = (train_mixture * 0.45).astype(np.float32)
    validation_mixture = rng.normal(0.0, 0.5, (1, 7, 516)).astype(np.float32)
    validation_target = (validation_mixture * 0.45).astype(np.float32)

    normalizer = FeatureNormalizer()
    normalizer.mean = np.zeros(516, dtype=np.float32)
    normalizer.std = np.ones(516, dtype=np.float32)

    train_metadata = pd.DataFrame([
        {"scene_id": "train_1", "speech_utterance_id": "u1", "speaker_id": "s1"},
        {"scene_id": "train_2", "speech_utterance_id": "u2", "speaker_id": "s2"},
    ])
    validation_metadata = pd.DataFrame([
        {"scene_id": "validation_1", "speech_utterance_id": "u3", "speaker_id": "s1"},
    ])
    train = PairedBinauralSceneDataset(
        train_mixture, train_target, train_metadata, config
    )
    validation = PairedBinauralSceneDataset(
        validation_mixture, validation_target, validation_metadata, config
    )
    return train, validation, normalizer


def test_training_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="epochs"):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="batch_size"):
        TrainingConfig(batch_size=0)


def test_identity_baseline_is_mixture_to_target_mse():
    train, validation, _ = _make_tiny_datasets()
    loader = DataLoader(validation, batch_size=1)
    actual = _mse_over_loader(None, loader)
    expected = np.mean(
        (validation.mixture_features - validation.target_features) ** 2
    )
    assert actual == pytest.approx(float(expected), rel=1e-6)


def test_training_writes_checkpoints_history_and_summary(tmp_path: Path):
    train, validation, normalizer = _make_tiny_datasets()
    output_dir = tmp_path / "training_run"
    config = TrainingConfig(
        epochs=2,
        batch_size=1,
        learning_rate=1e-3,
        patience=2,
        num_threads=1,
        seed=123,
    )

    model, history, summary = train_causal_denoiser(
        train,
        validation,
        normalizer,
        output_dir,
        config,
        verbose=False,
    )

    assert len(history) == 2
    assert model.training is False
    assert summary["epochs_completed"] == 2
    assert summary["model_parameters"] == sum(p.numel() for p in model.parameters())
    assert (output_dir / "best_model.pt").is_file()
    assert (output_dir / "last_checkpoint.pt").is_file()
    assert (output_dir / "training_history.csv").is_file()
    assert (output_dir / "experiment_summary.json").is_file()

    checkpoint = torch.load(
        output_dir / "best_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["stft_config"]["name"] == "B"
    assert checkpoint["normalizer_mean"].shape == (516,)
    assert checkpoint["normalizer_std"].shape == (516,)


def test_training_rejects_unfitted_normalizer(tmp_path: Path):
    train, validation, _ = _make_tiny_datasets()
    unfitted = FeatureNormalizer()
    with pytest.raises(ValueError, match="has not been fitted"):
        train_causal_denoiser(
            train,
            validation,
            unfitted,
            tmp_path,
            TrainingConfig(epochs=1, num_threads=1),
            verbose=False,
        )
