import numpy as np
import pandas as pd
import torch

from src.features.streaming.config import get_streaming_config
from src.training.dataset import FeatureNormalizer
from src.training.denoiser_mask_training import (
    MaskTrainingConfig,
    train_causal_mask_denoiser,
)
from src.training.paired_dataset import PairedBinauralSceneDataset


def test_mask_training_smoke_writes_reproducible_checkpoints(tmp_path):
    rng = np.random.default_rng(11)
    config = get_streaming_config("B")
    train_mix_raw = rng.normal(0, 0.2, (4, 9, 516)).astype(np.float32)
    train_target_raw = train_mix_raw * 0.7
    val_mix_raw = rng.normal(0, 0.2, (2, 9, 516)).astype(np.float32)
    val_target_raw = val_mix_raw * 0.65
    normalizer = FeatureNormalizer().fit(train_mix_raw)

    def make_dataset(mix, target, ids):
        metadata = pd.DataFrame({
            "scene_id": [f"scene_{i:03d}" for i in ids],
            "speech_utterance_id": [f"utt_{i:03d}" for i in ids],
            "speaker_id": ["spk_a"] * len(ids),
        })
        return PairedBinauralSceneDataset(
            normalizer.transform(mix),
            normalizer.transform(target),
            metadata,
            config,
        )

    train = make_dataset(train_mix_raw, train_target_raw, range(4))
    validation = make_dataset(val_mix_raw, val_target_raw, range(10, 12))
    model, history, summary = train_causal_mask_denoiser(
        train,
        validation,
        normalizer,
        tmp_path,
        MaskTrainingConfig(epochs=2, batch_size=2, patience=2, num_threads=1),
        verbose=False,
    )

    assert len(history) == 2
    assert model.input_dim == 516
    assert summary["experiment"] == "baseline_v2_shared_binaural_real_mask"
    assert (tmp_path / "best_model.pt").is_file()
    assert (tmp_path / "last_checkpoint.pt").is_file()
    assert (tmp_path / "training_history.csv").is_file()
    assert (tmp_path / "experiment_summary.json").is_file()

    checkpoint = torch.load(tmp_path / "best_model.pt", map_location="cpu", weights_only=True)
    assert "normalizer_mean" in checkpoint
    assert "normalizer_std" in checkpoint
    assert "mask_constraint" in checkpoint
