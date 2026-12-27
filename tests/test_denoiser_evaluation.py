import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.denoiser_evaluation import (
    _load_checkpoint,
    _load_validation_metadata,
    _reconstruct_features,
    _trim_common_interval,
)
from src.features.streaming.config import get_streaming_config
from src.training.causal_denoiser import CausalBinauralDenoiser


def test_trim_common_interval_aligns_and_guards_edges():
    # This helper enforces the speech-metric minimum of one second after
    # trimming, so the fixture must be longer than one second.
    clean = np.ones((2, 18000), dtype=np.float32)
    mixture = np.ones((2, 17980), dtype=np.float32) * 2
    processed = np.ones((2, 17990), dtype=np.float32) * 3
    c, m, p, start, stop = _trim_common_interval(
        clean, mixture, processed, start_guard=80, end_guard=80
    )
    assert (start, stop) == (80, 17900)
    assert c.shape == m.shape == p.shape == (2, 17820)
    assert np.all(c == 1) and np.all(m == 2) and np.all(p == 3)


def test_trim_common_interval_rejects_less_than_one_second():
    audio = np.ones((2, 16000), dtype=np.float32)
    with pytest.raises(ValueError, match="shorter than one second"):
        _trim_common_interval(audio, audio, audio, start_guard=80, end_guard=80)


def test_reconstruct_features_has_expected_causal_frame_length():
    config = get_streaming_config("B")
    rng = np.random.default_rng(4)
    features = rng.normal(size=(5, config.features_per_frame)).astype(np.float32)
    audio = _reconstruct_features(features, config)
    assert audio.shape == (2, 5 * config.hop_length + config.n_fft - config.hop_length)
    assert np.isfinite(audio).all()


def test_load_checkpoint_restores_model_and_normaliser(tmp_path):
    config = get_streaming_config("B")
    model_config = {
        "input_dim": config.features_per_frame,
        "hidden_dim": 16,
        "latent_dim": 8,
        "dilations": (1, 2, 4),
        "kernel_size": 3,
    }
    model = CausalBinauralDenoiser(**model_config)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "stft_config": {
            "name": config.name,
            "sample_rate": config.sample_rate,
            "n_fft": config.n_fft,
            "hop_length": config.hop_length,
            "features_per_frame": config.features_per_frame,
        },
        "normalizer_mean": torch.zeros(config.features_per_frame),
        "normalizer_std": torch.ones(config.features_per_frame),
    }
    path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, path)
    loaded, restored, restored_config, mean, std = _load_checkpoint(path, torch.device("cpu"))
    assert restored_config.name == "B"
    assert restored.input_dim == config.features_per_frame
    assert mean.shape == std.shape == (config.features_per_frame,)
    assert torch.equal(restored.encoder[0].weight, model.encoder[0].weight)


def test_load_validation_metadata_preserves_all_validation_scenes(tmp_path):
    root = tmp_path
    meta_dir = root / "outputs/day01/datasets_v2"
    split_dir = root / "outputs/day02"
    meta_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    metadata = pd.DataFrame([
        {"scene_id": "scene_1", "speech_utterance_id": "u1", "speaker_id": "s1", "snr_db": 0},
        {"scene_id": "scene_2", "speech_utterance_id": "u2", "speaker_id": "s2", "snr_db": 5},
    ])
    split = pd.DataFrame([
        {"scene_id": "scene_1", "speech_utterance_id": "u1", "speaker_id": "s1", "split": "train"},
        {"scene_id": "scene_2", "speech_utterance_id": "u2", "speaker_id": "s2", "split": "validation"},
    ])
    metadata.to_csv(meta_dir / "scene_metadata.csv", index=False)
    split.to_csv(split_dir / "data_split.csv", index=False)
    result = _load_validation_metadata(root)
    assert result["scene_id"].tolist() == ["scene_2"]
    assert result.iloc[0]["snr_db"] == 5


def test_load_validation_metadata_rejects_utterance_leakage(tmp_path):
    root = tmp_path
    meta_dir = root / "outputs/day01/datasets_v2"
    split_dir = root / "outputs/day02"
    meta_dir.mkdir(parents=True)
    split_dir.mkdir(parents=True)
    metadata = pd.DataFrame([
        {"scene_id": "scene_1", "speech_utterance_id": "u1", "speaker_id": "s1"},
        {"scene_id": "scene_2", "speech_utterance_id": "u1", "speaker_id": "s1"},
    ])
    split = pd.DataFrame([
        {"scene_id": "scene_1", "speech_utterance_id": "u1", "speaker_id": "s1", "split": "train"},
        {"scene_id": "scene_2", "speech_utterance_id": "u1", "speaker_id": "s1", "split": "validation"},
    ])
    metadata.to_csv(meta_dir / "scene_metadata.csv", index=False)
    split.to_csv(split_dir / "data_split.csv", index=False)
    with pytest.raises(ValueError, match="Utterance leakage"):
        _load_validation_metadata(root)
