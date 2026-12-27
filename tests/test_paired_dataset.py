from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.features.streaming.batch import binaural_causal_stft
from src.features.streaming.config import get_streaming_config
from src.features.streaming.stft import StreamingSTFT
from src.training.paired_dataset import (
    _merge_and_validate_metadata,
    prepare_paired_day02_datasets,
)


def _make_project(root: Path, sample_count: int = 4096) -> Path:
    audio_dir = root / "outputs/day01/datasets_v2/audio"
    audio_dir.mkdir(parents=True)
    (root / "outputs/day02").mkdir(parents=True)

    rows = [
        {"scene_id": "scene_001", "speech_utterance_id": "utt_a", "speaker_id": "spk_1"},
        {"scene_id": "scene_002", "speech_utterance_id": "utt_a", "speaker_id": "spk_1"},
        {"scene_id": "scene_003", "speech_utterance_id": "utt_b", "speaker_id": "spk_2"},
    ]
    metadata = pd.DataFrame(rows)
    split = pd.DataFrame([
        {**rows[0], "split": "train"},
        {**rows[1], "split": "train"},
        {**rows[2], "split": "validation"},
    ])
    metadata.to_csv(root / "outputs/day01/datasets_v2/scene_metadata.csv", index=False)
    split.to_csv(root / "outputs/day02/data_split.csv", index=False)

    rng = np.random.default_rng(2026)
    for row in rows:
        speech = rng.normal(0.0, 0.04, size=(sample_count, 2)).astype(np.float32)
        noise = rng.normal(0.0, 0.015, size=(sample_count, 2)).astype(np.float32)
        mixture = speech + noise
        sf.write(audio_dir / f"{row['scene_id']}_speech.wav", speech, 16000, subtype="FLOAT")
        sf.write(audio_dir / f"{row['scene_id']}_mixture.wav", mixture, 16000, subtype="FLOAT")

    return root


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_batch_causal_stft_matches_chunked_streaming(name):
    config = get_streaming_config(name)
    rng = np.random.default_rng(77)
    audio = rng.normal(0.0, 0.1, size=(2, 5000)).astype(np.float32)

    batch = binaural_causal_stft(audio, config)

    processor = StreamingSTFT(config)
    chunks = []
    for start in range(0, audio.shape[1], 113):
        chunks.append(processor.push(audio[:, start:start + 113]))
    streaming = np.concatenate(chunks, axis=0)

    assert batch.shape == streaming.shape
    np.testing.assert_allclose(batch, streaming, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_paired_loader_returns_aligned_features_for_each_config(tmp_path, name):
    root = _make_project(tmp_path)
    train, validation, normalizer = prepare_paired_day02_datasets(root, config=name)
    config = get_streaming_config(name)

    assert len(train) == 2
    assert len(validation) == 1
    assert train.mixture_features.shape == train.target_features.shape
    assert validation.mixture_features.shape == validation.target_features.shape
    assert train.mixture_features.shape[-1] == config.features_per_frame
    assert validation.mixture_features.shape[-1] == config.features_per_frame
    assert normalizer.mean.shape == (config.features_per_frame,)

    sample = train[0]
    assert sample["mixture_features"].shape == sample["target_features"].shape
    assert sample["mixture_features"].numpy().dtype == np.float32
    assert sample["scene_id"] == "scene_001"


def test_normalizer_is_fitted_on_training_mixtures_only(tmp_path):
    root = _make_project(tmp_path)
    train, validation, normalizer = prepare_paired_day02_datasets(root, config="B")

    config = get_streaming_config("B")
    raw_training_mixtures = []
    for scene_id in ("scene_001", "scene_002"):
        audio, sample_rate = sf.read(
            root / f"outputs/day01/datasets_v2/audio/{scene_id}_mixture.wav",
            dtype="float32",
            always_2d=True,
        )
        assert sample_rate == 16000
        raw_training_mixtures.append(binaural_causal_stft(audio.T, config))

    expected = np.stack(raw_training_mixtures).reshape(-1, config.features_per_frame)
    np.testing.assert_allclose(normalizer.mean, expected.mean(axis=0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        normalizer.std,
        np.maximum(expected.std(axis=0), 1e-6),
        rtol=1e-5,
        atol=1e-6,
    )
    assert len(train) == 2
    assert len(validation) == 1


def test_split_validation_rejects_utterance_leakage():
    metadata = pd.DataFrame([
        {"scene_id": "s1", "speech_utterance_id": "u1", "speaker_id": "p1"},
        {"scene_id": "s2", "speech_utterance_id": "u1", "speaker_id": "p1"},
    ])
    split = pd.DataFrame([
        {"scene_id": "s1", "speech_utterance_id": "u1", "speaker_id": "p1", "split": "train"},
        {"scene_id": "s2", "speech_utterance_id": "u1", "speaker_id": "p1", "split": "validation"},
    ])

    with pytest.raises(ValueError, match="Utterance leakage"):
        _merge_and_validate_metadata(metadata, split)


def test_split_validation_rejects_scene_mismatch():
    metadata = pd.DataFrame([
        {"scene_id": "s1", "speech_utterance_id": "u1", "speaker_id": "p1"},
        {"scene_id": "s2", "speech_utterance_id": "u2", "speaker_id": "p1"},
    ])
    split = pd.DataFrame([
        {"scene_id": "s1", "speech_utterance_id": "u1", "speaker_id": "p1", "split": "train"},
        {"scene_id": "s3", "speech_utterance_id": "u2", "speaker_id": "p1", "split": "validation"},
    ])

    with pytest.raises(ValueError, match="scene IDs do not match"):
        _merge_and_validate_metadata(metadata, split)


def test_loader_rejects_mixture_target_length_mismatch(tmp_path):
    root = _make_project(tmp_path)
    target_path = root / "outputs/day01/datasets_v2/audio/scene_003_speech.wav"
    audio, sample_rate = sf.read(target_path, dtype="float32", always_2d=True)
    sf.write(target_path, audio[:-1], sample_rate, subtype="FLOAT")

    with pytest.raises(ValueError, match="lengths or channels do not match"):
        prepare_paired_day02_datasets(root, config="B")


def test_loader_rejects_wrong_sample_rate_configuration(tmp_path):
    root = _make_project(tmp_path)
    config = get_streaming_config("B")
    wrong_rate_config = type(config)(
        name="wrong_rate",
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        sample_rate=8000,
    )

    with pytest.raises(ValueError, match="must use 16000 Hz"):
        prepare_paired_day02_datasets(root, config=wrong_rate_config)
