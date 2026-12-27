import numpy as np
import pandas as pd
import pytest

from src.analysis.latent_state_extraction import (
    _latent_summary,
    _linear_cka,
    _load_scene_table,
    _pairwise_condition_comparisons,
)


def test_linear_cka_identical_representations_is_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(200, 16))
    assert _linear_cka(x, x) == pytest.approx(1.0, abs=1e-10)


def test_linear_cka_invariant_to_orthogonal_rotation():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(150, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    y = x @ q
    assert _linear_cka(x, y) == pytest.approx(1.0, abs=1e-10)


def test_linear_cka_rejects_different_sample_counts():
    with pytest.raises(ValueError):
        _linear_cka(np.ones((10, 4)), np.ones((9, 4)))


def test_latent_summary_reports_temporal_dynamics():
    z = np.stack([np.ones(4) * i for i in range(5)]).astype(np.float32)
    summary = _latent_summary(z)
    assert summary["latent_frames"] == 5
    assert summary["latent_dim"] == 4
    assert summary["latent_temporal_delta_norm_mean"] > 0


def test_pairwise_comparison_uses_repeated_utterance_and_metadata():
    table = pd.DataFrame([
        {"scene_id": "s1", "speech_utterance_id": "u1", "split": "train", "speech_azimuth_deg": -30, "target_snr_db": -4},
        {"scene_id": "s2", "speech_utterance_id": "u1", "split": "train", "speech_azimuth_deg": 30, "target_snr_db": 4},
        {"scene_id": "s3", "speech_utterance_id": "u2", "split": "validation", "speech_azimuth_deg": 0, "target_snr_db": 0},
    ])
    z = {"s1": np.ones((10, 4), dtype=np.float32), "s2": np.ones((10, 4), dtype=np.float32) * 2,
         "s3": np.zeros((10, 4), dtype=np.float32)}
    rows = _pairwise_condition_comparisons(table, z, "v1")
    assert len(rows) == 1
    assert rows[0]["speech_utterance_id"] == "u1"
    assert rows[0]["delta_speech_azimuth_deg"] == 60
    assert rows[0]["delta_target_snr_db"] == 8
