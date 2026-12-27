import pytest
import torch

from src.training.causal_denoiser import CausalBinauralDenoiser


@pytest.fixture
def model():
    torch.manual_seed(7)
    return CausalBinauralDenoiser(input_dim=516).eval()


def test_output_and_latent_shapes(model):
    features = torch.randn(2, 31, 516)
    prediction, latent = model(features, return_latent=True)

    assert prediction.shape == features.shape
    assert latent.shape == (2, 31, 64)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(latent).all()


def test_default_forward_returns_prediction_only(model):
    features = torch.randn(1, 12, 516)
    prediction = model(features)
    assert isinstance(prediction, torch.Tensor)
    assert prediction.shape == features.shape


def test_future_frames_do_not_change_past_outputs(model):
    features_a = torch.randn(1, 40, 516)
    features_b = features_a.clone()
    boundary = 19
    features_b[:, boundary + 1 :, :] += 100.0

    with torch.no_grad():
        output_a = model(features_a)
        output_b = model(features_b)

    torch.testing.assert_close(
        output_a[:, : boundary + 1],
        output_b[:, : boundary + 1],
        rtol=0.0,
        atol=0.0,
    )


def test_chunked_output_matches_whole_sequence(model):
    features = torch.randn(2, 53, 516)

    with torch.no_grad():
        whole_prediction, whole_latent = model(features, return_latent=True)

        chunks = []
        latent_chunks = []
        state = None
        for start, end in [(0, 7), (7, 19), (19, 20), (20, 41), (41, 53)]:
            prediction, latent, state = model.forward_chunk(
                features[:, start:end], state
            )
            chunks.append(prediction)
            latent_chunks.append(latent)

        chunked_prediction = torch.cat(chunks, dim=1)
        chunked_latent = torch.cat(latent_chunks, dim=1)

    torch.testing.assert_close(
        chunked_prediction, whole_prediction, rtol=1e-5, atol=1e-6
    )
    torch.testing.assert_close(
        chunked_latent, whole_latent, rtol=1e-5, atol=1e-6
    )


def test_expected_receptive_field(model):
    assert model.context_frames == 14
    assert model.receptive_field_frames == 15


def test_wrong_feature_dimension_rejected(model):
    with pytest.raises(ValueError, match="Expected 516 input features"):
        model(torch.randn(1, 10, 1028))


def test_empty_chunk_rejected(model):
    with pytest.raises(ValueError, match="at least one frame"):
        model(torch.empty(1, 0, 516))


def test_invalid_temporal_state_count_rejected(model):
    with pytest.raises(ValueError, match="block states"):
        model.forward_chunk(torch.randn(1, 4, 516), state=())


def test_gradients_are_finite(model):
    model.train()
    features = torch.randn(2, 16, 516, requires_grad=True)
    target = torch.randn(2, 16, 516)
    loss = torch.nn.functional.mse_loss(model(features), target)
    loss.backward()

    assert torch.isfinite(loss)
    assert features.grad is not None
    assert torch.isfinite(features.grad).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
