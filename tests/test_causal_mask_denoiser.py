import numpy as np
import pytest
import torch

from src.training.causal_mask_denoiser import CausalBinauralMaskDenoiser


def _model(mean=None, std=None):
    return CausalBinauralMaskDenoiser(
        input_dim=516,
        frequency_bins=129,
        hidden_dim=32,
        latent_dim=16,
        dilations=(1, 2, 4),
        kernel_size=3,
        normalizer_mean=mean,
        normalizer_std=std,
    )


def test_output_latent_and_mask_shapes_and_bounds():
    model = _model().eval()
    x = torch.randn(2, 31, 516)
    prediction, latent, mask = model(x, return_latent=True, return_mask=True)
    assert prediction.shape == x.shape
    assert latent.shape == (2, 31, 16)
    assert mask.shape == (2, 31, 129)
    assert torch.all(mask >= 0.0)
    assert torch.all(mask <= 1.0)
    torch.testing.assert_close(mask, torch.full_like(mask, 0.95))


def test_shared_real_mask_applies_equally_to_both_ears_in_raw_domain():
    rng = np.random.default_rng(12)
    mean = rng.normal(0.0, 0.1, 516).astype(np.float32)
    std = rng.uniform(0.5, 2.0, 516).astype(np.float32)
    model = _model(mean, std).eval()
    x = torch.randn(1, 19, 516)
    with torch.inference_mode():
        prediction, mask = model(x, return_mask=True)

    raw_in = x * model.normalizer_std + model.normalizer_mean
    raw_out = prediction * model.normalizer_std + model.normalizer_mean
    in_components = raw_in.reshape(1, 19, 2, 129, 2)
    out_components = raw_out.reshape(1, 19, 2, 129, 2)
    expected = in_components * mask.unsqueeze(2).unsqueeze(-1)
    torch.testing.assert_close(out_components, expected, rtol=1e-5, atol=1e-6)


def test_mask_is_invariant_to_swapping_ears():
    model = _model().eval()
    x = torch.randn(1, 23, 516)
    swapped = x.reshape(1, 23, 2, 129, 2).flip(2).reshape(1, 23, 516)
    with torch.inference_mode():
        _, mask = model(x, return_mask=True)
        _, swapped_mask = model(swapped, return_mask=True)
    torch.testing.assert_close(mask, swapped_mask, rtol=1e-6, atol=1e-6)


def test_future_frames_do_not_change_past_predictions():
    torch.manual_seed(3)
    model = _model().eval()
    x = torch.randn(1, 40, 516)
    changed = x.clone()
    changed[:, 25:, :] = torch.randn_like(changed[:, 25:, :]) * 10
    with torch.inference_mode():
        y1 = model(x)
        y2 = model(changed)
    torch.testing.assert_close(y1[:, :25], y2[:, :25], rtol=1e-6, atol=1e-6)


def test_chunked_inference_matches_whole_sequence():
    torch.manual_seed(4)
    model = _model().eval()
    x = torch.randn(2, 53, 516)
    with torch.inference_mode():
        whole, whole_latent, whole_mask = model(
            x, return_latent=True, return_mask=True
        )
        state = None
        outputs, latents, masks = [], [], []
        for start, stop in ((0, 7), (7, 19), (19, 20), (20, 41), (41, 53)):
            y, z, state, mask = model.forward_chunk(
                x[:, start:stop], state, return_mask=True
            )
            outputs.append(y)
            latents.append(z)
            masks.append(mask)
    torch.testing.assert_close(torch.cat(outputs, dim=1), whole, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.cat(latents, dim=1), whole_latent, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(torch.cat(masks, dim=1), whole_mask, rtol=1e-5, atol=1e-6)


def test_gradients_are_finite():
    model = _model()
    x = torch.randn(2, 17, 516, requires_grad=True)
    y = model(x)
    loss = y.square().mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_invalid_normaliser_is_rejected():
    with pytest.raises(ValueError):
        _model(mean=np.zeros(515), std=np.ones(516))
    bad_std = np.ones(516, dtype=np.float32)
    bad_std[3] = 0
    with pytest.raises(ValueError):
        _model(mean=np.zeros(516), std=bad_std)


def test_configuration_dimensions_must_match_frequency_bins():
    with pytest.raises(ValueError):
        CausalBinauralMaskDenoiser(input_dim=516, frequency_bins=128)
