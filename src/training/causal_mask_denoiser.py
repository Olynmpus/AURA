"""Causal binaural denoiser using one real-valued mask shared by both ears.

The network estimates a single non-negative time-frequency mask M[t, f].
That same scalar is applied to the real and imaginary STFT components of both
left and right channels. Consequently, at each time-frequency bin where both
channels are non-zero, the interaural complex ratio is preserved exactly by
the mask operation. This constrains the model; it does not guarantee that
waveform-level ITD/IACC or perceived spatial quality will be preserved after
STFT overlap-add, nor that mixture spatial cues equal clean-speech cues.

Input and output are normalised feature tensors (batch, frames, features).
The mask is applied after undoing the training normalisation, in raw complex
STFT coefficient space, and the result is normalised again for the training
loss. This is essential: multiplying normalised coefficients directly would
not preserve complex interaural ratios when feature means/stds differ.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from src.training.causal_denoiser import CausalResidualBlock, TemporalState


class CausalBinauralMaskDenoiser(nn.Module):
    """Estimate a shared real-valued mask for binaural complex-STFT features.

    Feature packing follows ``StreamingSTFT``: ear-major, then frequency,
    then real/imaginary components. For configuration B, input_dim=516 and
    frequency_bins=129.

    ``forward`` returns predicted clean features in the same normalised space
    as the dataset. ``return_latent`` and ``return_mask`` expose diagnostics.
    """

    def __init__(
        self,
        input_dim: int = 516,
        frequency_bins: int = 129,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 3,
        min_mask: float = 0.0,
        initial_mask: float = 0.95,
        normalizer_mean: Optional[Tensor] = None,
        normalizer_std: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or frequency_bins <= 0:
            raise ValueError("input_dim and frequency_bins must be positive")
        if input_dim != 4 * frequency_bins:
            raise ValueError(
                "Expected input_dim == 4 * frequency_bins for two ears and "
                "real/imaginary components."
            )
        if hidden_dim <= 0 or latent_dim <= 0:
            raise ValueError("hidden_dim and latent_dim must be positive")
        if not dilations or any(int(value) <= 0 for value in dilations):
            raise ValueError("dilations must contain positive integers")
        if not 0.0 <= min_mask < 1.0:
            raise ValueError("min_mask must be in [0, 1)")
        if not min_mask < initial_mask < 1.0:
            raise ValueError("initial_mask must be greater than min_mask and below 1")

        self.input_dim = int(input_dim)
        self.frequency_bins = int(frequency_bins)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.dilations = tuple(int(value) for value in dilations)
        self.kernel_size = int(kernel_size)
        self.min_mask = float(min_mask)
        self.initial_mask = float(initial_mask)

        mean = torch.zeros(self.input_dim) if normalizer_mean is None else torch.as_tensor(
            normalizer_mean, dtype=torch.float32
        ).reshape(-1)
        std = torch.ones(self.input_dim) if normalizer_std is None else torch.as_tensor(
            normalizer_std, dtype=torch.float32
        ).reshape(-1)
        if tuple(mean.shape) != (self.input_dim,) or tuple(std.shape) != (self.input_dim,):
            raise ValueError(f"Normaliser mean/std must have shape ({self.input_dim},)")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or torch.any(std <= 0):
            raise ValueError("Normaliser statistics must be finite with positive std")
        self.register_buffer("normalizer_mean", mean.clone())
        self.register_buffer("normalizer_std", std.clone())

        # Shared ear encoder. The same parameters process left and right ears.
        ear_features = 2 * self.frequency_bins
        self.ear_encoder = nn.Sequential(
            nn.Linear(ear_features, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.GELU(),
        )

        # Symmetric fusion: mean, absolute difference and elementwise product.
        fused_dim = 3 * self.latent_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
            nn.GELU(),
        )

        self.temporal_blocks = nn.ModuleList(
            CausalResidualBlock(
                channels=self.latent_dim,
                dilation=dilation,
                kernel_size=self.kernel_size,
            )
            for dilation in self.dilations
        )

        self.mask_head = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.frequency_bins),
        )
        # Begin close to identity. This makes the initial model conservative;
        # training can learn frequency/time-dependent attenuation.
        final = self.mask_head[-1]
        nn.init.zeros_(final.weight)
        initial_logit = math.log(self.initial_mask / (1.0 - self.initial_mask))
        nn.init.constant_(final.bias, initial_logit)

    @property
    def context_frames(self) -> int:
        """Number of past frames retained across the causal temporal blocks."""
        return sum(block.context_frames for block in self.temporal_blocks)

    @property
    def receptive_field_frames(self) -> int:
        return self.context_frames + 1

    def _estimate_mask(
        self,
        mixture_normalised: Tensor,
        state: Optional[TemporalState] = None,
    ) -> tuple[Tensor, Tensor, TemporalState]:
        if mixture_normalised.ndim != 3:
            raise ValueError("Expected (batch, frames, features) input")
        if mixture_normalised.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features; got {mixture_normalised.shape[-1]}"
            )
        if mixture_normalised.shape[1] == 0:
            raise ValueError("A temporal chunk must contain at least one frame")
        if not torch.is_floating_point(mixture_normalised):
            raise TypeError("mixture_normalised must have a floating-point dtype")

        batch, frames, _ = mixture_normalised.shape
        # (B,T,ears,F,RI) -> encode each ear with shared weights.
        ear_input = mixture_normalised.reshape(
            batch, frames, 2, self.frequency_bins * 2
        )
        encoded = self.ear_encoder(
            ear_input.reshape(batch * frames * 2, self.frequency_bins * 2)
        ).reshape(batch, frames, 2, self.latent_dim)
        left = encoded[:, :, 0, :]
        right = encoded[:, :, 1, :]
        fused = torch.cat(
            (
                0.5 * (left + right),
                torch.abs(left - right),
                left * right,
            ),
            dim=-1,
        )
        latent = self.fusion(fused)

        if state is None:
            block_states: tuple[Optional[Tensor], ...] = tuple(
                None for _ in self.temporal_blocks
            )
        else:
            if len(state) != len(self.temporal_blocks):
                raise ValueError(
                    f"Expected {len(self.temporal_blocks)} temporal states; got {len(state)}"
                )
            block_states = state

        next_states = []
        for block, block_state in zip(self.temporal_blocks, block_states):
            latent, next_state = block.forward_chunk(latent, block_state)
            next_states.append(next_state)

        logits = self.mask_head(latent)
        mask = self.min_mask + (1.0 - self.min_mask) * torch.sigmoid(logits)
        return mask, latent, tuple(next_states)

    def forward_chunk(
        self,
        mixture_normalised: Tensor,
        state: Optional[TemporalState] = None,
        *,
        return_mask: bool = False,
    ):
        """Process a chunk; carry returned temporal state into the next call."""
        mask, latent, next_state = self._estimate_mask(mixture_normalised, state)

        # Undo training normalisation before applying the physical mask.
        raw = (
            mixture_normalised * self.normalizer_std.to(mixture_normalised.dtype)
            + self.normalizer_mean.to(mixture_normalised.dtype)
        )
        raw_components = raw.reshape(
            raw.shape[0], raw.shape[1], 2, self.frequency_bins, 2
        )
        masked_raw = raw_components * mask.unsqueeze(2).unsqueeze(-1)
        masked_flat = masked_raw.reshape_as(mixture_normalised)

        # Return to the normalised space used by the existing paired dataset.
        prediction = (
            masked_flat - self.normalizer_mean.to(masked_flat.dtype)
        ) / self.normalizer_std.to(masked_flat.dtype)
        if return_mask:
            return prediction, latent, next_state, mask
        return prediction, latent, next_state

    def forward(
        self,
        mixture_normalised: Tensor,
        return_latent: bool = False,
        return_mask: bool = False,
    ):
        prediction, latent, _, mask = self.forward_chunk(
            mixture_normalised, state=None, return_mask=True
        )
        if return_latent and return_mask:
            return prediction, latent, mask
        if return_latent:
            return prediction, latent
        if return_mask:
            return prediction, mask
        return prediction
