"""Lightweight causal binaural spectral denoiser for AURA.

The network maps normalised noisy binaural complex-STFT features to the
corresponding clean-speech features. It has no look-ahead and supports
chunk-by-chunk inference using explicit temporal convolution state.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


TemporalState = tuple[Optional[Tensor], ...]


class CausalResidualBlock(nn.Module):
    """Causal depthwise-separable residual block over the frame dimension."""

    def __init__(self, channels: int, dilation: int, kernel_size: int = 3):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        if dilation <= 0:
            raise ValueError("dilation must be positive")
        if kernel_size < 2:
            raise ValueError("kernel_size must be at least 2")

        self.channels = channels
        self.dilation = dilation
        self.kernel_size = kernel_size
        self.context_frames = dilation * (kernel_size - 1)

        self.norm = nn.LayerNorm(channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pointwise_in = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.pointwise_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward_chunk(
        self,
        x: Tensor,
        state: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Process a chunk and return its output plus updated input history."""
        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError(
                f"Expected (batch, frames, {self.channels}) input; got {tuple(x.shape)}"
            )
        if x.shape[1] == 0:
            raise ValueError("A temporal chunk must contain at least one frame")

        normalised = self.norm(x)
        if state is None:
            prefix = x.new_zeros(
                (x.shape[0], self.context_frames, self.channels)
            )
        else:
            expected = (x.shape[0], self.context_frames, self.channels)
            if tuple(state.shape) != expected:
                raise ValueError(
                    f"Invalid temporal state shape: expected {expected}, "
                    f"got {tuple(state.shape)}"
                )
            if state.device != x.device or state.dtype != x.dtype:
                raise ValueError("Temporal state must match input device and dtype")
            prefix = state

        combined = torch.cat((prefix, normalised), dim=1)
        convolved = self.depthwise(combined.transpose(1, 2))
        gated = F.glu(self.pointwise_in(convolved), dim=1)
        residual = self.pointwise_out(gated).transpose(1, 2)
        output = x + residual
        next_state = combined[:, -self.context_frames :, :]
        return output, next_state

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_chunk(x)
        return output


class CausalBinauralDenoiser(nn.Module):
    """Encode, temporally model, and decode binaural spectral frames.

    Input and output tensors have shape ``(batch, frames, input_dim)``.
    The returned latent sequence has shape ``(batch, frames, latent_dim)``.
    """

    def __init__(
        self,
        input_dim: int = 516,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 3,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or latent_dim <= 0:
            raise ValueError("input_dim, hidden_dim and latent_dim must be positive")
        if not dilations or any(int(d) <= 0 for d in dilations):
            raise ValueError("dilations must contain positive integers")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)

        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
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
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.input_dim),
        )

    @property
    def context_frames(self) -> int:
        """Number of past latent frames retained across all temporal blocks."""
        return sum(block.context_frames for block in self.temporal_blocks)

    @property
    def receptive_field_frames(self) -> int:
        return self.context_frames + 1

    def forward_chunk(
        self,
        mixture_features: Tensor,
        state: Optional[TemporalState] = None,
    ) -> tuple[Tensor, Tensor, TemporalState]:
        """Process one causal chunk.

        Returns ``(predicted_clean_features, latent_sequence, next_state)``.
        Pass ``next_state`` into the next call to preserve temporal continuity.
        """
        if mixture_features.ndim != 3:
            raise ValueError(
                "Expected mixture features with shape (batch, frames, features)"
            )
        if mixture_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} input features; "
                f"got {mixture_features.shape[-1]}"
            )
        if mixture_features.shape[1] == 0:
            raise ValueError("A temporal chunk must contain at least one frame")
        if not torch.is_floating_point(mixture_features):
            raise TypeError("mixture_features must have a floating-point dtype")

        if state is None:
            block_states: tuple[Optional[Tensor], ...] = tuple(
                None for _ in self.temporal_blocks
            )
        else:
            if len(state) != len(self.temporal_blocks):
                raise ValueError(
                    f"Expected {len(self.temporal_blocks)} block states; got {len(state)}"
                )
            block_states = state

        latent = self.encoder(mixture_features)
        next_states = []
        for block, block_state in zip(self.temporal_blocks, block_states):
            latent, next_block_state = block.forward_chunk(latent, block_state)
            next_states.append(next_block_state)

        prediction = self.decoder(latent)
        return prediction, latent, tuple(next_states)

    def forward(
        self,
        mixture_features: Tensor,
        return_latent: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Process a complete sequence, optionally exposing its latent states."""
        prediction, latent, _ = self.forward_chunk(mixture_features, state=None)
        if return_latent:
            return prediction, latent
        return prediction
