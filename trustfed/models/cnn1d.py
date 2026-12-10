"""DP-safe 1-D Convolutional Network (`CNN1DClassifier`) for flow-window sequences (`M-01`)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from trustfed.models.base import (
    BaseFlowClassifier,
    SequenceMode,
    compute_sequence_Dimensions,
    reshape_tabular_to_sequence,
)


class CNN1DClassifier(BaseFlowClassifier):
    """1-D temporal CNN accepting `(B, W, D)` flow sequences or `(B, D)` single flows.

    Uses `GroupNorm` (never `BatchNorm1d`) inside convolutional blocks so per-sample
    gradient computation via `torch.func.vmap` works without restriction.
    """

    model_type = "cnn1d"

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 2,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        seq_mode: SequenceMode = "single_step",
        num_chunks: int = 4,
        kernel_size: int = 3,
    ) -> None:
        super().__init__(input_dim=input_dim, num_classes=num_classes)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(1, int(num_layers))
        self.dropout = float(dropout)
        self.seq_mode: SequenceMode = seq_mode
        self.num_chunks = int(num_chunks)
        self.kernel_size = int(kernel_size)

        seq_len, step_width, pad_len = compute_sequence_Dimensions(
            input_dim, seq_mode=seq_mode, num_chunks=num_chunks
        )
        self.seq_len = seq_len
        self.step_width = step_width
        self.pad_len = pad_len

        num_groups = math.gcd(self.hidden_dim, 8)
        padding = self.kernel_size // 2

        conv_blocks: list[nn.Module] = []
        in_ch = step_width
        for layer_idx in range(self.num_layers):
            conv_blocks.append(
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=self.hidden_dim,
                    kernel_size=self.kernel_size,
                    padding=padding,
                )
            )
            conv_blocks.append(nn.GroupNorm(num_groups=num_groups, num_channels=self.hidden_dim))
            conv_blocks.append(nn.GELU())
            if self.dropout > 0.0 and layer_idx < self.num_layers - 1:
                conv_blocks.append(nn.Dropout(p=self.dropout))
            in_ch = self.hidden_dim
        self.encoder = nn.Sequential(*conv_blocks)

        head_mid = max(32, self.hidden_dim // 2)
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(p=self.dropout) if self.dropout > 0.0 else nn.Identity(),
            nn.Linear(self.hidden_dim, head_mid),
            nn.GELU(),
            nn.Linear(head_mid, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = reshape_tabular_to_sequence(x, seq_mode=self.seq_mode, num_chunks=self.num_chunks)
        # (B, W, F) -> (B, F, W) for Conv1d over sequence steps W
        encoded = self.encoder(seq.transpose(1, 2))
        if encoded.shape[2] > 1:
            feat = 0.5 * (encoded[:, :, -1] + encoded.mean(dim=2))
        else:
            feat = encoded[:, :, -1]
        return self.head(feat)
