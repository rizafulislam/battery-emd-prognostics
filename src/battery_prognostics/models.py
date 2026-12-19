"""Neural architectures for EMD-based Li-ion battery prognostics."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CNNFeatureExtractor(nn.Module):
    """1-D CNN front-end that returns a time sequence for recurrent heads."""

    def __init__(self, input_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: batch x time_points x channels
        x = x.permute(0, 2, 1)
        x = self.net(x)
        # Output: batch x reduced_time_points x feature_channels
        return x.permute(0, 2, 1)


class TemporalAttention(nn.Module):
    """Simple trainable attention over the time dimension."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, sequence: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # sequence: batch x time x hidden_dim
        scores = self.score(sequence).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(sequence * weights.unsqueeze(-1), dim=1)
        return context, weights


class MultiTaskBatteryModel(nn.Module):
    """Shared model class for all requested architectures.

    Outputs:
        output[:, 0] -> capacity retention normalized
        output[:, 1] -> RUL normalized
    """

    def __init__(self, input_channels: int, architecture: str):
        super().__init__()
        self.architecture = architecture.lower()
        self.cnn = CNNFeatureExtractor(input_channels)

        if self.architecture == "cnn":
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.sequence_model = None
            self.attention = None
            head_input_dim = 128

        elif self.architecture == "cnn_lstm":
            self.sequence_model = nn.LSTM(
                input_size=128,
                hidden_size=96,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )
            self.attention = None
            head_input_dim = 96

        elif self.architecture == "cnn_bilstm":
            self.sequence_model = nn.LSTM(
                input_size=128,
                hidden_size=96,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attention = None
            head_input_dim = 192

        elif self.architecture == "cnn_lstm_attention":
            self.sequence_model = nn.LSTM(
                input_size=128,
                hidden_size=96,
                num_layers=1,
                batch_first=True,
                bidirectional=False,
            )
            self.attention = TemporalAttention(hidden_dim=96)
            head_input_dim = 96

        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.regressor = nn.Sequential(
            nn.Linear(head_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = self.cnn(x)

        if self.architecture == "cnn":
            features = self.pool(sequence.permute(0, 2, 1)).squeeze(-1)
        else:
            sequence, _ = self.sequence_model(sequence)
            if self.attention is not None:
                features, _ = self.attention(sequence)
            else:
                features = sequence[:, -1, :]

        return self.regressor(features)
