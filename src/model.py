"""
The model definition and its preprocessing, in their own file.

Why a separate file: both train.py (training) and app.py (serving) need the exact same
model class and the exact same preprocessing. Keeping them in one place guarantees the API
transforms inputs exactly like training did. This file imports only torch and numpy, so the
serving container does not need MLflow or scikit-learn.
"""

import numpy as np
import torch
from torch import nn

WINDOW_LENGTH = 60  # number of daily samples the model expects


class EventDetectorCNN(nn.Module):
    """Two 1D convolution blocks, then global average pooling, then one output logit."""

    def __init__(self, hidden_channels: int):
        super().__init__()
        self.features = nn.Sequential(
            # in_channels=1: one displacement value per day
            nn.Conv1d(1, hidden_channels, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # average over time -> works for any window length
        )
        self.classifier = nn.Linear(hidden_channels, 1)  # 1 logit: event or not

    def forward(self, x):
        # x: (batch, WINDOW_LENGTH) -> add channel dimension -> (batch, 1, WINDOW_LENGTH)
        x = x.unsqueeze(1)
        x = self.features(x).squeeze(-1)  # (batch, hidden_channels)
        return self.classifier(x).squeeze(-1)  # (batch,)


def preprocess(signals: np.ndarray) -> torch.Tensor:
    """Remove each window's mean, so the model sees shape, not absolute position."""
    centered = signals - signals.mean(axis=1, keepdims=True)
    return torch.from_numpy(centered.astype(np.float32))
