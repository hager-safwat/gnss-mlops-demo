"""Tests of the model code and the data generator, independent of the API."""

import numpy as np
import torch

from data import make_dataset
from model import WINDOW_LENGTH, EventDetectorCNN, preprocess


def test_model_output_has_one_logit_per_window():
    model = EventDetectorCNN(hidden_channels=16)
    batch = torch.zeros(4, WINDOW_LENGTH)  # 4 windows
    assert model(batch).shape == (4,)


def test_model_has_expected_parameter_count():
    # conv1 1*16*7+16 = 128, conv2 16*16*7+16 = 1808, linear 16+1 = 17
    model = EventDetectorCNN(hidden_channels=16)
    assert sum(p.numel() for p in model.parameters()) == 1953


def test_preprocess_removes_each_window_mean():
    signals = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    centered = preprocess(signals)
    assert torch.allclose(centered.mean(dim=1), torch.zeros(2), atol=1e-6)


def test_dataset_is_balanced_and_reproducible():
    signals_a, labels_a = make_dataset(100, noise_std=1.5, seed=7)
    signals_b, labels_b = make_dataset(100, noise_std=1.5, seed=7)
    assert labels_a.sum() == 50                      # half the windows contain an event
    assert np.array_equal(signals_a, signals_b)      # same seed, same data
    assert signals_a.shape == (100, WINDOW_LENGTH)
