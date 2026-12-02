"""
Train a small 1D CNN that detects a slow-slip-like event in a synthetic GNSS window,
and record everything in MLflow: parameters, metrics per epoch, and the model itself.

Run examples (from the project root, with the virtual environment active):
    python src/train.py --learning-rate 0.001
    python src/train.py --learning-rate 0.01 --seed 1
"""

import argparse

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from data import WINDOW_LENGTH, make_dataset

# Where MLflow stores runs: a small SQLite database file in the project root.
# A database (not plain folders) is needed for the Model Registry.
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "gnss-event-detection"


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


def main():
    parser = argparse.ArgumentParser(description="Train the event detector and log to MLflow")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-channels", type=int, default=16)
    parser.add_argument("--noise-std", type=float, default=1.5, help="noise level in mm; higher = harder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Same seed -> same data split and same initial weights -> reproducible run
    torch.manual_seed(args.seed)

    # Data: separate seeds for train and test so they never share windows
    train_x, train_y = make_dataset(2000, args.noise_std, seed=args.seed)
    test_x, test_y = make_dataset(500, args.noise_std, seed=args.seed + 1000)
    train_x, test_x = preprocess(train_x), preprocess(test_x)
    train_y_t = torch.from_numpy(train_y).float()

    model = EventDetectorCNN(args.hidden_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy in one stable step

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"lr{args.learning_rate}_seed{args.seed}"):
        # 1. Parameters: everything needed to reproduce this run
        mlflow.log_params(vars(args))
        mlflow.log_param("n_trainable_parameters", sum(p.numel() for p in model.parameters()))

        # 2. Training loop, logging the loss after every epoch
        for epoch in range(args.epochs):
            model.train()
            permutation = torch.randperm(len(train_x))
            epoch_loss = 0.0
            for start in range(0, len(train_x), args.batch_size):
                batch_idx = permutation[start:start + args.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(model(train_x[batch_idx]), train_y_t[batch_idx])
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch_idx)
            mlflow.log_metric("train_loss", epoch_loss / len(train_x), step=epoch)

        # 3. Final evaluation on the held-out test set
        model.eval()
        with torch.no_grad():
            predictions = (torch.sigmoid(model(test_x)) > 0.5).int().numpy()
        test_f1 = f1_score(test_y, predictions)
        test_accuracy = accuracy_score(test_y, predictions)
        mlflow.log_metric("test_f1", test_f1)
        mlflow.log_metric("test_accuracy", test_accuracy)

        # 4. The model itself, with an input example so MLflow records its input shape
        model_info = mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=test_x[:2].numpy(),
        )
        # Remember where the model was stored, so register_best.py can find it
        mlflow.set_tag("model_uri", model_info.model_uri)

        print(f"lr={args.learning_rate} seed={args.seed}  test_f1={test_f1:.3f}  test_accuracy={test_accuracy:.3f}")


if __name__ == "__main__":
    main()
