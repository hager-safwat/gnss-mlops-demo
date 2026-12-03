"""
Take a model version out of the MLflow Model Registry and save it as a small, self-contained
file for serving: artifacts/model.pt (the trained weights plus the settings needed to rebuild it).

Why: the API container should not need MLflow, its database, or the training code.
It only needs model.py (the architecture) and this one file (the weights).

Run from the project root, with the virtual environment active:
    python src/export_model.py              # exports the latest version
    python src/export_model.py --version 2  # exports a specific version
"""

import argparse
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from mlflow import MlflowClient

TRACKING_URI = "sqlite:///mlflow.db"
REGISTERED_MODEL_NAME = "gnss-event-detector"
OUTPUT_PATH = Path("artifacts/model.pt")

parser = argparse.ArgumentParser(description="Export a registered model for serving")
parser.add_argument("--version", type=str, default=None, help="registry version; default = latest")
args = parser.parse_args()

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

# Pick the version: the one asked for, or the highest version number
if args.version is None:
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    version = str(max(int(v.version) for v in versions))
else:
    version = args.version

# MLflow 3 stores PyTorch models as an exported graph; its learned weights keep the
# same names as in EventDetectorCNN, so we only need the state_dict.
loaded = mlflow.pytorch.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}")
state_dict = {name: tensor.detach().clone() for name, tensor in loaded.state_dict().items()}

# hidden_channels is needed to rebuild the same architecture before loading the weights.
# classifier.weight has shape (1, hidden_channels).
hidden_channels = state_dict["classifier.weight"].shape[1]

OUTPUT_PATH.parent.mkdir(exist_ok=True)
torch.save(
    {
        "state_dict": state_dict,  # the learned weights only, no pickled class
        "hidden_channels": hidden_channels,
        "registry_name": REGISTERED_MODEL_NAME,
        "registry_version": version,
    },
    OUTPUT_PATH,
)
print(f"Exported {REGISTERED_MODEL_NAME} version {version} to {OUTPUT_PATH}")
