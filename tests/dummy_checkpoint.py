"""
Create a model checkpoint with RANDOM weights, in the same format as export_model.py.

Why: the real artifacts/model.pt is never on GitHub (*.pt is in .gitignore), so GitHub Actions
cannot use it. Tests check the API's behaviour (status codes, shapes, ranges), not the model's
accuracy, so random weights are enough. Never deploy a dummy checkpoint.

Usage from the command line (used by the CI workflow before docker build):
    python tests/dummy_checkpoint.py artifacts/model.pt
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model import EventDetectorCNN  # noqa: E402  (import after fixing the path)


def make_dummy_checkpoint(path: Path, hidden_channels: int = 16) -> Path:
    torch.manual_seed(0)  # same random weights every time: reproducible tests
    model = EventDetectorCNN(hidden_channels)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_channels": hidden_channels,
            "registry_name": "dummy-for-tests",
            "registry_version": "0",
        },
        path,
    )
    return path


if __name__ == "__main__":
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts/model.pt")
    make_dummy_checkpoint(output)
    print(f"Dummy checkpoint (random weights) written to {output}")
