"""
Shared test setup. pytest runs this file automatically before the tests.

app.py loads the model file when it is imported, so we must point MODEL_PATH to a
dummy checkpoint BEFORE importing it. This fixture does exactly that, once per test session.
"""

import importlib
import os

import pytest
from fastapi.testclient import TestClient

from dummy_checkpoint import make_dummy_checkpoint


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    checkpoint = make_dummy_checkpoint(tmp_path_factory.mktemp("model") / "model.pt")
    os.environ["MODEL_PATH"] = str(checkpoint)  # must happen before app is imported
    app_module = importlib.import_module("app")
    return TestClient(app_module.app)  # calls the API in memory, no server needed
