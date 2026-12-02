"""
Find the run with the highest test F1 in the experiment and register its model
in the MLflow Model Registry under the name "gnss-event-detector".

Run from the project root, with the virtual environment active:
    python src/register_best.py
"""

import mlflow

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "gnss-event-detection"
REGISTERED_MODEL_NAME = "gnss-event-detector"

mlflow.set_tracking_uri(TRACKING_URI)

# search_runs returns a pandas DataFrame, already sorted best-first by test F1
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    order_by=["metrics.test_f1 DESC"],
)
if runs.empty:
    raise SystemExit("No runs found: run src/train.py first.")

best = runs.iloc[0]
print(f"Best run: {best['tags.mlflow.runName']}  test_f1={best['metrics.test_f1']:.3f}")

# Each new registration of the same name creates a new version: 1, 2, 3...
version = mlflow.register_model(model_uri=best["tags.model_uri"], name=REGISTERED_MODEL_NAME)
print(f"Registered '{REGISTERED_MODEL_NAME}' version {version.version}")
