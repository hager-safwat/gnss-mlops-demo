# gnss-mlops-demo

[![CI](https://github.com/hager-safwat/gnss-mlops-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/hager-safwat/gnss-mlops-demo/actions/workflows/ci.yml)

An end-to-end MLOps pipeline around a small time-series model: it detects a slow-slip-like event
in a window of GNSS-like displacements. The model is deliberately simple; the point of the
project is everything around it: experiment tracking, a model registry, a serving API,
a container, a Kubernetes deployment, tests and continuous integration.

The data is **synthetic** (noise, a slow linear trend and, in half of the windows, an S-shaped step).
No real geodetic data is used or published.

## Architecture

```mermaid
flowchart LR
    A["data.py<br/>synthetic GNSS windows"] --> B["train.py<br/>PyTorch 1D CNN"]
    B -- "params, loss curves,<br/>F1, model" --> C[("MLflow<br/>tracking + registry")]
    C -- "export_model.py" --> D["artifacts/model.pt"]
    D --> E["app.py<br/>FastAPI: /health, /predict"]
    E --> F["Docker image<br/>gnss-api"]
    F --> G["Kubernetes (minikube)<br/>Deployment, 2 replicas<br/>+ Service"]
    H["GitHub Actions<br/>11 tests, Docker build,<br/>smoke test"] -. "every push" .-> F
```

## Results

Three runs that differ only in learning rate (seed 0, 15 epochs, 2,000 training and 500 test windows):

| Learning rate | Test F1 | Test accuracy | Training loss curve |
| --- | --- | --- | --- |
| 0.01 | 0.941 | 0.942 | Fastest; small zigzags from large steps |
| 0.001 | 0.930 | 0.932 | Smooth convergence |
| 0.0001 | 0.918 | 0.922 | Still decreasing at epoch 15: undertrained |

The best run is registered as `gnss-event-detector` version 1. With a single seed per setting,
the 0.011 F1 gap between the two best runs is not evidence that one learning rate is truly better.

Retraining on a second machine (same seed, same library versions) reproduced every F1 to the third
decimal, but the weights differ slightly: small hardware-dependent floating-point differences accumulate
over about 470 optimizer steps. Individual probabilities therefore differ around the 4th decimal
(0.9815 vs 0.9816 on the event example, 0.0969 vs 0.0966 on the noise example).

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/train.py --learning-rate 0.01        # logs a run to MLflow (mlflow.db)
python src/register_best.py                     # registers the best run's model
python src/export_model.py                      # writes artifacts/model.pt
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001   # port 5000 is taken by AirPlay on macOS

uvicorn app:app --app-dir src --port 8000       # interactive docs: http://127.0.0.1:8000/docs
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/event_window.json
```

## Run it in Docker

```bash
docker build -t gnss-api:1.1 .
docker run --rm -p 8000:8000 gnss-api:1.1
```

Image: CPU-only PyTorch on `python:3.12-slim`, about 1.4 GB on disk, 293 MB compressed.

## Deploy on Kubernetes (minikube)

```bash
minikube start --driver=docker --memory=4096 --cpus=2
minikube image load gnss-api:1.1
kubectl apply -f k8s/
kubectl get pods -w                             # 2 pods, ready about 6 s after start
minikube service gnss-api --url                 # prints a local URL to call
```

The Deployment keeps 2 replicas, with a readiness probe and a liveness probe on `/health`
and CPU and memory requests and limits. The Service load-balances requests across ready pods.
Deleting a pod by hand makes the Deployment create a replacement with a new name and IP.

## Tests and CI

```bash
python -m pytest -v                             # 11 tests
```

On every push, GitHub Actions runs the tests, builds the Docker image and starts the container
until `/health` answers. The tests use a checkpoint with random weights, because they check the API's
behaviour (status codes, shapes, ranges, logging), not the model's accuracy, which is tracked in MLflow.
The image built in CI is never deployed.

## Logging

Every `/predict` call logs the predicted probability and the request latency, in a `key=value`
format that is easy to search. `/health` is not logged, because the Kubernetes probes call it every
5 to 10 seconds.

## Kubernetes concepts, in my own words

- **Pod:** the smallest unit Kubernetes runs. It wraps one container, sometimes several, has its own IP, and is temporary: a dead pod is replaced, not repaired. (The tray carrying the plate.)
- **Deployment:** keeps a declared number of identical pods running. If one fails for any reason, it creates a replacement, and it rolls out new versions gradually. (The manager of the restaurant.)
- **Service:** a stable name and IP in front of a group of pods. It load-balances requests across ready pods. We need it because pods get a new IP every time they are replaced. (The restaurant's fixed phone number.)
- **Declarative:** I describe the state I want (for example, 1 replica of an image), not the steps. Kubernetes controllers continuously compare the actual state with the desired one and correct any difference: the reconciliation loop.

## Limitations

- Synthetic data only; the model is a small 1D CNN (1,953 parameters), not a research model.
- One seed per hyperparameter setting.
- Local cluster only (minikube, one node); no cloud deployment.
- No authentication on the API.
- Logs, not metrics: there is no Prometheus/Grafana dashboard and no automatic drift detection yet.

## Next steps

- Federated training with Flower: the same model trained across 3 simulated regions, compared with centralized training over several seeds.
- Metrics with Prometheus, and drift monitoring on the logged predictions.
- Export to ONNX to make the serving image smaller.
