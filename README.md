# gnss-mlops-demo

Learning MLOps step by step on a GNSS time-series model:
Docker, MLflow, FastAPI, Kubernetes, GitHub Actions and federated learning with Flower.

## Progress
- [x] Day 1: first Docker image (Python 3.11 + NumPy)
- [x] Day 2: MLflow experiment tracking (3 runs) and model registry
- [x] Day 3: FastAPI service in Docker (gnss-api:1.0)

## Kubernetes concepts, in my own words
- **Pod:** the smallest unit Kubernetes runs. It wraps one container, sometimes several, has its own IP, and is temporary: a dead pod is replaced, not repaired. (The tray carrying the plate.)
- **Deployment:** keeps a declared number of identical pods running. If one fails for any reason, it creates a replacement, and it rolls out new versions gradually. (The manager of the restaurant.)
- **Service:** a stable name and IP in front of a group of pods. It load-balances requests across ready pods. We need it because pods get a new IP every time they are replaced. (The restaurant's fixed phone number.)
- **Declarative:** I describe the state I want (for example, 1 replica of an image), not the steps. Kubernetes controllers continuously compare the actual state with the desired one and correct any difference: the reconciliation loop.
- [x] Day 4: minikube cluster and first Deployment + Service (hello-minikube)
- [x] Day 5: gnss-api on Kubernetes (2 replicas, probes, Service, self-healing)
- [x] Day 6: 9 pytest tests and GitHub Actions CI (tests, Docker build, smoke test)
