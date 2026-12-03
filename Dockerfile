# Serving image for the GNSS event detector API
FROM python:3.12-slim

WORKDIR /app

# 1. PyTorch CPU-only build: no GPU libraries, so the image stays far smaller
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# 2. The web libraries, pinned. Copied before the code so this layer stays cached
#    when only the code changes.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# 3. Only what serving needs: the architecture, the API, the exported weights
COPY src/model.py src/app.py ./
COPY artifacts/model.pt ./artifacts/model.pt

# 4. Document the port, then start the server listening on all network interfaces
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
