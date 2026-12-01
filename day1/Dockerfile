# Layer 1: start from a small Linux that already has Python 3.11
FROM python:3.11-slim

# Layer 2: work inside a folder called /app in the container
WORKDIR /app

# Layer 3: install NumPy with an exact version, so it is identical everywhere
RUN pip install --no-cache-dir numpy==2.1.3

# Layer 4: copy my script from my Mac into the image
COPY hello.py .

# What to run when a container starts from this image
CMD ["python", "hello.py"]
