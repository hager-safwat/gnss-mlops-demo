import numpy as np

# A tiny calculation, just to prove NumPy works inside the container
displacements = np.array([1.2, 0.8, 1.5, 2.1, 0.9])
print("Mean displacement:", displacements.mean())
print("NumPy version inside the container:", np.__version__)
