"""
Synthetic GNSS-like time series for learning MLOps.

Each sample is one station's daily displacement over WINDOW_LENGTH days.
Label 1 = a slow-slip-like event is inside the window, label 0 = only noise.

The event is a smooth "S-shaped" step (a sigmoid), which is a simple stand-in
for the transient displacement of a slow slip event. This is NOT real geodetic
data and NOT the ISTerre pipeline: it only gives us a realistic-looking task
to practise MLflow, Docker and Kubernetes on, without publishing any real data.
"""

import numpy as np

WINDOW_LENGTH = 60  # number of daily samples in one window


def make_dataset(n_samples: int, noise_std: float, seed: int):
    """
    Build a balanced dataset of noisy windows, half with an event, half without.

    Parameters
    ----------
    n_samples : total number of windows to generate
    noise_std : standard deviation of the Gaussian noise (mm). Higher = harder task.
    seed      : random seed, so the same arguments always give the same data

    Returns
    -------
    signals : float32 array of shape (n_samples, WINDOW_LENGTH)
    labels  : int64 array of shape (n_samples,), values 0 or 1
    """
    rng = np.random.default_rng(seed)
    time_axis = np.arange(WINDOW_LENGTH)

    signals = np.zeros((n_samples, WINDOW_LENGTH), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        # Background: white noise plus a slow random linear trend (plate motion)
        trend_slope = rng.normal(0.0, 0.02)
        window = trend_slope * time_axis + rng.normal(0.0, noise_std, WINDOW_LENGTH)

        has_event = i % 2 == 0  # alternate so classes are exactly balanced
        if has_event:
            amplitude = rng.uniform(2.0, 6.0)      # total displacement of the event, mm
            center_day = rng.uniform(15, 45)       # when the event happens
            duration_days = rng.uniform(3.0, 10.0) # how gradual the step is
            sigmoid_step = 1.0 / (1.0 + np.exp(-(time_axis - center_day) / duration_days))
            window = window + amplitude * sigmoid_step
            labels[i] = 1

        signals[i] = window

    # Shuffle so the 0/1 alternation does not leak into the train/test split
    order = rng.permutation(n_samples)
    return signals[order], labels[order]
