from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_california_housing

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_data(val_fraction=0.2, seed=0):
    """Return x_train, y_train, x_val, y_val as float32; y has shape (n, 1).

    Features are standardised with the training split's mean and std.
    """
    x, y = fetch_california_housing(data_home=DATA_DIR, return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(x))
    n_val = int(len(x) * val_fraction)
    val, train = order[:n_val], order[n_val:]

    mean, std = x[train].mean(axis=0), x[train].std(axis=0)
    x = ((x - mean) / std).astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)
    return x[train], y[train], x[val], y[val]
