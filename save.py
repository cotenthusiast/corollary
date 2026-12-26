import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_metrics(path, history):
    """Write {name: [value per epoch]} to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *history])
        for epoch, row in enumerate(zip(*history.values(), strict=True), start=1):
            writer.writerow([epoch, *row])


def save_weights(path, weights):
    """Write {name: array or tensor} to .npz."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{name: np.asarray(w) for name, w in weights.items()})


def save_plot(path, history, metric):
    """Plot every series in history whose name ends in metric, e.g. "loss"."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    for name, values in history.items():
        if name.endswith(metric):
            ax.plot(range(1, len(values) + 1), values, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.legend()
    fig.savefig(path)
    plt.close(fig)
