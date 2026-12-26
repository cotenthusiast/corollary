import gzip
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "fashion_mnist"
URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def _read(name, offset):
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urlretrieve(URL + name, partial)
        partial.rename(path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_data(n_val=10_000, seed=0):
    """Return x_train, y_train, x_val, y_val as float32.

    Images have shape (n, 784) in [0, 1]; labels are class indices, shape (n,).
    Both splits come from the 60,000 training images.
    """
    x = _read("train-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    x = x.astype(np.float32) / 255
    y = _read("train-labels-idx1-ubyte.gz", 8).astype(np.float32)
    order = np.random.default_rng(seed).permutation(len(x))
    val, train = order[:n_val], order[n_val:]
    return x[train], y[train], x[val], y[val]
