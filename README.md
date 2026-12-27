# corollary

Short results that follow directly from CoTorch.

| Model | Setup | Result |
|---|---|---|
| [Linear regression](linear_regression/train.py) | California Housing | validation MSE 0.497 |
| [Fashion-MNIST](fashion_mnist/train.py) | 784-128-10 network, squared error | validation accuracy 89.0% |
| transformer: next | | |

Fashion-MNIST: `train.py` on its own is the 100-epoch run at lr 0.1, which reaches 88.85%. The 88.98% came from 50 more epochs at lr 0.01, starting from the best checkpoint, in a separate one-off run that is not in this repo.

![Linear regression loss](linear_regression/loss.png)

![Fashion-MNIST training loss and validation accuracy](fashion_mnist/training_full.png)

## Running

You need Python 3.12+ and a C++20 compiler, because installing the requirements compiles CoTorch. Run these from the repo root:

```bash
pip install -r requirements.txt
python -m linear_regression.train
python -m fashion_mnist.train
```

| Script | Downloads into `data/` | Saves next to the script |
|---|---|---|
| `linear_regression.train` | California Housing, through scikit-learn | `weights.npz`, `loss.png` |
| `fashion_mnist.train` | Fashion-MNIST training images and labels | `weights.npz`, `metrics.csv`, `training.png` |

Running a script again overwrites its saved files. The 100 Fashion-MNIST epochs take about an hour on my laptop.

For an optional faster build of CoTorch, tuned to your CPU:

```bash
CXXFLAGS="-march=native" pip install --no-cache-dir --force-reinstall cotorch
```

[CoTorch](https://github.com/cotenthusiast/cotorch)
