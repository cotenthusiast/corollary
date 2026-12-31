# corollary

Short results that follow directly from CoTorch.

| Model | Setup | Result |
|---|---|---|
| [Linear regression](linear_regression/train.py) | California Housing | validation MSE 0.497 |
| [Fashion-MNIST](fashion_mnist/train.py) | 784-128-10 network, cross-entropy, SGD | best validation accuracy 89.1% ± 0.1 over 5 seeds |
| transformer: next | | |

Fashion-MNIST: "best" is the best epoch on the validation set, averaged over the seeds, ± the standard deviation. By epoch 100 accuracy slips to 88.7%. Per-seed numbers are in [summary.txt](fashion_mnist/cross_entropy/summary.txt).

The earlier squared-error run reached [88.85%](fashion_mnist/metrics.csv) in a single run.

![Linear regression loss](linear_regression/loss.png)

![Fashion-MNIST training loss and validation accuracy, seed 0](fashion_mnist/cross_entropy/training_seed0.png)

## Running

You need Python 3.12+ and a C++20 compiler, because installing the requirements compiles CoTorch. Run these from the repo root:

```bash
pip install -r requirements.txt
python -m linear_regression.train
python -m fashion_mnist.train --seed 0    # one seed
python -m fashion_mnist.run_seeds         # seeds 0-4
```

| Script | Downloads into `data/` | Saves next to the script |
|---|---|---|
| `linear_regression.train` | California Housing, through scikit-learn | `weights.npz`, `loss.png` |
| `fashion_mnist.train` | Fashion-MNIST training images and labels | in `cross_entropy/`: `weights_seed0.npz`, `metrics_seed0.csv`, `training_seed0.png` |
| `fashion_mnist.run_seeds` | the same | the above for each seed, plus `seconds_seed0.txt` and `summary.txt` |

Running a `train` script again overwrites its saved files. `run_seeds` skips finished seeds, including the ones committed here, so for a fresh run give it a new folder with `--out`.

A Fashion-MNIST seed (100 epochs) takes about 3 minutes on my laptop, with the CPU-tuned build below.

For an optional faster build of CoTorch, tuned to your CPU:

```bash
CXXFLAGS="-march=native" pip install --no-cache-dir --force-reinstall cotorch
```

[CoTorch](https://github.com/cotenthusiast/cotorch)
