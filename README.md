# corollary

Short results that follow directly from CoTorch.

| Model | Setup | Result |
|---|---|---|
| [Linear regression](linear_regression/train.py) | California Housing | validation MSE 0.497 |
| [Fashion-MNIST](fashion_mnist/train.py) | 784-128-10 network, squared error | validation accuracy 89.0% |
| transformer: next | | |

Fashion-MNIST: 100 epochs at lr 0.1 (`train.py`, 88.85%), then 50 more from the best checkpoint at lr 0.01 (88.98%).

![Linear regression loss](linear_regression/loss.png)

![Fashion-MNIST training loss and validation accuracy](fashion_mnist/training_full.png)

## Running

```bash
pip install git+https://github.com/cotenthusiast/cotorch
pip install -r requirements.txt
python -m linear_regression.train
```

[CoTorch](https://github.com/cotenthusiast/cotorch)
