# Run from the repo root: python -m fashion_mnist.train
import argparse
from pathlib import Path

import cotorch as ct
import matplotlib.pyplot as plt
import numpy as np
from cotorch.functional import cross_entropy
from cotorch.optim import SGD

from fashion_mnist.data import load_data

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--out", type=Path, default=Path("fashion_mnist/cross_entropy"))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)

x_train, y_train, x_val, y_val = load_data()
one_hot = np.eye(10, dtype="float32")[y_train.astype(int)]
x_train = ct.from_buffer(x_train)
y_train = ct.from_buffer(one_hot)
x_val = ct.from_buffer(x_val)

n = x_train.shape[0]
lr = 0.02
epochs = args.epochs
batch_size = 32
hidden = 128

ct.manual_seed(args.seed)
W1 = ct.randn([784, hidden], 0, 0.05)
b1 = ct.randn([1, hidden], 0, 0.05)
W2 = ct.randn([hidden, 10], 0, 0.1)
b2 = ct.randn([1, 10], 0, 0.1)
for p in [W1, b1, W2, b2]:
    p.requires_grad = True
optimizer = SGD([W1, b1, W2, b2], lr=lr)

losses, accuracies, best = [], [], 0.0
for epoch in range(epochs):
    total = 0.0
    for i in range(0, n, batch_size):
        optimizer.zero_grad()
        size = min(batch_size, n - i)
        x = x_train.narrow(0, i, size)
        y = y_train.narrow(0, i, size)
        logits = (x @ W1 + b1).relu() @ W2 + b2
        loss = cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * size

    scores = (x_val @ W1 + b1).relu() @ W2 + b2
    guess = np.asarray(scores).argmax(axis=1)
    accuracy = (guess == y_val.flatten()).mean()
    losses.append(total / n)
    accuracies.append(accuracy)
    print(
        f"epoch {epoch + 1}: loss {losses[-1]:.4f}, accuracy {accuracy:.4f}", flush=True
    )

    # Saved every epoch, so stopping early loses nothing.
    if accuracy > best:
        best = accuracy
        np.savez(
            args.out / f"weights_seed{args.seed}.npz",
            W1=np.asarray(W1),
            b1=np.asarray(b1),
            W2=np.asarray(W2),
            b2=np.asarray(b2),
        )
    np.savetxt(
        args.out / f"metrics_seed{args.seed}.csv",
        np.column_stack([losses, accuracies]),
        delimiter=",",
        header="loss,accuracy",
        comments="",
        fmt="%.6f",
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(range(1, epoch + 2), losses)
    left.set(xlabel="epoch", ylabel="cross-entropy", title="Training loss")
    right.plot(range(1, epoch + 2), accuracies)
    right.set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    fig.tight_layout()
    fig.savefig(args.out / f"training_seed{args.seed}.png", dpi=150)
    plt.close(fig)

print(f"best validation accuracy {best:.4f}")
