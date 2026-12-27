# Run from the repo root: python -m fashion_mnist.train
import cotorch as ct
import matplotlib.pyplot as plt
import numpy as np

from fashion_mnist.data import load_data

x_train, y_train, x_val, y_val = load_data()
one_hot = np.eye(10, dtype="float32")[y_train.astype(int)]
x_train = ct.from_buffer(x_train)
y_train = ct.from_buffer(one_hot)
x_val = ct.from_buffer(x_val)

n = x_train.shape[0]
lr = 0.1
epochs = 100
batch_size = 32
hidden = 128

ct.manual_seed(0)
W1 = ct.randn([784, hidden], 0, 0.05)
b1 = ct.randn([1, hidden], 0, 0.05)
W2 = ct.randn([hidden, 10], 0, 0.1)
b2 = ct.randn([1, 10], 0, 0.1)
for p in [W1, b1, W2, b2]:
    p.requires_grad = True

losses, accuracies, best = [], [], 0.0
for epoch in range(epochs):
    total = 0.0
    for i in range(0, n, batch_size):
        for p in [W1, b1, W2, b2]:
            p.zero_grad()
        size = min(batch_size, n - i)
        x = x_train.narrow(0, i, size)
        y = y_train.narrow(0, i, size)
        pred = (x @ W1 + b1).relu() @ W2 + b2
        error = y - pred
        loss = (error * error).mean()
        loss.backward()
        W1 -= lr * W1.grad
        b1 -= lr * b1.grad
        W2 -= lr * W2.grad
        b2 -= lr * b2.grad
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
            "fashion_mnist/weights.npz",
            W1=np.asarray(W1),
            b1=np.asarray(b1),
            W2=np.asarray(W2),
            b2=np.asarray(b2),
        )
    np.savetxt(
        "fashion_mnist/metrics.csv",
        np.column_stack([losses, accuracies]),
        delimiter=",",
        header="loss,accuracy",
        comments="",
        fmt="%.6f",
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(range(1, epoch + 2), losses)
    left.set(xlabel="epoch", ylabel="mean squared error", title="Training loss")
    right.plot(range(1, epoch + 2), accuracies)
    right.set(xlabel="epoch", ylabel="accuracy", title="Validation accuracy")
    fig.tight_layout()
    fig.savefig("fashion_mnist/training.png", dpi=150)
    plt.close(fig)

print(f"best validation accuracy {best:.4f}")
