# Run from the repo root: python -m linear_regression.train
import cotorch as ct
import matplotlib.pyplot as plt
import numpy as np

from linear_regression.data import load_data

x_train, y_train, x_val, y_val = [ct.from_buffer(a) for a in load_data()]

epochs = 500
lr = 0.1
w = ct.zeros([8, 1])
b = ct.zeros([1, 1])
w.requires_grad = True
b.requires_grad = True

losses = []
for epoch in range(epochs):
    w.zero_grad()
    b.zero_grad()
    error = x_train @ w + b - y_train
    loss = (error * error).mean()
    loss.backward()
    w -= lr * w.grad
    b -= lr * b.grad

    losses.append(loss.item())
    if (epoch + 1) % 50 == 0:
        print(f"epoch {epoch + 1}: loss {loss.item():.4f}")

error = x_val @ w + b - y_val
print(f"validation loss {(error * error).mean().item():.4f}")

names = [
    "income",
    "age",
    "rooms",
    "bedrooms",
    "population",
    "people per home",
    "latitude",
    "longitude",
]
for name, weight in zip(names, np.asarray(w).flatten()):
    print(f"{name:>16} {weight:+.3f}")

np.savez("linear_regression/weights.npz", w=np.asarray(w), b=np.asarray(b))

plt.plot(losses)
plt.xlabel("epoch")
plt.ylabel("mean squared error")
plt.title("Linear regression on California Housing")
plt.savefig("linear_regression/loss.png", dpi=150)
