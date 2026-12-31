# Run from the repo root: python -m fashion_mnist.run_seeds
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cotorch as ct
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=5)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--out", type=Path, default=Path("fashion_mnist/cross_entropy"))
args = parser.parse_args()


def read_metrics(seed):
    path = args.out / f"metrics_seed{seed}.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


for seed in range(args.seeds):
    # Written only after a run succeeds.
    timing = args.out / f"seconds_seed{seed}.txt"
    if timing.exists() and len(read_metrics(seed)) == args.epochs:
        print(f"seed {seed}: already finished, skipping", flush=True)
        continue
    timing.unlink(missing_ok=True)
    print(f"seed {seed}: starting", flush=True)
    start = time.monotonic()
    command = [sys.executable, "-m", "fashion_mnist.train", "--seed", str(seed)]
    command += ["--epochs", str(args.epochs), "--out", str(args.out)]
    code = subprocess.run(command).returncode
    if code != 0:
        sys.exit(f"seed {seed} failed with exit code {code}, see the output above")
    timing.write_text(f"{time.monotonic() - start:.1f}\n")

lines = ["seed  best accuracy  best epoch  final accuracy"]
best, final, seconds = [], [], 0.0
for seed in range(args.seeds):
    accuracy = read_metrics(seed)[:, 1]
    best.append(accuracy.max())
    final.append(accuracy[-1])
    seconds += float((args.out / f"seconds_seed{seed}.txt").read_text())
    lines.append(
        f"{seed:>4}  {best[-1]:>13.4f}  {accuracy.argmax() + 1:>10}  {final[-1]:>14.4f}"
    )

commit = subprocess.check_output(
    ["git", "describe", "--always", "--dirty", "--abbrev=40"], text=True
).strip()
lines += [
    "",
    f"best accuracy:  mean {np.mean(best):.4f}, std {np.std(best, ddof=1):.4f}",
    f"final accuracy: mean {np.mean(final):.4f}, std {np.std(final, ddof=1):.4f}",
    "std is the sample standard deviation",
    "",
    f"cotorch {ct.__version__}",
    f"commit {commit}",
    f"total training time {seconds / 60:.1f} minutes",
]
summary = "\n".join(lines) + "\n"
(args.out / "summary.txt").write_text(summary)
print(summary, end="")
