"""Overlay completion-delay CDFs from eval_completion_delay.py outputs.

Usage:
    python friendly/plot_cdf.py --out fig.png \
        baseline=runs/eval/baseline.npz \
        attacked=runs/eval/attacked.npz
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=path.npz pairs")
    p.add_argument("--out", type=str, default="cdf.png")
    p.add_argument("--title", type=str, default="Completion delay CDF")
    args = p.parse_args()

    plt.figure(figsize=(6, 4.2))
    for spec in args.runs:
        label, path = spec.split("=", 1)
        d = np.load(path, allow_pickle=True)
        delays = np.sort(d["delays"])
        n_tot = len(delays) + int(d["fails"])
        xs = np.arange(0, delays.max() + 1)
        cdf = [(delays <= x).sum() / n_tot for x in xs]
        mean = delays.mean()
        plt.step(xs, cdf, where="post",
                 label=f"{label} (mean {mean:.2f})")
    plt.xlabel("Completion delay (coded packets)")
    plt.ylabel("CDF")
    plt.title(args.title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=180)
    print("saved", args.out)


if __name__ == "__main__":
    main()
