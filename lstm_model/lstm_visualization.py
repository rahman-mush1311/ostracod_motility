"""
lstm_visualization.py — Plots from saved LSTM outputs (no model reload).

    plot_training_history(run_dir)               loss / accuracy per epoch
    plot_pr_curve(repeated_dir)                  Fig 7 LSTM curve (pooled + per-run AP)
    pr_curve_points(repeated_dir)                (recall, precision, pooled_ap, per_run_aps)
                                                 for a combined SVM/Bayesian/LSTM figure

    python src/lstm_visualization.py results/lstm/repeated_1   (or lofo_1)
"""

from __future__ import annotations

import os
import pickle
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def plot_training_history(run_dir: str, save_path: str = None) -> str:
    """Uses training_history.pkl (finished run) or training_log.csv (written every
    epoch, so this also works while a run is training or after a crash)."""
    pkl = os.path.join(run_dir, "training_history.pkl")
    if os.path.exists(pkl):
        with open(pkl, "rb") as f:
            h = pickle.load(f)
    else:
        h = pd.read_csv(os.path.join(run_dir, "training_log.csv")).to_dict("list")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ep = np.arange(1, len(h[key]) + 1)
        ax.plot(ep, h[key], label=f"train {key}")
        ax.plot(ep, h[f"val_{key}"], label=f"val {key}")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_title(key)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    save_path = save_path or os.path.join(run_dir, "training_history.png")
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return save_path


def pr_curve_points(repeated_dir: str):
    preds = pd.read_csv(os.path.join(repeated_dir, "pooled_test_predictions.csv"))
    precision, recall, _ = precision_recall_curve(preds.ground_truth, preds.score)
    pooled_ap = average_precision_score(preds.ground_truth, preds.score)
    per_run = [average_precision_score(g.ground_truth, g.score)
               for _, g in preds.groupby("seed")]
    return recall, precision, pooled_ap, per_run, float(preds.ground_truth.mean())


def plot_pr_curve(repeated_dir: str, save_path: str = None) -> str:
    recall, precision, ap, per_run, base = pr_curve_points(repeated_dir)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="tab:orange",
            label=f"LSTM pooled AP={ap:.2f}\nper-run={np.mean(per_run):.2f}±{np.std(per_run):.2f}")
    ax.axhline(base, ls="--", color="grey", lw=1, label=f"baseline (random) = {base:.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.05),
           title="Precision-Recall — LSTM (pooled over runs)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    save_path = save_path or os.path.join(repeated_dir, "pr_curve.png")
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    d = sys.argv[1]
    if os.path.exists(os.path.join(d, "pooled_test_predictions.csv")):
        print(plot_pr_curve(d))
    for s in sorted(os.listdir(d)):
        sub = os.path.join(d, s)
        if (s.startswith("seed_") or s.startswith("fold_")) and any(
                os.path.exists(os.path.join(sub, f))
                for f in ("training_history.pkl", "training_log.csv")):
            print(plot_training_history(sub))
