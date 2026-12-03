"""
svm_visualization.py — Plots for the SVM motility classifier.

Functions
---------
- plot_confusion_matrix   : heatmap for a single run.
- plot_repeated_runs      : mean ± std bar chart across N runs.
- plot_lofo_results       : per-fold metrics with aggregate mean ± std.
- plot_pr_curve           : PR curve(s) for any protocol.

All functions accept result objects from evaluation.py and display
plots via matplotlib. Nothing is saved to disk.

PR curve interface
------------------
``plot_pr_curve`` accepts a list of RunMetrics so it works identically
for all three protocols:

    plot_pr_curve([single_metrics],      protocol="Single Run")
    plot_pr_curve(repeated.per_run,      protocol="Repeated Runs (n=10)")
    plot_pr_curve([f.test for f in lofo.per_fold], protocol="LOFO",
                  fold_names=lofo.fold_names)
"""

from __future__ import annotations

from typing import List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import average_precision_score, precision_recall_curve

from constants import MOTILE
from evaluation import LOFOResult, RepeatedRunResult, RunMetrics

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

_MOTILE_COLOR    = "#2196F3"   # blue
_NONMOTILE_COLOR = "#F44336"   # red
_MEAN_COLOR      = "#212121"   # near-black for mean lines
_FOLD_ALPHA      = 0.25        # transparency for individual run/fold lines


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    metrics: RunMetrics,
    title:   str = "Confusion Matrix",
) -> None:
    """
    Plot a 2×2 confusion matrix as a colour-coded heatmap.

    Parameters
    ----------
    metrics : RunMetrics — result from any single evaluation run or fold.
    title   : str        — plot title.
    """
    cm     = metrics.confusion_matrix
    labels = ["Non-Motile", "Motile"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    # Annotate each cell with its count
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight="bold",
            )

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Repeated runs — mean ± std bar chart
# ---------------------------------------------------------------------------

def plot_repeated_runs(result: RepeatedRunResult) -> None:
    """
    Bar chart of mean ± std for each metric across N repeated runs,
    shown side by side for train and test sets.

    Parameters
    ----------
    result : RepeatedRunResult
    """
    metric_keys   = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    metric_labels = ["Accuracy", "F1", "Precision", "Recall", "PR-AUC"]

    x     = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    train_means = [result.train_mean[k] for k in metric_keys]
    train_stds  = [result.train_std[k]  for k in metric_keys]
    test_means  = [result.test_mean[k]  for k in metric_keys]
    test_stds   = [result.test_std[k]   for k in metric_keys]

    ax.bar(x - width/2, train_means, width, yerr=train_stds,
           label="Train", color=_MOTILE_COLOR, alpha=0.75, capsize=5,
           error_kw={"elinewidth": 1.5, "ecolor": _MEAN_COLOR})
    ax.bar(x + width/2, test_means,  width, yerr=test_stds,
           label="Test",  color=_NONMOTILE_COLOR, alpha=0.75, capsize=5,
           error_kw={"elinewidth": 1.5, "ecolor": _MEAN_COLOR})

    # Overlay individual run dots
    for i, key in enumerate(metric_keys):
        train_vals = [getattr(r.train, key) for r in result.per_run]
        test_vals  = [getattr(r.test,  key) for r in result.per_run]
        ax.scatter([i - width/2] * len(train_vals), train_vals,
                   color=_MEAN_COLOR, s=18, zorder=3, alpha=0.5)
        ax.scatter([i + width/2] * len(test_vals),  test_vals,
                   color=_MEAN_COLOR, s=18, zorder=3, alpha=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.set_title(f"Repeated Runs (n={result.n_runs}) — Train vs Test  mean ± std")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# LOFO — per-fold results
# ---------------------------------------------------------------------------

def plot_lofo_results(result: LOFOResult) -> None:
    """
    Plot per-fold metric values with aggregate mean ± std overlay.

    Each metric gets its own subplot row. Fold names are shown on the x-axis.

    Parameters
    ----------
    result : LOFOResult
    """
    metric_keys   = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    metric_labels = ["Accuracy", "F1", "Precision", "Recall", "PR-AUC"]

    n_folds  = result.n_folds
    x        = np.arange(n_folds)
    # Shorten fold names for display
    fold_labels = [n[:20] if len(n) > 20 else n for n in result.fold_names]

    fig, axes = plt.subplots(
        len(metric_keys), 1,
        figsize=(max(8, n_folds * 0.9), 3 * len(metric_keys)),
        sharex=True,
    )

    for ax, key, label in zip(axes, metric_keys, metric_labels):
        fold_vals = [getattr(f.test, key) for f in result.per_fold]

        ax.bar(x, fold_vals, color=_MOTILE_COLOR, alpha=0.7, label="Per-fold (test)")

        # Mean line
        mean_val = result.test_mean[key]
        std_val  = result.test_std[key]
        ax.axhline(mean_val, color=_MEAN_COLOR, linewidth=1.5,
                   linestyle="--", label=f"Mean {mean_val:.3f}")
        ax.axhspan(
            mean_val - std_val, mean_val + std_val,
            alpha=0.12, color=_MEAN_COLOR, label=f"±std {std_val:.3f}",
        )

        ax.set_ylabel(label)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(fold_labels, rotation=30, ha="right", fontsize=8)
    axes[0].set_title("Leave-One-File-Out — per-fold results")

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# PR curve  (single run, repeated runs, or LOFO)
# ---------------------------------------------------------------------------

_PR_COLOR = "#F44336"   # red — consistent across single and repeated runs


def plot_pr_curve(
    runs:      List[RunMetrics],
    protocol:  str = "",
) -> None:
    """
    Plot a precision-recall curve for any evaluation protocol.

    Single run
    ----------
    One curve computed directly from that run's y_true / y_prob.
    Legend shows the PR-AUC for that run.

    Multiple runs (repeated splits or LOFO)
    ----------------------------------------
    Predictions are pooled across all runs (y_true and y_prob concatenated),
    and one curve is computed from the pool — matching the Bayesian model's
    plot_pr_curve_pooled approach.  The legend reports both the pooled AP
    and the per-run AP mean ± std.

    Parameters
    ----------
    runs     : list of RunMetrics — pass [single_metrics] for a single run.
    protocol : str — label used in the plot title.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    # Baseline: class prevalence pooled across all runs.
    all_y_true = np.concatenate([r.y_true for r in runs])
    baseline   = float(np.sum(all_y_true == MOTILE) / len(all_y_true))
    ax.axhline(
        baseline, color="grey", linewidth=1.0, linestyle="--",
        label=f"Baseline (random) ≈ {baseline:.4f}",
    )

    if len(runs) == 1:
        run          = runs[0]
        prec, rec, _ = precision_recall_curve(
            run.y_true, run.y_prob, pos_label=MOTILE,
        )
        ax.plot(
            rec, prec,
            color=_PR_COLOR, linewidth=2.0,
            label=f"PR curve  AP = {run.pr_auc:.4f}",
        )

    else:
        # Pool predictions across all runs
        pooled_y_true = np.concatenate([r.y_true for r in runs])
        pooled_y_prob = np.concatenate([r.y_prob for r in runs])

        prec, rec, _ = precision_recall_curve(
            pooled_y_true, pooled_y_prob, pos_label=MOTILE,
        )
        pooled_ap  = float(average_precision_score(
            pooled_y_true, pooled_y_prob, pos_label=MOTILE,
        ))
        per_run_ap = [r.pr_auc for r in runs]
        mean_ap    = float(np.mean(per_run_ap))
        std_ap     = float(np.std(per_run_ap, ddof=1))

        ax.plot(
            rec, prec,
            color=_PR_COLOR, linewidth=2.0,
            label=(
                f"Pooled PR  AP = {pooled_ap:.4f}\n"
                f"Per-run AP = {mean_ap:.4f} ± {std_ap:.4f}"
            ),
        )

    ax.set_xlabel("Recall",    fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.35)

    title = "SVM Precision-Recall Curve"
    '''
    if protocol:
        title += f"  —  {protocol}"
    '''    
    ax.set_title(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.show()