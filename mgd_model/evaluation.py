"""
evaluation.py — Metrics computation and terminal reporting.

Responsibilities
----------------
- Compute confusion matrix, accuracy, precision, recall, F1 from a
  predictions dict returned by any model's predict() method.
- Print a formatted report to the terminal clearly labelled as train
  or test set.

Explicitly deferred (not in this version)
------------------------------------------
- PR-AUC / ROC-AUC curves
- Repeated-run averaging (mean ± std across n_runs)
- Per-age-group breakdown

Usage
-----
    result = evaluate(train_preds, split="train", model_type=BAYESIAN)
    print_report(result)

    result = evaluate(test_preds,  split="test",  model_type=BAYESIAN)
    print_report(result)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from constants import MOTILE, NOTMOTILE, PREDICTED_LABEL, TRUE_LABEL

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EvaluationResult
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """
    Metrics for one model evaluated on one split.

    Attributes
    ----------
    split       : "train" or "test"
    model_type  : OUTLIER or BAYESIAN (from constants)
    n_total     : Total number of objects evaluated.
    n_motile    : True motile objects in this split.
    n_nonmotile : True non-motile objects in this split.
    tp          : True positives  (predicted MOTILE,    true MOTILE)
    fp          : False positives (predicted MOTILE,    true NOTMOTILE)
    tn          : True negatives  (predicted NOTMOTILE, true NOTMOTILE)
    fn          : False negatives (predicted NOTMOTILE, true MOTILE)
    accuracy    : (TP + TN) / total
    precision   : TP / (TP + FP)
    recall      : TP / (TP + FN)
    f1          : Harmonic mean of precision and recall
    """
    split:       str
    model_type:  str
    n_total:     int
    n_motile:    int
    n_nonmotile: int
    tp:          int
    fp:          int
    tn:          int
    fn:          int
    accuracy:    float
    precision:   float
    recall:      float
    f1:          float


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def evaluate(
    predictions: Dict[str, dict],
    split:       str,
    model_type:  str,
) -> EvaluationResult:
    """
    Compute classification metrics from a model predictions dict.

    Parameters
    ----------
    predictions : dict
        Output of ``OutlierGridModel.predict()`` or
        ``BayesianGridModel.predict()``.  Each value must have
        ``TRUE_LABEL`` and ``PREDICTED_LABEL`` keys.
    split : str
        ``"train"`` or ``"test"`` — used for labelling only.
    model_type : str
        ``OUTLIER`` or ``BAYESIAN`` — used for labelling only.

    Returns
    -------
    EvaluationResult

    Raises
    ------
    ValueError
        If ``predictions`` is empty or any entry is missing required keys.
    """
    if not predictions:
        raise ValueError(
            "evaluate: predictions dict is empty. "
            "Nothing to evaluate."
        )

    true_labels  = []
    pred_labels  = []

    for obj_id, obj_data in predictions.items():
        if TRUE_LABEL not in obj_data or PREDICTED_LABEL not in obj_data:
            raise ValueError(
                f"evaluate: object {obj_id!r} is missing "
                f"TRUE_LABEL or PREDICTED_LABEL key."
            )
        true_labels.append(obj_data[TRUE_LABEL])
        pred_labels.append(obj_data[PREDICTED_LABEL])

    # --- class counts ---
    n_motile    = true_labels.count(MOTILE)
    n_nonmotile = true_labels.count(NOTMOTILE)

    # --- confusion matrix: sklearn returns [[TN, FP], [FN, TP]] ---
    cm = confusion_matrix(true_labels, pred_labels, labels=[NOTMOTILE, MOTILE])
    tn, fp, fn, tp = cm.ravel()

    # --- scalar metrics ---
    accuracy  = accuracy_score(true_labels, pred_labels)
    precision = precision_score(
        true_labels, pred_labels,
        pos_label=MOTILE, zero_division=0,
    )
    recall = recall_score(
        true_labels, pred_labels,
        pos_label=MOTILE, zero_division=0,
    )
    f1 = f1_score(
        true_labels, pred_labels,
        pos_label=MOTILE, zero_division=0,
    )

    return EvaluationResult(
        split       = split,
        model_type  = model_type,
        n_total     = len(true_labels),
        n_motile    = n_motile,
        n_nonmotile = n_nonmotile,
        tp          = int(tp),
        fp          = int(fp),
        tn          = int(tn),
        fn          = int(fn),
        accuracy    = float(accuracy),
        precision   = float(precision),
        recall      = float(recall),
        f1          = float(f1),
    )


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------

def print_report(result: EvaluationResult) -> None:
    """
    Print a formatted evaluation report to the terminal.

    Example output
    --------------

    ╔══════════════════════════════════════════════════════╗
    ║   EVALUATION REPORT — TEST SET — BAYESIAN MODEL     ║
    ╚══════════════════════════════════════════════════════╝

    Dataset
    ───────────────────────────────────────
    Total objects   :   266
    Motile          :   122  (45.9%)
    Non-Motile      :   144  (54.1%)

    Confusion Matrix
    ───────────────────────────────────────
                     Pred NOTMOTILE  Pred MOTILE
    True NOTMOTILE         138            6
    True MOTILE             28           94

    Metrics
    ───────────────────────────────────────
    Accuracy        :  0.8722
    Precision       :  0.9400
    Recall          :  0.7705
    F1 Score        :  0.8470
    ───────────────────────────────────────

    Parameters
    ----------
    result : EvaluationResult
    """
    split_label = result.split.upper()
    model_label = result.model_type.upper()
    title       = f"  EVALUATION REPORT — {split_label} SET — {model_label} MODEL  "
    width       = max(len(title), 54)
    sep         = "─" * width

    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")

    # --- dataset summary ---
    print()
    print("Dataset")
    print(sep)
    pct_m  = 100 * result.n_motile    / result.n_total if result.n_total else 0
    pct_nm = 100 * result.n_nonmotile / result.n_total if result.n_total else 0
    print(f"  {'Total objects':<18}: {result.n_total:>6}")
    print(f"  {'Motile':<18}: {result.n_motile:>6}  ({pct_m:.1f}%)")
    print(f"  {'Non-Motile':<18}: {result.n_nonmotile:>6}  ({pct_nm:.1f}%)")

    # --- confusion matrix ---
    print()
    print("Confusion Matrix")
    print(sep)
    print(f"  {'':20} {'Pred NOTMOTILE':>16} {'Pred MOTILE':>13}")
    print(f"  {'True NOTMOTILE':<20} {result.tn:>16} {result.fp:>13}")
    print(f"  {'True MOTILE':<20} {result.fn:>16} {result.tp:>13}")

    # --- metrics ---
    print()
    print("Metrics")
    print(sep)
    print(f"  {'Accuracy':<18}: {result.accuracy:.4f}")
    print(f"  {'Precision':<18}: {result.precision:.4f}")
    print(f"  {'Recall':<18}: {result.recall:.4f}")
    print(f"  {'F1 Score':<18}: {result.f1:.4f}")
    print(sep)
    print()