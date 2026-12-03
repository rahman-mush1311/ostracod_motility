"""
evaluation.py — Evaluation protocols for the SVM motility classifier.

Protocols
---------
- Single run     : one 80/20 per-session split, pool, train, evaluate.
- Repeated runs  : N independent 80/20 splits; report mean ± std.
- Leave-one-out  : hold out one session as test, train on the rest.
- PR curve       : precision-recall curve and PR-AUC from any protocol output.

Explicit non-responsibilities
------------------------------
- File loading and parsing    → data_parser.py
- Trajectory QA filtering     → trajectory_qa.py
- Feature extraction          → features.py
- Model training / predicting → svm_classifier.py

Input convention
----------------
All protocols accept ``sessions``, a list of (session_name, session_dict)
pairs where each session_dict is the output of ``trajectory_qa.run_qa``
(already filtered). Session identity is preserved so LOFO can hold out
one session at a time.

    sessions: List[Tuple[str, Dict[str, dict]]]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from config import ExperimentConfig
from constants import MOTILE
from data_parser import DataLoader
from feature_extraction import build_feature_matrix
from svm_classifier import SVMClassifier

logger = logging.getLogger(__name__)

# Convenient type alias
Sessions = List[Tuple[str, Dict[str, dict]]]


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RunMetrics:
    """Metrics for a single evaluation run or fold."""
    accuracy:         float
    f1:               float
    precision:        float
    recall:           float
    pr_auc:           float
    confusion_matrix: np.ndarray   # shape (2, 2), rows=actual, cols=predicted
    n_test:           int          # total test objects
    n_motile_test:    int          # motile objects in test set
    n_nonmotile_test: int          # non-motile objects in test set
    y_true:           np.ndarray   # ground truth labels for this run/fold
    y_prob:           np.ndarray   # motile-class probability scores


@dataclass
class SplitRunResult:
    """Train and test metrics for a single evaluation run."""
    train: RunMetrics
    test:  RunMetrics


@dataclass
class RepeatedRunResult:
    """Aggregated results across N repeated 80/20 runs."""
    per_run:    List[SplitRunResult]
    n_runs:     int
    train_mean: Dict[str, float]   # metric name → mean over training sets
    train_std:  Dict[str, float]
    test_mean:  Dict[str, float]   # metric name → mean over test sets
    test_std:   Dict[str, float]


@dataclass
class LOFOResult:
    """Results from leave-one-file-out evaluation."""
    per_fold:     List[SplitRunResult]  # one entry per fold, each has .train and .test
    fold_names:   List[str]             # session name for each fold
    n_folds:      int
    train_mean:   Dict[str, float]
    train_std:    Dict[str, float]
    test_mean:    Dict[str, float]
    test_std:     Dict[str, float]


@dataclass
class PRCurveData:
    """Precision-recall curve data."""
    precisions:  np.ndarray   # shape (n_thresholds + 1,)
    recalls:     np.ndarray   # shape (n_thresholds + 1,)
    thresholds:  np.ndarray   # shape (n_thresholds,)
    pr_auc:      float        # area under the PR curve (average precision)
    protocol:    str          # e.g. 'single_run', 'repeated', 'lofo'


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> RunMetrics:
    """
    Compute all evaluation metrics from predictions.

    Parameters
    ----------
    y_true : np.ndarray of shape (n,) — ground truth labels.
    y_pred : np.ndarray of shape (n,) — predicted labels.
    y_prob : np.ndarray of shape (n,) — motile-class probability scores.

    Returns
    -------
    RunMetrics
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return RunMetrics(
        accuracy         = float(accuracy_score(y_true, y_pred)),
        f1               = float(f1_score(y_true, y_pred, pos_label=MOTILE, zero_division=0)),
        precision        = float(precision_score(y_true, y_pred, pos_label=MOTILE, zero_division=0)),
        recall           = float(recall_score(y_true, y_pred, pos_label=MOTILE, zero_division=0)),
        pr_auc           = float(average_precision_score(y_true, y_prob, pos_label=MOTILE)),
        confusion_matrix = cm,
        n_test           = len(y_true),
        n_motile_test    = int(np.sum(y_true == MOTILE)),
        n_nonmotile_test = int(np.sum(y_true != MOTILE)),
        y_true           = y_true.copy(),
        y_prob           = y_prob.copy(),
    )


def _aggregate_metrics(runs: List[RunMetrics]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute mean and std across a list of RunMetrics.

    Parameters
    ----------
    runs : list of RunMetrics

    Returns
    -------
    mean : dict {metric_name: mean_value}
    std  : dict {metric_name: std_value}  (ddof=1, unbiased)
    """
    keys = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    mean = {k: float(np.mean([getattr(r, k) for r in runs])) for k in keys}
    std  = {k: float(np.std( [getattr(r, k) for r in runs], ddof=1)) for k in keys}
    return mean, std


def _split_and_pool(
    sessions: Sessions,
    seed: int,
    config: ExperimentConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split each session 80/20, build feature matrices, and pool across sessions.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    seed     : random seed for this split.
    config   : ExperimentConfig.

    Returns
    -------
    X_train, y_train, X_test, y_test : np.ndarray
    """
    X_train_parts, y_train_parts = [], []
    X_test_parts,  y_test_parts  = [], []

    for name, session in sessions:
        train_dict, test_dict = DataLoader.split_train_test(
            session, ratio=config.train_ratio, seed=seed
        )

        X_tr, y_tr, _ = build_feature_matrix(train_dict)
        X_te, y_te, _ = build_feature_matrix(test_dict)

        if X_tr.shape[0] == 0 or X_te.shape[0] == 0:
            logger.warning(
                "Session %r produced an empty train or test split — skipping.", name
            )
            continue

        X_train_parts.append(X_tr)
        y_train_parts.append(y_tr)
        X_test_parts.append(X_te)
        y_test_parts.append(y_te)

    if not X_train_parts:
        raise ValueError("All sessions produced empty splits. Check QA filtering.")

    return (
        np.vstack(X_train_parts), np.concatenate(y_train_parts),
        np.vstack(X_test_parts),  np.concatenate(y_test_parts),
    )


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------

def evaluate_single_run(
    sessions: Sessions,
    config:   ExperimentConfig,
    seed:     Optional[int] = None,
) -> SplitRunResult:
    """
    One 80/20 split per session, pooled train and test sets, one model.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    config   : ExperimentConfig.
    seed     : random seed. Defaults to config.random_seed.

    Returns
    -------
    SplitRunResult — train and test metrics.
    """
    if seed is None:
        seed = config.random_seed

    logger.info("=== Single run (seed=%d) ===", seed)

    X_train, y_train, X_test, y_test = _split_and_pool(sessions, seed, config)

    logger.info(
        "Train: %d objects (%d motile, %d non-motile) | "
        "Test: %d objects (%d motile, %d non-motile).",
        len(y_train), int(np.sum(y_train == MOTILE)), int(np.sum(y_train != MOTILE)),
        len(y_test),  int(np.sum(y_test  == MOTILE)), int(np.sum(y_test  != MOTILE)),
    )

    clf = SVMClassifier(config)
    clf.train(X_train, y_train)

    # Evaluate on test set
    y_pred_test, y_prob_test = clf.predict(X_test)
    test_metrics = _compute_metrics(y_test, y_pred_test, y_prob_test)

    # Evaluate on train set
    y_pred_train, y_prob_train = clf.predict(X_train)
    train_metrics = _compute_metrics(y_train, y_pred_train, y_prob_train)

    logger.info(
        "Train — Acc: %.3f | F1: %.3f | Prec: %.3f | Rec: %.3f | PR-AUC: %.3f",
        train_metrics.accuracy, train_metrics.f1,
        train_metrics.precision, train_metrics.recall, train_metrics.pr_auc,
    )
    logger.info(
        "Test  — Acc: %.3f | F1: %.3f | Prec: %.3f | Rec: %.3f | PR-AUC: %.3f",
        test_metrics.accuracy, test_metrics.f1,
        test_metrics.precision, test_metrics.recall, test_metrics.pr_auc,
    )

    return SplitRunResult(train=train_metrics, test=test_metrics)


# ---------------------------------------------------------------------------
# Repeated runs
# ---------------------------------------------------------------------------

def evaluate_repeated_runs(
    sessions: Sessions,
    config:   ExperimentConfig,
) -> RepeatedRunResult:
    """
    Run N independent 80/20 splits and report mean ± std across runs.

    Each run i uses seed = config.random_seed + i, ensuring reproducibility
    and independence between runs.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    config   : ExperimentConfig — uses config.n_runs and config.random_seed.

    Returns
    -------
    RepeatedRunResult
    """
    logger.info("=== Repeated runs (n=%d) ===", config.n_runs)

    per_run: List[SplitRunResult] = []

    for i in range(config.n_runs):
        seed = config.random_seed + i
        logger.info("Run %d/%d (seed=%d)", i + 1, config.n_runs, seed)
        result = evaluate_single_run(sessions, config, seed=seed)
        per_run.append(result)

    train_mean, train_std = _aggregate_metrics([r.train for r in per_run])
    test_mean,  test_std  = _aggregate_metrics([r.test  for r in per_run])

    logger.info(
        "Repeated runs — Train Acc: %.3f±%.3f | Test Acc: %.3f±%.3f | "
        "Train PR-AUC: %.3f±%.3f | Test PR-AUC: %.3f±%.3f",
        train_mean["accuracy"], train_std["accuracy"],
        test_mean["accuracy"],  test_std["accuracy"],
        train_mean["pr_auc"],   train_std["pr_auc"],
        test_mean["pr_auc"],    test_std["pr_auc"],
    )

    return RepeatedRunResult(
        per_run    = per_run,
        n_runs     = config.n_runs,
        train_mean = train_mean,
        train_std  = train_std,
        test_mean  = test_mean,
        test_std   = test_std,
    )


# ---------------------------------------------------------------------------
# Leave-one-file-out
# ---------------------------------------------------------------------------

def evaluate_lofo(
    sessions: Sessions,
    config:   ExperimentConfig,
) -> LOFOResult:
    """
    Leave-one-file-out evaluation.

    In each fold, one session is held out entirely as the test set.
    All remaining sessions are used for training (no splitting within them —
    each training session contributes all its objects).

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
               Must contain at least 2 sessions.
    config   : ExperimentConfig.

    Returns
    -------
    LOFOResult
    """
    if len(sessions) < 2:
        raise ValueError(
            f"LOFO requires at least 2 sessions; got {len(sessions)}."
        )

    logger.info("=== Leave-one-file-out (n_folds=%d) ===", len(sessions))

    per_fold:   List[RunMetrics] = []
    fold_names: List[str]        = []

    for i, (held_out_name, held_out_session) in enumerate(sessions):
        logger.info(
            "Fold %d/%d — held out: %r", i + 1, len(sessions), held_out_name
        )

        # Training: all sessions except the held-out one
        train_sessions = [
            (name, sess) for name, sess in sessions if name != held_out_name
        ]

        # Build train feature matrix by pooling all training sessions
        X_train_parts, y_train_parts = [], []
        for name, sess in train_sessions:
            X_tr, y_tr, _ = build_feature_matrix(sess)
            if X_tr.shape[0] == 0:
                logger.warning("Session %r is empty after feature extraction — skipping.", name)
                continue
            X_train_parts.append(X_tr)
            y_train_parts.append(y_tr)

        if not X_train_parts:
            logger.error("Fold %d: no valid training data — skipping fold.", i + 1)
            continue

        X_train = np.vstack(X_train_parts)
        y_train = np.concatenate(y_train_parts)

        # Build test feature matrix from held-out session
        X_test, y_test, _ = build_feature_matrix(held_out_session)

        if X_test.shape[0] == 0:
            logger.error(
                "Fold %d: held-out session %r produced no valid features — skipping.",
                i + 1, held_out_name,
            )
            continue

        logger.info(
            "Train: %d objects (%d motile, %d non-motile) | "
            "Test: %d objects (%d motile, %d non-motile).",
            len(y_train), int(np.sum(y_train == MOTILE)), int(np.sum(y_train != MOTILE)),
            len(y_test),  int(np.sum(y_test  == MOTILE)), int(np.sum(y_test  != MOTILE)),
        )

        clf = SVMClassifier(config)
        clf.train(X_train, y_train)

        y_pred_test,  y_prob_test  = clf.predict(X_test)
        y_pred_train, y_prob_train = clf.predict(X_train)

        test_metrics  = _compute_metrics(y_test,  y_pred_test,  y_prob_test)
        train_metrics = _compute_metrics(y_train, y_pred_train, y_prob_train)

        per_fold.append(SplitRunResult(train=train_metrics, test=test_metrics))
        fold_names.append(held_out_name)

        logger.info(
            "Fold %r — Train Acc: %.3f | F1: %.3f | Prec: %.3f | Rec: %.3f | PR-AUC: %.3f",
            held_out_name,
            train_metrics.accuracy, train_metrics.f1,
            train_metrics.precision, train_metrics.recall, train_metrics.pr_auc,
        )
        logger.info(
            "Fold %r — Test  Acc: %.3f | F1: %.3f | Prec: %.3f | Rec: %.3f | PR-AUC: %.3f",
            held_out_name,
            test_metrics.accuracy, test_metrics.f1,
            test_metrics.precision, test_metrics.recall, test_metrics.pr_auc,
        )

    train_mean, train_std = _aggregate_metrics([f.train for f in per_fold])
    test_mean,  test_std  = _aggregate_metrics([f.test  for f in per_fold])

    logger.info(
        "LOFO summary — Train Acc: %.3f±%.3f | Test Acc: %.3f±%.3f | "
        "Train PR-AUC: %.3f±%.3f | Test PR-AUC: %.3f±%.3f",
        train_mean["accuracy"], train_std["accuracy"],
        test_mean["accuracy"],  test_std["accuracy"],
        train_mean["pr_auc"],   train_std["pr_auc"],
        test_mean["pr_auc"],    test_std["pr_auc"],
    )

    return LOFOResult(
        per_fold    = per_fold,
        fold_names  = fold_names,
        n_folds     = len(per_fold),
        train_mean  = train_mean,
        train_std   = train_std,
        test_mean   = test_mean,
        test_std    = test_std,
    )


# ---------------------------------------------------------------------------
# PR curve
# ---------------------------------------------------------------------------

def compute_pr_curve(
    y_true:   np.ndarray,
    y_prob:   np.ndarray,
    protocol: str = "",
) -> PRCurveData:
    """
    Compute the precision-recall curve and PR-AUC from prediction outputs.

    This function is protocol-agnostic — pass in y_true and y_prob from
    any evaluation run (single, repeated, or LOFO) to get the PR curve.

    For repeated runs or LOFO, pool all test predictions across
    folds/runs before calling this function for a global PR curve, or
    call it per fold/run for individual curves.

    Parameters
    ----------
    y_true   : np.ndarray of shape (n,) — ground truth labels.
    y_prob   : np.ndarray of shape (n,) — motile-class probability scores.
    protocol : str — label describing which protocol produced these results.
               Used for logging and plot titles only.

    Returns
    -------
    PRCurveData
    """
    precisions, recalls, thresholds = precision_recall_curve(
        y_true, y_prob, pos_label=MOTILE
    )
    pr_auc = float(average_precision_score(y_true, y_prob, pos_label=MOTILE))

    logger.info(
        "PR curve (%s) — PR-AUC: %.3f | "
        "Max precision: %.3f | Max recall: %.3f",
        protocol or "unspecified", pr_auc,
        float(np.max(precisions)), float(np.max(recalls)),
    )

    return PRCurveData(
        precisions = precisions,
        recalls    = recalls,
        thresholds = thresholds,
        pr_auc     = pr_auc,
        protocol   = protocol,
    )