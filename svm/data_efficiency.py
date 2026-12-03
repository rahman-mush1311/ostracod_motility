"""
svm_data_efficiency.py — Data efficiency experiment for the SVM motility classifier.

Protocol
--------
- 90% of each session → training pool (fixed split, one seed).
- 10% of each session → fixed global test set (pooled across sessions).
- Stratified cumulative sampling: at fraction p, sample p% of each session's
  training pool (motile and non-motile sampled separately). Smaller fractions
  are always subsets of larger ones.
- Normalization fix: a global StandardScaler is fit on the FULL 90% training
  pool once before the fraction loop. Both X_train_fraction and X_test are
  pre-normalized with this fixed scaler. SVMClassifier's internal scaler then
  operates on already-normalized data (near-identity), ensuring test features
  are consistent across all fractions.
- n_train_total is incremented only after confirming valid features exist.
- Single seed run.

Output
------
Single interleaved table: one train row + one test row per fraction.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from config import ExperimentConfig
from constants import MOTILE, NOTMOTILE
from data_parser import DataLoader
from evaluation import Sessions, _compute_metrics
from feature_extraction import build_feature_matrix
from svm_classifier import SVMClassifier

logger = logging.getLogger(__name__)

TRAINING_FRACTIONS = [0.20, 0.40, 0.60, 0.80, 0.90, 1.00]

METRIC_KEYS   = ["accuracy", "f1", "precision", "recall"]
METRIC_LABELS = ["Accuracy", "F1", "Precision", "Recall"]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DataEfficiencyResult:
    fractions:       List[float]
    n_train_objects: List[int]
    split_seed:      int
    train_metrics:   Dict[str, List[float]] = field(default_factory=dict)
    test_metrics:    Dict[str, List[float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Stratified cumulative sampling
# ---------------------------------------------------------------------------

def _get_shuffled_keys(
    session: Dict,
    seed:    int,
) -> Tuple[List[str], List[str]]:
    motile_keys    = sorted(k for k, v in session.items() if v["true_label"] == MOTILE)
    nonmotile_keys = sorted(k for k, v in session.items() if v["true_label"] == NOTMOTILE)
    rng = np.random.default_rng(seed)
    rng.shuffle(motile_keys)
    rng.shuffle(nonmotile_keys)
    return motile_keys, nonmotile_keys


def _sample_fraction(
    session:            Dict,
    shuffled_motile:    List[str],
    shuffled_nonmotile: List[str],
    fraction:           float,
) -> Dict:
    n_motile    = max(1, round(len(shuffled_motile)    * fraction))
    n_nonmotile = max(1, round(len(shuffled_nonmotile) * fraction))
    selected    = shuffled_motile[:n_motile] + shuffled_nonmotile[:n_nonmotile]
    return {k: session[k] for k in selected}


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------

def print_data_efficiency_results(result: DataEfficiencyResult) -> None:
    width = 70
    sep   = "─" * width
    print()
    print("╔" + "═" * width + "╗")
    print("║" + f"SVM DATA EFFICIENCY  (seed={result.split_seed})".center(width) + "║")
    print("╚" + "═" * width + "╝")
    print(
        f"  {'Fraction':>8}  {'Split':>6}  {'N Obj':>6}  "
        + "".join(f"{lbl:>10}" for lbl in METRIC_LABELS)
    )
    print(sep)
    for i, fraction in enumerate(result.fractions):
        pct = f"{int(fraction * 100)}%"
        n   = result.n_train_objects[i]
        for split, metrics_dict in [("train", result.train_metrics),
                                    ("test",  result.test_metrics)]:
            n_col = n if split == "train" else "—"
            vals  = [metrics_dict[k][i] for k in METRIC_KEYS]
            if any(np.isnan(v) for v in vals):
                row = "  FAILED"
            else:
                row = "".join(f"{v:>10.4f}" for v in vals)
            print(f"  {pct:>8}  {split:>6}  {str(n_col):>6}  {row}")
        print()
    print(sep)


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def run_data_efficiency(
    sessions:   Sessions,
    config:     ExperimentConfig,
    fractions:  Optional[List[float]] = None,
    split_seed: Optional[int]         = None,
) -> DataEfficiencyResult:
    """
    Run a single data efficiency analysis for the SVM classifier.

    Normalization fix
    -----------------
    A StandardScaler is fit on the FULL pooled 90% training data before
    the fraction loop. Both training fraction and test features are
    pre-normalized with this fixed scaler. SVMClassifier's internal scaler
    then operates on already-normalized data, making it near-identity and
    ensuring test features are consistent across all training fractions.

    n_train_total fix
    -----------------
    Incremented only after confirming build_feature_matrix returns valid
    rows, preventing overcounting when sessions are skipped.
    """
    if fractions is None:
        fractions = TRAINING_FRACTIONS
    if split_seed is None:
        split_seed = config.random_seed

    logger.info(
        "SVM Data efficiency — %d sessions, fractions=%s, seed=%d.",
        len(sessions), fractions, split_seed,
    )

    # ------------------------------------------------------------------
    # Step 1: Fix 90/10 split for every session upfront.
    # ------------------------------------------------------------------
    session_data = []
    for name, session in sessions:
        train_obs, test_obs = DataLoader.split_train_test(
            session, ratio=0.9, seed=split_seed,
        )
        if not train_obs or not test_obs:
            logger.warning("Session %r: empty split — skipping.", name)
            continue

        shuffled_m, shuffled_nm = _get_shuffled_keys(train_obs, split_seed)
        session_data.append({
            "name":        name,
            "train_obs":   train_obs,
            "test_obs":    test_obs,
            "shuffled_m":  shuffled_m,
            "shuffled_nm": shuffled_nm,
        })
        logger.info(
            "Session %r: %d train, %d test objects.",
            name, len(train_obs), len(test_obs),
        )

    if not session_data:
        raise ValueError("No usable sessions after 90/10 split.")

    # ------------------------------------------------------------------
    # Step 2: Build fixed global test set (raw features).
    # ------------------------------------------------------------------
    X_test_parts, y_test_parts = [], []
    for s in session_data:
        X_te, y_te, _ = build_feature_matrix(s["test_obs"])
        if X_te.shape[0] > 0:
            X_test_parts.append(X_te)
            y_test_parts.append(y_te)

    X_test_global = np.vstack(X_test_parts)
    y_test_global = np.concatenate(y_test_parts)
    logger.info(
        "Fixed global test set: %d objects (%d motile, %d non-motile).",
        len(y_test_global),
        int(np.sum(y_test_global == MOTILE)),
        int(np.sum(y_test_global != MOTILE)),
    )

    # ------------------------------------------------------------------
    # Step 3: Fit reference scaler on FULL 90% training pool once.
    #         Pre-normalize test set with this fixed scaler.
    # ------------------------------------------------------------------
    X_train_full_parts = []
    for s in session_data:
        X_full, _, _ = build_feature_matrix(s["train_obs"])
        if X_full.shape[0] > 0:
            X_train_full_parts.append(X_full)

    if not X_train_full_parts:
        raise ValueError("No valid training features from any session.")

    X_train_full  = np.vstack(X_train_full_parts)
    full_scaler   = StandardScaler().fit(X_train_full)
    X_test_fixed  = full_scaler.transform(X_test_global)   # fixed for all fractions

    logger.info(
        "Reference scaler fit on %d training objects (full 90%% pool).",
        X_train_full.shape[0],
    )

    # ------------------------------------------------------------------
    # Step 4: Iterate over training fractions.
    # ------------------------------------------------------------------
    train_metrics:   Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
    test_metrics:    Dict[str, List[float]] = {k: [] for k in METRIC_KEYS}
    n_train_objects: List[int]              = []

    for fraction in fractions:
        X_train_parts, y_train_parts = [], []
        n_train_total = 0

        for s in session_data:
            subset_obs = _sample_fraction(
                s["train_obs"],
                s["shuffled_m"],
                s["shuffled_nm"],
                fraction,
            )
            X_tr, y_tr, _ = build_feature_matrix(subset_obs)

            # Fix: only count after confirming valid features exist
            if X_tr.shape[0] == 0:
                logger.warning(
                    "Session %r fraction %.0f%%: no valid features. Skipping.",
                    s["name"], fraction * 100,
                )
                continue

            # Pre-normalize with fixed full scaler
            X_train_parts.append(full_scaler.transform(X_tr))
            y_train_parts.append(y_tr)
            n_train_total += len(subset_obs)   # Fix: after valid check

        if not X_train_parts:
            logger.error(
                "Fraction %.0f%%: no valid training data — skipping.",
                fraction * 100,
            )
            for key in METRIC_KEYS:
                train_metrics[key].append(float("nan"))
                test_metrics[key].append(float("nan"))
            n_train_objects.append(0)
            continue

        X_train = np.vstack(X_train_parts)
        y_train = np.concatenate(y_train_parts)
        n_train_objects.append(n_train_total)

        # SVMClassifier's internal scaler is fit on pre-normalized data
        # → near-identity scaler → consistent test normalization across fractions
        clf = SVMClassifier(config)
        clf.train(X_train, y_train)

        y_pred_train, y_prob_train = clf.predict(X_train)
        y_pred_test,  y_prob_test  = clf.predict(X_test_fixed)

        tr_metrics = _compute_metrics(y_train,       y_pred_train, y_prob_train)
        te_metrics = _compute_metrics(y_test_global, y_pred_test,  y_prob_test)

        for key in METRIC_KEYS:
            train_metrics[key].append(getattr(tr_metrics, key))
            test_metrics[key].append(getattr(te_metrics, key))

        logger.info(
            "Fraction %3.0f%% (%d objects) — "
            "Train Acc=%.3f F1=%.3f | Test Acc=%.3f F1=%.3f",
            fraction * 100, n_train_total,
            tr_metrics.accuracy, tr_metrics.f1,
            te_metrics.accuracy, te_metrics.f1,
        )

    result = DataEfficiencyResult(
        fractions       = fractions,
        n_train_objects = n_train_objects,
        split_seed      = split_seed,
        train_metrics   = train_metrics,
        test_metrics    = test_metrics,
    )
    print_data_efficiency_results(result)
    return result