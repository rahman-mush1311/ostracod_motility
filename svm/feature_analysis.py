"""
feature_analysis.py — Feature ablation and discriminative analysis.

Three analyses
--------------
1. Ablation by category     : drop one feature category at a time, run
                              N repeated 80/20 splits, report train and
                              test mean ± std per metric.
2. Univariate statistical   : t-test and Mann-Whitney U test per feature,
   tests                      comparing motile vs non-motile distributions.
3. Feature correlation      : Pearson correlation matrix across all 23
                              features, plus a report of highly correlated
                              pairs above a configurable threshold.

Feature categories
------------------
FEATURE_CATEGORIES maps a human-readable name to the column indices in
the 23-dimensional feature vector. These indices must stay in sync with
FEATURE_NAMES in feature_extraction.py.

    Category          Indices   Features
    ----------------  -------   -----------------------------------
    Displacement      0–3       mean_dx, mean_dy, std_dx, std_dy
    Speed             4–6       mean_speed, std_speed, max_speed
    Path Geometry     7–9       total_distance, net_displacement, tortuosity
    Heading           10–11     mean_heading_cos, mean_heading_sin
    Turning           12–16     mean_abs_turn … mean_turn_sin
    Acceleration      17–20     mean_ax, mean_ay, std_ax, std_ay
    Accel. Magnitude  21–22     mean_accel_mag, std_accel_mag

Ablation protocol
-----------------
For each category:
  - Drop those columns from every feature matrix.
  - Run N repeated 80/20 per-session splits (same seeds as main evaluation).
  - Evaluate on both train and test sets.
  - Report mean ± std for accuracy, F1, precision, recall, PR-AUC.
A "Baseline (all features)" row is always included for comparison.

Explicit non-responsibilities
------------------------------
- File loading and parsing    → data_parser.py
- Trajectory QA               → trajectory_qa.py
- Feature extraction          → feature_extraction.py
- Model training / predicting → svm_classifier.py
- Main evaluation protocols   → evaluation.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats

from config import ExperimentConfig
from constants import MOTILE, NOTMOTILE
from data_parser import DataLoader
from evaluation import Sessions, SplitRunResult, _aggregate_metrics, _compute_metrics
from feature_extraction import FEATURE_NAMES, N_FEATURES, build_feature_matrix
from svm_classifier import SVMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature category definitions
# ---------------------------------------------------------------------------

FEATURE_CATEGORIES: Dict[str, List[int]] = {
    "Displacement":     [0, 1, 2, 3],
    "Speed":            [4, 5, 6],
    "Path Geometry":    [7, 8, 9],
    "Heading":          [10, 11],
    "Turning":          [12, 13, 14, 15, 16],
    "Acceleration":     [17, 18, 19, 20],
    "Accel. Magnitude": [21, 22],
}


# ---------------------------------------------------------------------------
# Ablation result dataclass
# ---------------------------------------------------------------------------

@dataclass
class AblationResult:
    """Results for one ablation condition (one category dropped)."""
    category:       str              # name of the dropped category, or "Baseline"
    dropped_indices: List[int]       # feature indices removed (empty for baseline)
    n_features:     int              # number of features used
    train_mean:     Dict[str, float]
    train_std:      Dict[str, float]
    test_mean:      Dict[str, float]
    test_std:       Dict[str, float]


# ---------------------------------------------------------------------------
# Private helper — split, mask, pool
# ---------------------------------------------------------------------------

def _split_pool_mask(
    sessions: Sessions,
    seed:     int,
    config:   ExperimentConfig,
    drop_indices: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split each session 80/20, build full feature matrices, drop specified
    columns, and pool across sessions.

    Parameters
    ----------
    sessions     : list of (name, session_dict) pairs.
    seed         : random seed for this split.
    config       : ExperimentConfig.
    drop_indices : column indices to remove before returning.

    Returns
    -------
    X_train, y_train, X_test, y_test : np.ndarray
        Feature matrices with ``drop_indices`` columns removed.
    """
    keep_indices = [i for i in range(N_FEATURES) if i not in drop_indices]

    X_train_parts, y_train_parts = [], []
    X_test_parts,  y_test_parts  = [], []

    for name, session in sessions:
        train_dict, test_dict = DataLoader.split_train_test(
            session, ratio=config.train_ratio, seed=seed
        )

        X_tr, y_tr, _ = build_feature_matrix(train_dict)
        X_te, y_te, _ = build_feature_matrix(test_dict)

        if X_tr.shape[0] == 0 or X_te.shape[0] == 0:
            logger.warning("Session %r produced an empty split — skipping.", name)
            continue

        X_train_parts.append(X_tr[:, keep_indices])
        y_train_parts.append(y_tr)
        X_test_parts.append(X_te[:, keep_indices])
        y_test_parts.append(y_te)

    if not X_train_parts:
        raise ValueError("All sessions produced empty splits.")

    return (
        np.vstack(X_train_parts), np.concatenate(y_train_parts),
        np.vstack(X_test_parts),  np.concatenate(y_test_parts),
    )


def _run_ablation_condition(
    sessions:     Sessions,
    config:       ExperimentConfig,
    drop_indices: List[int],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Run N repeated 80/20 splits with the given columns dropped.

    Returns
    -------
    train_mean, train_std, test_mean, test_std : dict {metric: value}
    """
    train_runs = []
    test_runs  = []

    for i in range(config.n_runs):
        seed = config.random_seed + i
        X_train, y_train, X_test, y_test = _split_pool_mask(
            sessions, seed, config, drop_indices
        )

        clf = SVMClassifier(config)
        clf.train(X_train, y_train)

        y_pred_train, y_prob_train = clf.predict(X_train)
        y_pred_test,  y_prob_test  = clf.predict(X_test)

        train_runs.append(_compute_metrics(y_train, y_pred_train, y_prob_train))
        test_runs.append( _compute_metrics(y_test,  y_pred_test,  y_prob_test))

    train_mean, train_std = _aggregate_metrics(train_runs)
    test_mean,  test_std  = _aggregate_metrics(test_runs)
    return train_mean, train_std, test_mean, test_std


# ---------------------------------------------------------------------------
# 1. Ablation study
# ---------------------------------------------------------------------------

def run_ablation(
    sessions: Sessions,
    config:   ExperimentConfig,
) -> List[AblationResult]:
    """
    Run ablation study by dropping one feature category at a time.

    A baseline condition (all 23 features) is always included first.
    Each condition runs ``config.n_runs`` repeated 80/20 splits.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    config   : ExperimentConfig.

    Returns
    -------
    list of AblationResult — one per condition (baseline + one per category).
    """
    conditions = [("Baseline (all features)", [])] + list(FEATURE_CATEGORIES.items())
    results: List[AblationResult] = []

    for condition_name, drop_indices in conditions:
        n_feat = N_FEATURES - len(drop_indices)
        logger.info(
            "Ablation — %r: dropping %d feature(s), using %d.",
            condition_name, len(drop_indices), n_feat,
        )
        train_mean, train_std, test_mean, test_std = _run_ablation_condition(
            sessions, config, drop_indices
        )
        results.append(AblationResult(
            category        = condition_name,
            dropped_indices = drop_indices,
            n_features      = n_feat,
            train_mean      = train_mean,
            train_std       = train_std,
            test_mean       = test_mean,
            test_std        = test_std,
        ))

    print_ablation_results(results, config.n_runs)
    return results


def print_ablation_results(
    results: List[AblationResult],
    n_runs:  int,
) -> None:
    """Print ablation results as a formatted table for train and test."""
    metric_keys   = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    metric_labels = ["Acc", "F1", "Prec", "Rec", "PR-AUC"]

    for split_name, mean_key, std_key in [
        ("TRAIN", "train_mean", "train_std"),
        ("TEST",  "test_mean",  "test_std"),
    ]:
        print("\n" + "=" * 90)
        print(f"ABLATION RESULTS — {split_name}  (n_runs={n_runs})")
        print("=" * 90)
        header = f"  {'Category':<28} {'N feat':>6}  "
        for lbl in metric_labels:
            header += f"{'Mean±Std ':>14}"
        print(header)
        print("-" * 90)

        for r in results:
            mean = getattr(r, mean_key)
            std  = getattr(r, std_key)
            row  = f"  {r.category:<28} {r.n_features:>6}  "
            for key in metric_keys:
                row += f"  {mean[key]:.3f}±{std[key]:.3f}  "
            print(row)

        print("=" * 90)


def plot_ablation_results(results: List[AblationResult]) -> None:
    """
    Bar chart comparing test accuracy and PR-AUC across ablation conditions.
    Baseline is highlighted in a distinct colour.
    """
    categories  = [r.category for r in results]
    test_acc    = [r.test_mean["accuracy"] for r in results]
    test_acc_std= [r.test_std["accuracy"]  for r in results]
    test_prauc  = [r.test_mean["pr_auc"]   for r in results]
    test_prauc_std=[r.test_std["pr_auc"]   for r in results]

    x     = np.arange(len(categories))
    width = 0.35
    colors = ["#78909C" if r.category.startswith("Baseline") else "#2196F3"
              for r in results]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for ax, vals, stds, ylabel, title in [
        (ax1, test_acc,   test_acc_std,  "Accuracy", "Test Accuracy"),
        (ax2, test_prauc, test_prauc_std,"PR-AUC",   "Test PR-AUC"),
    ]:
        ax.bar(x, vals, yerr=stds, color=colors, alpha=0.8, capsize=4,
               error_kw={"elinewidth": 1.2})
        ax.set_ylabel(ylabel)
        ax.set_ylim(max(0, min(vals) - 0.05), 1.02)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
        ax.set_title(f"Ablation — {title}  (drop one category)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        # Baseline reference line
        ax.axhline(vals[0], color="#78909C", linewidth=1, linestyle="--", alpha=0.6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(categories, rotation=25, ha="right", fontsize=9)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# 1b. Forward selection (add-one-in by category)
# ---------------------------------------------------------------------------

@dataclass
class ForwardSelectionResult:
    """
    Results from greedy forward category selection.

    The category ordering is determined once by greedy search using
    config.random_seed. Metrics at each step are then estimated via
    N repeated 80/20 splits (mean ± std).
    """
    category_order:      List[str]         # greedy order of categories added
    cumulative_features: List[List[int]]   # feature indices active at each step
    n_features_per_step: List[int]
    train_mean:          List[Dict[str, float]]   # one dict per step
    train_std:           List[Dict[str, float]]
    test_mean:           List[Dict[str, float]]
    test_std:            List[Dict[str, float]]


def _greedy_forward_order(
    sessions: Sessions,
    config:   ExperimentConfig,
) -> List[str]:
    """
    Determine greedy category ordering by forward selection on one seed.

    At each step, the remaining category that gives the highest test F1
    when added to the current cumulative feature set is selected.

    The seed used is config.random_seed — a single 80/20 split is used
    for selection only. N-run evaluation happens separately afterward.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    config   : ExperimentConfig.

    Returns
    -------
    list of category names in greedy selection order.
    """

    seed              = config.random_seed
    '''
    remaining         = dict(FEATURE_CATEGORIES)
    selected_indices: List[int] = []
    order:            List[str] = []

    logger.info("Forward selection — determining greedy order (seed=%d).", seed)

    for step in range(len(FEATURE_CATEGORIES)):
        best_name = None
        best_f1   = -1.0

        for cat_name, cat_indices in remaining.items():
            candidate_indices = selected_indices + cat_indices
            drop_indices      = [i for i in range(N_FEATURES)
                                 if i not in candidate_indices]

            X_train, y_train, X_test, y_test = _split_pool_mask(
                sessions, seed, config, drop_indices,
            )

            clf = SVMClassifier(config)
            clf.train(X_train, y_train)
            y_pred, _ = clf.predict(X_test)

            f1 = float(f1_score(y_test, y_pred, pos_label=MOTILE, zero_division=0))
            logger.info(
                "  Step %d — candidate %r: test F1 = %.4f", step + 1, cat_name, f1,
            )

            if f1 > best_f1:
                best_f1   = f1
                best_name = cat_name

        selected_indices += remaining[best_name]
        del remaining[best_name]
        order.append(best_name)
        logger.info(
            "  Step %d — selected %r (test F1 = %.4f, cumulative features = %d).",
            step + 1, best_name, best_f1, len(selected_indices),
        )

    return order
    '''
        # Step 1: Create one outer train/test split, but use ONLY train part
    # for selecting the feature order.
    drop_indices = []  # keep all features
    X_train_full, y_train_full, _, _ = _split_pool_mask(
        sessions,
        seed,
        config,
        drop_indices,
    )

    remaining = dict(FEATURE_CATEGORIES)
    selected_indices: List[int] = []
    order: List[str] = []

    n_splits = 5

    logger.info(
        "Forward selection — determining greedy order using %d-fold CV on training set only.",
        n_splits,
    )

    for step in range(len(FEATURE_CATEGORIES)):
        best_name = None
        best_cv_f1 = -1.0

        for cat_name, cat_indices in remaining.items():
            candidate_indices = selected_indices + cat_indices

            skf = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=seed,
            )

            fold_f1_scores = []

            for inner_train_idx, inner_val_idx in skf.split(X_train_full, y_train_full):
                X_inner_train = X_train_full[inner_train_idx][:, candidate_indices]
                y_inner_train = y_train_full[inner_train_idx]

                X_inner_val = X_train_full[inner_val_idx][:, candidate_indices]
                y_inner_val = y_train_full[inner_val_idx]

                clf = SVMClassifier(config)
                clf.train(X_inner_train, y_inner_train)

                y_pred, _ = clf.predict(X_inner_val)

                f1 = f1_score(
                    y_inner_val,
                    y_pred,
                    pos_label=MOTILE,
                    zero_division=0,
                )

                fold_f1_scores.append(f1)

            mean_cv_f1 = float(np.mean(fold_f1_scores))

            logger.info(
                "  Step %d — candidate %r: CV F1 = %.4f",
                step + 1,
                cat_name,
                mean_cv_f1,
            )

            if mean_cv_f1 > best_cv_f1:
                best_cv_f1 = mean_cv_f1
                best_name = cat_name

        selected_indices += remaining[best_name]
        del remaining[best_name]
        order.append(best_name)

        logger.info(
            "  Step %d — selected %r (CV F1 = %.4f, cumulative features = %d).",
            step + 1,
            best_name,
            best_cv_f1,
            len(selected_indices),
        )

    return order


def run_forward_selection(
    sessions: Sessions,
    config:   ExperimentConfig,
) -> ForwardSelectionResult:
    """
    Greedy forward selection: add one feature category at a time.

    Protocol
    --------
    1. Determine greedy ordering via _greedy_forward_order (single seed,
       selects the category with highest test F1 at each step).
    2. For each prefix of that ordering, run N repeated 80/20 splits
       and report mean ± std — reuses _run_ablation_condition.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.
    config   : ExperimentConfig — uses config.n_runs and config.random_seed.

    Returns
    -------
    ForwardSelectionResult
    """
    logger.info("=== Forward selection (add-one-in by category) ===")

    # Step 1 — determine greedy ordering
    order = _greedy_forward_order(sessions, config)
    logger.info("Final ordering: %s", " → ".join(order))

    # Step 2 — evaluate each cumulative prefix with N repeated splits
    cumulative_indices:  List[List[int]]      = []
    n_features_per_step: List[int]            = []
    train_means:         List[Dict[str, float]] = []
    train_stds:          List[Dict[str, float]] = []
    test_means:          List[Dict[str, float]] = []
    test_stds:           List[Dict[str, float]] = []

    active_indices: List[int] = []

    for step, cat_name in enumerate(order):
        active_indices = active_indices + FEATURE_CATEGORIES[cat_name]
        drop_indices   = [i for i in range(N_FEATURES) if i not in active_indices]
        n_feat         = len(active_indices)

        logger.info(
            "Step %d/%d — evaluating prefix %s (%d features, %d runs).",
            step + 1, len(order),
            " + ".join(order[:step + 1]),
            n_feat, config.n_runs,
        )

        tr_mean, tr_std, te_mean, te_std = _run_ablation_condition(
            sessions, config, drop_indices,
        )

        cumulative_indices.append(list(active_indices))
        n_features_per_step.append(n_feat)
        train_means.append(tr_mean)
        train_stds.append(tr_std)
        test_means.append(te_mean)
        test_stds.append(te_std)

    result = ForwardSelectionResult(
        category_order      = order,
        cumulative_features = cumulative_indices,
        n_features_per_step = n_features_per_step,
        train_mean          = train_means,
        train_std           = train_stds,
        test_mean           = test_means,
        test_std            = test_stds,
    )

    print_forward_selection_results(result, config.n_runs)
    return result


def print_forward_selection_results(
    result: ForwardSelectionResult,
    n_runs: int,
) -> None:
    """Print forward selection results as a formatted table for train and test."""
    metric_keys   = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    metric_labels = ["Acc", "F1", "Prec", "Rec", "PR-AUC"]

    for split_name, means, stds in [
        ("TRAIN", result.train_mean, result.train_std),
        ("TEST",  result.test_mean,  result.test_std),
    ]:
        print("\n" + "=" * 100)
        print(f"FORWARD SELECTION — {split_name}  (n_runs={n_runs})")
        print("=" * 100)
        header = f"  {'Step':<4} {'Category added':<18} {'N feat':>6}  "
        for lbl in metric_labels:
            header += f"{lbl}"
        print(header)
        print("-" * 100)

        for i, cat_name in enumerate(result.category_order):
            mean = means[i]
            std  = stds[i]
            row  = f"  {i + 1:<4} {cat_name:<18} {result.n_features_per_step[i]:>6}  "
            for key in metric_keys:
                row += f"  {mean[key]:.3f}±{std[key]:.3f}  "
            print(row)

        print("=" * 100)


# ---------------------------------------------------------------------------
# 2. Univariate statistical tests
# ---------------------------------------------------------------------------

@dataclass
class FeatureTestResult:
    """Statistical test results for one feature."""
    feature:      str
    t_statistic:  float
    t_pvalue:     float
    u_statistic:  float
    u_pvalue:     float


def univariate_statistical_tests(
    sessions: Sessions,
) -> List[FeatureTestResult]:
    """
    Perform t-test and Mann-Whitney U test for each feature, comparing
    motile vs non-motile distributions across all sessions.

    Parameters
    ----------
    sessions : list of (name, session_dict) pairs.

    Returns
    -------
    list of FeatureTestResult — one per feature, in FEATURE_NAMES order.
    """
    # Pool all objects across sessions
    X_parts, y_parts = [], []
    for _, session in sessions:
        X, y, _ = build_feature_matrix(session)
        if X.shape[0] > 0:
            X_parts.append(X)
            y_parts.append(y)

    X_all = np.vstack(X_parts)
    y_all = np.concatenate(y_parts)

    X_motile    = X_all[y_all == MOTILE]
    X_nonmotile = X_all[y_all == NOTMOTILE]

    print("\n" + "=" * 90)
    print("UNIVARIATE STATISTICAL TESTS — motile vs non-motile")
    print("=" * 90)
    print(f"  Motile samples    : {len(X_motile)}")
    print(f"  Non-motile samples: {len(X_nonmotile)}")
    print("\n" + "-" * 90)
    print(f"  {'Feature':<22} {'t-stat':>10} {'t-pval':>12} {'U-stat':>12} {'U-pval':>12}")
    print("-" * 90)

    results: List[FeatureTestResult] = []

    for i, name in enumerate(FEATURE_NAMES):
        motile_vals    = X_motile[:, i]
        nonmotile_vals = X_nonmotile[:, i]

        t_stat, t_pval = stats.ttest_ind(motile_vals, nonmotile_vals)
        u_stat, u_pval = stats.mannwhitneyu(
            motile_vals, nonmotile_vals, alternative="two-sided"
        )

        results.append(FeatureTestResult(
            feature     = name,
            t_statistic = float(t_stat),
            t_pvalue    = float(t_pval),
            u_statistic = float(u_stat),
            u_pvalue    = float(u_pval),
        ))

        print(
            f"  {name:<22} {t_stat:>10.4f} {t_pval:>12.4e} "
            f"{u_stat:>12.1f} {u_pval:>12.4e}"
        )

    print("=" * 90)
    return results


def print_top_discriminative_features(
    results: List[FeatureTestResult],
    top_n:   int = 10,
) -> None:
    """Print top N features ranked by t-test and Mann-Whitney U p-value."""
    for test_name, sort_key, stat_key, stat_label in [
        ("t-test",          "t_pvalue", "t_statistic", "t-stat"),
        ("Mann-Whitney U",  "u_pvalue", "u_statistic", "U-stat"),
    ]:
        ranked = sorted(results, key=lambda r: getattr(r, sort_key))
        print("\n" + "=" * 65)
        print(f"TOP {top_n} FEATURES — {test_name}")
        print("=" * 65)
        print(f"  {'Rank':<6} {'Feature':<22} {stat_label:>12} {'p-value':>12}")
        print("-" * 65)
        for rank, r in enumerate(ranked[:top_n], 1):
            print(
                f"  {rank:<6} {r.feature:<22} "
                f"{getattr(r, stat_key):>12.4f} "
                f"{getattr(r, sort_key):>12.4e}"
            )
        print("=" * 65)


def plot_univariate_tests(results: List[FeatureTestResult]) -> None:
    """
    Plot -log10(p-value) bar charts for both t-test and Mann-Whitney U test.
    Reference line at p=0.01 is shown.
    """
    feature_names = [r.feature for r in results]
    t_pvals = [r.t_pvalue for r in results]
    u_pvals = [r.u_pvalue for r in results]
    x = np.arange(len(feature_names))

    for pvals, title in [
        (t_pvals, "t-test"),
        (u_pvals, "Mann-Whitney U test"),
    ]:
        fig, ax = plt.subplots(figsize=(14, 6))
        fig.subplots_adjust(top=0.93, bottom=0.22)
        ax.bar(x, [-np.log10(p) for p in pvals], color="#0D47A1", alpha=0.85)
        ax.axhline(-np.log10(0.01), color="orange", linestyle="--",
                   linewidth=1.4, label="p=0.01")
        ax.set_xticks(x)
        ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=11)
        ax.set_ylabel("-log10(p-value)", fontsize=12)
        ax.set_title(f"Feature Discrimination — {title}", fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        plt.show()


# ---------------------------------------------------------------------------
# 3. Feature correlation
# ---------------------------------------------------------------------------

def feature_correlation_analysis(
    sessions:  Sessions,
    threshold: float = 0.8,
) -> Tuple[np.ndarray, List[Tuple[str, str, float]]]:
    """
    Compute Pearson correlation matrix across all 23 features and report
    highly correlated pairs above ``threshold``.

    Parameters
    ----------
    sessions  : list of (name, session_dict) pairs.
    threshold : absolute correlation threshold for reporting pairs.

    Returns
    -------
    corr_matrix : np.ndarray of shape (23, 23)
    high_corr_pairs : list of (feature_a, feature_b, correlation) tuples
        sorted by descending |correlation|.
    """
    X_parts = []
    for _, session in sessions:
        X, _, _ = build_feature_matrix(session)
        if X.shape[0] > 0:
            X_parts.append(X)

    X_all = np.vstack(X_parts)
    corr_matrix = np.corrcoef(X_all.T)

    # Find pairs above threshold
    high_corr_pairs: List[Tuple[str, str, float]] = []
    n = len(FEATURE_NAMES)
    for i in range(n):
        for j in range(i + 1, n):
            corr = corr_matrix[i, j]
            if abs(corr) >= threshold:
                high_corr_pairs.append((FEATURE_NAMES[i], FEATURE_NAMES[j], float(corr)))

    high_corr_pairs.sort(key=lambda t: abs(t[2]), reverse=True)

    _print_correlation_pairs(high_corr_pairs, threshold)
    return corr_matrix, high_corr_pairs


def _print_correlation_pairs(
    pairs:     List[Tuple[str, str, float]],
    threshold: float,
) -> None:
    print("\n" + "=" * 70)
    print(f"HIGHLY CORRELATED FEATURE PAIRS  (|r| >= {threshold})")
    print("=" * 70)
    print(f"  {'Feature A':<25} {'Feature B':<25} {'Correlation':>12}")
    print("-" * 70)
    if not pairs:
        print(f"  No pairs with |correlation| >= {threshold}.")
    else:
        for feat_a, feat_b, corr in pairs:
            print(f"  {feat_a:<25} {feat_b:<25} {corr:>12.4f}")
    print("=" * 70)


def plot_correlation_matrix(corr_matrix: np.ndarray) -> None:
    """
    Plot the 23×23 Pearson correlation matrix as a colour-coded heatmap.
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Pearson r")

    ticks = np.arange(len(FEATURE_NAMES))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(FEATURE_NAMES, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(FEATURE_NAMES, fontsize=7)
    ax.set_title("Feature Correlation Matrix (Pearson r)")

    plt.tight_layout()
    plt.show()