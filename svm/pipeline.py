"""
pipeline.py — Top-level entry point for the SVM motility classifier.

Usage
-----
Run directly:

    python pipeline.py

Uncomment the protocol(s) you want to run in main().

Responsibilities
----------------
- Load all sessions from disk using DataLoader.
- Apply trajectory QA filtering via run_qa.
- Pass cleaned sessions to evaluation protocols.
- Print results to console.
- Hand results to svm_visualization for plots.

Explicit non-responsibilities
------------------------------
- File parsing             → data_parser.py
- Trajectory QA            → trajectory_qa.py
- Feature extraction       → feature_extraction.py
- Model training           → svm_classifier.py
- Evaluation protocols     → evaluation.py
- Plots                    → svm_visualization.py
"""

from __future__ import annotations

import logging
import sys
from typing import List, Tuple, Dict
import os
import pandas as pd
import numpy as np

from config import ExperimentConfig
from constants import MOTILE
from data_parser import DataLoader
from evaluation import (
    LOFOResult,
    RepeatedRunResult,
    RunMetrics,
    SplitRunResult,
    Sessions,
    evaluate_lofo,
    evaluate_repeated_runs,
    evaluate_single_run,
)
from feature_extraction import build_feature_matrix
from trajectory_qa import run_qa
import svm_visualization as viz
import feature_analysis as fa
from data_efficiency import run_data_efficiency

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream = sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Session loading
# ---------------------------------------------------------------------------

def load_all_sessions(config: ExperimentConfig) -> Sessions:
    """
    Discover, load, and QA-filter all sessions under config.data_dir.

    Steps
    -----
    1. Find all (txt, label, age_group) triplets via DataLoader.find_file_pairs.
    2. Load each session via DataLoader.load_session.
    3. Apply trajectory QA via run_qa — keep only tracks that pass all filters.
    4. Skip sessions that are empty after filtering.

    Parameters
    ----------
    config : ExperimentConfig

    Returns
    -------
    list of (session_name, filtered_session_dict) pairs.
    """
    logger.info("Scanning data directory: %r", config.data_dir)
    file_pairs = DataLoader.find_paired_files(config.data_dir)
    logger.info("Found %d session(s).", len(file_pairs))

    sessions: Sessions = []

    for txt_path, label_path, age_group in file_pairs:
        session_name = _session_name(txt_path)
        logger.info("Loading session: %r", session_name)

        raw_session = DataLoader.load_session(txt_path, label_path, age_group)
        kept, discarded, summary = run_qa(raw_session, config)

        logger.info(
            "Session %r — kept %d/%d tracks "
            "(%d motile, %d non-motile) | discarded %d.",
            session_name,
            summary.kept_tracks,
            summary.total_tracks,
            summary.class_balance_after["motile"],
            summary.class_balance_after["nonmotile"],
            summary.discarded_tracks,
        )

        if not kept:
            logger.warning(
                "Session %r has no tracks after QA — skipping.", session_name
            )
            continue

        sessions.append((session_name, kept))

    if not sessions:
        raise RuntimeError(
            f"No valid sessions found under data_dir={config.data_dir!r}. "
            "Check your data directory and QA thresholds."
        )

    _print_dataset_summary(sessions)
    return sessions


def _session_name(txt_path: str) -> str:
    """Extract a clean session name from a tracking file path."""
    import os
    basename = os.path.basename(txt_path)
    return basename.replace("_trackStore.txt", "")


# ---------------------------------------------------------------------------
# Print helpers
# ---------------------------------------------------------------------------

def _print_dataset_summary(sessions: Sessions) -> None:
    """Print a summary of all loaded sessions."""
    total_objects = sum(len(s) for _, s in sessions)
    total_motile  = sum(
        sum(1 for v in s.values() if v["true_label"] == MOTILE)
        for _, s in sessions
    )
    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)
    print(f"  Sessions : {len(sessions)}")
    print(f"  Objects  : {total_objects}  "
          f"({total_motile} motile, {total_objects - total_motile} non-motile)")
    print("-" * 65)
    print(f"  {'Session':<45} {'Motile':>7} {'Non-M':>7} {'Total':>7}")
    print("-" * 65)
    for name, session in sessions:
        n_motile = sum(1 for v in session.values() if v["true_label"] == MOTILE)
        n_total  = len(session)
        print(f"  {name:<45} {n_motile:>7} {n_total - n_motile:>7} {n_total:>7}")
    print("=" * 65 + "\n")


def print_single_run(result: SplitRunResult) -> None:
    """Print train and test results from a single evaluation run."""
    for split_name, metrics in [("TRAIN", result.train), ("TEST", result.test)]:
        print("\n" + "=" * 65)
        print(f"SINGLE RUN — {split_name}")
        print("=" * 65)
        print(f"  Objects   : {metrics.n_test} "
              f"({metrics.n_motile_test} motile, {metrics.n_nonmotile_test} non-motile)")
        print("-" * 65)
        print(f"  Accuracy  : {metrics.accuracy:.4f}")
        print(f"  F1        : {metrics.f1:.4f}")
        print(f"  Precision : {metrics.precision:.4f}")
        print(f"  Recall    : {metrics.recall:.4f}")
        print(f"  PR-AUC    : {metrics.pr_auc:.4f}")
        print("-" * 65)
        _print_confusion_matrix(metrics.confusion_matrix)
        print("=" * 65)


def print_repeated_runs(result: RepeatedRunResult) -> None:
    """Print mean ± std across repeated runs for both train and test."""
    metric_keys   = ["accuracy", "f1", "precision", "recall", "pr_auc"]
    metric_labels = ["Accuracy", "F1", "Precision", "Recall", "PR-AUC"]

    for split_name, mean, std, runs in [
        ("TRAIN", result.train_mean, result.train_std, [r.train for r in result.per_run]),
        ("TEST",  result.test_mean,  result.test_std,  [r.test  for r in result.per_run]),
    ]:
        print("\n" + "=" * 65)
        print(f"REPEATED RUNS — {split_name}  (n={result.n_runs})")
        print("=" * 65)
        print(f"  {'Metric':<15} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print("-" * 65)
        for key, label in zip(metric_keys, metric_labels):
            values = [getattr(r, key) for r in runs]
            print(
                f"  {label:<15} "
                f"{mean[key]:>10.4f} "
                f"{std[key]:>10.4f} "
                f"{min(values):>10.4f} "
                f"{max(values):>10.4f}"
            )
        print("=" * 65)


def print_lofo(result: LOFOResult) -> None:
    """Print per-fold train and test results for LOFO, plus aggregate mean ± std."""
    for split_name, get_metrics, mean, std in [
        ("TRAIN", lambda f: f.train, result.train_mean, result.train_std),
        ("TEST",  lambda f: f.test,  result.test_mean,  result.test_std),
    ]:
        print("\n" + "=" * 65)
        print(f"LEAVE-ONE-FILE-OUT — {split_name}  (n_folds={result.n_folds})")
        print("=" * 65)
        print(f"  {'Fold':<35} {'Acc':>7} {'F1':>7} {'Prec':>7} {'Rec':>7} {'PR-AUC':>8}")
        print("-" * 65)
        for name, fold in zip(result.fold_names, result.per_fold):
            m = get_metrics(fold)
            short_name = name[:33] if len(name) > 33 else name
            print(
                f"  {short_name:<35} "
                f"{m.accuracy:>7.4f} "
                f"{m.f1:>7.4f} "
                f"{m.precision:>7.4f} "
                f"{m.recall:>7.4f} "
                f"{m.pr_auc:>8.4f}"
            )
        print("-" * 65)
        print(
            f"  {'Mean':<35} "
            f"{mean['accuracy']:>7.4f} "
            f"{mean['f1']:>7.4f} "
            f"{mean['precision']:>7.4f} "
            f"{mean['recall']:>7.4f} "
            f"{mean['pr_auc']:>8.4f}"
        )
        print(
            f"  {'Std':<35} "
            f"{std['accuracy']:>7.4f} "
            f"{std['f1']:>7.4f} "
            f"{std['precision']:>7.4f} "
            f"{std['recall']:>7.4f} "
            f"{std['pr_auc']:>8.4f}"
        )
        print("=" * 65)


def _print_confusion_matrix(cm: np.ndarray) -> None:
    """Print a 2x2 confusion matrix."""
    print("  Confusion Matrix (rows=actual, cols=predicted):")
    print(f"                  Pred Non-Motile  Pred Motile")
    print(f"  Actual Non-Motile     {cm[0, 0]:>6}         {cm[0, 1]:>6}")
    print(f"  Actual Motile         {cm[1, 0]:>6}         {cm[1, 1]:>6}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:

    config = ExperimentConfig()

    # ------------------------------------------------------------------
    # Load and QA-filter all sessions
    # ------------------------------------------------------------------
    sessions = load_all_sessions(config)

    # ------------------------------------------------------------------
    # Protocol 1 — Single run  (uncomment to run)
    # ------------------------------------------------------------------
    #single_result = evaluate_single_run(sessions, config)
    #print_single_run(single_result)
    # viz.plot_confusion_matrix(single_result.train, title="Single Run — Train")
    # viz.plot_confusion_matrix(single_result.test,  title="Single Run — Test")
    # viz.plot_pr_curve([single_result.train], protocol="Single Run — Train")
    #viz.plot_pr_curve([single_result.test],  protocol="Single Run — Test")

    # ------------------------------------------------------------------
    # Protocol 2 — Repeated runs  (uncomment to run)
    # ------------------------------------------------------------------
    #repeated_result = evaluate_repeated_runs(sessions, config)
    #print_repeated_runs(repeated_result)
    
    # viz.plot_repeated_runs(repeated_result)
    # viz.plot_pr_curve([r.train for r in repeated_result.per_run], protocol="Repeated Runs — Train")
    # viz.plot_pr_curve([r.test  for r in repeated_result.per_run], protocol="Repeated Runs — Test")
    # ------------------------------------------------------------------
    # Protocol 3 — Leave-one-file-out  (uncomment to run)
    # ------------------------------------------------------------------
    #lofo_result = evaluate_lofo(sessions, config)
    #print_lofo(lofo_result)
    # viz.plot_lofo_results(lofo_result)
    # viz.plot_pr_curve([f.test for f in lofo_result.per_fold], protocol="LOFO — Test",
    #                   fold_names=lofo_result.fold_names)

    # ------------------------------------------------------------------
    # Feature analysis — Ablation by category
    # ------------------------------------------------------------------
    #ablation_results = fa.run_ablation(sessions, config)
    #fa.plot_ablation_results(ablation_results)

    #Feature analysis — Forward selection (add-one-in by category)
    #forward_result = fa.run_forward_selection(sessions, config)

    # Feature analysis — Statistical tests  (uncomment to run)
    #test_results = fa.univariate_statistical_tests(sessions)
    #fa.print_top_discriminative_features(test_results, top_n=10)
    #fa.plot_univariate_tests(test_results)

    # Feature analysis — Correlation matrix  (uncomment to run)
    # corr_matrix, pairs = fa.feature_correlation_analysis(sessions, threshold=0.8)
    # fa.plot_correlation_matrix(corr_matrix)
    
    #efficiency_result = run_data_efficiency(sessions, config)


if __name__ == "__main__":
    main()