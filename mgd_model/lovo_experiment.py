"""
lovo_experiment.py — Leave-One-Video-Out (LOVO) cross-validation.

For each fold one session is held out as the test set and the model is
trained on all remaining sessions.

Normalisation
-------------
Training sessions (N-1) : per-session Z-score scaler, consistent with
                          experiment.py.
Test session             : one combined scaler fit on all pooled RAW
                          feature vectors from the N-1 training sessions.

Output per fold
---------------
- Fold header (which session is held out)
- Full evaluation report for train set
- Full evaluation report for test set

Final output
------------
- Mean ± std across all folds (train and test)
- Aggregated confusion matrix (summed across all folds, test only)

Usage
-----
    python lovo_experiment.py
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

from config import ExperimentConfig
from constants import BAYESIAN, DISPLACEMENT, EXTENDED, OUTLIER
from data_parser import DataLoader
from evaluation import EvaluationResult, evaluate, print_report
from repeat_experiment import _aggregate, print_aggregated_report
from feature_extraction import (
    FeatureRecord,
    apply_scaler,
    build_feature_records,
    fit_scaler,
)
from pipeline import (
    instantiate_model,
    load_and_qa_session,
    setup_logging,
)
import json
from dataclasses import asdict
from datetime import datetime
import statistics
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training record preparation
# ---------------------------------------------------------------------------

def _prepare_training_records(
    train_sessions: List[Tuple[str, Dict[str, dict]]],
    config:         ExperimentConfig,
) -> Tuple[List[FeatureRecord], Optional[object]]:
    """
    Build normalised training records from N-1 sessions.

    Each training session is normalised with its own per-session scaler
    (consistent with experiment.py). In parallel, raw feature vectors from
    all training sessions are collected to fit the combined scaler that will
    be used to normalise the held-out test session.

    Parameters
    ----------
    train_sessions : list of (session_name, kept_dict)
    config         : ExperimentConfig

    Returns
    -------
    tuple[list[FeatureRecord], StandardScaler | None]
        (normalised_train_records, combined_raw_scaler)
        combined_raw_scaler is None if no training records could be produced.
    """
    all_train_records: List[FeatureRecord] = []
    all_raw_records:   List[FeatureRecord] = []

    for session_name, kept in train_sessions:
        raw_records = build_feature_records(kept, config.feature_type)
        if not raw_records:
            logger.warning(
                "Training session %r produced no feature records. Skipping.",
                session_name,
            )
            continue

        # collect raw records for combined scaler
        all_raw_records.extend(raw_records)

        # per-session normalisation
        session_scaler = fit_scaler(raw_records)
        all_train_records.extend(apply_scaler(raw_records, session_scaler))

    if not all_raw_records:
        return [], None

    # combined scaler fit on all raw training vectors — used for test session
    combined_scaler = fit_scaler(all_raw_records)

    logger.info(
        "Training: %d records from %d sessions.",
        len(all_train_records), len(train_sessions),
    )
    return all_train_records, combined_scaler


# ---------------------------------------------------------------------------
# Test record preparation
# ---------------------------------------------------------------------------

def _prepare_test_records(
    test_kept:       Dict[str, dict],
    config:          ExperimentConfig,
    combined_scaler, # StandardScaler
) -> List[FeatureRecord]:
    """
    Build normalised test records for the held-out session.

    Normalises using the combined scaler fit on all N-1 training sessions'
    raw feature vectors — no test-session statistics are used.

    Parameters
    ----------
    test_kept       : dict   Kept objects from the held-out session.
    config          : ExperimentConfig
    combined_scaler : StandardScaler   From _prepare_training_records.

    Returns
    -------
    list[FeatureRecord]   Empty if no records could be produced.
    """
    raw_records = build_feature_records(test_kept, config.feature_type)
    if not raw_records:
        logger.warning("Held-out session produced no feature records.")
        return []

    test_records = apply_scaler(raw_records, combined_scaler)
    logger.info("Test: %d records.", len(test_records))
    return test_records


# ---------------------------------------------------------------------------
# Fold header
# ---------------------------------------------------------------------------

def _print_fold_header(
    fold_idx:    int,
    n_folds:     int,
    session_name: str,
) -> None:
    """Print a clear separator before each fold's results."""
    width = 60
    title = f"  FOLD {fold_idx}/{n_folds} — Held out: {session_name}  "
    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")


# ---------------------------------------------------------------------------
# Aggregated confusion matrix
# ---------------------------------------------------------------------------

def _print_aggregated_confusion_matrix(
    test_results: List[EvaluationResult],
    model_type:   str,
) -> None:
    """
    Print the confusion matrix summed across all LOVO folds (test set only).

    Summing across folds means every object in the full dataset appears
    exactly once as a test object, giving a full-dataset confusion matrix.

    Parameters
    ----------
    test_results : list[EvaluationResult]
    model_type   : str
    """
    tp = sum(r.tp for r in test_results)
    fp = sum(r.fp for r in test_results)
    tn = sum(r.tn for r in test_results)
    fn = sum(r.fn for r in test_results)

    total    = tp + fp + tn + fn
    accuracy  = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp)    if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn)    if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    n_folds    = len(test_results)
    model_str  = model_type.upper()
    width      = 60
    title      = f"  AGGREGATED TEST RESULTS — {n_folds} FOLDS — {model_str}  "
    sep        = "─" * width

    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")

    n_motile    = sum(r.n_motile    for r in test_results)
    n_nonmotile = sum(r.n_nonmotile for r in test_results)
    pct_m       = 100 * n_motile    / total if total > 0 else 0.0
    pct_nm      = 100 * n_nonmotile / total if total > 0 else 0.0

    print()
    print("Dataset (all folds combined)")
    print(sep)
    print(f"  {'Total objects':<18}: {total:>6}")
    print(f"  {'Motile':<18}: {n_motile:>6}  ({pct_m:.1f}%)")
    print(f"  {'Non-Motile':<18}: {n_nonmotile:>6}  ({pct_nm:.1f}%)")

    print()
    print("Confusion Matrix (summed across all folds)")
    print(sep)
    print(f"  {'':20} {'Pred NOTMOTILE':>16} {'Pred MOTILE':>13}")
    print(f"  {'True NOTMOTILE':<20} {tn:>16} {fp:>13}")
    print(f"  {'True MOTILE':<20} {fn:>16} {tp:>13}")

    print()
    print("Metrics (from aggregated counts)")
    print(sep)
    print(f"  {'Accuracy':<18}: {accuracy:.4f}")
    print(f"  {'Precision':<18}: {precision:.4f}")
    print(f"  {'Recall':<18}: {recall:.4f}")
    print(f"  {'F1 Score':<18}: {f1:.4f}")
    print(sep)
    print()


# ---------------------------------------------------------------------------
# LOVO experiment
# ---------------------------------------------------------------------------

def run_lovo_experiment(config: ExperimentConfig) -> None:
    """
    Run Leave-One-Video-Out cross-validation.

    Each session is held out exactly once as the test set. The model is
    trained on all remaining sessions. Results are reported per fold and
    aggregated across all folds.

    Parameters
    ----------
    config : ExperimentConfig
    """
    logger.info("=" * 60)
    logger.info("LOVO EXPERIMENT START")
    logger.info("  Model        : %s", config.model_type)
    logger.info("  Feature type : %s", config.feature_type)
    logger.info("  Grid         : %dx%d", config.grid_rows, config.grid_cols)
    logger.info("  Data dir     : %s", config.data_dir)
    logger.info("=" * 60)

    # --- discover and load all sessions ---
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r. Exiting.", config.data_dir)
        return

    logger.info("Found %d session(s). Loading and QA-ing...", len(pairs))

    all_sessions: List[Tuple[str, Dict[str, dict]]] = []

    for idx, (txt_path, label_path, age_group) in enumerate(pairs, start=1):
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        logger.info(
            "Session %d/%d: %s  [%s]", idx, len(pairs), session_name, age_group,
        )
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if kept:
                all_sessions.append((session_name, kept))
            else:
                logger.warning("Session %r skipped after QA.", session_name)
        except Exception as exc:
            logger.error("Session %s failed to load: %s. Skipping.", session_name, exc)

    n_folds = len(all_sessions)
    if n_folds < 2:
        logger.error(
            "Need at least 2 usable sessions for LOVO. Found %d. Exiting.", n_folds,
        )
        return

    logger.info(
        "─" * 60
    )
    logger.info(
        "%d/%d sessions passed QA. Running %d folds.",
        n_folds, len(pairs), n_folds,
    )

    # --- LOVO folds ---
    train_results: List[EvaluationResult] = []
    test_results:  List[EvaluationResult] = []
    fold_names:    List[str] = []

    for fold_idx in range(n_folds):
        test_name, test_kept = all_sessions[fold_idx]
        train_sessions = [
            (n, k) for i, (n, k) in enumerate(all_sessions) if i != fold_idx
        ]

        logger.info("=" * 60)
        logger.info(
            "Fold %d/%d — held out: %s  (%d training sessions)",
            fold_idx + 1, n_folds, test_name, len(train_sessions),
        )

        # prepare training records
        all_train_records, combined_scaler = _prepare_training_records(
            train_sessions, config,
        )
        if not all_train_records or combined_scaler is None:
            logger.error(
                "Fold %d: no training records. Skipping fold.", fold_idx + 1,
            )
            continue

        # prepare test records
        all_test_records = _prepare_test_records(test_kept, config, combined_scaler)
        if not all_test_records:
            logger.error(
                "Fold %d: no test records. Skipping fold.", fold_idx + 1,
            )
            continue

        logger.info(
            "Fold %d: %d train records, %d test records.",
            fold_idx + 1, len(all_train_records), len(all_test_records),
        )

        # fit model
        model = instantiate_model(config)
        model.fit(all_train_records)

        if config.model_type == OUTLIER:
            logger.info("Selecting threshold...")
            model.select_threshold(all_train_records)

        # evaluate
        train_result = evaluate(
            model.predict(all_train_records),
            split="train", model_type=config.model_type,
        )
        test_result = evaluate(
            model.predict(all_test_records),
            split="test", model_type=config.model_type,
        )

        # print fold header + full reports
        _print_fold_header(fold_idx + 1, n_folds, test_name)
        print_report(train_result)
        print_report(test_result)

        train_results.append(train_result)
        test_results.append(test_result)
        fold_names.append(test_name)

    # --- final aggregated output ---
    if not test_results:
        logger.error("No successful folds. Cannot produce aggregated report.")
        return

    logger.info("=" * 60)
    logger.info("FINAL AGGREGATED RESULTS (%d/%d folds succeeded)", len(test_results), n_folds)

    train_agg = _aggregate(train_results, split="train", model_type=config.model_type)
    test_agg  = _aggregate(test_results,  split="test",  model_type=config.model_type)
    print_aggregated_report(train_agg, test_agg)

    _print_aggregated_confusion_matrix(test_results, config.model_type)

    logger.info("LOVO EXPERIMENT COMPLETE.")
    return train_results, test_results, fold_names


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()

    config = ExperimentConfig(
        model_type   = BAYESIAN,
        feature_type = EXTENDED,
        grid_rows    = 5,
        grid_cols    = 5,
        max_x        = 4128,
        max_y        = 2196,
        fps          = 59.9,
        min_track_length              = 15,
        entry_margin_ratio            = 0.25,
        exit_margin_ratio             = 0.25,
        min_frames_for_exit_exception = 100,
        max_total_missing_frames      = 2,
        train_ratio  = 0.8,   # not used in LOVO but kept for consistency
        random_seed  = 42,    # not used in LOVO but kept for consistency
        data_dir     = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla",
    )

    #run_lovo_experiment(config)
    out_dir = os.path.join(
        "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results", "03_lovo",
        f"{config.model_type}_{config.feature_type}_{config.grid_rows}x{config.grid_cols}"
        f"_{datetime.now():%Y%m%d_%H%M}",
    )
    os.makedirs(out_dir, exist_ok=True)

    train_results, test_results, fold_names = run_lovo_experiment(config)

    # one row per fold (held-out session), test set
    rows = [{"held_out_session": name, **asdict(r)}
            for name, r in zip(fold_names, test_results)]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_fold_test_metrics.csv"), index=False)

    # mean ± population std across folds — matches the console report
    metrics = ["accuracy", "precision", "recall", "f1"]
    summary = {m: (statistics.mean(df[m]), statistics.pstdev(df[m])) for m in metrics}
    pd.DataFrame(summary, index=["mean", "std"]).to_csv(
        os.path.join(out_dir, "summary.csv"))

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2)

    print(f"Saved to {out_dir}")
    print("Table III (test, mean ± std across folds):")
    for m in metrics:
        print(f"  {m:10s} {summary[m][0]:.2f} ± {summary[m][1]:.2f}")