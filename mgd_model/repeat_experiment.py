"""
experiment.py — Repeated-run experiments with mean±std reporting.

Runs the full pipeline n_runs times, each with a different random seed
(base_seed, base_seed+1, ..., base_seed+n_runs-1).

Loading and QA are performed once per session before the run loop.
Only the train/test split, feature normalisation, model fitting, and
evaluation are repeated — so additional runs are fast.

Usage
-----
    python experiment.py

Modify the ExperimentConfig at the bottom to change any parameters.
n_runs and random_seed (base seed) are the key fields.
"""

from __future__ import annotations

import logging
import os
import statistics
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

from config import ExperimentConfig
from constants import BAYESIAN, DISPLACEMENT, EXTENDED, OUTLIER
from data_parser import DataLoader
from evaluation import EvaluationResult, evaluate, print_report
from feature_extraction import FeatureRecord
from pipeline import (
    instantiate_model,
    load_and_qa_session,
    prepare_session_features,
    setup_logging,
)
import json
from dataclasses import asdict
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Aggregated result
# ---------------------------------------------------------------------------

@dataclass
class AggregatedResult:
    """
    Mean and population std for each metric across n_runs experiments.

    Fields are (mean, std) tuples for accuracy, precision, recall, F1.
    """
    split:      str
    model_type: str
    n_runs:     int

    accuracy:  Tuple[float, float]   # (mean, std)
    precision: Tuple[float, float]
    recall:    Tuple[float, float]
    f1:        Tuple[float, float]


# ---------------------------------------------------------------------------
# Aggregation helper
# ---------------------------------------------------------------------------

def _aggregate(
    results:    List[EvaluationResult],
    split:      str,
    model_type: str,
) -> AggregatedResult:
    """
    Compute mean and population std for each metric across a list of
    EvaluationResult objects.

    Parameters
    ----------
    results    : list[EvaluationResult]
    split      : str   "train" or "test"
    model_type : str   BAYESIAN or OUTLIER

    Returns
    -------
    AggregatedResult
    """
    def _ms(attr: str) -> Tuple[float, float]:
        vals = [getattr(r, attr) for r in results]
        return statistics.mean(vals), statistics.pstdev(vals)

    return AggregatedResult(
        split      = split,
        model_type = model_type,
        n_runs     = len(results),
        accuracy   = _ms("accuracy"),
        precision  = _ms("precision"),
        recall     = _ms("recall"),
        f1         = _ms("f1"),
    )


# ---------------------------------------------------------------------------
# Per-run one-line summary
# ---------------------------------------------------------------------------

def _print_run_summary(
    run_idx:      int,
    n_runs:       int,
    seed:         int,
    train_result: EvaluationResult,
    test_result:  EvaluationResult,
) -> None:
    """
    Print a compact one-line summary for one run to the terminal.

    Example
    -------
    Run 1/5  seed=42  | Train  Acc=0.8011  Prec=0.8600  Rec=0.7016  F1=0.7728
                      | Test   Acc=0.8114  Prec=0.8542  Rec=0.7387  F1=0.7923
    """
    sep = " | "
    print(
        f"\nRun {run_idx}/{n_runs}  seed={seed}"
        f"{sep}Train "
        f"Acc={train_result.accuracy:.4f}  "
        f"Prec={train_result.precision:.4f}  "
        f"Rec={train_result.recall:.4f}  "
        f"F1={train_result.f1:.4f}"
    )
    print(
        f"{'':>20}"
        f"{sep}Test  "
        f"Acc={test_result.accuracy:.4f}  "
        f"Prec={test_result.precision:.4f}  "
        f"Rec={test_result.recall:.4f}  "
        f"F1={test_result.f1:.4f}"
    )


# ---------------------------------------------------------------------------
# Final mean±std report
# ---------------------------------------------------------------------------

def print_aggregated_report(
    train_agg: AggregatedResult,
    test_agg:  AggregatedResult,
) -> None:
    """
    Print the final mean±std table for train and test sets.

    Example output
    --------------

    ╔══════════════════════════════════════════════════════════╗
    ║   REPEATED-RUN REPORT — 5 RUNS — BAYESIAN MODEL         ║
    ╚══════════════════════════════════════════════════════════╝

    Results: mean ± std across 5 runs
    ──────────────────────────────────────────────────────────
    Metric          Train                  Test
    ──────────────────────────────────────────────────────────
    Accuracy        0.8104 ± 0.0083        0.8147 ± 0.0098
    Precision       0.8813 ± 0.0153        0.8849 ± 0.0196
    Recall          0.7023 ± 0.0044        0.7092 ± 0.0286
    F1 Score        0.7817 ± 0.0079        0.7867 ± 0.0141
    ──────────────────────────────────────────────────────────
    """
    n_runs     = train_agg.n_runs
    model_type = train_agg.model_type.upper()
    title      = f"  REPEATED-RUN REPORT — {n_runs} RUNS — {model_type} MODEL  "
    width      = max(len(title), 60)
    sep        = "─" * width

    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")
    print()
    print(f"  Results: mean ± std across {n_runs} runs")
    print(sep)
    print(f"  {'Metric':<16} {'Train':^24} {'Test':^24}")
    print(sep)

    metrics = [
        ("Accuracy",  "accuracy"),
        ("Precision", "precision"),
        ("Recall",    "recall"),
        ("F1 Score",  "f1"),
    ]

    for label, attr in metrics:
        t_mean, t_std = getattr(train_agg, attr)
        e_mean, e_std = getattr(test_agg,  attr)
        train_str = f"{t_mean:.4f} ± {t_std:.4f}"
        test_str  = f"{e_mean:.4f} ± {e_std:.4f}"
        print(f"  {label:<16} {train_str:^24} {test_str:^24}")

    print(sep)
    print()


# ---------------------------------------------------------------------------
# Repeated-run experiment
# ---------------------------------------------------------------------------

def run_repeated_experiments(config: ExperimentConfig) -> None:
    """
    Run n_runs experiments, loading each session only once.

    Seeds used: config.random_seed, config.random_seed+1, ...,
                config.random_seed + config.n_runs - 1

    Parameters
    ----------
    config : ExperimentConfig
        n_runs and random_seed are the key fields for this function.
    """
    logger.info("=" * 60)
    logger.info(
        "REPEATED EXPERIMENTS START  (%d runs, base seed=%d)",
        config.n_runs, config.random_seed,
    )
    logger.info("  Model        : %s", config.model_type)
    logger.info("  Feature type : %s", config.feature_type)
    logger.info("  Grid         : %dx%d", config.grid_rows, config.grid_cols)
    logger.info("  Data dir     : %s", config.data_dir)
    logger.info("=" * 60)

    # --- discover sessions ---
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r. Exiting.", config.data_dir)
        return
    logger.info("Found %d session(s).", len(pairs))

    # --- load and QA all sessions once ---
    logger.info("─" * 60)
    logger.info("Loading and QA-ing all sessions (once)...")
    all_kept: List[Dict[str, dict]] = []

    for idx, (txt_path, label_path, age_group) in enumerate(pairs, start=1):
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        logger.info(
            "Session %d/%d: %s  [%s]", idx, len(pairs), session_name, age_group
        )
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if kept:
                all_kept.append(kept)
        except Exception as exc:
            logger.error("Session %s failed: %s. Skipping.", session_name, exc)

    if not all_kept:
        logger.error("No usable sessions after QA. Exiting.")
        return
    logger.info(
        "─" * 60
    )
    logger.info("%d/%d sessions passed QA.", len(all_kept), len(pairs))

    # --- repeated runs ---
    train_results: List[EvaluationResult] = []
    test_results:  List[EvaluationResult] = []

    logger.info("=" * 60)
    logger.info("Starting %d runs...", config.n_runs)

    for run_idx in range(1, config.n_runs + 1):
        seed = config.random_seed + (run_idx - 1)
        logger.info("─" * 60)
        logger.info("Run %d/%d  seed=%d", run_idx, config.n_runs, seed)

        # pool features across all sessions for this seed
        all_train_records: List[FeatureRecord] = []
        all_test_records:  List[FeatureRecord] = []

        for kept in all_kept:
            try:
                train_recs, test_recs = prepare_session_features(
                    kept, config, seed=seed, verbose=False,
                )
            except Exception as exc:
                logger.error(
                    "prepare_session_features failed (seed=%d): %s. Skipping.",
                    seed, exc,
                )
                continue
            all_train_records.extend(train_recs)
            all_test_records.extend(test_recs)

        if not all_train_records or not all_test_records:
            logger.error(
                "Run %d: no records after preparing features. Skipping.", run_idx,
            )
            continue

        logger.info(
            "Run %d: %d train records, %d test records.",
            run_idx, len(all_train_records), len(all_test_records),
        )

        # fit
        model = instantiate_model(config)
        model.fit(all_train_records)

        if config.model_type == OUTLIER:
            model.select_threshold(all_train_records)

        # predict and evaluate
        train_result = evaluate(
            model.predict(all_train_records),
            split="train", model_type=config.model_type,
        )
        test_result = evaluate(
            model.predict(all_test_records),
            split="test", model_type=config.model_type,
        )

        _print_run_summary(run_idx, config.n_runs, seed, train_result, test_result)

        train_results.append(train_result)
        test_results.append(test_result)

    # --- final aggregated report ---
    if not train_results:
        logger.error("No successful runs. Cannot produce aggregated report.")
        return

    logger.info("=" * 60)
    logger.info("AGGREGATED RESULTS")

    train_agg = _aggregate(train_results, split="train", model_type=config.model_type)
    test_agg  = _aggregate(test_results,  split="test",  model_type=config.model_type)
    print_aggregated_report(train_agg, test_agg)

    logger.info("REPEATED EXPERIMENTS COMPLETE.")
    return train_results, test_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()

    config = ExperimentConfig(
        model_type   = BAYESIAN,
        feature_type = DISPLACEMENT,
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
        train_ratio  = 0.8,
        random_seed  = 42,   # seeds used: 42, 43, 44, 45, 46
        n_runs       = 5,
        data_dir     ="C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla",
    )
    
    out_dir = os.path.join(
        "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results", "02_grid_repeated",
        f"{config.model_type}_{config.feature_type}_{config.grid_rows}x{config.grid_cols}"
        f"_{datetime.now():%Y%m%d_%H%M}",
    )
    os.makedirs(out_dir, exist_ok=True)

    train_results, test_results = run_repeated_experiments(config)

    rows = []
    for results in (train_results, test_results):
        for i, r in enumerate(results):
            rows.append({**asdict(r), "run": i + 1, "seed": config.random_seed + i})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "per_run_metrics.csv"), index=False)

    metrics = ["accuracy", "precision", "recall", "f1"]
    summary = df.groupby("split")[metrics].agg(["mean", lambda s: s.std(ddof=0)])
    summary.to_csv(os.path.join(out_dir, "summary.csv"))

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2)
    print(f"Saved to {out_dir}")

    #run_repeated_experiments(config)