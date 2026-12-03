"""
data_efficiency.py — Data efficiency experiment.

Measures how model performance changes as the number of labeled training
trajectories increases, while keeping the test set fixed.

Protocol
--------
- 10% of each session  → fixed test set (pooled across sessions)
- 90% of each session  → training pool
- Per-session Z-score normalisation fitted on available training data
  at each fraction — realistic: normalisation quality scales with data.
  Test records for each session are normalised with that session's
  training-fraction scaler.
- Stratified cumulative sampling: smaller fractions are subsets of
  larger ones; class balance is preserved at every fraction.
- Single seed run.
- Fractions: configurable via TRAINING_FRACTIONS below.

Output
------
Prints a table of Accuracy, Precision, Recall, F1 per fraction.
No plots generated.

Usage
-----
    python data_efficiency.py

Modify the config and TRAINING_FRACTIONS at the bottom of this file.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import ExperimentConfig
from constants import (
    BAYESIAN,
    DISPLACEMENT,
    EXTENDED,
    MOTILE,
    NOTMOTILE,
    OUTLIER,
    TRACKING_DATA,
    TRUE_LABEL,
)
from data_parser import DataLoader
from evaluation import evaluate
from feature_extraction import (
    FeatureRecord,
    apply_scaler,
    build_feature_records,
    fit_scaler,
)
from pipeline import instantiate_model, load_and_qa_session, setup_logging
from trajectory_qa import run_qa

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable training fractions
# ---------------------------------------------------------------------------
TRAINING_FRACTIONS = [0.10, 0.20, 0.40, 0.60, 0.80, 0.90, 1.00]


# ---------------------------------------------------------------------------
# Stratified cumulative sampling
# ---------------------------------------------------------------------------

def _get_shuffled_keys(
    labeled_obs: Dict[str, dict],
    seed:        int,
) -> Tuple[List[str], List[str]]:
    """
    Return shuffled motile and non-motile key lists for one session.

    The shuffle order is fixed for a given seed — every fraction uses the
    same order so smaller fractions are always subsets of larger ones.

    Parameters
    ----------
    labeled_obs : dict   Session kept-objects dict.
    seed        : int    Random seed for shuffle.

    Returns
    -------
    tuple[list[str], list[str]]
        (shuffled_motile_keys, shuffled_nonmotile_keys)
    """
    motile_keys    = sorted(
        k for k, v in labeled_obs.items() if v[TRUE_LABEL] == MOTILE
    )
    nonmotile_keys = sorted(
        k for k, v in labeled_obs.items() if v[TRUE_LABEL] == NOTMOTILE
    )

    rng = np.random.default_rng(seed)
    rng.shuffle(motile_keys)
    rng.shuffle(nonmotile_keys)

    return motile_keys, nonmotile_keys


def _sample_fraction(
    labeled_obs:        Dict[str, dict],
    shuffled_motile:    List[str],
    shuffled_nonmotile: List[str],
    fraction:           float,
) -> Dict[str, dict]:
    """
    Return the subset of labeled_obs for a given training fraction.

    Sampling is stratified (motile and non-motile sampled separately) and
    cumulative (the 20% set is always a superset of the 10% set).
    At least one object per class is always included.

    Parameters
    ----------
    labeled_obs        : dict   Full session train dict.
    shuffled_motile    : list   Pre-shuffled motile keys (fixed order).
    shuffled_nonmotile : list   Pre-shuffled non-motile keys.
    fraction           : float  Fraction of training objects to include.

    Returns
    -------
    dict   Subset of labeled_obs.
    """
    n_motile    = max(1, round(len(shuffled_motile)    * fraction))
    n_nonmotile = max(1, round(len(shuffled_nonmotile) * fraction))

    selected = (
        shuffled_motile[:n_motile]
        + shuffled_nonmotile[:n_nonmotile]
    )
    return {k: labeled_obs[k] for k in selected}


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------

def _print_header(
    config:       ExperimentConfig,
    n_test:       int,
    n_test_m:     int,
    n_test_nm:    int,
    n_train_pool: int,
) -> None:
    width = 70
    sep   = "─" * width
    title = (
        f"DATA EFFICIENCY — {config.model_type.upper()} "
        f"[{config.feature_type}] — "
        f"{config.grid_rows}×{config.grid_cols} grid — "
        f"seed={config.random_seed}"
    )
    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")
    print(f"  Test set    : {n_test} objects  "
          f"(motile={n_test_m}, non-motile={n_test_nm})")
    print(f"  Train pool  : {n_train_pool} objects total")
    print()
    print(f"  {'Fraction':>8}  {'Split':>6}  {'N Obj':>8}  "
          f"{'Accuracy':>10}  {'Precision':>10}  "
          f"{'Recall':>10}  {'F1':>10}")
    print(sep)


def _print_row(
    fraction:  float,
    split:     str,
    n_objects: int,
    accuracy:  float,
    precision: float,
    recall:    float,
    f1:        float,
) -> None:
    pct = f"{int(fraction * 100)}%" if split == "train" else ""
    print(
        f"  {pct:>8}  {split:>6}  {n_objects:>8}  "
        f"{accuracy:>10.4f}  {precision:>10.4f}  "
        f"{recall:>10.4f}  {f1:>10.4f}"
    )


def _print_footer() -> None:
    print("─" * 70)
    print()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_data_efficiency(config: ExperimentConfig) -> None:
    """
    Run the data efficiency experiment for a single seed.

    Steps
    -----
    1. Load and QA all sessions.
    2. Split each session: 10% test (fixed), 90% training pool.
    3. Pre-compute shuffled key order per session for cumulative sampling.
    4. Build fixed test records per session — scaler fit on the FULL 90%
       training pool once. Test features do not change across fractions.
    5. For each training fraction p:
       a. Per session: sample p% of train objects (stratified, cumulative).
       b. Fit scaler on that sample (per session) — training normalisation
          quality scales with data as intended.
       c. Normalise train sample with fraction scaler.
          Test records are already normalised (from step 4).
       d. Pool normalised train and fixed test records across all sessions.
       e. Train model on pooled train, evaluate on pooled test.
       f. Print one result row.

    Parameters
    ----------
    config : ExperimentConfig
        model_type, feature_type, grid sizes, random_seed, data_dir are
        the key fields. train_ratio is overridden to 0.9 internally.
    """
    logger.info("=" * 60)
    logger.info("DATA EFFICIENCY START")
    logger.info("  Model        : %s", config.model_type)
    logger.info("  Feature type : %s", config.feature_type)
    logger.info("  Grid         : %dx%d", config.grid_rows, config.grid_cols)
    logger.info("  Seed         : %d", config.random_seed)
    logger.info("  Fractions    : %s", TRAINING_FRACTIONS)
    logger.info("=" * 60)

    # --- discover sessions ---
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r. Exiting.", config.data_dir)
        return

    # --- load, QA, split 90/10 per session ---
    sessions: List[Dict] = []   # list of {train_obs, test_obs, shuffled_m, shuffled_nm}

    for txt_path, label_path, age_group in pairs:
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        logger.info("Loading: %s", session_name)
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if not kept:
                continue

            # 90% train, 10% test
            train_obs, test_obs = DataLoader.split_train_test(
                kept, ratio=0.9, seed=config.random_seed,
            )

            if not train_obs or not test_obs:
                logger.warning(
                    "Session %r: empty split (train=%d, test=%d). Skipping.",
                    session_name, len(train_obs), len(test_obs),
                )
                continue

            # pre-compute shuffled key order for cumulative sampling
            shuffled_m, shuffled_nm = _get_shuffled_keys(train_obs, config.random_seed)

            sessions.append({
                "name":        session_name,
                "train_obs":   train_obs,
                "test_obs":    test_obs,
                "shuffled_m":  shuffled_m,
                "shuffled_nm": shuffled_nm,
            })
            logger.info(
                "  %s: %d train, %d test objects.",
                session_name, len(train_obs), len(test_obs),
            )

        except Exception as exc:
            logger.error("Session %s failed: %s. Skipping.", session_name, exc)

    if not sessions:
        logger.error("No usable sessions. Exiting.")
        return

    # --- compute test set size for header ---
    n_train_pool = sum(len(s["train_obs"]) for s in sessions)
    all_test_labels = [
        v[TRUE_LABEL]
        for s in sessions
        for v in s["test_obs"].values()
    ]
    n_test    = len(all_test_labels)
    n_test_m  = all_test_labels.count(MOTILE)
    n_test_nm = all_test_labels.count(NOTMOTILE)

    _print_header(config, n_test, n_test_m, n_test_nm, n_train_pool)

    # --- build fixed test records once (scaler from full 90% pool) ---
    # Test features are fixed across all fractions so that only the
    # training data amount changes — not the test normalisation.
    fixed_test_records: List[FeatureRecord] = []
    for s in sessions:
        full_train_raw = build_feature_records(s["train_obs"], config.feature_type)
        test_raw       = build_feature_records(s["test_obs"],  config.feature_type)
        if not full_train_raw:
            logger.warning(
                "Session %r: no train records for full pool scaler. "
                "Test records for this session will be excluded.",
                s["name"],
            )
            continue
        full_scaler = fit_scaler(full_train_raw)
        fixed_test_records.extend(apply_scaler(test_raw, full_scaler))

    if not fixed_test_records:
        logger.error("No fixed test records could be built. Exiting.")
        return

    logger.info("Fixed test set: %d records.", len(fixed_test_records))

    # --- run each fraction ---
    for fraction in TRAINING_FRACTIONS:
        all_train_records: List[FeatureRecord] = []
        n_train_total = 0

        for s in sessions:
            # sample this fraction of training objects
            subset_obs = _sample_fraction(
                s["train_obs"],
                s["shuffled_m"],
                s["shuffled_nm"],
                fraction,
            )

            # build raw features for this fraction
            train_raw = build_feature_records(subset_obs, config.feature_type)

            # Bug fix: only count and use session if train records exist
            if not train_raw:
                logger.warning(
                    "Session %r fraction %.0f%%: no train records. Skipping.",
                    s["name"], fraction * 100,
                )
                continue

            # fit scaler on this fraction's training data only
            # (training normalisation quality intentionally scales with data)
            scaler = fit_scaler(train_raw)
            all_train_records.extend(apply_scaler(train_raw, scaler))

            # Bug fix: count only after confirming records are valid
            n_train_total += len(subset_obs)

        if not all_train_records:
            logger.warning(
                "Fraction %.0f%%: no train records. Skipping.", fraction * 100,
            )
            continue

        # train model
        model = instantiate_model(config)
        try:
            model.fit(all_train_records)
            if config.model_type == OUTLIER:
                model.select_threshold(all_train_records)
        except Exception as exc:
            logger.error(
                "Fraction %.0f%%: model fit failed: %s. Skipping.",
                fraction * 100, exc,
            )
            continue

        # evaluate on train and fixed test sets
        try:
            train_preds  = model.predict(all_train_records)
            test_preds   = model.predict(fixed_test_records)
            train_result = evaluate(train_preds, split="train",
                                    model_type=config.model_type)
            test_result  = evaluate(test_preds,  split="test",
                                    model_type=config.model_type)
        except Exception as exc:
            logger.error(
                "Fraction %.0f%%: evaluation failed: %s. Skipping.",
                fraction * 100, exc,
            )
            continue

        _print_row(fraction, "train", n_train_total,
                   train_result.accuracy, train_result.precision,
                   train_result.recall,  train_result.f1)
        _print_row(fraction, "test",  test_result.n_total,
                   test_result.accuracy,  test_result.precision,
                   test_result.recall,   test_result.f1)
        print()

    _print_footer()
    logger.info("DATA EFFICIENCY COMPLETE.")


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
        train_ratio  = 0.9,   # overridden internally — kept for consistency
        random_seed  = 42,
        data_dir     = "C:/Users/mushfika_rahman1/Documents/movement_classifier/data",
    )

    run_data_efficiency(config)