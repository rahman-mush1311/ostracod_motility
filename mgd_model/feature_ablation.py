"""
feature_ablation.py — Feature subset ablation study.

Trains the Bayesian model with progressively richer feature subsets
to quantify how much each feature group contributes to performance.

All configurations use the same train/test split and the same
normalisation protocol — the only variable is which dimensions
of the 6D extended vector [dx, dy, heading, turning, ax, ay]
are passed to the model.

Protocol
--------
- Full 6D extended features are extracted for all objects.
- Per-session Z-score scaler is fit on training data for each config
  (scaler is re-fit per config since the active dimensions change).
- Single seed run.
- All four metrics reported for both train and test.

Ablation configurations (additive)
-----------------------------------
Config                    Dims used       Dim indices
──────────────────────────────────────────────────────
dx, dy                    2D              [0, 1]
dx, dy, heading           3D              [0, 1, 2]
dx, dy, heading, turning  4D              [0, 1, 2, 3]
dx, dy, ax, ay            4D              [0, 1, 4, 5]
all 6D                    6D              [0, 1, 2, 3, 4, 5]
──────────────────────────────────────────────────────

Usage
-----
    python feature_ablation.py

Modify the config at the bottom of this file.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

from bayesian_grid_model import BayesianGridModel
from config import ExperimentConfig
from constants import (
    BAYESIAN,
    EXTENDED,
    MOTILE,
    NOTMOTILE,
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
from pipeline import load_and_qa_session, prepare_session_features, setup_logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ablation configurations
# ---------------------------------------------------------------------------
# Each entry: (display_name, list_of_dim_indices_into_6D_vector)
# 6D vector layout: [dx(0), dy(1), heading(2), turning(3), ax(4), ay(5)]

ABLATION_CONFIGS: List[Tuple[str, List[int]]] = [
    ("dx, dy",                    [0, 1]),
    ("dx, dy, heading",           [0, 1, 2]),
    ("dx, dy, heading, turning",  [0, 1, 2, 3]),
    ("dx, dy, ax, ay",            [0, 1, 4, 5]),
    ("all 6D",                    [0, 1, 2, 3, 4, 5]),
]


# ---------------------------------------------------------------------------
# Dimension selector
# ---------------------------------------------------------------------------

def select_dims(
    records: List[FeatureRecord],
    dims:    List[int],
) -> List[FeatureRecord]:
    """
    Return new FeatureRecord objects with only the selected dimensions.

    Does not modify the originals.

    Parameters
    ----------
    records : list[FeatureRecord]   Full-dimensional records.
    dims    : list[int]             Indices to keep from each feature vector.

    Returns
    -------
    list[FeatureRecord]
    """
    return [
        FeatureRecord(
            obj_id         = r.obj_id,
            feature_vector = r.feature_vector[dims],
            start_x        = r.start_x,
            start_y        = r.start_y,
            label          = r.label,
        )
        for r in records
    ]


# ---------------------------------------------------------------------------
# Terminal report
# ---------------------------------------------------------------------------

def _print_header(config: ExperimentConfig) -> None:
    width = 90
    sep   = "─" * width
    title = (
        f"  FEATURE ABLATION — BAYESIAN [{config.grid_rows}×{config.grid_cols} grid] "
        f"— seed={config.random_seed}  "
    )
    print()
    print("╔" + "═" * width + "╗")
    print("║" + title.center(width) + "║")
    print("╚" + "═" * width + "╝")
    print()
    print(f"  {'Config':<30}  {'Split':>6}  "
          f"{'Accuracy':>10}  {'Precision':>10}  {'Recall':>10}  {'F1':>10}")
    print(sep)


def _print_rows(
    config_name:  str,
    train_result,
    test_result,
) -> None:
    sep_name = config_name
    print(
        f"  {sep_name:<30}  {'train':>6}  "
        f"{train_result.accuracy:>10.4f}  {train_result.precision:>10.4f}  "
        f"{train_result.recall:>10.4f}  {train_result.f1:>10.4f}"
    )
    print(
        f"  {'':30}  {'test':>6}  "
        f"{test_result.accuracy:>10.4f}  {test_result.precision:>10.4f}  "
        f"{test_result.recall:>10.4f}  {test_result.f1:>10.4f}"
    )
    print()


def _print_footer() -> None:
    print("─" * 90)
    print()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_feature_ablation(config: ExperimentConfig) -> None:
    """
    Run the feature ablation study for a single seed.

    Steps
    -----
    1. Load and QA all sessions once.
    2. Split into train (80%) and test (20%) — fixed across all configs.
    3. Extract full 6D extended features for all objects.
    4. For each ablation config:
       a. Select the relevant dimensions.
       b. Re-fit scaler on the selected train dims (per session).
       c. Normalise train and test with this scaler.
       d. Pool across sessions, train model, evaluate.
       e. Print train and test metrics.

    Parameters
    ----------
    config : ExperimentConfig
        feature_type is overridden to EXTENDED internally — the ablation
        always starts from the full 6D vector and subsets from it.
        model_type must be BAYESIAN.
    """
    if config.model_type != BAYESIAN:
        logger.error(
            "Feature ablation only supports BAYESIAN model_type. "
            "Got %r. Exiting.", config.model_type,
        )
        return

    logger.info("=" * 60)
    logger.info("FEATURE ABLATION START")
    logger.info("  Grid   : %dx%d", config.grid_rows, config.grid_cols)
    logger.info("  Seed   : %d",    config.random_seed)
    logger.info("  Configs: %d",    len(ABLATION_CONFIGS))
    logger.info("=" * 60)

    # --- discover and load all sessions once ---
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r. Exiting.", config.data_dir)
        return

    # Store per-session (train_raw_records, test_raw_records) using full 6D
    # Raw = un-normalised 6D vectors; normalisation is done per config below
    sessions: List[Dict] = []

    for txt_path, label_path, age_group in pairs:
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        logger.info("Loading: %s", session_name)
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if not kept:
                continue

            train_obs, test_obs = DataLoader.split_train_test(
                kept,
                ratio = config.train_ratio,
                seed  = config.random_seed,
            )
            if not train_obs or not test_obs:
                logger.warning(
                    "Session %r: empty split. Skipping.", session_name,
                )
                continue

            # Extract full 6D extended features — raw, un-normalised
            train_raw = build_feature_records(train_obs, EXTENDED)
            test_raw  = build_feature_records(test_obs,  EXTENDED)

            if not train_raw:
                logger.warning("Session %r: no train records. Skipping.", session_name)
                continue

            sessions.append({
                "name":      session_name,
                "train_raw": train_raw,
                "test_raw":  test_raw,
            })
            logger.info(
                "  %s: %d train records, %d test records (6D).",
                session_name, len(train_raw), len(test_raw),
            )

        except Exception as exc:
            logger.error("Session %r failed: %s. Skipping.", session_name, exc)

    if not sessions:
        logger.error("No usable sessions. Exiting.")
        return

    _print_header(config)

    # --- run each ablation config ---
    for config_name, dims in ABLATION_CONFIGS:
        logger.info("─" * 60)
        logger.info("Config: %s  (dims=%s)", config_name, dims)

        all_train_records: List[FeatureRecord] = []
        all_test_records:  List[FeatureRecord] = []

        for s in sessions:
            # select dimensions
            train_sub = select_dims(s["train_raw"], dims)
            test_sub  = select_dims(s["test_raw"],  dims)

            # re-fit scaler on this config's training dims
            scaler = fit_scaler(train_sub)

            all_train_records.extend(apply_scaler(train_sub, scaler))
            all_test_records.extend(apply_scaler(test_sub,  scaler))

        if not all_train_records or not all_test_records:
            logger.warning("Config %r: no records. Skipping.", config_name)
            continue

        logger.info(
            "  Pooled: %d train records, %d test records (%dD).",
            len(all_train_records), len(all_test_records), len(dims),
        )

        # train model
        model = BayesianGridModel(config)
        try:
            model.fit(all_train_records)
        except Exception as exc:
            logger.error("Config %r: fit failed: %s. Skipping.", config_name, exc)
            continue

        # evaluate
        try:
            train_result = evaluate(
                model.predict(all_train_records),
                split="train", model_type=BAYESIAN,
            )
            test_result = evaluate(
                model.predict(all_test_records),
                split="test", model_type=BAYESIAN,
            )
        except Exception as exc:
            logger.error("Config %r: evaluation failed: %s. Skipping.", config_name, exc)
            continue

        _print_rows(config_name, train_result, test_result)

    _print_footer()
    logger.info("FEATURE ABLATION COMPLETE.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()

    config = ExperimentConfig(
        model_type   = BAYESIAN,
        feature_type = EXTENDED,   # overridden internally, kept for consistency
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
        random_seed  = 42,
        data_dir     = "data/",
    )

    run_feature_ablation(config)