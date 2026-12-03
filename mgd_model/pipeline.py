"""
pipeline.py — End-to-end pipeline for ostracod motility classification.

Single-run entry point. For repeated runs with mean±std reporting use
experiment.py instead.

Usage
-----
    python pipeline.py

Modify the ExperimentConfig at the bottom to change model, features,
grid size, data directory, etc.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Dict, List, Tuple, Union

from bayesian_grid_model import BayesianGridModel
from config import ExperimentConfig
from constants import BAYESIAN, DISPLACEMENT, EXTENDED, OUTLIER
from data_parser import DataLoader
from evaluation import evaluate, print_report
from feature_extraction import (
    FeatureRecord,
    apply_scaler,
    build_feature_records,
    describe_scaler,
    fit_scaler,
)
from outlier_grid_model import OutlierGridModel
from trajectory_qa import run_qa

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging() -> None:
    """Configure root logger to print INFO+ to stdout with a clean format."""
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt = "%H:%M:%S",
        stream  = sys.stdout,
    )


# ---------------------------------------------------------------------------
# Step 1 — Load and QA one session  (run once per session)
# ---------------------------------------------------------------------------

def load_and_qa_session(
    txt_path:   str,
    label_path: str,
    age_group:  str,
    config:     ExperimentConfig,
) -> Dict[str, dict]:
    """
    Load and quality-filter one session.

    This is the expensive step (disk I/O + QA). In repeated-run experiments
    it is called once per session before the run loop so the cost is not
    paid on every iteration.

    Parameters
    ----------
    txt_path   : str
    label_path : str
    age_group  : str
    config     : ExperimentConfig

    Returns
    -------
    dict
        Kept objects after QA. Empty dict if the session is unusable.
    """
    session = DataLoader.load_session(txt_path, label_path, age_group)
    if not session:
        logger.warning("Session %r produced no objects — skipping.", txt_path)
        return {}

    kept, discarded, summary = run_qa(session, config)

    logger.info(
        "QA: %d kept / %d discarded  "
        "(motile %d->%d, non-motile %d->%d).",
        summary.kept_tracks,
        summary.discarded_tracks,
        summary.class_balance_before["motile"],
        summary.class_balance_after["motile"],
        summary.class_balance_before["nonmotile"],
        summary.class_balance_after["nonmotile"],
    )

    if len(kept) < 2:
        logger.warning(
            "Session %r has fewer than 2 objects after QA — skipping.", txt_path,
        )
        return {}

    return kept


# ---------------------------------------------------------------------------
# Step 2 — Split and normalise one session  (run every iteration)
# ---------------------------------------------------------------------------

def prepare_session_features(
    kept:    Dict[str, dict],
    config:  ExperimentConfig,
    seed:    int,
    verbose: bool = False,
) -> Tuple[List[FeatureRecord], List[FeatureRecord]]:
    """
    Split, extract features, and normalise one session's kept objects.

    Called once per session per run. The seed controls the 80/20 split so
    different runs produce different train/test partitions.

    Parameters
    ----------
    kept    : dict   Output of load_and_qa_session.
    config  : ExperimentConfig
    seed    : int    Random seed for the train/test split.
    verbose : bool   If True, print scaler statistics. Set False during
                     repeated runs to reduce terminal noise.

    Returns
    -------
    tuple[list[FeatureRecord], list[FeatureRecord]]
        (normalised_train_records, normalised_test_records)
        Both empty if no feature records could be produced.
    """
    train_obs, test_obs = DataLoader.split_train_test(
        kept, ratio=config.train_ratio, seed=seed,
    )
    logger.debug(
        "Split (seed=%d): %d train objects, %d test objects.",
        seed, len(train_obs), len(test_obs),
    )

    train_records_raw = build_feature_records(train_obs, config.feature_type)
    test_records_raw  = build_feature_records(test_obs,  config.feature_type)

    if not train_records_raw:
        logger.warning(
            "prepare_session_features: no train records (seed=%d). Skipping.", seed,
        )
        return [], []

    scaler = fit_scaler(train_records_raw)
    if verbose:
        describe_scaler(scaler, config.feature_type)

    return apply_scaler(train_records_raw, scaler), apply_scaler(test_records_raw, scaler)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def instantiate_model(
    config: ExperimentConfig,
) -> Union[BayesianGridModel, OutlierGridModel]:
    """
    Create and return a fresh model instance based on config.model_type.

    Raises
    ------
    ValueError
        If config.model_type is not recognised.
    """
    if config.model_type == BAYESIAN:
        return BayesianGridModel(config)
    if config.model_type == OUTLIER:
        return OutlierGridModel(config)
    raise ValueError(
        f"Unknown model_type {config.model_type!r}. "
        f"Expected {BAYESIAN!r} or {OUTLIER!r}."
    )


# ---------------------------------------------------------------------------
# Single-run pipeline
# ---------------------------------------------------------------------------

def run_pipeline(config: ExperimentConfig) -> None:
    """
    Run one full experiment: load -> QA -> split -> features -> fit ->
    predict -> evaluate -> print report.
    """
    logger.info("=" * 60)
    logger.info("PIPELINE START  (single run, seed=%d)", config.random_seed)
    logger.info("  Model        : %s", config.model_type)
    logger.info("  Feature type : %s", config.feature_type)
    logger.info("  Grid         : %dx%d", config.grid_rows, config.grid_cols)
    logger.info("  Data dir     : %s", config.data_dir)
    logger.info("=" * 60)

    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r. Exiting.", config.data_dir)
        return
    logger.info("Found %d session(s).", len(pairs))

    all_train_records: List[FeatureRecord] = []
    all_test_records:  List[FeatureRecord] = []

    for idx, (txt_path, label_path, age_group) in enumerate(pairs, start=1):
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        logger.info("─" * 60)
        logger.info("Session %d/%d: %s  [%s]", idx, len(pairs), session_name, age_group)
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if not kept:
                continue
            train_recs, test_recs = prepare_session_features(
                kept, config, seed=config.random_seed, verbose=True,
            )
        except Exception as exc:
            logger.error("Session %s failed: %s. Skipping.", session_name, exc)
            continue
        all_train_records.extend(train_recs)
        all_test_records.extend(test_recs)

    logger.info("─" * 60)
    logger.info(
        "Pooled: %d train records, %d test records.",
        len(all_train_records), len(all_test_records),
    )

    if not all_train_records or not all_test_records:
        logger.error("Insufficient records. Exiting.")
        return

    model = instantiate_model(config)
    logger.info("=" * 60)
    logger.info("Fitting %s model...", config.model_type)
    model.fit(all_train_records)

    if config.model_type == OUTLIER:
        logger.info("Selecting threshold...")
        model.select_threshold(all_train_records)

    logger.info("=" * 60)
    logger.info("RESULTS")

    train_result = evaluate(
        model.predict(all_train_records), split="train", model_type=config.model_type,
    )
    print_report(train_result)

    test_result = evaluate(
        model.predict(all_test_records), split="test", model_type=config.model_type,
    )
    print_report(test_result)

    logger.info("PIPELINE COMPLETE.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()
    
    config = ExperimentConfig(
        model_type   = BAYESIAN,
        feature_type = DISPLACEMENT,
        grid_rows    = 1,
        grid_cols    = 1,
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
        data_dir     = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_subset",
    )

    #run_pipeline(config)