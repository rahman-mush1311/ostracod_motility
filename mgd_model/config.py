# config.py
"""
config.py — Pipeline configuration.

One dataclass: ExperimentConfig. All tuneable parameters live here.
Import this and pass the config object through the pipeline —
no magic numbers scattered across modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from constants import BAYESIAN, DISPLACEMENT


@dataclass
class ExperimentConfig:
    """
    All parameters that control one experiment run.

    Instantiate with defaults, then override specific fields as needed:

        config = ExperimentConfig(grid_rows=7, grid_cols=7, n_runs=10)

    Parameters are grouped by the module that consumes them.
    """

    # ------------------------------------------------------------------
    # Video / imaging geometry  (data_parser.py, trajectory_qa.py)
    # ------------------------------------------------------------------
    max_x: int   = 4128   # frame width in pixels
    max_y: int   = 2196   # frame height in pixels
    fps:   float = 59.9   # frames per second — used for duration conversion

    # ------------------------------------------------------------------
    # Trajectory QA thresholds  (trajectory_qa.py)
    # ------------------------------------------------------------------
    min_track_length: int         = 10
    """Minimum number of observations to keep a track."""

    entry_margin_ratio: float     = 0.25
    """
    Valid entry zone: track must start within the left
    ``entry_margin_ratio * max_x`` pixels.  Late entry is always discarded.
    """

    exit_margin_ratio: float      = 0.25
    """
    Valid exit zone: track must end within the right
    ``exit_margin_ratio * max_x`` pixels.  Exception: tracks with
    >= ``min_frames_for_exit_exception`` observations are kept regardless.
    """

    min_frames_for_exit_exception: int = 100
    """
    Early-exit discard is waived for tracks this long or longer.
    A long track that exits early likely captured a full traversal.
    """

    max_total_missing_frames: int = 2
    """
    Maximum total number of missing frames allowed across the full track.
    Computed as: len(expected_frame_set - actual_frame_set).
    Tracks exceeding this are discarded as fragmented.
    """

    id_switch_mahal_threshold: float = 4.0
    """
    Mahalanobis distance threshold for flagging a displacement step as a
    potential ID switch.  Used for metadata / diagnostics only —
    never causes a track to be discarded.
    """

    min_steps_for_id_switch: int = 10
    """
    Minimum number of displacement steps required before the ID switch
    check is attempted. Tracks shorter than this get n_id_switch_flags=0.
    Prevents singular covariance on very short tracks.
    """

    # ------------------------------------------------------------------
    # Feature extraction  (features.py)
    # ------------------------------------------------------------------
    feature_type: str = DISPLACEMENT
    """Which feature extractor to use: DISPLACEMENT or EXTENDED."""

    # ------------------------------------------------------------------
    # Grid model  (grid_model.py)
    # ------------------------------------------------------------------
    grid_rows: int = 5
    grid_cols: int = 5

    # ------------------------------------------------------------------
    # Model  (models.py)
    # ------------------------------------------------------------------
    model_type: str = BAYESIAN
    """Which classifier to use: BAYESIAN or OUTLIER."""

    min_coverage_ratio: float = 0.5
    """
    Minimum fraction of steps with valid (non-nan) log-likelihoods for
    a prediction to be trusted. Objects below this are flagged in output
    but still assigned a label.
    """

    # ------------------------------------------------------------------
    # Outlier model hyper-parameters  (models.py)
    # ------------------------------------------------------------------
    window_sizes: List[int] = field(default_factory=lambda: list(range(1, 11)))
    """Window sizes searched during outlier threshold selection."""

    # ------------------------------------------------------------------
    # Experiment protocol  (evaluation.py, pipeline.py)
    # ------------------------------------------------------------------
    train_ratio: float = 0.8
    """Fraction of objects per session assigned to training."""

    random_seed: int = 43
    """Base seed. Run i uses seed = random_seed + i."""

    n_runs: int = 5
    """Number of independent 80-20 repeated-split runs."""

    data_dir: str= "C:/Users/mushfika_rahman1/Documents/movement_classifier/data"
    """Root directory for Phase 1 control data."""

    # ------------------------------------------------------------------
    # Phase 2 — not used in Phase 1
    # ------------------------------------------------------------------
    tox_data_dir: str = "tox_data/"
    """Root directory for toxicity sessions. Not used in Phase 1."""