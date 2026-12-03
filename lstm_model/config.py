"""
config.py — Pipeline configuration.

Four dataclasses:
  BaseConfig  — fields shared by every model (data loading, QA, protocol).
  GridConfig  — BaseConfig + grid-MGD-specific fields (Bayesian / Outlier).
  SVMConfig   — BaseConfig + SVM-specific fields (kernel, hyperparam search).
  LSTMConfig  — BaseConfig + LSTM-specific fields (sequence model, training).

Pass a GridConfig, SVMConfig or LSTMConfig through the pipeline. The shared data layer
(data_parser, trajectory_qa) and the evaluation protocols read only BaseConfig
fields, so they work with either subclass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from constants import BAYESIAN, DISPLACEMENT


# ---------------------------------------------------------------------------
# Shared base — every model gets these
# ---------------------------------------------------------------------------
@dataclass
class BaseConfig:
    """Parameters shared by all models: imaging geometry, QA, and protocol."""

    # --- Video / imaging geometry (data_parser.py, trajectory_qa.py) ---
    max_x: int   = 4128   # frame width in pixels
    max_y: int   = 2196   # frame height in pixels
    fps:   float = 59.9   # frames per second

    # --- Trajectory QA thresholds (trajectory_qa.py) ---
    min_track_length: int = 15
    """Minimum number of observations to keep a track."""

    entry_margin_ratio: float = 0.25
    """Track must start within the left entry_margin_ratio * max_x pixels."""

    exit_margin_ratio: float = 0.25
    """Track must end within the right exit_margin_ratio * max_x pixels,
    unless it has >= min_frames_for_exit_exception observations."""

    min_frames_for_exit_exception: int = 100
    """Early-exit discard is waived for tracks this long or longer."""

    max_total_missing_frames: int = 2
    """Max missing frames allowed across a track before it is discarded."""

    id_switch_mahal_threshold: float = 4.0
    """Mahalanobis threshold to flag a potential ID switch. Diagnostic only."""

    min_steps_for_id_switch: int = 10
    """Min displacement steps before the ID-switch check runs."""

    # --- Experiment protocol (evaluation.py) ---
    train_ratio: float = 0.8
    """Fraction of objects per session assigned to training."""

    random_seed: int = 43
    """Base seed. Run i uses seed = random_seed + i."""

    n_runs: int = 5
    """Number of independent repeated 80/20 split runs."""

    # --- Data locations ---
    data_dir: str = "data/"
    """Root directory for Phase 1 control data (relative; no hardcoded paths)."""

    tox_data_dir: str = "tox_data/"
    """Root directory for toxicity sessions. Not used in Phase 1."""


# ---------------------------------------------------------------------------
# Grid MGD models (Bayesian / Outlier)
# ---------------------------------------------------------------------------
@dataclass
class GridConfig(BaseConfig):
    """BaseConfig + grid-MGD-specific fields.

        config = GridConfig(model_type=BAYESIAN, feature_type=EXTENDED,
                            grid_rows=5, grid_cols=5)
    """

    grid_rows: int = 5
    grid_cols: int = 5

    model_type: str = BAYESIAN
    """Which grid classifier: BAYESIAN or OUTLIER."""

    feature_type: str = DISPLACEMENT
    """Which feature extractor: DISPLACEMENT (2D) or EXTENDED (6D)."""

    min_coverage_ratio: float = 0.5
    """Min fraction of steps with valid log-likelihoods for a trusted
    prediction. Objects below this are flagged but still labeled."""

    window_sizes: List[int] = field(default_factory=lambda: list(range(1, 11)))
    """Window sizes searched during outlier threshold selection."""


# ---------------------------------------------------------------------------
# SVM model
# ---------------------------------------------------------------------------
@dataclass
class SVMConfig(BaseConfig):
    """BaseConfig + SVM-specific fields.

        config = SVMConfig(n_runs=5, perform_hyperparam_search=True)

    When perform_hyperparam_search=True, a grid search over hyperparam_grid
    runs once on pooled training data; the best kernel/C/gamma then apply to
    every evaluation run. When False, the fixed kernel/C/gamma below are used.
    """

    kernel: str = "rbf"
    """SVM kernel. Options: 'rbf', 'linear'."""

    C: float = 10.0
    """Regularisation parameter. Larger -> less regularisation."""

    gamma: str = "scale"
    """Kernel coefficient for 'rbf'. 'scale' = 1/(n_features*X.var()),
    'auto' = 1/n_features."""

    perform_hyperparam_search: bool = False
    """If True, grid-search hyperparam_grid once before the evaluation loop;
    the best params override kernel/C/gamma for all subsequent runs."""

    hyperparam_cv_folds: int = 5
    """CV folds used during grid search."""

    hyperparam_scoring: str = "average_precision"
    """Metric optimised during grid search (PR-AUC: threshold-free, good for
    imbalanced binary classification)."""

    hyperparam_grid: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "C":      [0.1, 1, 10, 100],
            "gamma":  ["scale", "auto", 0.001, 0.01, 0.1],
            "kernel": ["rbf", "linear"],
        }
    )
    """Candidate values swept during grid search. Stored here so every
    experiment log carries the exact grid that was evaluated."""


# ---------------------------------------------------------------------------
# LSTM model
# ---------------------------------------------------------------------------
@dataclass
class LSTMConfig(BaseConfig):
    """BaseConfig + LSTM-specific fields.

        config = LSTMConfig(data_dir="data/control_icmla", random_seed=42)

    Defaults use the shared data path (DataLoader + run_qa) and the same
    per-session 80/20 split as GridConfig / SVMConfig. Model and training
    defaults are the ICMLA settings. To reproduce the ICMLA LSTM runs
    exactly, use data_source="legacy", split_mode="pooled",
    seeds=[42, 123, 256, 789, 1024], normalization="demean"  (4 commented lines in the __main__ block of lstm_evaluation.py).
    """

    # --- Data ---
    data_source: str = "shared"
    """'shared' = data_parser + trajectory_qa (same trajectories as grid/SVM).
    'legacy' = old LSTM loader, only for reproducing the ICMLA numbers."""

    # --- Sequence features (lstm_feature_extractor.py) ---
    normalization: str = "standard_scaler"
    """sklearn StandardScaler fit on the training (dx, dy) steps only.
    'standard_scaler' = z-score (subtract mean, divide by std)  [default]
    'demean'          = StandardScaler(with_std=False), mean subtraction only
                        (what the ICMLA LSTM runs used)."""

    # --- Model (lstm_classifier.py) ---
    lstm_units: int = 64
    dense_units: int = 16
    dropout: float = 0.1

    # --- Training ---
    learning_rate: float = 1e-3
    batch_size: int = 16
    num_epochs: int = 100
    early_stop_patience: int = 15
    reduce_lr_patience: int = 5
    reduce_lr_factor: float = 0.5
    min_lr: float = 1e-6
    save_epoch_checkpoints: bool = False
    """Save a .keras snapshot every 10 epochs."""

    # --- Protocol (lstm_evaluation.py) ---
    split_mode: str = "per_session"
    """'per_session' = DataLoader.split_train_test per session (same as grid/SVM).
    'pooled' = one shuffle over all trajectories (ICMLA LSTM runs)."""

    val_ratio: float = 0.10
    """Fraction of the training part held out for early stopping only.
    Test sets are unaffected."""

    seeds: Optional[List[int]] = None
    """Explicit seeds for repeated runs. None -> random_seed + i (like grid/SVM)."""

    lofo_seed: int = 42
    """Seed for the train/val split inside every LOFO fold."""

    threshold: float = 0.5
    """Label = motile if P(motile) >= threshold."""

    output_dir: str = "results/lstm/"
