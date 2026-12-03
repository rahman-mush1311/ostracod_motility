# config.py
"""
config.py — Pipeline configuration for the SVM motility classifier.

One dataclass: ExperimentConfig. All tuneable parameters live here.
Import this and pass the config object through the pipeline —
no magic numbers scattered across modules.

Hyperparameter search workflow
-------------------------------
Set ``perform_hyperparam_search = True`` to run a grid search once on the
pooled training data. The best ``kernel``, ``C``, and ``gamma`` found are
then used for all subsequent evaluation runs (repeated 80/20, leave-one-out,
data efficiency, PR-AUC). The search itself is a one-time setup step —
it does not repeat inside the evaluation loop.

When ``perform_hyperparam_search = False``, the fixed ``kernel``, ``C``,
and ``gamma`` fields below are used directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ExperimentConfig:
    """
    All parameters that control one experiment run.

    Instantiate with defaults, then override specific fields as needed:

        config = ExperimentConfig(n_runs=10, perform_hyperparam_search=True)
    """

    # ------------------------------------------------------------------
    # Video / imaging geometry  (trajectory_qa.py)
    # ------------------------------------------------------------------
    max_x: int   = 4128   # frame width in pixels
    max_y: int   = 2196   # frame height in pixels
    fps:   float = 59.9   # frames per second

    # ------------------------------------------------------------------
    # Trajectory QA thresholds  (trajectory_qa.py)
    # ------------------------------------------------------------------
    min_track_length: int = 15
    """Minimum number of observations to keep a track."""

    entry_margin_ratio: float = 0.25
    """
    Valid entry zone: track must start within the left
    ``entry_margin_ratio * max_x`` pixels. Late entry is always a hard discard.
    """

    exit_margin_ratio: float = 0.25
    """
    Valid exit zone: track must end within the right
    ``exit_margin_ratio * max_x`` pixels. Exception: tracks with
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
    Tracks exceeding this are discarded as fragmented.
    """

    id_switch_mahal_threshold: float = 4.0
    """
    Mahalanobis distance threshold for flagging a displacement step as a
    potential ID switch. Diagnostic only — never causes a discard.
    """

    min_steps_for_id_switch: int = 10
    """
    Minimum displacement steps required before the ID switch check is
    attempted. Prevents singular covariance on very short tracks.
    """

    # ------------------------------------------------------------------
    # SVM hyperparameters  (svm_classifier.py)
    #
    # These are the fixed values used when perform_hyperparam_search=False,
    # or the starting point that gets overwritten by the search result.
    # ------------------------------------------------------------------
    kernel: str   = "rbf"
    """SVM kernel type. Options: 'rbf', 'linear'."""

    C: float      = 10.0
    """Regularisation parameter. Larger values → less regularisation."""

    gamma: str    = "scale"
    """
    Kernel coefficient for 'rbf'. 'scale' sets gamma = 1 / (n_features * X.var()),
    'auto' sets gamma = 1 / n_features.
    """

    # ------------------------------------------------------------------
    # Hyperparameter search  (svm_classifier.py)
    # ------------------------------------------------------------------
    perform_hyperparam_search: bool = False
    """
    If True, run a grid search over ``hyperparam_grid`` once before the
    evaluation loop. The best parameters found override ``kernel``, ``C``,
    and ``gamma`` for all subsequent runs.
    """

    hyperparam_cv_folds: int = 5
    """Number of cross-validation folds used during grid search."""

    hyperparam_scoring: str = "average_precision"
    """
    Metric optimised during grid search.
    'average_precision' is the area under the PR curve (PR-AUC),
    which is threshold-free and more informative than F1 for
    imbalanced binary classification.
    """

    hyperparam_grid: Dict[str, List[Any]] = field(
        default_factory=lambda: {
            "C":      [0.1, 1, 10, 100],
            "gamma":  ["scale", "auto", 0.001, 0.01, 0.1],
            "kernel": ["rbf", "linear"],
        }
    )
    """
    Candidate values swept during grid search.
    Stored here (not hardcoded in the search function) so that every
    experiment log carries the exact grid that was evaluated.
    """

    # ------------------------------------------------------------------
    # Experiment protocol  (evaluation.py, pipeline.py)
    # ------------------------------------------------------------------
    train_ratio: float = 0.8
    """Fraction of objects per session assigned to training."""

    random_seed: int = 43
    """Base seed. Run i uses seed = random_seed + i."""

    n_runs: int = 5
    """Number of independent repeated 80/20 split runs."""

    data_dir = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla"
    """Root directory for session data."""

    # ------------------------------------------------------------------
    # Phase 2 — not used in Phase 1
    # ------------------------------------------------------------------
    tox_data_dir: str = "tox_data/"
    """Root directory for toxicity sessions. Not used in Phase 1."""