"""
grid_model.py — GridModel base class.

Shared grid and MGD machinery used by both OutlierGridModel and
BayesianGridModel. Contains no model-specific fitting or inference logic.

Subclasses
----------
outlier_grid_model.py  → OutlierGridModel
bayesian_grid_model.py → BayesianGridModel
"""

from __future__ import annotations

import collections
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats

from config import ExperimentConfig
from constants import (
    TRUE_LABEL,
)
from feature_extraction import FeatureRecord

logger = logging.getLogger(__name__)

# Minimum number of samples per cell before the MGD estimate is considered
# reliable. Cells below this still get fitted (with regularisation) but a
# WARNING is emitted.
MIN_RELIABLE_SAMPLES = 30


class GridModel:
    """
    Base class for grid-based Multivariate Gaussian models.

    Partitions the imaging space into a grid_rows × grid_cols grid.
    Each cell independently models the distribution of feature vectors
    whose starting position falls within that cell.

    Public methods intended for use by subclasses and callers
    ---------------------------------------------------------
    find_grid_cell          Map (x, y) pixel coordinates to a (row, col) index.
    fit_cell_mgd            Fit a single-cell MGD from a list of vectors.
    compute_cell_log_prob   Evaluate a fitted MGD at a feature vector.

    Protected helpers (used by subclasses)
    ---------------------------------------
    _group_by_cell          Group FeatureRecords into a 2-D cell structure.
    _group_by_obj           Group FeatureRecords by object id.
    _compute_log_prob_sequence
                            Compute the per-step log-prob sequence for one
                            object, skipping and warning on bad steps.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config     = config
        self.grid_rows  = config.grid_rows
        self.grid_cols  = config.grid_cols
        self.max_x      = config.max_x
        self.max_y      = config.max_y

    # ------------------------------------------------------------------
    # Grid cell assignment
    # ------------------------------------------------------------------

    def find_grid_cell(self, start_x: int, start_y: int) -> Tuple[int, int]:
        """
        Map pixel coordinates to a (row, col) grid index.

        Uses floor-division so the grid partitions evenly.  Edge-clamps
        coordinates that land exactly on max_x or max_y (rare but possible).

        Parameters
        ----------
        start_x : int   X pixel coordinate.
        start_y : int   Y pixel coordinate.

        Returns
        -------
        tuple[int, int]   (row, col) — both in [0, grid_rows/cols - 1].
        """
        row = int(start_y * self.grid_rows // self.max_y)
        col = int(start_x * self.grid_cols // self.max_x)
        row = min(row, self.grid_rows - 1)
        col = min(col, self.grid_cols - 1)
        return row, col

    # ------------------------------------------------------------------
    # MGD fitting
    # ------------------------------------------------------------------

    def fit_cell_mgd(
        self,
        vectors:  List[np.ndarray],
        cell_id:  Optional[Tuple[int, int]] = None,
    ) -> Optional[Dict]:
        """
        Fit a Multivariate Gaussian to a list of feature vectors.

        Parameters
        ----------
        vectors : list[np.ndarray]
            Feature vectors assigned to this cell (all same dimension).
        cell_id : tuple[int, int], optional
            (row, col) used only for logging messages.

        Returns
        -------
        dict with keys ``mean``, ``cov``, ``n`` — or ``None`` if the list
        is empty (cell has no training data).

        Notes
        -----
        - A small diagonal regularisation (1e-6 × I) is always added to the
          covariance to guarantee invertibility.
        - A WARNING is emitted if n < MIN_RELIABLE_SAMPLES (30).
        """
        n = len(vectors)
        if n == 0:
            return None

        if n < MIN_RELIABLE_SAMPLES:
            logger.warning(
                "Cell %s has only %d training vectors (< %d). "
                "MGD estimate may be unreliable.",
                cell_id, n, MIN_RELIABLE_SAMPLES,
            )

        arr  = np.vstack(vectors)               # shape (n, d)
        d    = arr.shape[1]
        mean = arr.mean(axis=0)
        cov  = np.cov(arr.T) if n > 1 else np.zeros((d, d))

        # Ensure 2-D even for d=1 edge cases
        cov = np.atleast_2d(cov)

        # Diagonal regularisation — guarantees invertibility
        cov += 1e-6 * np.eye(d)

        return {"mean": mean, "cov": cov, "n": n}

    # ------------------------------------------------------------------
    # Log-probability evaluation
    # ------------------------------------------------------------------

    def compute_cell_log_prob(
        self,
        feature_vector: np.ndarray,
        mean:           np.ndarray,
        cov:            np.ndarray,
        obj_id:         Optional[str]  = None,
        step_idx:       Optional[int]  = None,
    ) -> Optional[float]:
        """
        Evaluate the log PDF of a feature vector under a fitted cell MGD.

        Parameters
        ----------
        feature_vector : np.ndarray
        mean           : np.ndarray   Cell mean from fit_cell_mgd.
        cov            : np.ndarray   Cell covariance from fit_cell_mgd.
        obj_id         : str, optional   For warning messages.
        step_idx       : int, optional   For warning messages.

        Returns
        -------
        float   log P(feature_vector | cell_MGD)
        None    if the probability is non-positive, non-finite, or if scipy
                raises any exception.  A WARNING is emitted in every such case.
        """
        try:
            mvn  = scipy.stats.multivariate_normal(mean=mean, cov=cov)
            prob = mvn.pdf(feature_vector)

            if not np.isfinite(prob) or prob <= 0:
                '''
                logger.warning(
                    "Object %s step %s: invalid probability value %s. "
                    "Skipping this step.",
                    obj_id, step_idx, prob,
                )
                '''
                return None

            return float(np.log(prob))

        except Exception as exc:
            '''
            logger.warning(
                "Object %s step %s: scipy raised %s (%s). "
                "Skipping this step.",
                obj_id, step_idx, type(exc).__name__, exc,
            )
            '''
            return None

    # ------------------------------------------------------------------
    # Protected helpers
    # ------------------------------------------------------------------

    def _group_by_cell(
        self,
        records: List[FeatureRecord],
    ) -> List[List[List[np.ndarray]]]:
        """
        Group feature vectors into a 2-D cell structure.

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        list[list[list[np.ndarray]]]
            ``grid[row][col]`` is a list of feature vectors whose starting
            position mapped to that cell.
        """
        grid: List[List[List[np.ndarray]]] = [
            [[] for _ in range(self.grid_cols)]
            for _ in range(self.grid_rows)
        ]
        for rec in records:
            row, col = self.find_grid_cell(rec.start_x, rec.start_y)
            grid[row][col].append(rec.feature_vector)
        return grid

    def _group_by_obj(
        self,
        records: List[FeatureRecord],
    ) -> Dict[str, List[FeatureRecord]]:
        """
        Group FeatureRecords by object id, preserving chronological order.

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        dict[str, list[FeatureRecord]]
        """
        grouped: Dict[str, List[FeatureRecord]] = collections.defaultdict(list)
        for rec in records:
            grouped[rec.obj_id].append(rec)
        return dict(grouped)

    def _compute_log_prob_sequence(
        self,
        obj_id:   str,
        steps:    List[FeatureRecord],
        cell_params: List[List[Optional[Dict]]],
    ) -> Tuple[List[float], float]:
        """
        Compute the per-step log-probability sequence for one object.

        For each step:
        - Look up the cell from the step's start_x, start_y.
        - If the cell has no fitted parameters (empty during training),
          skip the step.
        - Otherwise call compute_cell_log_prob. If that returns None
          (bad probability), skip the step with a warning already emitted.

        Parameters
        ----------
        obj_id      : str
        steps       : list[FeatureRecord]   All steps for this object.
        cell_params : 2-D list of dicts or None   Fitted cell parameters.

        Returns
        -------
        tuple[list[float], float]
            (log_prob_sequence, coverage_ratio)
            coverage_ratio = n_valid / n_total.
            A WARNING is emitted if coverage_ratio < config.min_coverage_ratio.
        """
        log_probs: List[float] = []
        n_total  = len(steps)
        n_valid  = 0

        for step_idx, rec in enumerate(steps):
            row, col = self.find_grid_cell(rec.start_x, rec.start_y)
            params   = cell_params[row][col]

            if params is None:
                logger.warning(
                    "Object %s step %d: cell (%d, %d) has no training data. "
                    "Skipping this step.",
                    obj_id, step_idx, row, col,
                )
                continue

            log_p = self.compute_cell_log_prob(
                rec.feature_vector,
                params["mean"],
                params["cov"],
                obj_id   = obj_id,
                step_idx = step_idx,
            )

            if log_p is not None:
                log_probs.append(log_p)
                n_valid += 1

        coverage = n_valid / n_total if n_total > 0 else 0.0

        if coverage < self.config.min_coverage_ratio:
            logger.warning(
                "Object %s has low coverage ratio %.2f (%d/%d valid steps). "
                "Prediction may be unreliable.",
                obj_id, coverage, n_valid, n_total,
            )

        return log_probs, coverage