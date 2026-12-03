"""
bayesian_grid_model.py — BayesianGridModel.

Two-class grid classifier: each cell has one MGD fitted on motile
training vectors and one fitted on non-motile training vectors.  At
inference, an object's log-probability sequence is summed under each
class model and combined with a log-prior.  The class with the higher
log-posterior wins.

An optional margin threshold delta can be learnt from training data via
select_threshold() to shift the decision boundary.

Usage
-----
    model = BayesianGridModel(config)
    model.fit(train_records)
    model.select_threshold(train_records)   # optional but recommended
    predictions = model.predict(test_records)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
)

from config import ExperimentConfig
from constants import (
    COVERAGE_RATIO,
    MOTILE,
    MOTILE_LOG_PROBS,
    NOTMOTILE,
    NOTMOTILE_LOG_PROBS,
    PREDICTED_LABEL,
    TRUE_LABEL,
)
from feature_extraction import FeatureRecord
from grid_model import GridModel

logger = logging.getLogger(__name__)


class BayesianGridModel(GridModel):
    """
    Grid-based two-class Bayesian classifier.

    Fits one MGD per cell per class.  Classification is by log-posterior:

        log P(class | object) ∝ Σ_i log P(step_i | class, cell_i) + log prior(class)

    An optional delta margin shifts the decision boundary:

        predict NOTMOTILE  if  log_sum_nonmotile > log_sum_motile + delta
        predict MOTILE     otherwise

    delta=0 is the standard Bayesian decision rule.  select_threshold()
    finds the optimal delta on training data.

    Attributes (set after fit / select_threshold)
    ---------------------------------------------
    _motile_cells    : 2-D list of cell dicts for the motile class.
    _nonmotile_cells : 2-D list of cell dicts for the non-motile class.
    _prior_motile    : float   log prior P(motile).
    _prior_nonmotile : float   log prior P(nonmotile).
    _delta           : float   Decision boundary margin (default 0.0).
    """

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config)
        self._motile_cells: List[List[Optional[Dict]]] = [
            [None] * self.grid_cols for _ in range(self.grid_rows)
        ]
        self._nonmotile_cells: List[List[Optional[Dict]]] = [
            [None] * self.grid_cols for _ in range(self.grid_rows)
        ]
        self._prior_motile:    float = 0.5
        self._prior_nonmotile: float = 0.5
        self._delta:           float = 0.0

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, train_records: List[FeatureRecord]) -> None:
        """
        Fit per-cell MGDs for both motile and non-motile classes, and
        compute empirical class priors.

        Parameters
        ----------
        train_records : list[FeatureRecord]
            All training records.  Both motile and non-motile are used.

        Raises
        ------
        ValueError
            If training records contain only one class.
        """
        motile_records    = [r for r in train_records if r.label == MOTILE]
        nonmotile_records = [r for r in train_records if r.label == NOTMOTILE]

        if not motile_records:
            raise ValueError(
                "BayesianGridModel.fit: no motile records found. "
                "Cannot fit the motile class model."
            )
        if not nonmotile_records:
            raise ValueError(
                "BayesianGridModel.fit: no non-motile records found. "
                "Cannot fit the non-motile class model."
            )

        # --- empirical priors (by number of objects, not steps) ---
        obj_ids_motile    = {r.obj_id for r in motile_records}
        obj_ids_nonmotile = {r.obj_id for r in nonmotile_records}
        n_motile          = len(obj_ids_motile)
        n_nonmotile       = len(obj_ids_nonmotile)
        total             = n_motile + n_nonmotile

        self._prior_motile    = n_motile    / total
        self._prior_nonmotile = n_nonmotile / total

        logger.info(
            "BayesianGridModel.fit: prior_motile=%.3f, prior_nonmotile=%.3f "
            "(%d motile objects, %d non-motile objects).",
            self._prior_motile, self._prior_nonmotile, n_motile, n_nonmotile,
        )

        # --- per-cell fitting ---
        motile_grid    = self._group_by_cell(motile_records)
        nonmotile_grid = self._group_by_cell(nonmotile_records)

        n_fitted_m = n_fitted_nm = n_empty = 0

        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                mp = self.fit_cell_mgd(motile_grid[row][col],    cell_id=(row, col))
                np_ = self.fit_cell_mgd(nonmotile_grid[row][col], cell_id=(row, col))

                self._motile_cells[row][col]    = mp
                self._nonmotile_cells[row][col] = np_

                if mp is not None:
                    n_fitted_m  += 1
                if np_ is not None:
                    n_fitted_nm += 1
                if mp is None and np_ is None:
                    n_empty += 1

        logger.info(
            "BayesianGridModel.fit: motile cells fitted=%d, "
            "nonmotile cells fitted=%d, fully empty cells=%d.",
            n_fitted_m, n_fitted_nm, n_empty,
        )

    # ------------------------------------------------------------------
    # Log-probability computation
    # ------------------------------------------------------------------

    def compute_log_probs(
        self,
        records: List[FeatureRecord],
    ) -> Dict[str, dict]:
        """
        Compute per-step log-probability sequences under both class models.

        A step is included only if BOTH the motile and non-motile cell
        have fitted parameters AND both produce valid log-probabilities.
        If either side is missing or bad, the step is skipped entirely
        (so the two sequences always have the same length).

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        dict[str, dict]
            ``{obj_id: {MOTILE_LOG_PROBS: [...], NOTMOTILE_LOG_PROBS: [...],
                        TRUE_LABEL: int, COVERAGE_RATIO: float}}``
        """
        by_obj = self._group_by_obj(records)
        result = {}

        for obj_id, steps in by_obj.items():
            motile_probs:    List[float] = []
            nonmotile_probs: List[float] = []
            n_total = len(steps)
            n_valid = 0

            for step_idx, rec in enumerate(steps):
                row, col = self.find_grid_cell(rec.start_x, rec.start_y)

                m_params  = self._motile_cells[row][col]
                nm_params = self._nonmotile_cells[row][col]

                if m_params is None or nm_params is None:
                    logger.warning(
                        "Object %s step %d: cell (%d, %d) missing %s model. "
                        "Skipping step.",
                        obj_id, step_idx, row, col,
                        "motile" if m_params is None else "non-motile",
                    )
                    continue

                log_p_m  = self.compute_cell_log_prob(
                    rec.feature_vector, m_params["mean"],  m_params["cov"],
                    obj_id=obj_id, step_idx=step_idx,
                )
                log_p_nm = self.compute_cell_log_prob(
                    rec.feature_vector, nm_params["mean"], nm_params["cov"],
                    obj_id=obj_id, step_idx=step_idx,
                )

                if log_p_m is None or log_p_nm is None:
                    continue  # warning already emitted by compute_cell_log_prob

                motile_probs.append(log_p_m)
                nonmotile_probs.append(log_p_nm)
                n_valid += 1

            coverage = n_valid / n_total if n_total > 0 else 0.0
            if coverage < self.config.min_coverage_ratio:
                logger.warning(
                    "Object %s has low coverage ratio %.2f (%d/%d valid steps). "
                    "Prediction may be unreliable.",
                    obj_id, coverage, n_valid, n_total,
                )

            result[obj_id] = {
                MOTILE_LOG_PROBS:    motile_probs,
                NOTMOTILE_LOG_PROBS: nonmotile_probs,
                TRUE_LABEL:          steps[0].label,
                COVERAGE_RATIO:      coverage,
            }

        return result

    # ------------------------------------------------------------------
    # Threshold (delta margin) selection
    # ------------------------------------------------------------------

    def select_threshold(self, train_records: List[FeatureRecord]) -> None:
        """
        Select an optimal decision margin delta on training data.

        The basic Bayesian rule is: predict NOTMOTILE if
        ``nonmotile_log_sum > motile_log_sum``.  The margin delta shifts
        this boundary:

            predict NOTMOTILE  if  nonmotile_log_sum > motile_log_sum + delta

        Candidate deltas are the per-object differences
        ``nonmotile_log_sum - motile_log_sum`` observed on training data.
        For each candidate, accuracy and precision are computed.

        Selection criterion: maximise accuracy; precision is tiebreaker.

        Sets ``self._delta``.

        Parameters
        ----------
        train_records : list[FeatureRecord]

        Raises
        ------
        RuntimeError
            If fit() has not been called.
        """
        if all(p is None for row in self._motile_cells for p in row):
            raise RuntimeError(
                "BayesianGridModel.select_threshold: model not fitted. "
                "Call fit() first."
            )

        log_prob_dict = self.compute_log_probs(train_records)

        # --- compute per-object log sums ---
        deltas:      List[float] = []
        true_labels: List[int]   = []

        for obj_data in log_prob_dict.values():
            m_probs  = obj_data[MOTILE_LOG_PROBS]
            nm_probs = obj_data[NOTMOTILE_LOG_PROBS]

            if not m_probs or not nm_probs:
                continue

            log_sum_m  = float(np.sum(m_probs))  + np.log(self._prior_motile)
            log_sum_nm = float(np.sum(nm_probs)) + np.log(self._prior_nonmotile)

            deltas.append(log_sum_nm - log_sum_m)
            true_labels.append(obj_data[TRUE_LABEL])

        if not deltas:
            logger.warning(
                "select_threshold: no valid training objects found. "
                "Keeping delta=0.0 (standard Bayesian rule)."
            )
            return

        # --- search over candidate deltas ---
        best_accuracy  = -1.0
        best_precision = -1.0
        best_delta     = 0.0

        for candidate_delta in deltas:
            predictions = [
                NOTMOTILE if d > candidate_delta else MOTILE
                for d in deltas
            ]
            acc  = accuracy_score(true_labels, predictions)
            prec = precision_score(
                true_labels, predictions,
                pos_label=MOTILE, zero_division=0,
            )

            if acc > best_accuracy or (
                acc == best_accuracy and prec > best_precision
            ):
                best_accuracy  = acc
                best_precision = prec
                best_delta     = candidate_delta

        self._delta = best_delta

        logger.info(
            "BayesianGridModel.select_threshold: delta=%.4f "
            "(train accuracy=%.3f, precision=%.3f).",
            self._delta, best_accuracy, best_precision,
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        records: List[FeatureRecord],
    ) -> Dict[str, dict]:
        """
        Classify objects using the fitted MGDs, priors, and delta margin.

        Decision rule:
            predict NOTMOTILE  if  log_sum_nonmotile > log_sum_motile + delta
            predict MOTILE     otherwise

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        dict[str, dict]
            ``{obj_id: {MOTILE_LOG_PROBS, NOTMOTILE_LOG_PROBS,
                        TRUE_LABEL, PREDICTED_LABEL, COVERAGE_RATIO}}``

        Raises
        ------
        RuntimeError
            If fit() has not been called.
        """
        if all(p is None for row in self._motile_cells for p in row):
            raise RuntimeError(
                "BayesianGridModel.predict: model not fitted. "
                "Call fit() first."
            )

        log_prob_dict = self.compute_log_probs(records)
        result        = {}

        for obj_id, obj_data in log_prob_dict.items():
            m_probs  = obj_data[MOTILE_LOG_PROBS]
            nm_probs = obj_data[NOTMOTILE_LOG_PROBS]

            if not m_probs or not nm_probs:
                logger.warning(
                    "Object %s has no valid log-probabilities. "
                    "Defaulting to NOTMOTILE.",
                    obj_id,
                )
                cls = NOTMOTILE
            else:
                log_sum_m  = float(np.sum(m_probs))  + np.log(self._prior_motile)
                log_sum_nm = float(np.sum(nm_probs)) + np.log(self._prior_nonmotile)
                cls = NOTMOTILE if log_sum_nm > log_sum_m + self._delta else MOTILE

            result[obj_id] = {
                MOTILE_LOG_PROBS:    m_probs,
                NOTMOTILE_LOG_PROBS: nm_probs,
                TRUE_LABEL:          obj_data[TRUE_LABEL],
                PREDICTED_LABEL:     cls,
                COVERAGE_RATIO:      obj_data[COVERAGE_RATIO],
            }

        return result