"""
outlier_grid_model.py — OutlierGridModel.

One-class outlier detector: each grid cell is modelled using only
non-motile training vectors.  At inference, an object is classified as
motile if any sliding window of W consecutive log-probabilities all fall
below a threshold T.

T and W are selected jointly on training data via select_threshold().

Usage
-----
    model = OutlierGridModel(config)
    model.fit(train_records)
    model.select_threshold(train_records)
    predictions = model.predict(test_records)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    roc_curve,
)

from config import ExperimentConfig
from constants import (
    COVERAGE_RATIO,
    LOG_PROBS,
    MOTILE,
    NOTMOTILE,
    PREDICTED_LABEL,
    TRUE_LABEL,
)
from feature_extraction import FeatureRecord
from grid_model import GridModel

logger = logging.getLogger(__name__)


class OutlierGridModel(GridModel):
    """
    Grid-based one-class outlier detector.

    Fits one MGD per cell using non-motile training vectors only.
    An object is classified as MOTILE if any window of W consecutive
    log-probabilities are ALL below threshold T.

    Attributes (set after fit / select_threshold)
    ---------------------------------------------
    _cell_params    : 2-D list of cell dicts (or None for empty cells).
    _threshold      : float   Optimal log-probability threshold.
    _window_size    : int     Optimal sliding window width.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config)
        self._cell_params: List[List[Optional[Dict]]] = [
            [None] * self.grid_cols for _ in range(self.grid_rows)
        ]
        self._threshold:   Optional[float] = None
        self._window_size: Optional[int]   = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, train_records: List[FeatureRecord]) -> None:
        """
        Fit per-cell MGDs using non-motile training vectors only.

        Parameters
        ----------
        train_records : list[FeatureRecord]
            All training records (motile + non-motile).
            Motile records are silently ignored during fitting.
        """
        nonmotile_records = [r for r in train_records if r.label == NOTMOTILE]

        if not nonmotile_records:
            raise ValueError(
                "OutlierGridModel.fit: no non-motile records found in "
                "train_records. Cannot fit the model."
            )

        grid = self._group_by_cell(nonmotile_records)

        n_fitted = 0
        n_empty  = 0
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                params = self.fit_cell_mgd(
                    grid[row][col],
                    cell_id=(row, col),
                )
                self._cell_params[row][col] = params
                if params is not None:
                    n_fitted += 1
                else:
                    n_empty += 1

        logger.info(
            "OutlierGridModel.fit: %d/%d cells fitted, %d empty.",
            n_fitted, self.grid_rows * self.grid_cols, n_empty,
        )

    # ------------------------------------------------------------------
    # Log-probability computation
    # ------------------------------------------------------------------

    def compute_log_probs(
        self,
        records: List[FeatureRecord],
    ) -> Dict[str, dict]:
        """
        Compute per-step log-probability sequences for all objects.

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        dict[str, dict]
            ``{obj_id: {LOG_PROBS: [...], TRUE_LABEL: int,
                        COVERAGE_RATIO: float}}``
        """
        by_obj = self._group_by_obj(records)
        result = {}

        for obj_id, steps in by_obj.items():
            log_probs, coverage = self._compute_log_prob_sequence(
                obj_id, steps, self._cell_params,
            )
            result[obj_id] = {
                LOG_PROBS:      log_probs,
                TRUE_LABEL:     steps[0].label,
                COVERAGE_RATIO: coverage,
            }

        return result

    # ------------------------------------------------------------------
    # Threshold selection
    # ------------------------------------------------------------------

    def select_threshold(self, train_records: List[FeatureRecord]) -> None:
        """
        Select the optimal log-probability threshold and window size on
        training data.

        Strategy
        --------
        1. Compute log-probability sequences for all training objects.
        2. Collect all individual log-prob values with their object-level
           true labels — used to generate candidate thresholds via
           sklearn's roc_curve.
        3. Filter candidates to those where TPR improves or FPR decreases
           (rounded to 2 d.p.) — removes redundant thresholds.
        4. For each (threshold, window) pair, apply sliding-window
           classification and compute accuracy and precision.
        5. Select the pair that maximises accuracy; precision is the
           tiebreaker.

        Sets ``self._threshold`` and ``self._window_size``.

        Parameters
        ----------
        train_records : list[FeatureRecord]

        Raises
        ------
        RuntimeError
            If fit() has not been called yet.
        ValueError
            If no valid log-probability values could be computed.
        """
        if all(p is None for row in self._cell_params for p in row):
            raise RuntimeError(
                "OutlierGridModel.select_threshold: model has not been "
                "fitted. Call fit() first."
            )

        log_prob_dict = self.compute_log_probs(train_records)

        # --- collect (log_prob_value, object_true_label) pairs ---
        all_values: List[float] = []
        all_labels: List[int]   = []
        for obj_data in log_prob_dict.values():
            label = obj_data[TRUE_LABEL]
            for lp in obj_data[LOG_PROBS]:
                all_values.append(lp)
                all_labels.append(label)

        if not all_values:
            raise ValueError(
                "select_threshold: no valid log-probability values found "
                "in training data. Check that fit() produced non-empty cells."
            )

        # --- candidate thresholds from ROC curve ---
        fpr, tpr, roc_thresholds = roc_curve(
            np.array(all_labels),
            np.array(all_values),
        )
        candidate_thresholds = [
            roc_thresholds[i]
            for i in range(1, len(roc_thresholds))
            if (round(tpr[i], 2) > round(tpr[i - 1], 2)
                or round(fpr[i], 2) < round(fpr[i - 1], 2))
        ]

        if not candidate_thresholds:
            candidate_thresholds = list(roc_thresholds)
            logger.warning(
                "select_threshold: ROC filtering removed all thresholds. "
                "Using all %d raw thresholds.", len(candidate_thresholds),
            )

        logger.info(
            "select_threshold: %d candidate thresholds × %d window sizes.",
            len(candidate_thresholds), len(self.config.window_sizes),
        )

        # --- grid search over (threshold, window) ---
        best_accuracy  = -1.0
        best_precision = -1.0
        best_threshold = candidate_thresholds[0]
        best_window    = self.config.window_sizes[0]

        for window in self.config.window_sizes:
            for threshold in candidate_thresholds:
                true_labels:  List[int] = []
                predictions:  List[int] = []

                for obj_id, obj_data in log_prob_dict.items():
                    log_seq = obj_data[LOG_PROBS]
                    cls     = NOTMOTILE

                    for i in range(len(log_seq) - window + 1):
                        if all(lp <= threshold for lp in log_seq[i: i + window]):
                            cls = MOTILE
                            break

                    predictions.append(cls)
                    true_labels.append(obj_data[TRUE_LABEL])

                acc  = accuracy_score(true_labels, predictions)
                prec = precision_score(
                    true_labels, predictions,
                    pos_label=MOTILE, zero_division=0,
                )

                # Primary criterion: accuracy; tiebreaker: precision
                if acc > best_accuracy or (
                    acc == best_accuracy and prec > best_precision
                ):
                    best_accuracy  = acc
                    best_precision = prec
                    best_threshold = threshold
                    best_window    = window

        self._threshold   = best_threshold
        self._window_size = best_window

        logger.info(
            "select_threshold: optimal threshold=%.4f, window=%d "
            "(train accuracy=%.3f, precision=%.3f).",
            self._threshold, self._window_size, best_accuracy, best_precision,
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        records: List[FeatureRecord],
    ) -> Dict[str, dict]:
        """
        Classify objects using the fitted MGDs and selected threshold.

        Parameters
        ----------
        records : list[FeatureRecord]

        Returns
        -------
        dict[str, dict]
            ``{obj_id: {LOG_PROBS, TRUE_LABEL, PREDICTED_LABEL,
                        COVERAGE_RATIO}}``

        Raises
        ------
        RuntimeError
            If fit() or select_threshold() has not been called.
        """
        if self._threshold is None or self._window_size is None:
            raise RuntimeError(
                "OutlierGridModel.predict: threshold not set. "
                "Call select_threshold() after fit()."
            )

        log_prob_dict = self.compute_log_probs(records)
        result        = {}

        for obj_id, obj_data in log_prob_dict.items():
            log_seq = obj_data[LOG_PROBS]
            cls     = NOTMOTILE

            for i in range(len(log_seq) - self._window_size + 1):
                if all(lp <= self._threshold
                       for lp in log_seq[i: i + self._window_size]):
                    cls = MOTILE
                    break

            result[obj_id] = {
                LOG_PROBS:       log_seq,
                TRUE_LABEL:      obj_data[TRUE_LABEL],
                PREDICTED_LABEL: cls,
                COVERAGE_RATIO:  obj_data[COVERAGE_RATIO],
            }

        return result