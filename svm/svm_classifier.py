"""
svm_classifier.py — SVM motility classifier.

Responsibilities
----------------
- Fit a StandardScaler on training features and apply it to test features.
- Train an SVM on scaled training features.
- Predict class labels and probability scores on scaled test features.

Explicit non-responsibilities
------------------------------
- Feature extraction from raw tracks  → features.py
- Evaluation metrics and protocols    → evaluation.py
- Hyperparameter search               → to be added later

Interface
---------
The classifier operates on feature matrices, not session dicts.
Call ``features.build_feature_matrix`` first to convert a session dict
into (X, y, obj_ids), then pass X and y here.

    classifier = SVMClassifier(config)
    classifier.train(X_train, y_train)
    y_pred, y_prob = classifier.predict(X_test)
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import ExperimentConfig
from constants import MOTILE

logger = logging.getLogger(__name__)


class SVMClassifier:
    """
    SVM motility classifier with integrated feature scaling.

    Scaling and classification are bundled in a single sklearn Pipeline.
    This guarantees that the scaler is always fit on training data only —
    calling ``train`` and ``predict`` in the wrong order raises a clear
    error rather than silently producing wrong results.

    Parameters
    ----------
    config : ExperimentConfig
        Supplies ``kernel``, ``C``, and ``gamma``.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("svm",    SVC(
                kernel      = config.kernel,
                C           = config.C,
                gamma       = config.gamma,
                probability = True,   # needed for predict_proba / PR-AUC
                random_state= config.random_seed,
            )),
        ])
        self._is_trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Fit the scaler and SVM on training data.

        Parameters
        ----------
        X_train : np.ndarray of shape (n_train, n_features)
        y_train : np.ndarray of shape (n_train,)
            Integer labels — MOTILE (1) or NOTMOTILE (0).
        """
        if X_train.shape[0] == 0:
            raise ValueError("Training set is empty — cannot fit the classifier.")

        logger.info(
            "Training SVM (kernel=%s, C=%s, gamma=%s) on %d objects, %d features.",
            self.config.kernel, self.config.C, self.config.gamma,
            X_train.shape[0], X_train.shape[1],
        )

        self._pipeline.fit(X_train, y_train)
        self._is_trained = True

        n_motile    = int(np.sum(y_train == MOTILE))
        n_nonmotile = int(np.sum(y_train != MOTILE))
        logger.info(
            "Training complete — %d motile, %d non-motile.",
            n_motile, n_nonmotile,
        )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        X: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict class labels and motile-class probability scores.

        Parameters
        ----------
        X : np.ndarray of shape (n_objects, n_features)
            Raw (unscaled) feature matrix. Scaling is applied internally
            using the scaler fit during ``train``.

        Returns
        -------
        y_pred : np.ndarray of shape (n_objects,)
            Predicted integer labels (MOTILE=1, NOTMOTILE=0).
        y_prob : np.ndarray of shape (n_objects,)
            Probability of the MOTILE class for each object.
            Used for PR-AUC and threshold-free evaluation.

        Raises
        ------
        RuntimeError
            If called before ``train``.
        """
        if not self._is_trained:
            raise RuntimeError(
                "SVMClassifier.predict called before train. "
                "Call train(X_train, y_train) first."
            )

        if X.shape[0] == 0:
            logger.warning("predict called with empty feature matrix.")
            return np.array([], dtype=int), np.array([], dtype=float)

        y_pred      = self._pipeline.predict(X)
        proba_matrix = self._pipeline.predict_proba(X)

        # predict_proba returns one column per class in sorted order.
        # Retrieve the column corresponding to the MOTILE class.
        classes  = list(self._pipeline.named_steps["svm"].classes_)
        motile_col = classes.index(MOTILE)
        y_prob   = proba_matrix[:, motile_col]

        logger.info(
            "Predicted %d objects — %d motile, %d non-motile.",
            len(y_pred),
            int(np.sum(y_pred == MOTILE)),
            int(np.sum(y_pred != MOTILE)),
        )

        return y_pred, y_prob