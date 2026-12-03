"""
lstm_classifier.py — Keras LSTM motility classifier (ICMLA Fig 6).

    Input (max_seq_len, 2) -> Masking(0.0) -> LSTM(64) -> Dropout(0.1)
          -> Dense(16, ReLU) -> Dense(1, sigmoid) = P(motile | trajectory)

Training: Adam (lr 1e-3), binary cross-entropy, batch 16, <= 100 epochs,
EarlyStopping(val_loss, patience 15, restore best), ReduceLROnPlateau
(factor 0.5, patience 5, min 1e-6), best-by-val_loss checkpoint.

Common model interface (same as the grid / SVM wrappers):
    clf.fit(train_data, val_data)
    obj_ids, y_true, y_pred, scores = clf.predict_labels_scores(data)
`data` is a {object_id: record} dict from lstm_data_loader.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Optional

import numpy as np

from lstm_feature_extractor import SequenceStats, build_sequences, fit_sequence_stats


def build_movement_lstm(max_seq_len: int, lstm_units: int = 64,
                        dense_units: int = 16, dropout: float = 0.1):
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.Input(shape=(max_seq_len, 2), name="input"),
            layers.Masking(mask_value=0.0, name="masking"),
            layers.LSTM(lstm_units, return_sequences=False, name="lstm"),
            layers.Dropout(dropout, name="dropout"),
            layers.Dense(dense_units, activation="relu", name="dense_1"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="MovementLSTM",
    )


def set_seeds(seed: int) -> None:
    import random
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _periodic_checkpoint(ckpt_dir: str, every: int = 10):
    from tensorflow import keras

    class PeriodicCheckpoint(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if (epoch + 1) % every == 0:
                logs = logs or {}
                os.makedirs(ckpt_dir, exist_ok=True)
                name = (f"epoch_{epoch + 1:03d}_valloss{logs.get('val_loss', float('nan')):.4f}"
                        f"_valacc{logs.get('val_accuracy', float('nan')):.4f}.keras")
                self.model.save(os.path.join(ckpt_dir, name))

    return PeriodicCheckpoint()


class LSTMClassifier:
    """Owns its feature step (sequence stats) + the Keras model."""

    def __init__(self, config):
        self.config = config
        self.stats: Optional[SequenceStats] = None
        self.model = None
        self.history: Dict[str, list] = {}

    # ── Training ─────────────────────────────────────────────────────────────

    def fit(self, train_data: Dict[str, dict], val_data: Dict[str, dict],
            max_seq_len: int, out_dir: Optional[str] = None, seed: Optional[int] = None):
        """
        Fit normalization stats on train_data, build sequences, train.
        max_seq_len is passed in (ICMLA used the full-dataset maximum).
        If out_dir is given, best_model.keras / sequence_stats.json /
        training_history.pkl are written there.
        """
        from tensorflow import keras

        c = self.config
        if seed is not None:
            keras.backend.clear_session()
            set_seeds(seed)

        self.stats = fit_sequence_stats(train_data, c.normalization, max_seq_len)
        X_tr, y_tr, _, _ = build_sequences(train_data, self.stats)
        X_va, y_va, _, _ = build_sequences(val_data, self.stats)

        self.model = build_movement_lstm(max_seq_len, c.lstm_units, c.dense_units, c.dropout)
        self.model.compile(optimizer=keras.optimizers.Adam(learning_rate=c.learning_rate),
                           loss="binary_crossentropy", metrics=["accuracy"])

        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=c.early_stop_patience,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=c.reduce_lr_factor,
                                              patience=c.reduce_lr_patience, min_lr=c.min_lr,
                                              verbose=1),
        ]
        model_path = None
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            model_path = os.path.join(out_dir, "best_model.keras")
            callbacks.insert(0, keras.callbacks.ModelCheckpoint(
                model_path, monitor="val_loss", save_best_only=True, verbose=0))
            # loss/accuracy written every epoch -> readable while training / after a crash
            callbacks.append(keras.callbacks.CSVLogger(os.path.join(out_dir, "training_log.csv")))
            if c.save_epoch_checkpoints:
                callbacks.append(_periodic_checkpoint(os.path.join(out_dir, "epoch_checkpoints")))

        hist = self.model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                              epochs=c.num_epochs, batch_size=c.batch_size,
                              callbacks=callbacks, verbose=2)
        self.history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

        if out_dir:
            # ICMLA reloaded the best checkpoint before evaluating
            self.model = keras.models.load_model(model_path)
            self.stats.save(os.path.join(out_dir, "sequence_stats.json"))
            with open(os.path.join(out_dir, "training_history.pkl"), "wb") as f:
                pickle.dump(self.history, f)
        return self

    # ── Inference ────────────────────────────────────────────────────────────

    def predict_proba(self, data: Dict[str, dict]):
        X, y, obj_ids, file_ids = build_sequences(data, self.stats)
        prob = self.model.predict(X, verbose=0).flatten() if len(X) else np.array([])
        return obj_ids, file_ids, y.astype(int), prob

    def predict_labels_scores(self, data: Dict[str, dict]):
        """-> (obj_ids, y_true, y_pred, scores); scores = P(motile)."""
        obj_ids, _, y_true, prob = self.predict_proba(data)
        y_pred = (prob >= self.config.threshold).astype(int)
        return obj_ids, y_true, y_pred, prob

    # ── Persistence ──────────────────────────────────────────────────────────

    @classmethod
    def load(cls, config, run_dir: str) -> "LSTMClassifier":
        """Reload a trained run (best_model.keras + sequence_stats.json)."""
        from tensorflow import keras

        clf = cls(config)
        clf.model = keras.models.load_model(os.path.join(run_dir, "best_model.keras"))
        clf.stats = SequenceStats.load(os.path.join(run_dir, "sequence_stats.json"))
        hist_path = os.path.join(run_dir, "training_history.pkl")
        if os.path.exists(hist_path):
            with open(hist_path, "rb") as f:
                clf.history = pickle.load(f)
        return clf

    @staticmethod
    def is_complete(run_dir: str, predictions_file: str) -> bool:
        """True if a run/fold finished: model, stats, history and predictions saved."""
        return all(os.path.exists(os.path.join(run_dir, f)) for f in
                   ("best_model.keras", "sequence_stats.json", "training_history.pkl",
                    predictions_file))
