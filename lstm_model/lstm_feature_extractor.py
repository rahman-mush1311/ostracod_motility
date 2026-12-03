"""
lstm_feature_extractor.py — Trajectories -> padded displacement sequences.

    (x, y, frame) track
        -> per-step displacement  dx = Δx/Δframe, dy = Δy/Δframe
        -> sklearn StandardScaler fit on TRAINING steps only (z-score; or mean-only)
        -> zero-pad (or truncate) to max_seq_len
        -> X : (N, max_seq_len, 2) float32, ready for Keras Masking(0.0)

Displacement + padding follow the ICMLA code (old `_prepare_single_sequence`).
Normalization uses sklearn StandardScaler (decided 2026-12-02). The ICMLA runs
subtracted the mean only; that is normalization="demean" =
StandardScaler(with_std=False).
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from constants import TRACKING_DATA, TRUE_LABEL
from lstm_data_loader import FILE_ID


# ─────────────────────────────────────────────────────────────────────────────
# Displacements
# ─────────────────────────────────────────────────────────────────────────────

def compute_displacements(track: list) -> List[Tuple[float, float]]:
    """Per-step (dx, dy) divided by the frame gap. Length = len(track) - 1."""
    out = []
    for (x0, y0, f0), (x1, y1, f1) in zip(track[:-1], track[1:]):
        df = f1 - f0
        if df > 0:
            out.append(((x1 - x0) / df, (y1 - y0) / df))
    return out


def find_max_seq_len(data: Dict[str, dict]) -> int:
    """Longest displacement sequence (len(track) - 1) over the given records.
    ICMLA computed this over the full dataset before splitting."""
    return max(len(r[TRACKING_DATA]) - 1 for r in data.values())


# ─────────────────────────────────────────────────────────────────────────────
# Normalization — sklearn StandardScaler, fit on training steps only
# ─────────────────────────────────────────────────────────────────────────────

# normalization name -> StandardScaler(with_mean, with_std)
NORMALIZATION_OPTIONS = {
    "standard_scaler": (True, True),    # z-score: (x - mean) / std   (default)
    "demean":          (True, False),   # x - mean only (what the ICMLA runs used)
}
VALID_NORMALIZATION = tuple(NORMALIZATION_OPTIONS)


@dataclass
class SequenceStats:
    """Fitted StandardScaler + fixed sequence length."""
    normalization: str
    scaler: StandardScaler
    max_seq_len: int

    def save(self, path: str) -> None:
        """path = .../sequence_stats.json; the scaler goes next to it as scaler.pkl."""
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "scaler.pkl"), "wb") as f:
            pickle.dump(self.scaler, f)
        info = {"normalization": self.normalization, "max_seq_len": self.max_seq_len,
                "mean_dx_dy": None if self.scaler.mean_ is None else self.scaler.mean_.tolist(),
                "std_dx_dy": None if self.scaler.scale_ is None else self.scaler.scale_.tolist()}
        with open(path, "w") as f:
            json.dump(info, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SequenceStats":
        with open(path) as f:
            info = json.load(f)
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        return cls(info["normalization"], scaler, int(info["max_seq_len"]))


def fit_sequence_stats(train_data: Dict[str, dict], normalization: str,
                       max_seq_len: int) -> SequenceStats:
    """Fit StandardScaler on every (dx, dy) step of every TRAINING trajectory."""
    if normalization not in NORMALIZATION_OPTIONS:
        raise ValueError(f"normalization must be one of {VALID_NORMALIZATION}")
    with_mean, with_std = NORMALIZATION_OPTIONS[normalization]
    steps = np.array([d for r in train_data.values()
                      for d in compute_displacements(r[TRACKING_DATA])], dtype=float)
    scaler = StandardScaler(with_mean=with_mean, with_std=with_std).fit(steps)
    return SequenceStats(normalization, scaler, int(max_seq_len))


# ─────────────────────────────────────────────────────────────────────────────
# Sequences
# ─────────────────────────────────────────────────────────────────────────────

def build_sequences(data: Dict[str, dict], stats: SequenceStats):
    """
    Returns
    -------
    X        : (N, max_seq_len, 2) float32   zero-padded / truncated
    y        : (N,) float32                 0 = non-motile, 1 = motile
    obj_ids  : list[str]
    file_ids : list[str]
    """
    n = len(data)
    X = np.zeros((n, stats.max_seq_len, 2), dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    obj_ids, file_ids = [], []
    for i, (oid, rec) in enumerate(data.items()):
        disp = np.asarray(compute_displacements(rec[TRACKING_DATA]), dtype=float)
        if len(disp):
            seq = stats.scaler.transform(disp)[: stats.max_seq_len]
            X[i, : len(seq)] = seq
        y[i] = rec[TRUE_LABEL]
        obj_ids.append(oid)
        file_ids.append(rec.get(FILE_ID, ""))
    return X, y, obj_ids, file_ids
