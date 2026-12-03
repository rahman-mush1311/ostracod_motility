"""
features.py — Trajectory feature extraction for the SVM motility classifier.

Responsibilities
----------------
- Compute the 23-dimensional summary feature vector from a single track.
- Build a (X, y, obj_ids) feature matrix from a session dict.

Explicit non-responsibilities
------------------------------
- Trajectory quality filtering  → trajectory_qa.py
- Normalisation / scaling       → svm_classifier.py
- Any model or training logic   → svm_classifier.py

Feature vector layout  (FEATURE_NAMES mirrors index order)
-----------------------------------------------------------
Index  Name               Category
-----  -----------------  ----------------
0      mean_dx            Displacement
1      mean_dy            Displacement
2      std_dx             Displacement
3      std_dy             Displacement
4      mean_speed         Speed
5      std_speed          Speed
6      max_speed          Speed
7      total_distance     Path geometry
8      net_displacement   Path geometry
9      tortuosity         Path geometry
10     mean_heading_cos   Heading
11     mean_heading_sin   Heading
12     mean_abs_turn      Turning
13     std_abs_turn       Turning
14     max_abs_turn       Turning
15     mean_turn_cos      Turning
16     mean_turn_sin      Turning
17     mean_ax            Acceleration
18     mean_ay            Acceleration
19     std_ax             Acceleration
20     std_ay             Acceleration
21     mean_accel_mag     Accel. magnitude
22     std_accel_mag      Accel. magnitude

Notes
-----
- Displacements are normalised by frame gap: dx = (x2-x1) / (t2-t1).
- Accelerations are normalised by frame gap: ax = (dx_i - dx_{i-1}) / dt,
  matching the paper definition.
- Heading angle  θ = atan2(dy, dx)  ∈ (-π, π].
- Turning angle  φ = θ_i - θ_{i-1}, wrapped to (-π, π].
- Heading and turning are stored as (cos, sin) means to handle circularity
  correctly.
- Speed is the Euclidean magnitude of each displacement vector (px/frame).
- Total distance sums Euclidean step lengths (not normalised by frame gap),
  consistent with the original implementation and paper.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from constants import TRACKING_DATA, TRUE_LABEL

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature metadata
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    "mean_dx",           # 0
    "mean_dy",           # 1
    "std_dx",            # 2
    "std_dy",            # 3
    "mean_speed",        # 4
    "std_speed",         # 5
    "max_speed",         # 6
    "total_distance",    # 7
    "net_displacement",  # 8
    "tortuosity",        # 9
    "mean_heading_cos",  # 10
    "mean_heading_sin",  # 11
    "mean_abs_turn",     # 12
    "std_abs_turn",      # 13
    "max_abs_turn",      # 14
    "mean_turn_cos",     # 15
    "mean_turn_sin",     # 16
    "mean_ax",           # 17
    "mean_ay",           # 18
    "std_ax",            # 19
    "std_ay",            # 20
    "mean_accel_mag",    # 21
    "std_accel_mag",     # 22
]

N_FEATURES: int = len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _displacement_sequence(
    track: List[Tuple[int, int, int]],
) -> Tuple[np.ndarray, List[int]]:
    """
    Compute per-frame displacement vectors for consecutive track observations.

    Parameters
    ----------
    track : list of (x, y, frame), sorted ascending by frame.

    Returns
    -------
    displacements : np.ndarray of shape (n_steps, 2)
        Each row is (dx/dt, dy/dt).
    dts : list of int
        Frame gap for each valid step, same length as displacements.
        Returned alongside displacements so acceleration can use the
        correct dt per step without re-scanning the track.

    Steps with dt <= 0 are skipped and logged at DEBUG level.
    """
    steps: List[Tuple[float, float]] = []
    dts:   List[int]                 = []

    for i in range(len(track) - 1):
        dt = track[i + 1][2] - track[i][2]
        if dt <= 0:
            logger.debug(
                "Skipping step %d→%d: dt=%d.",
                track[i][2], track[i + 1][2], dt,
            )
            continue
        dx = (track[i + 1][0] - track[i][0]) / dt
        dy = (track[i + 1][1] - track[i][1]) / dt
        steps.append((dx, dy))
        dts.append(dt)

    return np.array(steps, dtype=float), dts


def _acceleration_sequence(
    displacements: np.ndarray,
    dts: List[int],
) -> np.ndarray:
    """
    Compute per-frame acceleration vectors from the displacement sequence.

    Acceleration at step i:
        a_i = (displacement_i - displacement_{i-1}) / dt_i

    This matches the paper definition and correctly handles non-unit frame
    gaps. For fully consecutive tracks (all dt=1) this is numerically
    identical to the simple difference.

    Parameters
    ----------
    displacements : np.ndarray of shape (n_steps, 2)
    dts : list of int, same length as displacements.

    Returns
    -------
    np.ndarray of shape (n_steps - 1, 2)
    """
    accels: List[Tuple[float, float]] = []
    for i in range(len(displacements) - 1):
        dt = dts[i + 1]
        ax = (displacements[i + 1, 0] - displacements[i, 0]) / dt
        ay = (displacements[i + 1, 1] - displacements[i, 1]) / dt
        accels.append((ax, ay))
    return np.array(accels, dtype=float)


def _heading_angles(displacements: np.ndarray) -> np.ndarray:
    """
    Compute heading angle θ = atan2(dy, dx) for each displacement step.

    Parameters
    ----------
    displacements : np.ndarray of shape (n_steps, 2)

    Returns
    -------
    np.ndarray of shape (n_steps,), values in (-π, π].
    """
    return np.arctan2(displacements[:, 1], displacements[:, 0])


def _turning_angles(headings: np.ndarray) -> np.ndarray:
    """
    Compute turning angle φ_i = θ_i - θ_{i-1}, wrapped to (-π, π].

    Parameters
    ----------
    headings : np.ndarray of shape (n_steps,)

    Returns
    -------
    np.ndarray of shape (n_steps - 1,)
    """
    raw_diff = np.diff(headings)
    return np.arctan2(np.sin(raw_diff), np.cos(raw_diff))


def _total_distance(track: List[Tuple[int, int, int]]) -> float:
    """
    Sum of Euclidean distances between consecutive track positions.

    Note: uses raw pixel differences (not normalised by frame gap),
    consistent with the original implementation and paper.

    Parameters
    ----------
    track : list of (x, y, frame)

    Returns
    -------
    float
    """
    total = 0.0
    for i in range(len(track) - 1):
        dx = track[i + 1][0] - track[i][0]
        dy = track[i + 1][1] - track[i][1]
        total += math.sqrt(dx * dx + dy * dy)
    return total


# ---------------------------------------------------------------------------
# Per-trajectory feature extraction
# ---------------------------------------------------------------------------

def extract_trajectory_features(
    track: List[Tuple[int, int, int]],
) -> Optional[np.ndarray]:
    """
    Extract the 23-dimensional summary feature vector from one trajectory.

    Parameters
    ----------
    track : list of (x, y, frame) tuples, sorted ascending by frame.
        Must produce at least 2 valid displacement steps. Tracks with
        exactly 2 steps have turning features set to 0 (need at least 2
        headings to compute a difference) but are otherwise valid.

    Returns
    -------
    np.ndarray of shape (N_FEATURES,), or None if:
        - fewer than 2 valid displacement steps can be computed, or
        - the resulting feature vector contains NaN or Inf.
    """
    displacements, dts = _displacement_sequence(track)

    if len(displacements) < 2:
        logger.debug(
            "Track too short for feature extraction: only %d displacement step(s).",
            len(displacements),
        )
        return None

    # ------------------------------------------------------------------
    # Displacement statistics
    # ------------------------------------------------------------------
    mean_dx = float(np.mean(displacements[:, 0]))
    mean_dy = float(np.mean(displacements[:, 1]))
    std_dx  = float(np.std(displacements[:, 0]))
    std_dy  = float(np.std(displacements[:, 1]))

    # ------------------------------------------------------------------
    # Speed  (Euclidean magnitude of each displacement vector, px/frame)
    # ------------------------------------------------------------------
    speeds     = np.linalg.norm(displacements, axis=1)
    mean_speed = float(np.mean(speeds))
    std_speed  = float(np.std(speeds))
    max_speed  = float(np.max(speeds))

    # ------------------------------------------------------------------
    # Path geometry
    # ------------------------------------------------------------------
    path_length = _total_distance(track)
    net_disp    = math.sqrt(
        (track[-1][0] - track[0][0]) ** 2 +
        (track[-1][1] - track[0][1]) ** 2
    )
    tortuosity = path_length / net_disp if net_disp > 0 else 0.0

    # ------------------------------------------------------------------
    # Heading angles  (cos/sin means handle circular statistics correctly)
    # ------------------------------------------------------------------
    headings         = _heading_angles(displacements)
    mean_heading_cos = float(np.mean(np.cos(headings)))
    mean_heading_sin = float(np.mean(np.sin(headings)))

    # ------------------------------------------------------------------
    # Turning angles  (need >= 2 headings, i.e. >= 3 displacement steps)
    # ------------------------------------------------------------------
    if len(headings) > 1:
        turns         = _turning_angles(headings)
        abs_turns     = np.abs(turns)
        mean_abs_turn = float(np.mean(abs_turns))
        std_abs_turn  = float(np.std(abs_turns))
        max_abs_turn  = float(np.max(abs_turns))
        mean_turn_cos = float(np.mean(np.cos(turns)))
        mean_turn_sin = float(np.mean(np.sin(turns)))
    else:
        mean_abs_turn = std_abs_turn = max_abs_turn = 0.0
        mean_turn_cos = mean_turn_sin = 0.0

    # ------------------------------------------------------------------
    # Acceleration  (paper definition: delta_displacement / dt)
    # ------------------------------------------------------------------
    accels         = _acceleration_sequence(displacements, dts)
    mean_ax        = float(np.mean(accels[:, 0]))
    mean_ay        = float(np.mean(accels[:, 1]))
    std_ax         = float(np.std(accels[:, 0]))
    std_ay         = float(np.std(accels[:, 1]))
    accel_mags     = np.linalg.norm(accels, axis=1)
    mean_accel_mag = float(np.mean(accel_mags))
    std_accel_mag  = float(np.std(accel_mags))

    # ------------------------------------------------------------------
    # Assemble feature vector  (order must match FEATURE_NAMES)
    # ------------------------------------------------------------------
    features = np.array([
        mean_dx, mean_dy, std_dx, std_dy,            # 0–3   displacement
        mean_speed, std_speed, max_speed,             # 4–6   speed
        path_length, net_disp, tortuosity,            # 7–9   path geometry
        mean_heading_cos, mean_heading_sin,           # 10–11 heading
        mean_abs_turn, std_abs_turn, max_abs_turn,    # 12–14 turning
        mean_turn_cos, mean_turn_sin,                 # 15–16 turning (circular)
        mean_ax, mean_ay, std_ax, std_ay,             # 17–20 acceleration
        mean_accel_mag, std_accel_mag,                # 21–22 accel. magnitude
    ], dtype=float)

    if np.any(np.isnan(features)) or np.any(np.isinf(features)):
        logger.warning(
            "Feature vector contains NaN or Inf — skipping track. "
            "Track length: %d, displacement steps: %d.",
            len(track), len(displacements),
        )
        return None

    return features


# ---------------------------------------------------------------------------
# Session-level feature matrix
# ---------------------------------------------------------------------------

def build_feature_matrix(
    session: Dict[str, dict],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Extract features from all objects in a session dict.

    Objects whose feature extraction fails (returns None) are logged and
    skipped. The returned arrays are always aligned:
    ``X[i]`` corresponds to ``y[i]`` and ``obj_ids[i]``.

    Parameters
    ----------
    session : dict
        ``{global_obj_id: {TRACKING_DATA: [...], TRUE_LABEL: int, ...}}``
        as returned by ``DataLoader.load_session`` and filtered by
        ``trajectory_qa.run_qa``.

    Returns
    -------
    X : np.ndarray of shape (n_valid, N_FEATURES)
        Feature matrix.
    y : np.ndarray of shape (n_valid,)
        Integer class labels (MOTILE=1, NOTMOTILE=0).
    obj_ids : list of str
        Global object IDs corresponding to each row of X.
    """
    X_rows:  List[np.ndarray] = []
    y_vals:  List[int]        = []
    obj_ids: List[str]        = []

    for obj_id, obj_data in session.items():
        track = obj_data[TRACKING_DATA]
        label = obj_data[TRUE_LABEL]

        features = extract_trajectory_features(track)

        if features is None:
            logger.warning(
                "Skipping object %r: feature extraction returned None.", obj_id,
            )
            continue

        X_rows.append(features)
        y_vals.append(label)
        obj_ids.append(obj_id)

    if not X_rows:
        logger.error("No valid features extracted from session.")
        return np.empty((0, N_FEATURES)), np.empty((0,), dtype=int), []

    return np.array(X_rows), np.array(y_vals, dtype=int), obj_ids