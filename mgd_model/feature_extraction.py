"""
feature_extraction.py — Feature computation and per-session normalisation.

Responsibilities
----------------
- Compute displacement (2D) or extended (6D) feature vectors from tracks.
- Build FeatureRecord lists from a labeled observation dict.
- Fit a per-session Z-score scaler on training records.
- Apply a fitted scaler to any set of records (train or test).
- Provide a terminal utility to inspect scaler statistics.

Explicit non-responsibilities
------------------------------
- Grid cell assignment       → grid_model.py
- Model fitting / inference  → grid_model.py, models.py
- File I/O / serialisation   → pipeline.py (use joblib.dump on the scaler)

Feature types
-------------
DISPLACEMENT (2D)
    [dx, dy]
    One vector per consecutive observation pair.
    dx = (x_{i+1} - x_i) / (frame_{i+1} - frame_i)
    dy = (y_{i+1} - y_i) / (frame_{i+1} - frame_i)
    Yields N-1 vectors for a track of N observations.

EXTENDED (6D)
    [dx, dy, heading, turning, ax, ay]
    The first displacement step is dropped because turning angle and
    acceleration require a previous step to be defined.
    Yields N-2 vectors for a track of N observations.
    start_x, start_y come from the second observation (index 1).

    heading  : atan2(dy, dx)  in radians, range (-π, π]
    turning  : heading_i - heading_{i-1}, wrapped to (-π, π]
    ax       : (dx_i - dx_{i-1}) / dt_i
    ay       : (dy_i - dy_{i-1}) / dt_i
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler

from constants import DISPLACEMENT, EXTENDED, TRACKING_DATA, TRUE_LABEL

logger = logging.getLogger(__name__)

# Human-readable names per feature dimension — used in describe_scaler.
_FEATURE_NAMES: Dict[str, List[str]] = {
    DISPLACEMENT: ["dx",      "dy"],
    EXTENDED:     ["dx",      "dy", "heading", "turning", "ax", "ay"],
}


# ---------------------------------------------------------------------------
# FeatureRecord
# ---------------------------------------------------------------------------

@dataclass
class FeatureRecord:
    """
    One displacement step for one object.

    Attributes
    ----------
    obj_id : str
        Global object identifier inherited from the session dict.
    feature_vector : np.ndarray
        2D (displacement) or 6D (extended) feature vector.
        Raw (un-normalised) when produced by ``build_feature_records``.
        Normalised when returned by ``apply_scaler``.
    start_x : int
        X pixel coordinate at the start of this step.
        Used by the grid model to assign the step to a grid cell.
    start_y : int
        Y pixel coordinate at the start of this step.
    label : int
        MOTILE or NOTMOTILE — inherited from the object's true label.
    """
    obj_id:         str
    feature_vector: np.ndarray
    start_x:        int
    start_y:        int
    label:          int


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _wrap_angle(angle: float) -> float:
    """
    Wrap an angle in radians to the interval (-π, π].

    Parameters
    ----------
    angle : float
        Angle in radians (unwrapped).

    Returns
    -------
    float
        Equivalent angle in (-π, π].
    """
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _compute_displacement_steps(
    track: List[Tuple[int, int, int]],
) -> List[Tuple[float, float, int, int, int]]:
    """
    Compute all valid displacement steps for a track.

    Each step is (dx, dy, start_x, start_y, dt) where dx and dy are
    normalised by the frame difference.  dt is kept so callers can
    compute physically correct acceleration (change in velocity / dt).
    Steps with dt <= 0 are skipped
    (duplicate or reversed frames — should be rare after parsing).

    Parameters
    ----------
    track : list of (x, y, frame) tuples, sorted ascending by frame.

    Returns
    -------
    list of (dx, dy, start_x, start_y, dt) tuples.
    """
    steps = []
    for i in range(len(track) - 1):
        dt = track[i + 1][2] - track[i][2]
        if dt <= 0:
            logger.debug(
                "_compute_displacement_steps: skipping step %d→%d (dt=%d).",
                track[i][2], track[i + 1][2], dt,
            )
            continue
        dx = (track[i + 1][0] - track[i][0]) / dt
        dy = (track[i + 1][1] - track[i][1]) / dt
        start_x = track[i][0]
        start_y = track[i][1]
        steps.append((dx, dy, start_x, start_y, dt))
    return steps


# ---------------------------------------------------------------------------
# Feature extractors
# ---------------------------------------------------------------------------

def extract_displacement_features(
    obj_id: str,
    track: List[Tuple[int, int, int]],
    label: int,
) -> List[FeatureRecord]:
    """
    Extract 2D displacement feature records from a track.

    Produces one FeatureRecord per valid consecutive observation pair.
    Tracks shorter than 2 observations produce an empty list.

    Parameters
    ----------
    obj_id : str
    track  : list of (x, y, frame), sorted by frame.
    label  : int  MOTILE or NOTMOTILE

    Returns
    -------
    list[FeatureRecord]
        One record per step.  ``feature_vector`` is shape (2,).
    """
    steps = _compute_displacement_steps(track)
    records = []
    for dx, dy, start_x, start_y, _ in steps:
        records.append(FeatureRecord(
            obj_id         = obj_id,
            feature_vector = np.array([dx, dy], dtype=np.float64),
            start_x        = start_x,
            start_y        = start_y,
            label          = label,
        ))
    return records


def extract_extended_features(
    obj_id: str,
    track: List[Tuple[int, int, int]],
    label: int,
) -> List[FeatureRecord]:
    """
    Extract 6D extended feature records from a track.

    The first displacement step is dropped because turning angle and
    acceleration are undefined without a preceding step.  Tracks shorter
    than 3 observations produce an empty list (fewer than 2 steps after
    dropping the first).

    Feature vector: [dx, dy, heading, turning, ax, ay]

    start_x, start_y come from the second observation (index 1) for the
    first extended record, and advance normally from there.

    Parameters
    ----------
    obj_id : str
    track  : list of (x, y, frame), sorted by frame.
    label  : int  MOTILE or NOTMOTILE

    Returns
    -------
    list[FeatureRecord]
        One record per step (starting from step index 1).
        ``feature_vector`` is shape (6,).
    """
    steps = _compute_displacement_steps(track)

    # Need at least 2 steps: step 0 provides context, step 1 is first record
    if len(steps) < 2:
        return []

    records = []
    for i in range(1, len(steps)):
        dx_prev, dy_prev, _,       _,       _        = steps[i - 1]
        dx_curr, dy_curr, start_x, start_y, dt_curr  = steps[i]

        heading_prev = np.arctan2(dy_prev, dx_prev)
        heading_curr = np.arctan2(dy_curr, dx_curr)
        turning      = _wrap_angle(heading_curr - heading_prev)
        ax           = (dx_curr - dx_prev) / dt_curr
        ay           = (dy_curr - dy_prev) / dt_curr

        records.append(FeatureRecord(
            obj_id         = obj_id,
            feature_vector = np.array(
                [dx_curr, dy_curr, heading_curr, turning, ax, ay],
                dtype=np.float64,
            ),
            start_x        = start_x,
            start_y        = start_y,
            label          = label,
        ))
    return records


# ---------------------------------------------------------------------------
# Build from session dict
# ---------------------------------------------------------------------------

def build_feature_records(
    labeled_obs: Dict[str, dict],
    feature_type: str,
) -> List[FeatureRecord]:
    """
    Build a flat list of FeatureRecords from a labeled observation dict.

    Typically called separately on the train dict and test dict that come
    out of ``DataLoader.split_train_test``.  The scaler is then fit on the
    train records and applied to both.

    Parameters
    ----------
    labeled_obs : dict
        Session dict — any subset (full session, train split, test split).
        Each value must have ``TRACKING_DATA`` and ``TRUE_LABEL`` keys.
    feature_type : str
        ``DISPLACEMENT`` or ``EXTENDED``.

    Returns
    -------
    list[FeatureRecord]
        Flat list — all steps from all objects concatenated.
        Order: sorted by obj_id, then chronological within each object.

    Raises
    ------
    ValueError
        If ``feature_type`` is not recognised.
    """
    if feature_type not in (DISPLACEMENT, EXTENDED):
        raise ValueError(
            f"Unknown feature_type {feature_type!r}. "
            f"Expected {DISPLACEMENT!r} or {EXTENDED!r}."
        )

    extractor = (
        extract_displacement_features
        if feature_type == DISPLACEMENT
        else extract_extended_features
    )

    all_records: List[FeatureRecord] = []
    n_empty = 0

    for obj_id in sorted(labeled_obs):
        obj_data = labeled_obs[obj_id]
        track    = obj_data[TRACKING_DATA]
        label    = obj_data[TRUE_LABEL]
        records  = extractor(obj_id, track, label)

        if not records:
            n_empty += 1
            logger.warning(
                "build_feature_records: object %r produced no feature "
                "records (track length %d, feature_type=%r). "
                "Consider tightening min_track_length in config.",
                obj_id, len(track), feature_type,
            )
        all_records.extend(records)

    logger.info(
        "build_feature_records: %d records from %d objects "
        "(%d objects produced no records) [%s].",
        len(all_records), len(labeled_obs), n_empty, feature_type,
    )
    return all_records


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def fit_scaler(train_records: List[FeatureRecord]) -> StandardScaler:
    """
    Fit a Z-score scaler on training feature records.

    The scaler is fit across all training steps from all training objects
    combined.  It normalises each feature dimension independently (no
    cross-dimension covariance — that is captured by the per-cell MGD).

    Parameters
    ----------
    train_records : list[FeatureRecord]
        Records from the training split of one session.

    Returns
    -------
    sklearn.preprocessing.StandardScaler
        Fitted scaler.  Persist with ``joblib.dump`` if needed for
        deployment or inspection.

    Raises
    ------
    ValueError
        If ``train_records`` is empty.
    """
    if not train_records:
        raise ValueError(
            "fit_scaler received an empty record list. "
            "Cannot fit a scaler with no data."
        )

    vectors = np.vstack([r.feature_vector for r in train_records])
    scaler  = StandardScaler()
    scaler.fit(vectors)
    return scaler


def apply_scaler(
    records: List[FeatureRecord],
    scaler:  StandardScaler,
) -> List[FeatureRecord]:
    """
    Apply a fitted scaler to a list of FeatureRecords.

    Returns new FeatureRecord objects with normalised feature vectors.
    The originals are not modified.

    Parameters
    ----------
    records : list[FeatureRecord]
        Raw (un-normalised) records — train or test split.
    scaler : StandardScaler
        A scaler previously returned by ``fit_scaler``.

    Returns
    -------
    list[FeatureRecord]
        New records with normalised ``feature_vector`` fields.
    """
    if not records:
        return []

    vectors    = np.vstack([r.feature_vector for r in records])
    normalised = scaler.transform(vectors)

    return [
        FeatureRecord(
            obj_id         = r.obj_id,
            feature_vector = normalised[i],
            start_x        = r.start_x,
            start_y        = r.start_y,
            label          = r.label,
        )
        for i, r in enumerate(records)
    ]


# ---------------------------------------------------------------------------
# Terminal utility
# ---------------------------------------------------------------------------

def describe_scaler(
    scaler:       StandardScaler,
    feature_type: str,
) -> None:
    """
    Print per-dimension normalisation statistics to the terminal.

    Useful for sanity-checking that the scaler captured sensible values
    before running the model.

    Example output (DISPLACEMENT)
    ------------------------------
    Scaler statistics [displacement]
    ─────────────────────────────────────
    Dim  Name        Mean       Std
    ─────────────────────────────────────
      0  dx          1.2341     3.8821
      1  dy         -0.0412     2.1093
    ─────────────────────────────────────

    Parameters
    ----------
    scaler : StandardScaler
        A fitted scaler returned by ``fit_scaler``.
    feature_type : str
        ``DISPLACEMENT`` or ``EXTENDED`` — used to label dimensions.
    """
    names  = _FEATURE_NAMES.get(feature_type, [])
    means  = scaler.mean_
    stds   = scaler.scale_
    n_dims = len(means)

    # Pad names list if feature_type is unrecognised
    while len(names) < n_dims:
        names.append(f"dim_{len(names)}")

    header = f"Scaler statistics [{feature_type}]"
    sep    = "─" * 45
    print(f"\n{header}")
    print(sep)
    print(f"{'Dim':>4}  {'Name':<12}{'Mean':>12}{'Std':>12}")
    print(sep)
    for i in range(n_dims):
        print(f"{i:>4}  {names[i]:<12}{means[i]:>12.4f}{stds[i]:>12.4f}")
    print(sep)
    print()