"""
trajectory_qa.py — Trajectory quality filtering and dataset diagnostics.

Responsibilities
----------------
- Apply per-track quality filters to a loaded session dict.
- Compute per-track metrics (length, gaps, entry/exit, ID switch flags).
- Aggregate into a dataset-level summary for reporting.

Filter order (stops at first failure)
--------------------------------------
1. Track length        → FILTER_SHORT
2. Valid entry         → FILTER_LATE_ENTRY   (always hard discard)
3. Valid exit          → FILTER_EARLY_EXIT   (waived if track >= 100 frames)
4. Frame gaps          → FILTER_MISSING_FRAME
5. ID switch check     → flag only, never discards

Explicit non-responsibilities
------------------------------
- Parsing files               → data_parser.py
- Feature computation         → features.py
- Any model or training logic → models.py
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.spatial.distance

from config import ExperimentConfig
from constants import (
    AGE_GROUP,
    FILTER_EARLY_EXIT,
    FILTER_ID_SWITCH,
    FILTER_LATE_ENTRY,
    FILTER_MISSING_FRAME,
    FILTER_PASS,
    FILTER_REASON,
    FILTER_SHORT,
    MOTILE,
    NOTMOTILE,
    TOO_SHORT,
    TRACK_DIVERGES,
    TRACKING_DATA,
    TRUE_LABEL,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------

def _displacement_sequence(
    track: List[Tuple[int, int, int]],
) -> List[Tuple[float, float]]:
    """
    Compute (dx/dt, dy/dt) for consecutive observations in a track.

    Parameters
    ----------
    track : list of (x, y, frame) tuples, sorted by frame.

    Returns
    -------
    list of (dx_per_frame, dy_per_frame) tuples.
    Empty steps (dt <= 0) are silently skipped — these indicate duplicate
    frame entries and should be rare after parsing.
    """
    displacements = []
    for i in range(len(track) - 1):
        dt = track[i + 1][2] - track[i][2]
        if dt > 0:
            dx = (track[i + 1][0] - track[i][0]) / dt
            dy = (track[i + 1][1] - track[i][1]) / dt
            displacements.append((dx, dy))
        else:
            logger.debug(
                "Skipping step %d→%d: dt=%d (duplicate or reversed frame).",
                track[i][2], track[i + 1][2], dt,
            )
    return displacements


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TrackMetrics:
    """
    Per-track quality measurements computed after filtering.

    Fields that require the label file (``expert_track_diverges``,
    ``expert_too_short``) are set from the object's dict entry; they are
    ``False`` for CSV-sourced objects where that metadata is unavailable.
    """
    obj_id:               str
    track_length:         int           # number of observations
    duration_seconds:     float         # track_length / fps
    frame_span:           int           # last_frame - first_frame
    completeness:         float         # track_length / frame_span (1.0 = no gaps)
    total_missing_frames: int           # total frames absent from track
    n_gaps:               int           # number of separate gap occurrences
    max_single_gap:       int           # largest individual gap in frames
    entry_x:              int           # x pixel of first observation
    exit_x:               int           # x pixel of last observation
    valid_entry:          bool
    valid_exit:           bool
    n_id_switch_flags:    int           # steps exceeding Mahalanobis threshold
    expert_track_diverges: bool         # from label file (XLSX only)
    expert_too_short:     bool          # from label file (XLSX only)
    filter_reason:        str           # FILTER_PASS or one of FILTER_* constants


@dataclass
class DatasetSummary:
    """
    Dataset-level aggregate statistics across all tracks (before and after
    filtering). Used for reporting and visualisation.
    """
    total_tracks:    int
    kept_tracks:     int
    discarded_tracks: int

    discard_by_reason:    Dict[str, int]  # {FILTER_* constant: count}
    class_balance_before: Dict[str, int]  # {motile: N, nonmotile: N}
    class_balance_after:  Dict[str, int]

    age_group_counts: Dict[str, int]      # per age group, after filter

    # Aggregate stats (mean, std, min, max, median) for kept tracks
    track_length_stats:  Dict[str, float]
    duration_stats:      Dict[str, float]
    completeness_stats:  Dict[str, float]

    # Expert-vs-algo ID switch comparison (XLSX files only)
    # Keys: tp, fp, fn (algo flag vs expert track_diverges flag)
    expert_vs_algo_switch: Dict[str, int]


# ---------------------------------------------------------------------------
# Individual track checks
# ---------------------------------------------------------------------------

def check_valid_entry(
    track: List[Tuple[int, int, int]],
    config: ExperimentConfig,
) -> bool:
    """
    Return True if the track starts within the left entry margin.

    Entry zone: x_start <= entry_margin_ratio * max_x.
    Late entry is always a hard discard — no length exception.

    Parameters
    ----------
    track : list of (x, y, frame), sorted by frame.
    config : ExperimentConfig
    """
    x_start = track[0][0]
    entry_boundary = config.entry_margin_ratio * config.max_x
    return x_start <= entry_boundary


def check_valid_exit(
    track: List[Tuple[int, int, int]],
    config: ExperimentConfig,
) -> bool:
    """
    Return True if the track ends within the right exit margin, OR if the
    track is long enough that early exit is forgiven.

    Exit zone: x_end >= (1 - exit_margin_ratio) * max_x.
    Exception: tracks with >= min_frames_for_exit_exception observations
    are kept regardless of where they exit.

    Parameters
    ----------
    track : list of (x, y, frame), sorted by frame.
    config : ExperimentConfig
    """
    if len(track) >= config.min_frames_for_exit_exception:
        return True

    x_end = track[-1][0]
    exit_boundary = (1.0 - config.exit_margin_ratio) * config.max_x
    return x_end >= exit_boundary


def check_frame_gaps(
    track: List[Tuple[int, int, int]],
    config: ExperimentConfig,
) -> Tuple[bool, int, int, int]:
    """
    Analyse missing frames in a track.

    Missing frames are defined as frames in
    ``range(first_frame, last_frame + 1)`` that are absent from the track.

    Parameters
    ----------
    track : list of (x, y, frame), sorted by frame.
    config : ExperimentConfig

    Returns
    -------
    tuple of (is_clean, total_missing, n_gaps, max_single_gap)

    is_clean : bool
        True if total_missing <= config.max_total_missing_frames.
    total_missing : int
        Total number of absent frames across the full track.
    n_gaps : int
        Number of separate gap occurrences (frame differences > 1).
    max_single_gap : int
        Largest single gap in frames (0 if no gaps).
    """
    frames = [obs[2] for obs in track]
    expected = set(range(frames[0], frames[-1] + 1))
    actual   = set(frames)
    total_missing = len(expected - actual)

    # Count gap occurrences and find the largest single gap
    n_gaps = 0
    max_single_gap = 0
    for i in range(len(frames) - 1):
        gap = frames[i + 1] - frames[i] - 1  # frames skipped between observations
        if gap > 0:
            n_gaps += 1
            max_single_gap = max(max_single_gap, gap)

    is_clean = total_missing <= config.max_total_missing_frames
    return is_clean, total_missing, n_gaps, max_single_gap


def check_id_switch(
    track: List[Tuple[int, int, int]],
    config: ExperimentConfig,
) -> Tuple[bool, int]:
    """
    Flag displacement steps that are statistical outliers within the track,
    using Mahalanobis distance from the track's own displacement distribution.

    This is a **metadata-only** check — it never causes a track to be
    discarded. It is used for diagnostics and to compare against expert
    ``track_diverges`` annotations.

    If the track has fewer than ``config.min_steps_for_id_switch``
    displacement steps, the check is skipped and (False, 0) is returned to
    avoid singular covariance estimates on very short tracks.

    Parameters
    ----------
    track : list of (x, y, frame), sorted by frame.
    config : ExperimentConfig

    Returns
    -------
    tuple of (has_switch, n_flagged_steps)

    has_switch : bool
        True if at least one step exceeds the Mahalanobis threshold.
    n_flagged_steps : int
        Number of steps that exceeded the threshold.
    """
    disps = _displacement_sequence(track)

    if len(disps) < config.min_steps_for_id_switch:
        return False, 0

    arr = np.array(disps)          # shape (N, 2)
    mean = arr.mean(axis=0)
    cov  = np.cov(arr.T)

    # Guard against singular covariance (rare for short or degenerate tracks)
    cov += np.eye(2) * 1e-6
    try:
        vi = np.linalg.inv(cov)    # inverse covariance for Mahalanobis
    except np.linalg.LinAlgError:
        logger.debug(
            "check_id_switch: covariance inversion failed "
            "(track length %d). Skipping check.", len(track),
        )
        return False, 0

    n_flagged = 0
    for d in disps:
        dist = scipy.spatial.distance.mahalanobis(d, mean, vi)
        if dist > config.id_switch_mahal_threshold:
            n_flagged += 1

    return n_flagged > 0, n_flagged


# ---------------------------------------------------------------------------
# Per-track filter
# ---------------------------------------------------------------------------

def filter_track(
    obj_id: str,
    track: List[Tuple[int, int, int]],
    config: ExperimentConfig,
) -> Tuple[bool, str]:
    """
    Apply all quality filters to a single track.

    Checks are applied in this order and stop at the first failure:
      1. Track length  (FILTER_SHORT)
      2. Valid entry   (FILTER_LATE_ENTRY)
      3. Valid exit    (FILTER_EARLY_EXIT)
      4. Frame gaps    (FILTER_MISSING_FRAME)

    ID switch is NOT a discard criterion — it is computed separately in
    ``compute_track_metrics`` and stored as metadata.

    Parameters
    ----------
    obj_id : str
        Global object identifier (for logging only).
    track : list of (x, y, frame), sorted by frame.
    config : ExperimentConfig

    Returns
    -------
    tuple of (keep, reason)

    keep : bool
        True if the track passes all filters.
    reason : str
        FILTER_PASS if kept; one of the FILTER_* discard constants otherwise.
    """
    # 1. Track length
    if len(track) < config.min_track_length:
        logger.debug(
            "Object %s discarded: track too short (%d < %d).",
            obj_id, len(track), config.min_track_length,
        )
        return False, FILTER_SHORT

    # 2. Valid entry — hard discard, no exceptions
    if not check_valid_entry(track, config):
        logger.debug(
            "Object %s discarded: late entry (x_start=%d, boundary=%.1f).",
            obj_id, track[0][0], config.entry_margin_ratio * config.max_x,
        )
        return False, FILTER_LATE_ENTRY

    # 3. Valid exit — waived for long tracks
    if not check_valid_exit(track, config):
        logger.debug(
            "Object %s discarded: early exit (x_end=%d, boundary=%.1f, "
            "length=%d).",
            obj_id, track[-1][0],
            (1.0 - config.exit_margin_ratio) * config.max_x,
            len(track),
        )
        return False, FILTER_EARLY_EXIT

    # 4. Frame gaps
    is_clean, total_missing, _, _ = check_frame_gaps(track, config)
    if not is_clean:
        logger.debug(
            "Object %s discarded: %d total missing frames "
            "(threshold=%d).",
            obj_id, total_missing, config.max_total_missing_frames,
        )
        return False, FILTER_MISSING_FRAME

    return True, FILTER_PASS


# ---------------------------------------------------------------------------
# Dataset-level filter
# ---------------------------------------------------------------------------

def filter_dataset(
    labeled_obs: Dict[str, dict],
    config: ExperimentConfig,
) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    """
    Apply ``filter_track`` to every object in a session dict.

    Parameters
    ----------
    labeled_obs : dict
        Session dict as returned by ``DataLoader.load_session``.
    config : ExperimentConfig

    Returns
    -------
    tuple of (kept, discarded)

    kept : dict
        Objects that passed all filters. Same structure as ``labeled_obs``.
    discarded : dict
        Objects that failed a filter. Same structure as ``labeled_obs`` with
        an added ``FILTER_REASON`` key.
    """
    kept:      Dict[str, dict] = {}
    discarded: Dict[str, dict] = {}

    for obj_id, obj_data in labeled_obs.items():
        track = obj_data[TRACKING_DATA]
        keep, reason = filter_track(obj_id, track, config)

        if keep:
            kept[obj_id] = obj_data
        else:
            discarded[obj_id] = {**obj_data, FILTER_REASON: reason}

    logger.info(
        "filter_dataset: %d kept, %d discarded (from %d total).",
        len(kept), len(discarded), len(labeled_obs),
    )

    return kept, discarded


# ---------------------------------------------------------------------------
# Per-track metrics
# ---------------------------------------------------------------------------

def compute_track_metrics(
    obj_id: str,
    obj_data: dict,
    config: ExperimentConfig,
) -> TrackMetrics:
    """
    Compute all quality metrics for one track.

    Called for both kept and discarded objects so the full dataset summary
    captures what was filtered and why.

    Parameters
    ----------
    obj_id : str
        Global object identifier.
    obj_data : dict
        One entry from a session dict (includes TRACKING_DATA, TRUE_LABEL,
        TRACK_DIVERGES, TOO_SHORT, and optionally FILTER_REASON).
    config : ExperimentConfig

    Returns
    -------
    TrackMetrics
    """
    track = obj_data[TRACKING_DATA]

    track_length     = len(track)
    duration_seconds = track_length / config.fps
    first_frame      = track[0][2]
    last_frame       = track[-1][2]
    frame_span       = max(last_frame - first_frame, 1)  # avoid /0 on single-obs tracks
    completeness     = track_length / frame_span

    _, total_missing, n_gaps, max_single_gap = check_frame_gaps(track, config)

    entry_x     = track[0][0]
    exit_x      = track[-1][0]
    valid_entry = check_valid_entry(track, config)
    valid_exit  = check_valid_exit(track, config)

    # TODO: re-enable once validated on full dataset
    # _, n_id_switch_flags = check_id_switch(track, config)
    n_id_switch_flags = 0

    filter_reason = obj_data.get(FILTER_REASON, FILTER_PASS)

    return TrackMetrics(
        obj_id               = obj_id,
        track_length         = track_length,
        duration_seconds     = duration_seconds,
        frame_span           = frame_span,
        completeness         = completeness,
        total_missing_frames = total_missing,
        n_gaps               = n_gaps,
        max_single_gap       = max_single_gap,
        entry_x              = entry_x,
        exit_x               = exit_x,
        valid_entry          = valid_entry,
        valid_exit           = valid_exit,
        n_id_switch_flags    = n_id_switch_flags,
        expert_track_diverges = obj_data.get(TRACK_DIVERGES, False),
        expert_too_short      = obj_data.get(TOO_SHORT, False),
        filter_reason        = filter_reason,
    )


# ---------------------------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------------------------

def _aggregate_stats(values: List[float]) -> Dict[str, float]:
    """Compute mean, std, min, max, median for a list of values."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}
    return {
        "mean":   statistics.mean(values),
        "std":    statistics.pstdev(values),
        "min":    min(values),
        "max":    max(values),
        "median": statistics.median(values),
    }


def compute_dataset_summary(
    all_metrics: List[TrackMetrics],
    labeled_obs: Dict[str, dict],
) -> DatasetSummary:
    """
    Aggregate per-track metrics into a dataset-level summary.

    Parameters
    ----------
    all_metrics : list[TrackMetrics]
        One entry per object (both kept and discarded).
    labeled_obs : dict
        The original unfiltered session dict — used for class balance before
        filtering.

    Returns
    -------
    DatasetSummary
    """
    total_tracks    = len(all_metrics)
    kept_metrics    = [m for m in all_metrics if m.filter_reason == FILTER_PASS]
    kept_ids        = {m.obj_id for m in kept_metrics}
    discarded_tracks = total_tracks - len(kept_metrics)

    # --- discard counts by reason ---
    discard_by_reason: Dict[str, int] = {}
    for m in all_metrics:
        if m.filter_reason != FILTER_PASS:
            discard_by_reason[m.filter_reason] = (
                discard_by_reason.get(m.filter_reason, 0) + 1
            )

    # --- class balance before filtering ---
    n_motile_before    = sum(
        1 for v in labeled_obs.values() if v[TRUE_LABEL] == MOTILE
    )
    n_nonmotile_before = sum(
        1 for v in labeled_obs.values() if v[TRUE_LABEL] == NOTMOTILE
    )
    class_balance_before = {"motile": n_motile_before, "nonmotile": n_nonmotile_before}

    # --- class balance after filtering ---
    n_motile_after    = sum(
        1 for m in kept_metrics
        if labeled_obs[m.obj_id][TRUE_LABEL] == MOTILE
    )
    n_nonmotile_after = sum(
        1 for m in kept_metrics
        if labeled_obs[m.obj_id][TRUE_LABEL] == NOTMOTILE
    )
    class_balance_after = {"motile": n_motile_after, "nonmotile": n_nonmotile_after}

    # --- age group counts after filtering ---
    age_group_counts: Dict[str, int] = {}
    for m in kept_metrics:
        ag = labeled_obs[m.obj_id].get(AGE_GROUP, "unknown")
        age_group_counts[ag] = age_group_counts.get(ag, 0) + 1

    # --- aggregate stats on kept tracks ---
    track_length_stats = _aggregate_stats([m.track_length      for m in kept_metrics])
    duration_stats     = _aggregate_stats([m.duration_seconds  for m in kept_metrics])
    completeness_stats = _aggregate_stats([m.completeness      for m in kept_metrics])

    # --- expert vs algo ID switch comparison ---
    # Only meaningful for objects where expert annotation is available
    # (XLSX sources; CSV sources always have expert_track_diverges=False).
    tp = sum(
        1 for m in all_metrics
        if m.n_id_switch_flags > 0 and m.expert_track_diverges
    )
    fp = sum(
        1 for m in all_metrics
        if m.n_id_switch_flags > 0 and not m.expert_track_diverges
    )
    fn = sum(
        1 for m in all_metrics
        if m.n_id_switch_flags == 0 and m.expert_track_diverges
    )
    expert_vs_algo_switch = {"tp": tp, "fp": fp, "fn": fn}

    return DatasetSummary(
        total_tracks         = total_tracks,
        kept_tracks          = len(kept_metrics),
        discarded_tracks     = discarded_tracks,
        discard_by_reason    = discard_by_reason,
        class_balance_before = class_balance_before,
        class_balance_after  = class_balance_after,
        age_group_counts     = age_group_counts,
        track_length_stats   = track_length_stats,
        duration_stats       = duration_stats,
        completeness_stats   = completeness_stats,
        expert_vs_algo_switch = expert_vs_algo_switch,
    )


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def run_qa(
    labeled_obs: Dict[str, dict],
    config: ExperimentConfig,
) -> Tuple[Dict[str, dict], Dict[str, dict], DatasetSummary]:
    """
    Run the full QA pipeline on one session.

    Steps:
      1. Filter all objects via ``filter_dataset``.
      2. Compute ``TrackMetrics`` for every object (kept and discarded).
      3. Compute ``DatasetSummary`` across all metrics.

    Parameters
    ----------
    labeled_obs : dict
        Session dict as returned by ``DataLoader.load_session``.
    config : ExperimentConfig

    Returns
    -------
    tuple of (kept, discarded, summary)

    kept : dict
        Objects that passed all filters.
    discarded : dict
        Objects that failed, with FILTER_REASON added.
    summary : DatasetSummary
        Dataset-level aggregates for reporting.
    """
    kept, discarded = filter_dataset(labeled_obs, config)

    # Merge kept and discarded for metric computation (discarded already has
    # FILTER_REASON; kept objects get FILTER_PASS via compute_track_metrics)
    all_objects = {**kept, **discarded}
    all_metrics = [
        compute_track_metrics(obj_id, obj_data, config)
        for obj_id, obj_data in all_objects.items()
    ]

    summary = compute_dataset_summary(all_metrics, labeled_obs)

    logger.info(
        "run_qa complete: %d/%d kept | motile %d → %d | non-motile %d → %d",
        summary.kept_tracks,
        summary.total_tracks,
        summary.class_balance_before["motile"],
        summary.class_balance_after["motile"],
        summary.class_balance_before["nonmotile"],
        summary.class_balance_after["nonmotile"],
    )

    return kept, discarded, summary