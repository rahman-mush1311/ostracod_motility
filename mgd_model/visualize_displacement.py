"""
visualize_displacement.py — Per-cell displacement histograms.

Produces one PNG per grid cell showing overlaid histograms of dx and dy
for motile (green) and non-motile (red) objects.

Two entry points
----------------
run_raw_histograms(config, output_dir)
    Uses raw (un-normalised) displacement values in pixels/frame.
    Saved under: {output_dir}/raw/cell_{row}_{col}.png

run_normalized_histograms(config, output_dir)
    Uses Z-score normalised values (per-session scaler fit on all objects).
    Saved under: {output_dir}/normalized/cell_{row}_{col}.png

Usage
-----
    python visualize_displacement.py

Modify the config and output_dir at the bottom of this file.
"""

from __future__ import annotations

import logging
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from config import ExperimentConfig
from constants import (
    BAYESIAN,
    DISPLACEMENT,
    EXTENDED,
    LOG_PROBS,
    MOTILE,
    MOTILE_LOG_PROBS,
    NOTMOTILE,
    NOTMOTILE_LOG_PROBS,
    OUTLIER,
    TRACKING_DATA,
    TRUE_LABEL,
)
from data_parser import DataLoader
from feature_extraction import (
    FeatureRecord,
    apply_scaler,
    build_feature_records,
    fit_scaler,
)
from grid_model import GridModel
from pipeline import (
    instantiate_model,
    load_and_qa_session,
    prepare_session_features,
    setup_logging,
)
from sklearn.metrics import average_precision_score, precision_recall_curve

logger = logging.getLogger(__name__)

# Colours consistent with the paper (green = motile, red = non-motile)
_COLOUR = {MOTILE: "#2ca02c", NOTMOTILE: "#d62728"}
_LABEL  = {MOTILE: "Motile",  NOTMOTILE: "Non-Motile"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_all_records(
    config:     ExperimentConfig,
    normalized: bool,
) -> List[FeatureRecord]:
    """
    Load all sessions, QA-filter, build displacement feature records.

    No train/test split is applied — all objects are used for visualisation.

    Parameters
    ----------
    config     : ExperimentConfig
    normalized : bool
        If True, apply per-session Z-score normalisation (scaler fit on all
        objects in each session). If False, return raw pixel/frame values.

    Returns
    -------
    list[FeatureRecord]   Flat list across all sessions.
    """
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r.", config.data_dir)
        return []

    logger.info(
        "Loading %d session(s) for visualisation [%s]...",
        len(pairs),
        "normalized" if normalized else "raw",
    )

    all_records: List[FeatureRecord] = []

    for txt_path, label_path, age_group in pairs:
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if not kept:
                continue

            raw_records = build_feature_records(kept, DISPLACEMENT)
            if not raw_records:
                logger.warning("Session %r: no feature records.", session_name)
                continue

            if normalized:
                # fit scaler on all objects (no split — visualisation only)
                scaler  = fit_scaler(raw_records)
                records = apply_scaler(raw_records, scaler)
            else:
                records = raw_records

            all_records.extend(records)
            logger.info(
                "Session %r: %d records loaded.", session_name, len(records),
            )

        except Exception as exc:
            logger.error("Session %r failed: %s. Skipping.", session_name, exc)

    logger.info("Total records loaded: %d.", len(all_records))
    return all_records


# ---------------------------------------------------------------------------
# Grouping by cell
# ---------------------------------------------------------------------------

def _group_by_cell(
    records: List[FeatureRecord],
    config:  ExperimentConfig,
) -> Dict[Tuple[int, int], Dict[int, List[np.ndarray]]]:
    """
    Group feature vectors by grid cell and label.

    Parameters
    ----------
    records : list[FeatureRecord]
    config  : ExperimentConfig

    Returns
    -------
    dict[(row, col), dict[label, list[np.ndarray]]]
        Outer key: (row, col) cell index.
        Inner key: MOTILE or NOTMOTILE.
        Value: list of 2D feature vectors for that cell and class.
    """
    gm = GridModel(config)
    grouped: Dict[Tuple[int, int], Dict[int, List[np.ndarray]]] = defaultdict(
        lambda: {MOTILE: [], NOTMOTILE: []}
    )
    for rec in records:
        row, col = gm.find_grid_cell(rec.start_x, rec.start_y)
        grouped[(row, col)][rec.label].append(rec.feature_vector)

    return dict(grouped)


# ---------------------------------------------------------------------------
# Single-cell histogram plot
# ---------------------------------------------------------------------------

def _plot_cell_histogram(
    cell_data:    Dict[int, List[np.ndarray]],
    row:          int,
    col:          int,
    output_path:  str,
    normalized:   bool,
    n_bins:       int = 40,
    clip_pct:     Tuple[float, float] = (2.0, 98.0),
) -> None:
    """
    Plot and save dx/dy histograms for one grid cell.

    Two side-by-side subplots: left = dx histogram, right = dy histogram.
    Motile (green) and non-motile (red) are overlaid with transparency.

    Each subplot shows:
    - Density histogram (comparable across imbalanced class counts)
    - Fitted Gaussian curve (dashed) using that class mean and std
    - X-axis clipped to clip_pct percentile range to remove outlier stretching

    Parameters
    ----------
    cell_data   : dict[label, list[np.ndarray]]
    row, col    : int
    output_path : str
    normalized  : bool  Affects axis label text only.
    n_bins      : int   Number of histogram bins (default 40).
    clip_pct    : tuple[float, float]
        (lower, upper) percentiles for x-axis clipping. Default (2, 98).
    """
    from scipy.stats import norm as scipy_norm

    units = "normalised units" if normalized else "pixels / frame"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(
        f"Cell ({row}, {col}) — Displacement Histograms",
        fontsize=13, fontweight="bold",
    )

    for ax, dim_idx, dim_name in zip(axes, [0, 1], ["dx", "dy"]):

        # collect values per class
        all_dim_values = []
        class_values: Dict[int, np.ndarray] = {}
        for label in (NOTMOTILE, MOTILE):
            vectors = cell_data.get(label, [])
            if not vectors:
                continue
            vals = np.array([v[dim_idx] for v in vectors])
            class_values[label] = vals
            all_dim_values.append(vals)

        if not all_dim_values:
            ax.text(
                0.5, 0.5, "No data",
                ha="center", va="center",
                transform=ax.transAxes,
                fontsize=12, color="grey",
            )
            ax.set_title(dim_name, fontsize=11)
            continue

        # percentile-based x-axis limits
        combined = np.concatenate(all_dim_values)
        x_lo     = float(np.percentile(combined, clip_pct[0]))
        x_hi     = float(np.percentile(combined, clip_pct[1]))
        x_range  = np.linspace(x_lo, x_hi, 300)

        for label in (NOTMOTILE, MOTILE):
            if label not in class_values:
                continue
            values = class_values[label]
            n      = len(values)
            mu     = float(np.mean(values))
            sigma  = float(np.std(values))
            colour = _COLOUR[label]

            # density histogram
            ax.hist(
                values,
                bins      = n_bins,
                range     = (x_lo, x_hi),
                alpha     = 0.45,
                color     = colour,
                edgecolor = "none",
                density   = True,
                label     = f"{_LABEL[label]} (n={n})",
            )

            # Gaussian fit curve
            if sigma > 0:
                pdf = scipy_norm.pdf(x_range, mu, sigma)
                ax.plot(
                    x_range, pdf,
                    color     = colour,
                    linewidth = 2.0,
                    linestyle = "--",
                    label     = f"Gaussian fit  μ={mu:.2f}, σ={sigma:.2f}",
                )

        ax.set_xlim(x_lo, x_hi)
        ax.set_title(dim_name, fontsize=11)
        ax.set_xlabel(f"{dim_name}  ({units})", fontsize=9)
        ax.set_ylabel("Density", fontsize=9)
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", output_path)


# ---------------------------------------------------------------------------
# Main functions
# ---------------------------------------------------------------------------

def run_raw_histograms(
    config:     ExperimentConfig,
    output_dir: str,
    n_bins:     int = 40,
) -> None:
    """
    Generate per-cell dx/dy histograms using raw (un-normalised) displacement.

    Parameters
    ----------
    config     : ExperimentConfig
    output_dir : str   Root output directory.
                       Files saved to {output_dir}/raw/cell_{row}_{col}.png
    n_bins     : int   Number of histogram bins (default 40).
    """
    save_dir = os.path.join(output_dir, "raw")
    os.makedirs(save_dir, exist_ok=True)

    records = _load_all_records(config, normalized=False)
    if not records:
        logger.error("No records loaded. Aborting.")
        return

    cell_data = _group_by_cell(records, config)
    _plot_all_cells(cell_data, config, save_dir, normalized=False, n_bins=n_bins)


def run_normalized_histograms(
    config:     ExperimentConfig,
    output_dir: str,
    n_bins:     int = 40,
) -> None:
    """
    Generate per-cell dx/dy histograms using Z-score normalised displacement.

    The scaler is fit per-session on all objects (no train/test split).

    Parameters
    ----------
    config     : ExperimentConfig
    output_dir : str   Root output directory.
                       Files saved to {output_dir}/normalized/cell_{row}_{col}.png
    n_bins     : int   Number of histogram bins (default 40).
    """
    save_dir = os.path.join(output_dir, "normalized")
    os.makedirs(save_dir, exist_ok=True)

    records = _load_all_records(config, normalized=True)
    if not records:
        logger.error("No records loaded. Aborting.")
        return

    cell_data = _group_by_cell(records, config)
    _plot_all_cells(cell_data, config, save_dir, normalized=True, n_bins=n_bins)


def _plot_all_cells(
    cell_data:  Dict[Tuple[int, int], Dict[int, List[np.ndarray]]],
    config:     ExperimentConfig,
    save_dir:   str,
    normalized: bool,
    n_bins:     int,
) -> None:
    """
    Iterate over all grid cells and save one histogram per cell.

    Empty cells (no data at all) are skipped with a warning.
    """
    n_saved  = 0
    n_empty  = 0
    total    = config.grid_rows * config.grid_cols

    for row in range(config.grid_rows):
        for col in range(config.grid_cols):
            data = cell_data.get((row, col), {MOTILE: [], NOTMOTILE: []})

            n_motile    = len(data.get(MOTILE,    []))
            n_nonmotile = len(data.get(NOTMOTILE, []))

            if n_motile + n_nonmotile == 0:
                logger.warning(
                    "Cell (%d, %d): no data — skipping.", row, col,
                )
                n_empty += 1
                continue

            output_path = os.path.join(save_dir, f"cell_{row}_{col}.png")
            _plot_cell_histogram(
                cell_data   = data,
                row         = row,
                col         = col,
                output_path = output_path,
                normalized  = normalized,
                n_bins      = n_bins,
            )
            n_saved += 1

    logger.info(
        "Done: %d/%d cells saved, %d empty cells skipped.",
        n_saved, total, n_empty,
    )


# ---------------------------------------------------------------------------
# Single-session histograms
# ---------------------------------------------------------------------------

def run_single_session_histograms(
    config:        ExperimentConfig,
    session_names: Union[str, List[str]],
    output_dir:    str,
    label:         str  = "",
    normalized:    bool = False,
    n_bins:        int  = 25,
) -> None:
    """
    Generate per-cell histograms for one or more sessions combined.

    When sessions contain only one class (e.g. one motile session + one
    non-motile session), pass both names as a list — their records are
    pooled before plotting so both classes appear in every cell histogram.

    Parameters
    ----------
    config        : ExperimentConfig
    session_names : str or list[str]
        One session prefix, a list of prefixes to pool together, or "all"
        to run every session separately.
        Session prefix = tracking filename minus "_trackStore.txt".
        Example single  : "2-18-25_Image_1"
        Example combined: ["2-18-25_Image_1", "3-05-25_Image_2"]
    output_dir    : str
        Root output directory. Files saved to:
        {output_dir}/single_session/{raw|normalized}/{subfolder}/cell_{r}_{c}.png
        subfolder = label (if given) or session name (single) or "combined".
    label         : str
        Optional subfolder name override for combined sessions.
    normalized    : bool
        If True, normalise per session independently before pooling.
    n_bins        : int
        Number of histogram bins (default 25).
    """
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r.", config.data_dir)
        return

    # build lookup: name -> (txt_path, label_path, age_group)
    all_available = {
        os.path.basename(t).replace("_trackStore.txt", ""): (t, lp, a)
        for t, lp, a in pairs
    }

    mode_label = "normalized" if normalized else "raw"

    # resolve which sessions to run and how to group them
    if session_names == "all":
        # each session independently
        groups = [([name], name) for name in sorted(all_available)]
    elif isinstance(session_names, str):
        groups = [([session_names], label or session_names)]
    else:
        # list — pool all into one combined plot
        subfolder = label or ("combined" if len(session_names) > 1 else session_names[0])
        groups = [(list(session_names), subfolder)]

    for names_to_load, subfolder in groups:
        logger.info(
            "Histograms for session(s): %s  [%s]", names_to_load, mode_label,
        )

        pooled_records: List[FeatureRecord] = []

        for name in names_to_load:
            if name not in all_available:
                logger.error(
                    "Session %r not found. Available:\n  %s",
                    name, "\n  ".join(sorted(all_available)),
                )
                continue

            txt_path, label_path, age_group = all_available[name]
            try:
                kept = load_and_qa_session(txt_path, label_path, age_group, config)
                if not kept:
                    logger.warning("Session %r: no objects after QA.", name)
                    continue

                raw_records = build_feature_records(kept, DISPLACEMENT)
                if not raw_records:
                    logger.warning("Session %r: no feature records.", name)
                    continue

                if normalized:
                    scaler  = fit_scaler(raw_records)
                    records = apply_scaler(raw_records, scaler)
                else:
                    records = raw_records

                pooled_records.extend(records)
                logger.info("Session %r: %d records loaded.", name, len(records))

            except Exception as exc:
                logger.error("Session %r failed: %s. Skipping.", name, exc)

        if not pooled_records:
            logger.error("No records loaded for %s. Skipping.", names_to_load)
            continue

        cell_data = _group_by_cell(pooled_records, config)
        save_dir  = os.path.join(output_dir, "single_session", mode_label, subfolder)
        os.makedirs(save_dir, exist_ok=True)

        _plot_all_cells(cell_data, config, save_dir, normalized=normalized, n_bins=n_bins)
        logger.info("Saved to %s", save_dir)



# ---------------------------------------------------------------------------
# PR curve helpers
# ---------------------------------------------------------------------------

def _extract_scores(
    predictions: Dict[str, dict],
    model_type:  str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a continuous motility score and true label per object.

    Scores are oriented so that higher = more likely MOTILE, which is
    what sklearn's precision_recall_curve expects for pos_label=MOTILE.

    Bayesian : score = sum(motile_log_probs) - sum(nonmotile_log_probs)
    Outlier  : score = -mean(log_probs)   (negated: lower log-prob = more motile)

    Objects with no valid log-probs receive score 0.

    Parameters
    ----------
    predictions : dict   Output of model.predict().
    model_type  : str    BAYESIAN or OUTLIER.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]   (scores, true_labels)
    """
    scores      = []
    true_labels = []

    for obj_data in predictions.values():
        true_labels.append(obj_data[TRUE_LABEL])

        if model_type == BAYESIAN:
            m_probs  = obj_data.get(MOTILE_LOG_PROBS,    [])
            nm_probs = obj_data.get(NOTMOTILE_LOG_PROBS, [])
            score = (float(np.sum(m_probs)) - float(np.sum(nm_probs))
                     if m_probs and nm_probs else 0.0)
        else:  # OUTLIER
            lp    = obj_data.get(LOG_PROBS, [])
            score = -float(np.mean(lp)) if lp else 0.0

        scores.append(score)

    scores_arr = np.array(scores)
    labels_arr = np.array(true_labels)
    pos_fraction = float(labels_arr.sum()) / len(labels_arr) if len(labels_arr) > 0 else 0.0

    logger.info("PR diagnostics:")
    logger.info("  Number of test objects   : %d", len(labels_arr))
    logger.info("  Number of PR scores      : %d", len(scores_arr))
    logger.info("  Number of PR labels      : %d", len(labels_arr))
    logger.info("  Positive fraction (motile): %.4f  (%d motile / %d total)",
                pos_fraction, int(labels_arr.sum()), len(labels_arr))

    return scores_arr, labels_arr


def _single_run_pr(
    all_kept:  List[Dict[str, dict]],
    config:    ExperimentConfig,
    seed:      int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Run one full experiment and return (precision, recall, auc_pr) on test set.

    Parameters
    ----------
    all_kept : list of kept session dicts (already loaded and QA-filtered).
    config   : ExperimentConfig
    seed     : int   Random seed for this run.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        (precision, recall, auc_pr) — arrays for plotting, scalar for legend.
    """
    all_train: List[FeatureRecord] = []
    all_test:  List[FeatureRecord] = []

    for kept in all_kept:
        try:
            tr, te = prepare_session_features(kept, config, seed=seed, verbose=False)
            all_train.extend(tr)
            all_test.extend(te)
        except Exception as exc:
            logger.warning("prepare_session_features failed (seed=%d): %s", seed, exc)

    if not all_train or not all_test:
        raise RuntimeError(f"No records for seed={seed}.")

    model = instantiate_model(config)
    model.fit(all_train)
    if config.model_type == OUTLIER:
        model.select_threshold(all_train)

    predictions    = model.predict(all_test)
    scores, labels = _extract_scores(predictions, config.model_type)
    ap             = average_precision_score(labels, scores, pos_label=MOTILE)

    return scores, labels, ap


# ---------------------------------------------------------------------------
# PR curve plot
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# PR curve — single run
# ---------------------------------------------------------------------------

def plot_pr_curve_single_run(
    config:     ExperimentConfig,
    output_dir: str,
    seed:       Optional[int] = None,
) -> None:
    """
    Compute and plot a PR curve for one experiment run.

    Parameters
    ----------
    config     : ExperimentConfig
    output_dir : str   Root output directory.
    seed       : int, optional.  Defaults to config.random_seed.

    Saves
    -----
    {output_dir}/pr_curves/{model_type}_single_seed{seed}/pr_curve.png
    {output_dir}/pr_curves/{model_type}_single_seed{seed}/pr_results.json
    """
    import json

    seed = seed if seed is not None else config.random_seed
    tag  = f"{config.model_type}_single_seed{seed}"

    save_dir = os.path.join(output_dir, "pr_curves", tag)
    os.makedirs(save_dir, exist_ok=True)

    # load sessions once
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r.", config.data_dir)
        return

    all_kept: List[Dict[str, dict]] = []
    for txt_path, label_path, age_group in pairs:
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if kept:
                all_kept.append(kept)
        except Exception as exc:
            logger.error("Session load failed: %s. Skipping.", exc)

    if not all_kept:
        logger.error("No usable sessions. Aborting.")
        return

    # run experiment
    try:
        scores, labels, ap = _single_run_pr(all_kept, config, seed=seed)
    except Exception as exc:
        logger.error("Single run failed: %s", exc)
        return

    precision, recall, _ = precision_recall_curve(labels, scores, pos_label=MOTILE)
    n_total      = len(labels)
    n_motile     = int(labels.sum())
    pos_fraction = n_motile / n_total if n_total > 0 else 0.0
    baseline     = pos_fraction

    # terminal report
    sep = "─" * 54
    print()
    print(f"PR Curve — {config.model_type.upper()} — Single Run (seed={seed})")
    print(sep)
    print(f"  {'Test objects':<26}: {n_total}")
    print(f"  {'Positive fraction (motile)':<26}: {pos_fraction:.4f}  "
          f"({n_motile} / {n_total})")
    print(f"  {'AP (PR-AUC)':<26}: {ap:.4f}")
    print(sep)

    # plot
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color=_COLOUR[MOTILE], linewidth=2.0,
            label=f"PR curve  AP = {ap:.4f}")
    ax.axhline(y=baseline, color="grey", linewidth=1.0, linestyle="--",
               label=f"Baseline (random) ≈ {baseline:.4f}")
    ax.set_title(
        f"{config.model_type.upper()} — PR Curve  (seed={seed})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Recall",    fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    plot_path = os.path.join(save_dir, "pr_curve.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # save results
    results = {
        "model_type":     config.model_type,
        "feature_type":   config.feature_type,
        "grid":           f"{config.grid_rows}x{config.grid_cols}",
        "seed":           seed,
        "n_test_objects": n_total,
        "n_motile":       n_motile,
        "positive_fraction": round(pos_fraction, 6),
        "ap":             round(float(ap), 6),
        "precision":      precision.tolist(),
        "recall":         recall.tolist(),
    }
    json_path = os.path.join(save_dir, "pr_results.json")
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"  Saved plot : {plot_path}")
    print(f"  Saved data : {json_path}")
    print()


# ---------------------------------------------------------------------------
# PR curve — pooled across multiple runs
# ---------------------------------------------------------------------------

def plot_pr_curve_pooled(
    config:     ExperimentConfig,
    output_dir: str,
) -> None:
    """
    Pool test predictions across n_runs seeds and compute one PR curve.

    Seeds used: config.random_seed, config.random_seed+1, ...,
                config.random_seed + config.n_runs - 1

    Per-seed AP is computed and reported as mean ± std.
    The curve itself is computed from pooled predictions (all seeds combined).

    Parameters
    ----------
    config     : ExperimentConfig
    output_dir : str   Root output directory.

    Saves
    -----
    {output_dir}/pr_curves/{model_type}_pooled_{n_runs}runs/pr_curve.png
    {output_dir}/pr_curves/{model_type}_pooled_{n_runs}runs/pr_results.json
    """
    import json

    tag      = f"{config.model_type}_pooled_{config.n_runs}runs"
    save_dir = os.path.join(output_dir, "pr_curves", tag)
    os.makedirs(save_dir, exist_ok=True)

    # load sessions once
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r.", config.data_dir)
        return

    all_kept: List[Dict[str, dict]] = []
    for txt_path, label_path, age_group in pairs:
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if kept:
                all_kept.append(kept)
        except Exception as exc:
            logger.error("Session load failed: %s. Skipping.", exc)

    if not all_kept:
        logger.error("No usable sessions. Aborting.")
        return

    # run n_runs seeds
    sep = "─" * 54
    print()
    print(f"PR Curve — {config.model_type.upper()} — "
          f"Pooled ({config.n_runs} runs, "
          f"seeds {config.random_seed}–{config.random_seed + config.n_runs - 1})")
    print(sep)

    all_scores: List[float] = []
    all_labels: List[int]   = []
    per_seed_ap: List[float] = []

    for run_idx in range(config.n_runs):
        seed = config.random_seed + run_idx
        try:
            scores, labels, ap = _single_run_pr(all_kept, config, seed=seed)
            per_seed_ap.append(ap)
            all_scores.extend(scores.tolist())
            all_labels.extend(labels.tolist())
            print(f"  Run {run_idx + 1}/{config.n_runs}  seed={seed}  AP = {ap:.4f}")
        except Exception as exc:
            logger.error("  Run %d (seed=%d) failed: %s. Skipping.", run_idx+1, seed, exc)

    if not per_seed_ap:
        logger.error("All runs failed. Aborting.")
        return

    mean_ap = float(np.mean(per_seed_ap))
    std_ap  = float(np.std(per_seed_ap))

    pooled_scores = np.array(all_scores)
    pooled_labels = np.array(all_labels)
    n_total       = len(pooled_labels)
    n_motile      = int(pooled_labels.sum())
    pos_fraction  = n_motile / n_total if n_total > 0 else 0.0
    baseline      = pos_fraction

    precision, recall, _ = precision_recall_curve(
        pooled_labels, pooled_scores, pos_label=MOTILE,
    )
    pooled_ap = average_precision_score(pooled_labels, pooled_scores, pos_label=MOTILE)

    # terminal summary
    print(sep)
    print(f"  {'AP mean ± std':<26}: {mean_ap:.4f} ± {std_ap:.4f}")
    print(f"  {'Pooled test objects':<26}: {n_total}  "
          f"({config.n_runs} × {n_total // config.n_runs})")
    print(f"  {'Positive fraction (motile)':<26}: {pos_fraction:.4f}  "
          f"({n_motile} / {n_total})")
    print(f"  {'Pooled AP (PR-AUC)':<26}: {pooled_ap:.4f}")
    print(sep)

    # plot
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        recall, precision,
        color     = _COLOUR[MOTILE],
        linewidth = 2.0,
        label     = (f"Pooled PR  AP = {pooled_ap:.4f}\n"
                     f"Per-seed AP = {mean_ap:.4f} ± {std_ap:.4f}"),
    )
    ax.axhline(y=baseline, color="grey", linewidth=1.0, linestyle="--",
               label=f"Baseline (random) ≈ {baseline:.4f}")
    ax.set_title(
        f"{config.model_type.upper()} — Pooled PR Curve  "
        f"({config.n_runs} runs)",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Recall",    fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)
    plt.tight_layout()

    plot_path = os.path.join(save_dir, "pr_curve.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # save results
    results = {
        "model_type":        config.model_type,
        "feature_type":      config.feature_type,
        "grid":              f"{config.grid_rows}x{config.grid_cols}",
        "n_runs":            config.n_runs,
        "seeds":             list(range(config.random_seed,
                                        config.random_seed + config.n_runs)),
        "per_seed_ap":       [round(v, 6) for v in per_seed_ap],
        "mean_ap":           round(mean_ap, 6),
        "std_ap":            round(std_ap, 6),
        "pooled_ap":         round(float(pooled_ap), 6),
        "n_pooled_objects":  n_total,
        "n_motile_pooled":   n_motile,
        "positive_fraction": round(pos_fraction, 6),
        "precision":         precision.tolist(),
        "recall":            recall.tolist(),
    }
    json_path = os.path.join(save_dir, "pr_results.json")
    with open(json_path, "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"  Saved plot : {plot_path}")
    print(f"  Saved data : {json_path}")
    print()


# ---------------------------------------------------------------------------
# Session flow statistics — mean & covariance ellipse plot
# ---------------------------------------------------------------------------

def plot_session_flow_statistics(
    config:     ExperimentConfig,
    output_dir: str,
) -> None:
    """
    Plot mean and covariance ellipses of raw displacement for 3 representative
    sessions, reproducing Figure 3 in the CVPR paper.

    Representative sessions are selected by sorting all sessions by their
    mean dx (dominant flow direction) and picking the slowest, median, and
    fastest flow session. This shows the range of background flow conditions
    across the dataset.

    Each session contributes:
    - One filled dot at (mean_dx, mean_dy)
    - One covariance ellipse at 1 standard deviation

    Saved to: {output_dir}/session_flow_statistics.png

    Parameters
    ----------
    config     : ExperimentConfig
    output_dir : str
    """
    from matplotlib.patches import Ellipse

    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        logger.error("No session files found under %r.", config.data_dir)
        return

    # --- compute per-session mean and covariance of raw dx, dy ---
    session_stats = []   # list of {name, mean, cov}

    for txt_path, label_path, age_group in pairs:
        session_name = os.path.basename(txt_path).replace("_trackStore.txt", "")
        try:
            kept = load_and_qa_session(txt_path, label_path, age_group, config)
            if not kept:
                continue

            # collect raw displacement steps from all objects
            all_dx, all_dy = [], []
            for obj_data in kept.values():
                track = obj_data[TRACKING_DATA]
                for i in range(len(track) - 1):
                    dt = track[i + 1][2] - track[i][2]
                    if dt <= 0:
                        continue
                    all_dx.append((track[i + 1][0] - track[i][0]) / dt)
                    all_dy.append((track[i + 1][1] - track[i][1]) / dt)

            if len(all_dx) < 10:
                logger.warning("Session %r: too few steps. Skipping.", session_name)
                continue

            arr    = np.array(list(zip(all_dx, all_dy)))
            mean   = arr.mean(axis=0)
            cov    = np.cov(arr.T)

            session_stats.append({
                "name": session_name,
                "mean": mean,
                "cov":  cov,
            })
            logger.info(
                "Session %r: mean=(%.2f, %.2f)  n_steps=%d",
                session_name, mean[0], mean[1], len(all_dx),
            )

        except Exception as exc:
            logger.error("Session %r failed: %s. Skipping.", session_name, exc)

    if len(session_stats) < 3:
        logger.error(
            "Need at least 3 usable sessions, got %d. Aborting.",
            len(session_stats),
        )
        return

    # --- pick 3 representative sessions by mean dx ---
    session_stats.sort(key=lambda s: s["mean"][0])
    n = len(session_stats)
    mid_idx  = n // 2
    selected = [
        session_stats[0],            # slowest flow
        session_stats[mid_idx],      # median flow
        session_stats[-1],           # fastest flow
    ]

    logger.info(
        "Selected sessions: %s",
        [s["name"] for s in selected],
    )

    # --- plot ---
    colours = ["#d62728", "#2ca02c", "#1f77b4"]   # red, green, blue (matches paper)
    labels  = ["File 1", "File 2", "File 3"]

    fig, ax = plt.subplots(figsize=(10, 4))

    for s, colour, label in zip(selected, colours, labels):
        mean = s["mean"]
        cov  = s["cov"]

        # covariance ellipse at 1 std
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        angle  = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
        width  = 2 * np.sqrt(eigenvalues[0])
        height = 2 * np.sqrt(eigenvalues[1])

        ellipse = Ellipse(
            xy        = (mean[0], mean[1]),
            width     = width,
            height    = height,
            angle     = angle,
            facecolor = colour,
            edgecolor = colour,
            alpha     = 0.35,
            linewidth = 2,
        )
        ax.add_patch(ellipse)

        # mean dot
        ax.scatter(
            mean[0], mean[1],
            color  = colour,
            s      = 200,
            zorder = 5,
            label  = label,
        )

    ax.set_xlabel("dx", fontsize=11)
    ax.set_ylabel("dy", fontsize=11)
    ax.set_title("mean & covariance of 3 different sample files", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.autoscale()
    plt.tight_layout()

    save_dir = output_dir
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "session_flow_statistics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print()
    print("Session flow statistics")
    print("─" * 50)
    print(f"  {'Session':<35}  {'mean_dx':>8}  {'mean_dy':>8}")
    print("─" * 50)
    for s, label in zip(selected, labels):
        print(
            f"  {s['name']:<35}  "
            f"{s['mean'][0]:>8.2f}  {s['mean'][1]:>8.2f}  ← {label}"
        )
    print("─" * 50)
    print(f"  Saved: {path}")
    print()

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logging()

    config = ExperimentConfig(
        model_type   = BAYESIAN,
        feature_type = DISPLACEMENT,
        grid_rows    = 5,
        grid_cols    = 5,
        max_x        = 4128,
        max_y        = 2196,
        fps          = 59.9,
        min_track_length              = 15,
        entry_margin_ratio            = 0.25,
        exit_margin_ratio             = 0.25,
        min_frames_for_exit_exception = 100,
        max_total_missing_frames      = 2,
        train_ratio  = 0.8,
        random_seed  = 42,
        n_runs       = 5,
        data_dir     = "C:/Users/mushfika_rahman1/Documents/movement_classifier/data",
    )

    output_dir = "plots/displacement_histograms"

    # --- all sessions pooled ---
    # run_raw_histograms(config, output_dir)
    # run_normalized_histograms(config, output_dir)

    # --- single session ---
    # run_single_session_histograms(
    #     config, session_names="2-18-25_Image_1", output_dir=output_dir,
    # )

    # --- combine a motile session + a non-motile session ---
    '''
    run_single_session_histograms(
        config,
        session_names = ["2-18-25_Image_1", "3-05-25_Image_2"],
        output_dir    = output_dir,
        label         = "motile_plus_nonmotile",
        normalized    = False,
        n_bins        = 25,
    )
    '''
    # --- run every session independently ---
    # run_single_session_histograms(config, session_names="all", output_dir=output_dir)

    # --- session flow statistics (Figure 3 CVPR) ---
    plot_session_flow_statistics(config, output_dir)

    # --- PR curves ---
    # plot_pr_curve_single_run(config, output_dir)
    # plot_pr_curve_pooled(config, output_dir)