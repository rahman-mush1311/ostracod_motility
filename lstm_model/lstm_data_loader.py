"""
lstm_data_loader.py — Sessions for the LSTM stack.

Two sources, same output format:

    load_sessions(config)         SHARED layer (default) — DataLoader.find_paired_files
                                  -> DataLoader.load_session -> trajectory_qa.run_qa.
                                  Same trajectories the grid and SVM models see.
    load_sessions_legacy(config)  The old LSTM loader, kept only to reproduce the
                                  ICMLA LSTM numbers (config.data_source="legacy").

Output (same convention as svm_evaluation.py)
---------------------------------------------
sessions : List[Tuple[str, Dict[str, dict]]]
    [(session_name, {object_id: {TRACKING_DATA, TRUE_LABEL, FILE_ID, ...}}), ...]

`pool(sessions)` flattens them into one {object_id: record} dict.
"""

from __future__ import annotations

import collections
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from constants import MOTILE, NOTMOTILE, TRACKING_DATA, TRUE_LABEL

FILE_ID = "file_id"   # session name stored on each record (for per-object CSVs)

Sessions = List[Tuple[str, Dict[str, dict]]]


def load(config, verbose: bool = True) -> Sessions:
    """Dispatch on config.data_source ('shared' or 'legacy')."""
    if config.data_source == "shared":
        return load_sessions(config, verbose)
    if config.data_source == "legacy":
        return load_sessions_legacy(config, verbose)
    raise ValueError("data_source must be 'shared' or 'legacy'")


def pool(sessions: Sessions) -> Dict[str, dict]:
    out = {}
    for _, data in sessions:
        out.update(data)
    return out


def _report(sessions: Sessions, verbose: bool) -> None:
    if not verbose:
        return
    for name, data in sessions:
        m = sum(r[TRUE_LABEL] == MOTILE for r in data.values())
        print(f"  {name:<36} tracks={len(data):4d}  M={m:4d}  NM={len(data) - m:4d}")
    print(f"Loaded {len(sessions)} sessions, {sum(len(d) for _, d in sessions)} trajectories\n")


# ─────────────────────────────────────────────────────────────────────────────
# Shared layer (default)
# ─────────────────────────────────────────────────────────────────────────────

def load_sessions(config, verbose: bool = True) -> Sessions:
    """
    data_dir/<age_group>/<prefix>_trackStore.txt + <prefix>.xlsx|.csv
    -> DataLoader.load_session -> run_qa (kept tracks only).
    """
    from data_parser import DataLoader
    from trajectory_qa import run_qa

    sessions = []
    for txt_path, label_path, age_group in DataLoader.find_paired_files(config.data_dir):
        name = os.path.basename(txt_path)[: -len("_trackStore.txt")]
        session = DataLoader.load_session(txt_path, label_path, age_group)
        kept, _discarded, _summary = run_qa(session, config)
        if not kept:
            print(f"WARNING: no trajectories left after QA in {name} — skipped")
            continue
        sessions.append((name, {oid: {**rec, FILE_ID: name} for oid, rec in kept.items()}))
    _report(sessions, verbose)
    return sessions


# ─────────────────────────────────────────────────────────────────────────────
# Legacy ICMLA loader (reproduction only)
# Differences from the shared layer, kept on purpose:
#   • label file paired by '<date>_Image_<n>' prefix (first match wins) — this
#     COLLIDES for names like 1-6-25_Image_1_1 / 1-6-25_Image_1_2 (see warning)
#   • xlsx rows with 'Inconclusive Motile Response' == X are dropped
#   • missing-frame count = frames absent from range(first, first + len(track))
#   • object ids '<date>_<obj>_<Image_..._>' in file-line order
# ─────────────────────────────────────────────────────────────────────────────

_LINE_RE = re.compile(
    r"^[ ]*(?P<objectid>[0-9]+),[ ]*(?P<occurrence>[0-9]+),[ ]'[^']+',"
    r"[ ]cX=[ ]*(?P<cx>[0-9]+),[ ]cY=[ ]*(?P<cy>[0-9]+),[ ]Frame=[ ]*(?P<frame>[0-9]+)"
)
_FILE_RE = re.compile(r"(?P<date>\d{1,2}-\d{1,2}-\d{2})_(?P<image_id>.+)trackStore\.txt$")


def _parse_track_file(path: str) -> Dict[int, list]:
    obs = collections.defaultdict(list)
    with open(path) as fh:
        for line in fh:
            m = _LINE_RE.match(line)
            if not m:
                raise ValueError(f"Unparseable line in {path}: {line!r}")
            obs[int(m["objectid"])].append((int(m["cx"]), int(m["cy"]), int(m["frame"])))
    for oid in obs:
        obs[oid].sort(key=lambda t: t[2])
    return obs


def _legacy_key(path: str) -> Optional[str]:
    name = os.path.splitext(os.path.basename(path))[0]
    parts = name.split("_")
    idx = [i for i, p in enumerate(parts) if p.startswith("Image")]
    if "Image_" not in name or not idx:
        return None
    return "_".join(parts[: idx[0] + 2])


def _read_table(path: str, skiprows: int) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=skiprows) if path.lower().endswith(".csv") \
        else pd.read_excel(path, skiprows=skiprows)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _legacy_labels(path: str) -> Dict[int, int]:
    labels = {}
    try:
        df = _read_table(path, 0)
        if "Expert Label" in df.columns or "Bad Track" in df.columns:
            for _, row in df.iterrows():
                try:
                    oid = int(row["Object Id"])
                except (ValueError, TypeError):
                    continue
                bad = str(row.get("Bad Track", "")).strip().upper()
                lab = str(row.get("Expert Label", "")).strip().upper()
                if bad != "YES" and lab in ("MOTILE", "NON-MOTILE"):
                    labels[oid] = MOTILE if lab == "MOTILE" else NOTMOTILE
            return labels
    except Exception:
        pass
    df = _read_table(path, 1)
    has_inc = "Inconclusive Motile Response" in df.columns
    for _, row in df.iterrows():
        try:
            oid = int(row["Object Id"])
        except (ValueError, TypeError):
            continue
        if str(row["Tracked Object"]).strip().upper() != "YES":
            continue
        if str(row["Good Track?"]).strip().upper() != "YES":
            continue
        if has_inc and str(row.get("Inconclusive Motile Response", "")).strip() == "X":
            continue
        labels[oid] = MOTILE if str(row["Motile Organism"]).strip() == "X" else NOTMOTILE
    return labels


def _legacy_qa(track: list, config) -> bool:
    if len(track) < config.min_track_length:
        return False
    if track[0][0] > config.entry_margin_ratio * config.max_x:
        return False
    exits_right = track[-1][0] >= config.max_x - config.exit_margin_ratio * config.max_x
    if not (exits_right or len(track) >= config.min_frames_for_exit_exception):
        return False
    frames = [t[2] for t in track]
    expected = set(range(min(frames), min(frames) + len(frames)))
    return len(expected - set(frames)) <= config.max_total_missing_frames


def load_sessions_legacy(config, verbose: bool = True) -> Sessions:
    root = config.data_dir
    txt_files = sorted(glob.glob(os.path.join(root, "**", "*trackStore.txt"), recursive=True))
    label_files = []
    for ext in ("*.xlsx", "*.xls", "*.csv"):
        label_files += sorted(glob.glob(os.path.join(root, "**", ext), recursive=True))

    used_by = collections.defaultdict(list)
    sessions = []
    for txt in txt_files:
        key = _legacy_key(txt)
        label = next((l for l in label_files if key and _legacy_key(l) == key), None)
        if label is None:
            print(f"WARNING: no label file for {os.path.basename(txt)} — skipped")
            continue
        used_by[label].append(os.path.basename(txt))
        m = _FILE_RE.search(os.path.basename(txt))
        date_str, image_id = m["date"], m["image_id"]
        file_id = f"{date_str}_{image_id}"
        tracks, labels = _parse_track_file(txt), _legacy_labels(label)
        data = {f"{date_str}_{oid}_{image_id}": {TRACKING_DATA: t, TRUE_LABEL: labels[oid],
                                                 FILE_ID: file_id}
                for oid, t in tracks.items() if oid in labels and _legacy_qa(t, config)}
        if data:
            sessions.append((file_id, data))

    for label, txts in used_by.items():
        if len(txts) > 1:
            print(f"WARNING (legacy pairing): {os.path.basename(label)} was used as the "
                  f"label file for {len(txts)} track files: {txts}")
    _report(sessions, verbose)
    return sessions
