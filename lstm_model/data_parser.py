"""
data_parser.py — Raw data loading and train/test splitting.

Responsibilities
----------------
- Parse tracking .txt files into per-object observation sequences.
- Parse label .xlsx and .csv files into LabelRecord dicts.
- Pair tracking files with their label files by filename prefix.
- Merge tracking data with expert labels into a unified session dict.
- Split session objects into train/test subsets reproducibly.

Explicit non-responsibilities (handled elsewhere)
--------------------------------------------------
- Trajectory quality filtering  → trajectory_qa.py
- Feature computation           → features.py
- Z-score normalisation         → feature_extraction.py
- Any model logic               → models.py
"""

from __future__ import annotations

import collections
import logging
import os
import re
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from constants import (
    AGE_GROUP,
    MOTILE,
    NOTMOTILE,
    TOO_SHORT,
    TRACK_DIVERGES,
    TRACKING_DATA,
    TRUE_LABEL,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tracking-file line pattern
#
# Example line (spacing may vary):
#   1,  1, 'ObjectXYs',  cX=  512,  cY=  384,  Frame=  10
# ---------------------------------------------------------------------------
_TRACKING_LINE_RE = re.compile(
    r"^\s*(?P<objectid>[0-9]+),\s*"   # object id
    r"(?P<occurrence>[0-9]+),\s*"     # occurrence (not used)
    r"'[^']+',\s*"                    # quoted label string (not used)
    r"cX=\s*(?P<cx>[0-9]+),\s*"      # centroid x pixel
    r"cY=\s*(?P<cy>[0-9]+),\s*"      # centroid y pixel
    r"Frame=\s*(?P<frame>[0-9]+)"     # frame number
)


# ---------------------------------------------------------------------------
# LabelRecord
# ---------------------------------------------------------------------------

@dataclass
class LabelRecord:
    """
    Expert annotation for one tracked object.

    Attributes
    ----------
    label : int
        MOTILE (1) or NOTMOTILE (0).
    track_diverges : bool
        Expert-flagged identity switch in the track.
        Populated from XLSX only; always False for CSV files.
    too_short : bool
        Expert-flagged short track.
        Populated from XLSX only; always False for CSV files.
    """
    label: int
    track_diverges: bool = False
    too_short: bool = False


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """
    Namespace for all file-loading and train/test-splitting operations.

    All methods are static. No instance state is created or stored.
    The class exists purely for organisational grouping.
    """

    # ------------------------------------------------------------------
    # Tracking file parser
    # ------------------------------------------------------------------

    @staticmethod
    def parse_tracking_file(
        filepath: str,
    ) -> Dict[int, List[Tuple[int, int, int]]]:
        """
        Parse a tracking .txt file into per-object observation sequences.

        Each line encodes one observation for one object. Blank lines are
        skipped. Any line that does not match the expected format raises
        a ValueError that includes the filepath and the offending line
        number — this surfaces corrupt or misformatted files immediately
        rather than silently producing wrong data.

        Parameters
        ----------
        filepath : str
            Path to the .txt tracking file.

        Returns
        -------
        dict[int, list[tuple[int, int, int]]]
            ``{object_id: [(x, y, frame), ...]}`` sorted ascending by frame.

        Raises
        ------
        ValueError
            If any non-blank line does not match the expected format.
        """
        observations: Dict[int, List[Tuple[int, int, int]]] = (
            collections.defaultdict(list)
        )

        with open(filepath, encoding="utf-8") as fh:
            for line_num, raw_line in enumerate(fh, start=1):
                line = raw_line.rstrip("\n")
                if not line.strip():
                    continue  # skip blank lines silently

                m = _TRACKING_LINE_RE.match(line)
                if m is None:
                    raise ValueError(
                        f"Unrecognised line format in tracking file.\n"
                        f"  File : {filepath!r}\n"
                        f"  Line {line_num}: {line!r}"
                    )

                obj_id = int(m.group("objectid"))
                x      = int(m.group("cx"))
                y      = int(m.group("cy"))
                frame  = int(m.group("frame"))
                observations[obj_id].append((x, y, frame))

        # Sort each object's observations chronologically by frame number
        for obj_id in observations:
            observations[obj_id].sort(key=lambda t: t[2])

        return dict(observations)

    # ------------------------------------------------------------------
    # Label file parsers
    # ------------------------------------------------------------------

    @staticmethod
    def parse_labels_xlsx(filepath: str) -> Dict[int, LabelRecord]:
        """
        Parse an XLSX label file.

        File structure
        --------------
        One header row sits above the column-name row, so ``skiprows=1``
        is applied. Required columns:

        ==================  ================================================
        Column              Behaviour
        ==================  ================================================
        ``Object Id``       Integer object identifier.
        ``Tracked Object``  Skip row if value is not "YES".
        ``Motile Organism`` "X" → MOTILE; anything else → NOTMOTILE.
        ``Good Track?``     Skip row if value is not "YES" (includes blank,
                            "NO", "N/A", etc.)
        ==================  ================================================

        Optional columns (default to False if absent):

        ==================  ================================================
        ``Track Diverges``  "YES" → ``track_diverges = True``
        ``Too Short``       "YES" → ``too_short = True``
        ==================  ================================================

        Skipped rows are logged at DEBUG level with the object id and the
        value that caused the skip.

        Parameters
        ----------
        filepath : str
            Path to the .xlsx file.

        Returns
        -------
        dict[int, LabelRecord]

        Raises
        ------
        ValueError
            If any required column is missing from the file.
        """
        df = pd.read_excel(filepath, skiprows=1)
        df.columns = df.columns.str.strip()

        required = {"Object Id", "Tracked Object", "Motile Organism", "Good Track?"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"XLSX label file is missing required columns: "
                f"{sorted(missing_cols)}\n"
                f"  File           : {filepath!r}\n"
                f"  Columns found  : {list(df.columns)}"
            )

        has_diverges  = "Track Diverges" in df.columns
        has_too_short = "Too Short" in df.columns

        records: Dict[int, LabelRecord] = {}

        for _, row in df.iterrows():
            obj_id = int(row["Object Id"])

            # --- filter: must be tracked ---
            tracked = str(row["Tracked Object"]).strip().upper()
            if tracked != "YES":
                logger.debug(
                    "XLSX %r — skipping object %d: "
                    "'Tracked Object' = %r (not 'YES')",
                    filepath, obj_id, row["Tracked Object"],
                )
                continue

            # --- filter: must be a good track ---
            good_track = str(row["Good Track?"]).strip().upper()
            if good_track != "YES":
                logger.debug(
                    "XLSX %r — skipping object %d: "
                    "'Good Track?' = %r (not 'YES')",
                    filepath, obj_id, row["Good Track?"],
                )
                continue

            # --- label ---
            motile_cell = str(row["Motile Organism"]).strip()
            label = MOTILE if motile_cell == "X" else NOTMOTILE

            # --- optional metadata ---
            track_diverges = (
                str(row["Track Diverges"]).strip().upper() == "YES"
                if has_diverges else False
            )
            too_short = (
                str(row["Too Short"]).strip().upper() == "YES"
                if has_too_short else False
            )

            records[obj_id] = LabelRecord(
                label=label,
                track_diverges=track_diverges,
                too_short=too_short,
            )

        return records

    @staticmethod
    def parse_labels_csv(filepath: str) -> Dict[int, LabelRecord]:
        """
        Parse a CSV label file (active-learning / manually corrected format).

        Required columns:

        ==================  ================================================
        Column              Behaviour
        ==================  ================================================
        ``Object Id``       Integer object identifier.
        ``Bad Track``       Skip row if value is "YES".
        ``Expert Label``    "MOTILE" → 1, "NON-MOTILE" → 0,
                            empty / other → skip row.
        ==================  ================================================

        All other columns (``Track Length``, RF/LR model outputs, etc.)
        are read but ignored. ``track_diverges`` and ``too_short`` are
        always ``False`` — the CSV format does not carry that metadata.

        Skipped rows are logged at DEBUG level.

        Parameters
        ----------
        filepath : str
            Path to the .csv file.

        Returns
        -------
        dict[int, LabelRecord]

        Raises
        ------
        ValueError
            If any required column is missing.
        """
        df = pd.read_csv(filepath)
        df.columns = df.columns.str.strip()

        required = {"Object Id", "Bad Track", "Expert Label"}
        missing_cols = required - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"CSV label file is missing required columns: "
                f"{sorted(missing_cols)}\n"
                f"  File           : {filepath!r}\n"
                f"  Columns found  : {list(df.columns)}"
            )

        records: Dict[int, LabelRecord] = {}

        for _, row in df.iterrows():
            obj_id = int(row["Object Id"])

            # --- filter: bad track ---
            bad_track = str(row["Bad Track"]).strip().upper()
            if bad_track == "YES":
                logger.debug(
                    "CSV %r — skipping object %d: 'Bad Track' = YES",
                    filepath, obj_id,
                )
                continue

            # --- label ---
            expert_label = str(row["Expert Label"]).strip().upper()
            if expert_label == "MOTILE":
                label = MOTILE
            elif expert_label == "NON-MOTILE":
                label = NOTMOTILE
            else:
                logger.debug(
                    "CSV %r — skipping object %d: "
                    "'Expert Label' = %r (expected 'MOTILE' or 'NON-MOTILE')",
                    filepath, obj_id, row["Expert Label"],
                )
                continue

            records[obj_id] = LabelRecord(label=label)

        return records

    @staticmethod
    def parse_labels(filepath: str) -> Dict[int, LabelRecord]:
        """
        Dispatch to the correct label parser based on file extension.

        Parameters
        ----------
        filepath : str
            Path to a .xlsx or .csv label file.

        Returns
        -------
        dict[int, LabelRecord]

        Raises
        ------
        ValueError
            If the file extension is not ``.xlsx`` or ``.csv``.
        """
        ext = os.path.splitext(filepath)[1].lower()
        if ext == ".xlsx":
            return DataLoader.parse_labels_xlsx(filepath)
        if ext == ".csv":
            return DataLoader.parse_labels_csv(filepath)
        raise ValueError(
            f"Unsupported label file extension {ext!r}. "
            f"Expected '.xlsx' or '.csv'.\n  File: {filepath!r}"
        )

    # ------------------------------------------------------------------
    # File discovery
    # ------------------------------------------------------------------

    @staticmethod
    def find_paired_files(data_dir: str) -> List[Tuple[str, str, str]]:
        """
        Walk ``data_dir`` and pair each tracking .txt with its label file.

        Directory layout assumed::

            data_dir/
            ├── day_old/
            │   ├── 2-18-25_Image_1_trackStore.txt
            │   ├── 2-18-25_Image_1.xlsx        ← or .csv
            │   └── ...
            ├── week_old/
            └── mixed/

        Pairing logic
        -------------
        The session prefix is the tracking filename with ``_trackStore.txt``
        stripped. The label file must be named ``{prefix}.xlsx`` or
        ``{prefix}.csv`` in the **same directory**. Matching is exact —
        there is no partial or fuzzy matching.

        The age group is the name of the immediate subfolder directly under
        ``data_dir`` (e.g. ``"day_old"``). It is the same for every session
        file within that subfolder.

        Parameters
        ----------
        data_dir : str
            Root directory containing age-group subfolders.

        Returns
        -------
        list[tuple[str, str, str]]
            ``[(txt_path, label_path, age_group), ...]`` sorted
            deterministically (alphabetically by txt_path).

        Raises
        ------
        FileNotFoundError
            If a tracking file has no matching label file.

        Warns
        -----
        UserWarning
            If ``data_dir`` contains no tracking files at all.
        """
        pairs: List[Tuple[str, str, str]] = []

        for entry in sorted(os.scandir(data_dir), key=lambda e: e.name):
            if not entry.is_dir():
                continue
            age_group = entry.name

            for root, _dirs, files in os.walk(entry.path):
                for filename in sorted(files):
                    if not filename.endswith("_trackStore.txt"):
                        continue

                    txt_path = os.path.join(root, filename)
                    prefix   = filename[: -len("_trackStore.txt")]

                    # Look for matching label file — exactly one must exist
                    xlsx_path = os.path.join(root, prefix + ".xlsx")
                    csv_path  = os.path.join(root, prefix + ".csv")
                    has_xlsx  = os.path.isfile(xlsx_path)
                    has_csv   = os.path.isfile(csv_path)

                    if has_xlsx and has_csv:
                        raise ValueError(
                            f"Ambiguous label files: both .xlsx and .csv exist "
                            f"for the same session. Remove one.\n"
                            f"  Tracking file : {txt_path!r}\n"
                            f"  XLSX          : {xlsx_path!r}\n"
                            f"  CSV           : {csv_path!r}"
                        )

                    if not has_xlsx and not has_csv:
                        raise FileNotFoundError(
                            f"No label file found for tracking file.\n"
                            f"  Tracking file : {txt_path!r}\n"
                            f"  Searched for  : {xlsx_path!r}\n"
                            f"              and {csv_path!r}"
                        )

                    label_path = xlsx_path if has_xlsx else csv_path

                    pairs.append((txt_path, label_path, age_group))

        if not pairs:
            warnings.warn(
                f"No tracking files (*_trackStore.txt) found under "
                f"data_dir={data_dir!r}. "
                "Check that the directory exists and is structured correctly.",
                UserWarning,
                stacklevel=2,
            )

        return pairs

    # ------------------------------------------------------------------
    # Session loader
    # ------------------------------------------------------------------

    @staticmethod
    def load_session(
        txt_path: str,
        label_path: str,
        age_group: str,
    ) -> Dict[str, dict]:
        """
        Load and merge one session from its tracking and label files.

        This is the primary entry point for per-session loading. It:
        1. Calls ``parse_tracking_file`` on the .txt file.
        2. Calls ``parse_labels`` on the .xlsx/.csv file.
        3. Calls ``merge_labels`` to join them.

        No trajectory filtering is applied here — that is
        ``trajectory_qa.py``'s responsibility.

        Parameters
        ----------
        txt_path : str
            Path to the tracking .txt file.
        label_path : str
            Path to the .xlsx or .csv label file.
        age_group : str
            Age-group label inherited from the parent subfolder name.

        Returns
        -------
        dict[str, dict]
            ``{global_obj_id: {TRACKING_DATA, TRUE_LABEL, AGE_GROUP,
                               TRACK_DIVERGES, TOO_SHORT}}``
        """
        filename       = os.path.basename(txt_path)
        session_prefix = filename[: -len("_trackStore.txt")]

        tracking = DataLoader.parse_tracking_file(txt_path)
        labels   = DataLoader.parse_labels(label_path)
        session  = DataLoader.merge_labels(
            tracking, labels, session_prefix, age_group
        )

        n_motile    = sum(1 for v in session.values() if v[TRUE_LABEL] == MOTILE)
        n_nonmotile = sum(1 for v in session.values() if v[TRUE_LABEL] == NOTMOTILE)
        logger.info(
            "Loaded session %r — %d objects "
            "(%d motile, %d non-motile).",
            session_prefix, len(session), n_motile, n_nonmotile,
        )

        return session

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    @staticmethod
    def merge_labels(
        tracking: Dict[int, List[Tuple[int, int, int]]],
        labels: Dict[int, LabelRecord],
        session_prefix: str,
        age_group: str,
    ) -> Dict[str, dict]:
        """
        Join tracking observations with expert labels into a session dict.

        Object IDs are local per session (both tracking and label files
        start from 1). After merging, IDs are made globally unique:

            ``global_id = f"{session_prefix}_{int_obj_id}"``

        Unmatched objects are dropped with a WARNING that includes the
        session prefix, the object id, and the reason for dropping.

        Parameters
        ----------
        tracking : dict[int, list[tuple]]
            Output of ``parse_tracking_file``.
        labels : dict[int, LabelRecord]
            Output of ``parse_labels``.
        session_prefix : str
            Unique session identifier (tracking filename stem, without
            ``_trackStore.txt``).
        age_group : str
            Age-group label for all objects in this session.

        Returns
        -------
        dict[str, dict]
            ``{global_obj_id: {TRACKING_DATA, TRUE_LABEL, AGE_GROUP,
                               TRACK_DIVERGES, TOO_SHORT}}``
        """
        tracked_ids = set(tracking.keys())
        labeled_ids = set(labels.keys())

        # Objects with tracking data but no expert label
        for obj_id in sorted(tracked_ids - labeled_ids):
            logger.warning(
                "Session %r — dropping object %d: "
                "has tracking data but no entry in the label file.",
                session_prefix, obj_id,
            )

        # Objects in label file but no tracking data
        for obj_id in sorted(labeled_ids - tracked_ids):
            logger.warning(
                "Session %r — dropping object %d: "
                "present in label file but has no tracking data.",
                session_prefix, obj_id,
            )

        merged: Dict[str, dict] = {}
        for obj_id in sorted(tracked_ids & labeled_ids):
            global_id = f"{session_prefix}_{obj_id}"
            rec = labels[obj_id]
            merged[global_id] = {
                TRACKING_DATA:  tracking[obj_id],
                TRUE_LABEL:     rec.label,
                AGE_GROUP:      age_group,
                TRACK_DIVERGES: rec.track_diverges,
                TOO_SHORT:      rec.too_short,
            }

        return merged

    # ------------------------------------------------------------------
    # Train / test split
    # ------------------------------------------------------------------

    @staticmethod
    def split_train_test(
        labeled_obs: Dict[str, dict],
        ratio: float = 0.8,
        seed: int = 42,
    ) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        """
        Split a session's objects into train and test subsets.

        Uses ``sklearn.model_selection.train_test_split`` with
        ``random_state=seed``. This is isolated from Python's global
        ``random`` module — two calls with the same ``seed`` always
        produce identical splits regardless of what other random operations
        have run beforehand.

        Parameters
        ----------
        labeled_obs : dict[str, dict]
            Session dict as returned by ``load_session``.
        ratio : float
            Fraction of objects to assign to train. Default 0.8.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        tuple[dict, dict]
            ``(train_dict, test_dict)``
        """
        keys = list(labeled_obs.keys())
        train_keys, test_keys = train_test_split(
            keys,
            test_size=1.0 - ratio,
            random_state=seed,
        )
        train_dict = {k: labeled_obs[k] for k in train_keys}
        test_dict  = {k: labeled_obs[k] for k in test_keys}
        return train_dict, test_dict