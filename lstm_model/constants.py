# constants.py
# Single source of truth for all string keys and integer labels.
# No logic, no imports. Import this everywhere — never redefine locally.

# ---------------------------------------------------------------------------
# Motility labels
# ---------------------------------------------------------------------------
MOTILE    = 1
NOTMOTILE = 0

# ---------------------------------------------------------------------------
# Observation dictionary keys
# ---------------------------------------------------------------------------
TRACKING_DATA       = "tracking_data"
TRUE_LABEL          = "true_label"
PREDICTED_LABEL     = "predicted_label"
COVERAGE_RATIO      = "coverage_ratio"
AGE_GROUP           = "age_group"
TRACK_DIVERGES      = "track_diverges"
TOO_SHORT           = "too_short"
LOG_PROBS           = "log_probs"
MOTILE_LOG_PROBS    = "motile_log_probs"
NOTMOTILE_LOG_PROBS = "notmotile_log_probs"
FILTER_REASON       = "filter_reason"

# ---------------------------------------------------------------------------
# Feature types
# ---------------------------------------------------------------------------
DISPLACEMENT = "displacement"
EXTENDED     = "extended"

# ---------------------------------------------------------------------------
# Model types
# ---------------------------------------------------------------------------
OUTLIER  = "outlier"
BAYESIAN = "bayesian"

# ---------------------------------------------------------------------------
# Age groups  (must match subfolder names under data/)
# ---------------------------------------------------------------------------
DAY_OLD  = "day_old"
WEEK_OLD = "week_old"
MIXED    = "mixed"

# ---------------------------------------------------------------------------
# Label file formats
# ---------------------------------------------------------------------------
FMT_XLSX = "xlsx"
FMT_CSV  = "csv"

# ---------------------------------------------------------------------------
# Trajectory filter outcome reasons
# ---------------------------------------------------------------------------
FILTER_PASS          = "pass"
FILTER_SHORT         = "short_track"
FILTER_LATE_ENTRY    = "late_entry"
FILTER_EARLY_EXIT    = "early_exit"
FILTER_MISSING_FRAME = "missing_frames"
FILTER_ID_SWITCH     = "id_switch"

# ---------------------------------------------------------------------------
# Phase 2 — toxicity session metadata keys  (not used in Phase 1)
# ---------------------------------------------------------------------------
TOX_HOUR             = "tox_hour"
TOX_CONCENTRATION    = "tox_concentration"
TOX_TREATMENT        = "tox_treatment"
MOTILITY_FRACTION    = "motility_fraction"