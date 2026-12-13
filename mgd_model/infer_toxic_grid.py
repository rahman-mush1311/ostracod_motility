"""
infer_toxin.py  (GRID: Bayesian + Outlier)  —  label-free inference on toxin files.

Place this in  mgd_model/  and run it from there:   python infer_toxin.py

What it does
------------
1. Trains the Bayesian and Outlier grid models on ALL 15 control files
   (no train/test split — this is the deployment model).
2. Walks the toxin folders (one folder per dose; hour is in each filename),
   loads each file WITHOUT labels, QA-filters it, self-normalizes it
   (per-session z-score, the same scheme grid training uses), and predicts.
3. Writes one row per object per model.

Normalization choice (documented): the grid models were trained on
per-session z-scored displacements, so each toxic file is z-scored by its OWN
statistics before scoring. (Alternative — reuse a control scaler — is the
LOFO-style scheme; switch only if you decide that is more appropriate.)

Output CSV columns:
    dose, hour, age, file, obj_id, model, pred, score
      model = grid_bayesian | grid_outlier
      pred  = 1 (motile) / 0 (non-motile)
      score = grid_bayesian: sum(motile logL) - sum(nonmotile logL)
              grid_outlier : blank (no natural score; paper draws no PR for it)
"""
import os
import re
import csv
import glob
import logging

from config import ExperimentConfig
from constants import (
    TRACKING_DATA, TRUE_LABEL, AGE_GROUP, TRACK_DIVERGES, TOO_SHORT,
    EXTENDED, BAYESIAN, OUTLIER,
    MOTILE_LOG_PROBS, NOTMOTILE_LOG_PROBS, PREDICTED_LABEL,
)
from data_parser import DataLoader
from trajectory_qa import run_qa
from feature_extraction import build_feature_records, fit_scaler, apply_scaler
from pipeline import load_and_qa_session, instantiate_model, setup_logging

# ============================ EDIT THESE ============================
CONTROL_DIR  = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla"        # 15 labeled control files (training)
TOXIC_ROOT   = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/toxin_study"                # one subfolder per dose; files inside
OUT_CSV      = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results/tox_study/grid_toxin_pred.csv"
FEATURE_TYPE = EXTENDED                        # 6D — must match the trained model
GRID         = 5                               # 5x5 — must match the trained model
MIN_TRACK    = 15                              # must match training QA
# ===================================================================

UNKNOWN = -1
logger = logging.getLogger(__name__)


def _cfg(model_type):
    return ExperimentConfig(
        model_type=model_type, feature_type=FEATURE_TYPE,
        grid_rows=GRID, grid_cols=GRID,
        min_track_length=MIN_TRACK, data_dir=CONTROL_DIR,
    )


def build_training_records(config):
    """All control objects (no split), per-session z-scored, then pooled."""
    pooled = []
    pairs = DataLoader.find_paired_files(config.data_dir)
    if not pairs:
        raise SystemExit(f"No control files under {config.data_dir!r}.")
    for txt, label, age in pairs:
        kept = load_and_qa_session(txt, label, age, config)
        raw = build_feature_records(kept, config.feature_type)
        if not raw:
            continue
        scaler = fit_scaler(raw)
        pooled.extend(apply_scaler(raw, scaler))
    logger.info("Training pool: %d feature records.", len(pooled))
    return pooled


def train_models():
    cfg_b = _cfg(BAYESIAN)
    train_recs = build_training_records(cfg_b)
    bayes = instantiate_model(cfg_b)
    bayes.fit(train_recs)
    outl = instantiate_model(_cfg(OUTLIER))
    outl.fit(train_recs)
    outl.select_threshold(train_recs)
    return bayes, outl, cfg_b


def age_from_folder(folder_name):
    # Read age from the folder label ("Days Old ..." / "Weeks Old ...").
    f = folder_name.lower()
    return "weeks_old" if "week" in f else ("days_old" if "day" in f else "unknown")


def parse_dose(folder_name):
    m = re.search(r'(\d+)\s*p+b+', folder_name, re.I)   # 60ppb / 60pbb / 0ppb ...
    return int(m.group(1)) if m else None


def parse_field(fname):
    m = re.search(r'_F(\d+)', fname, re.I)              # F1, F2, ...
    return "F" + m.group(1) if m else ""


def parse_hour(fname):
    m = re.search(r'(\d+(?:\.\d+)?)\s*hr', fname, re.I)  # 0Hr, 4Hr, 0.5Hr
    return float(m.group(1)) if m else None


def load_toxic_session(filepath, age):
    """Read x,y,frame into the model's session-dict shape, label unknown."""
    tracking = DataLoader.parse_tracking_file(filepath)
    prefix = os.path.basename(filepath)
    if prefix.endswith("_trackStore.txt"):
        prefix = prefix[:-len("_trackStore.txt")]
    return {
        f"{prefix}_{oid}": {
            TRACKING_DATA: obs, TRUE_LABEL: UNKNOWN, AGE_GROUP: age,
            TRACK_DIVERGES: False, TOO_SHORT: False,
        }
        for oid, obs in tracking.items()
    }


def _bayes_score(d):
    m, nm = d[MOTILE_LOG_PROBS], d[NOTMOTILE_LOG_PROBS]
    if not m or not nm:
        return ""
    return sum(m) - sum(nm)


def main():
    setup_logging()
    bayes, outl, cfg = train_models()
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    rows = []
    for dose_folder in sorted(os.listdir(TOXIC_ROOT)):
        dpath = os.path.join(TOXIC_ROOT, dose_folder)
        if not os.path.isdir(dpath):
            continue
        dose = parse_dose(dose_folder)
        age = age_from_folder(dose_folder)
        files = sorted(glob.glob(os.path.join(dpath, "*trackStore.txt")))
        logger.info("Dose folder %s (dose=%s, age=%s): %d files",
                    dose_folder, dose, age, len(files))
        for txt in files:
            fname = os.path.basename(txt)
            hour = parse_hour(fname)
            field = parse_field(fname)
            sess = load_toxic_session(txt, age)
            kept, _, _ = run_qa(sess, cfg)
            raw = build_feature_records(kept, cfg.feature_type)
            if not raw:
                logger.warning("No feature records for %s — skipping.", fname)
                continue
            scaler = fit_scaler(raw)                 # per-session self-normalization
            recs = apply_scaler(raw, scaler)
            bd = bayes.predict(recs)
            od = outl.predict(recs)
            for oid in bd:
                rows.append([dose, hour, field, age, fname, oid, "grid_bayesian",
                             bd[oid][PREDICTED_LABEL], _bayes_score(bd[oid])])
            for oid in od:
                rows.append([dose, hour, field, age, fname, oid, "grid_outlier",
                             od[oid][PREDICTED_LABEL], ""])

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dose", "hour", "field", "age", "file", "obj_id",
                    "model", "pred", "score"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()