"""
infer_toxin.py  (SVM)  —  label-free inference on toxin files.

Place this in  svm/  and run it from there:   python infer_toxin.py

What it does
------------
1. Trains the SVM on ALL 15 control files (uses your svm/config.py defaults —
   kernel / C / gamma and perform_hyperparam_search as you saved them; it does
   NOT re-run the hyperparameter search).
2. Walks the toxin folders (one folder per dose; hour in each filename), loads
   each file WITHOUT labels, QA-filters it, builds the 23-feature matrix, and
   predicts. The SVM's StandardScaler (fit on control during training) is applied
   automatically inside predict — the correct scheme for SVM.
3. Writes one row per object.

Output CSV columns:
    dose, hour, age, file, obj_id, model, pred, score
      model = svm
      pred  = 1 (motile) / 0 (non-motile)
      score = P(motile)   (from predict_proba)
"""
import os
import re
import csv
import glob
import logging

import numpy as np

from config import ExperimentConfig
from constants import TRACKING_DATA, TRUE_LABEL, AGE_GROUP, TRACK_DIVERGES, TOO_SHORT
from data_parser import DataLoader
from trajectory_qa import run_qa
from feature_extraction import build_feature_matrix
from svm_classifier import SVMClassifier
from pipeline import load_all_sessions

# ============================ EDIT THESE ============================
CONTROL_DIR = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla"        # 15 labeled control files (training)
TOXIC_ROOT  = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/toxin_study"                # one subfolder per dose; files inside
OUT_CSV     = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results/tox_study/svm_toxin_pred.csv"
MIN_TRACK   = 15                              # must match training QA
# ===================================================================

UNKNOWN = -1
logger = logging.getLogger(__name__)


def train_svm():
    cfg = ExperimentConfig(min_track_length=MIN_TRACK)
    cfg.data_dir = CONTROL_DIR                  # data_dir is a plain attribute in svm/config.py, not a constructor arg
    sessions = load_all_sessions(cfg)          # QA'd control sessions
    Xs, ys = [], []
    for _name, sess in sessions:
        X, y, _ids = build_feature_matrix(sess)
        if len(y):
            Xs.append(X)
            ys.append(y)
    if not Xs:
        raise SystemExit(f"No control features built from {CONTROL_DIR!r}.")
    X_train = np.vstack(Xs)
    y_train = np.concatenate(ys)
    logger.info("SVM training on %d control objects.", len(y_train))
    clf = SVMClassifier(cfg)
    clf.train(X_train, y_train)
    return clf, cfg


def age_from_folder(folder_name):
    f = folder_name.lower()
    return "weeks_old" if "week" in f else ("days_old" if "day" in f else "unknown")


def parse_dose(folder_name):
    m = re.search(r'(\d+)\s*p+b+', folder_name, re.I)
    return int(m.group(1)) if m else None


def parse_hour(fname):
    m = re.search(r'(\d+(?:\.\d+)?)\s*hr', fname, re.I)
    return float(m.group(1)) if m else None


def parse_field(fname):
    m = re.search(r'_F(\d+)', fname, re.I)
    return "F" + m.group(1) if m else ""


def load_toxic_session(filepath, age):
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


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s  %(levelname)-8s %(name)s — %(message)s")
    clf, cfg = train_svm()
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
            X, _y, ids = build_feature_matrix(kept)
            if X.shape[0] == 0:
                logger.warning("No features for %s — skipping.", fname)
                continue
            y_pred, y_prob = clf.predict(X)          # scaler applied inside
            for oid, p, s in zip(ids, y_pred, y_prob):
                rows.append([dose, hour, field, age, fname, oid, "svm", int(p), float(s)])

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dose", "hour", "field", "age", "file", "obj_id",
                    "model", "pred", "score"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()