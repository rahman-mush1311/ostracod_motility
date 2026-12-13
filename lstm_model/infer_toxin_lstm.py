"""
infer_toxin.py  (LSTM)  —  retrain on control, then infer on toxin (label-free).

Place in  lstm_model/  and run from there:   python infer_toxin.py

Safe to leave running unattended:
  * Training saves progress continuously — best_model.keras (best epoch so far),
    training_log.csv (one row per epoch), and sequence_stats.json / history at the end.
  * RESUMABLE: if RUN_DIR already holds a finished model (best_model.keras +
    sequence_stats.json), the script LOADS it and skips straight to inference.
    So if it finishes training and you re-run, it won't retrain.

Outputs:
  RUN_DIR/best_model.keras, sequence_stats.json, training_history.pkl, training_log.csv
  OUT_CSV   one row per toxic object: dose,hour,field,age,file,obj_id,model,pred,score
"""
import os
import re
import csv
import glob
import logging

from config import LSTMConfig
from constants import TRACKING_DATA, TRUE_LABEL, AGE_GROUP, TRACK_DIVERGES, TOO_SHORT
from data_parser import DataLoader
from trajectory_qa import run_qa
from lstm_data_loader import load as load_sessions, pool
from lstm_feature_extractor import find_max_seq_len
from lstm_evaluation import split_train_val
from lstm_classifier import LSTMClassifier

# ============================ EDIT THESE ============================
CONTROL_DIR = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla"              # 15 labeled control files
TOXIC_ROOT  = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/toxin_study"                 # per-dose subfolders
RUN_DIR     = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/lstm_model/lstm_run"          # trained model saved here (resume point)
OUT_CSV     = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results/tox_study/lstm_toxin_pred.csv"
SEED        = 42
# ===================================================================

UNKNOWN = -1
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s %(message)s")
log = logging.getLogger(__name__)


def get_model(config):
    """Load a finished model from RUN_DIR if present, else train and save it."""
    finished = (os.path.exists(os.path.join(RUN_DIR, "best_model.keras")) and
                os.path.exists(os.path.join(RUN_DIR, "sequence_stats.json")))
    if finished:
        log.info("Found trained LSTM in %s — loading it, skipping retraining.", RUN_DIR)
        return LSTMClassifier.load(config, RUN_DIR)

    log.info("Training LSTM on control data: %s", config.data_dir)
    sessions = load_sessions(config)            # shared loader: find_paired -> load -> QA
    all_data = pool(sessions)
    max_seq_len = find_max_seq_len(all_data)
    train, val = split_train_val(all_data, config.val_ratio, SEED)
    log.info("train=%d  val=%d  max_seq_len=%d  (this is the slow step)",
             len(train), len(val), max_seq_len)
    clf = LSTMClassifier(config)
    clf.fit(train, val, max_seq_len, out_dir=RUN_DIR, seed=SEED)
    log.info("Training done, model saved to %s", RUN_DIR)
    return clf


# ---- metadata from folder / filename (same rules as grid & SVM scripts) ----
def parse_dose(folder):
    m = re.search(r'(\d+)\s*p+b+', folder, re.I)
    return int(m.group(1)) if m else None


def age_from_folder(folder):
    f = folder.lower()
    return "weeks_old" if "week" in f else ("days_old" if "day" in f else "unknown")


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
    config = LSTMConfig(data_dir=CONTROL_DIR, random_seed=SEED)
    clf = get_model(config)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    rows = []
    for dose_folder in sorted(os.listdir(TOXIC_ROOT)):
        dpath = os.path.join(TOXIC_ROOT, dose_folder)
        if not os.path.isdir(dpath):
            continue
        dose = parse_dose(dose_folder)
        age = age_from_folder(dose_folder)
        files = sorted(glob.glob(os.path.join(dpath, "*trackStore.txt")))
        log.info("Dose folder %s (dose=%s, age=%s): %d files",
                 dose_folder, dose, age, len(files))
        for txt in files:
            fname = os.path.basename(txt)
            hour = parse_hour(fname)
            field = parse_field(fname)
            sess = load_toxic_session(txt, age)
            kept, _, _ = run_qa(sess, config)
            if not kept:
                log.warning("No objects pass QA for %s — skipping.", fname)
                continue
            obj_ids, _y_true, y_pred, scores = clf.predict_labels_scores(kept)
            for oid, p, s in zip(obj_ids, y_pred, scores):
                rows.append([dose, hour, field, age, fname, oid, "lstm", int(p), float(s)])

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dose", "hour", "field", "age", "file", "obj_id",
                    "model", "pred", "score"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_CSV}")


if __name__ == "__main__":
    main()