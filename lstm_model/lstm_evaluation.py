"""
lstm_evaluation.py — Evaluation protocols for the LSTM stack.

    evaluate_repeated_runs(sessions, config)  -> Table II LSTM row, Fig 7 LSTM curve
    evaluate_lofo(sessions, config)           -> Table III LSTM row

Kept separate from grid (repeat_experiment.py / lovo_experiment.py) and SVM
(svm_evaluation.py) on purpose: normalization is part of each method.

Run (settings are in the __main__ block at the bottom, like repeat_experiment.py):
    python src/lstm_evaluation.py

Default = same data path as grid/SVM: DataLoader + run_qa, per-session 80/20 via
DataLoader.split_train_test, seeds random_seed + i.
ICMLA reproduction = legacy loader, one pooled shuffle, seeds 42,123,256,789,1024
(four commented lines in the __main__ block).

Outputs (under config.output_dir, one numbered folder per call):
    repeated_<N>/seed_<s>/  best_model.keras, sequence_stats.json,
                            training_history.pkl, test_predictions.csv, run_config.json
    repeated_<N>/repeated_runs_summary.csv  (+ mean / std rows, pooled AP)
    lofo_<N>/fold_<k>_<file_id>/ ... predictions.csv
    lofo_<N>/lofo_summary.csv, lofo_aggregate.txt
Prediction CSVs use the shared per-object format:
    file_id, object_id, model, ground_truth, score, pred
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.utils import shuffle as sk_shuffle

from lstm_classifier import LSTMClassifier
from constants import MOTILE, TRUE_LABEL
from lstm_data_loader import Sessions, load, pool
from lstm_feature_extractor import find_max_seq_len
from lstm_visualization import plot_pr_curve, plot_training_history

MODEL_NAME = "LSTM"
METRICS = ("accuracy", "precision", "recall", "f1", "auc_pr")


# ─────────────────────────────────────────────────────────────────────────────
# Splits
# ─────────────────────────────────────────────────────────────────────────────

def split_pooled(all_data: Dict[str, dict], train_ratio: float, val_ratio: float, seed: int):
    """ICMLA LSTM split: shuffle every trajectory together (sklearn, random_state=seed),
    first train_ratio -> train+val, rest -> test; first val_ratio of train+val -> val."""
    keys = sk_shuffle(list(all_data.keys()), random_state=seed)
    cut = int(len(keys) * train_ratio)
    trainval, test = keys[:cut], keys[cut:]
    n_val = int(len(trainval) * val_ratio)
    val, train = trainval[:n_val], trainval[n_val:]
    pick = lambda ks: {k: all_data[k] for k in ks}
    return pick(train), pick(val), pick(test)


def split_per_session(sessions: Sessions, train_ratio: float, val_ratio: float, seed: int):
    """Same split as grid/SVM: DataLoader.split_train_test(session, ratio, seed) per
    session, pooled. Test sets are identical to the SVM's for the same seed.
    Val (for early stopping only) is carved from the pooled training part."""
    from data_parser import DataLoader

    train_pool, test = {}, {}
    for name, data in sessions:
        tr, te = DataLoader.split_train_test(data, ratio=train_ratio, seed=seed)
        if not tr or not te:
            print(f"WARNING: session {name} gave an empty train or test split — skipped")
            continue
        train_pool.update(tr)
        test.update(te)
    keys = sk_shuffle(list(train_pool.keys()), random_state=seed)
    n_val = int(len(keys) * val_ratio)
    val = {k: train_pool[k] for k in keys[:n_val]}
    train = {k: train_pool[k] for k in keys[n_val:]}
    return train, val, test


def split_train_val(pool_data: Dict[str, dict], val_ratio: float, seed: int):
    """LOFO: train pool -> (train, val)."""
    keys = sk_shuffle(list(pool_data.keys()), random_state=seed)
    n_val = max(1, int(len(keys) * val_ratio))
    return ({k: pool_data[k] for k in keys[n_val:]},
            {k: pool_data[k] for k in keys[:n_val]})


# ─────────────────────────────────────────────────────────────────────────────
# Metrics / IO helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, scores=None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                  zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m = {"n": int(len(y_true)), "accuracy": accuracy_score(y_true, y_pred),
         "precision": p, "recall": r, "f1": f1,
         "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}
    if scores is not None and len(np.unique(y_true)) == 2:
        m["auc_pr"] = float(average_precision_score(y_true, scores))
    else:
        m["auc_pr"] = float("nan")
    return m


def predictions_frame(clf: LSTMClassifier, data: Dict[str, dict]) -> pd.DataFrame:
    obj_ids, file_ids, y_true, prob = clf.predict_proba(data)
    return pd.DataFrame({
        "file_id": file_ids, "object_id": obj_ids, "model": MODEL_NAME,
        "ground_truth": y_true, "score": prob,
        "pred": (prob >= clf.config.threshold).astype(int),
    })


def next_run_dir(base: str, prefix: str) -> str:
    i = 1
    while os.path.exists(os.path.join(base, f"{prefix}_{i}")):
        i += 1
    return os.path.join(base, f"{prefix}_{i}")


def write_run_config(path: str, config, **extra) -> None:
    with open(path, "w") as f:
        json.dump({**asdict(config), **extra}, f, indent=2, default=str)


def mean_std_table(rows: List[dict], prefix: str, keys=METRICS) -> str:
    lines = [f"{'metric':<10} {'mean':>7} {'± std':>7}"]
    for k in keys:
        vals = np.array([r[f"{prefix}{k}"] for r in rows], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            lines.append(f"{k:<10} {vals.mean():>7.4f} {vals.std():>7.4f}")
    return "\n".join(lines)


def _counts(data):
    m = sum(r[TRUE_LABEL] == MOTILE for r in data.values())
    return f"{len(data)} (M={m}, NM={len(data) - m})"


# ─────────────────────────────────────────────────────────────────────────────
# Protocol 1 — repeated 80/20 runs  (Table II, Fig 7)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_repeated_runs(sessions: Sessions, config, out_dir: Optional[str] = None):
    """
    One model per seed. Std is population std (np.std, ddof=0).
    Returns (summary DataFrame, pooled test predictions DataFrame).
    """
    seeds = config.seeds or [config.random_seed + i for i in range(config.n_runs)]
    out_dir = out_dir or next_run_dir(config.output_dir, "repeated")
    os.makedirs(out_dir, exist_ok=True)

    all_data = pool(sessions)
    max_seq_len = find_max_seq_len(all_data)
    print(f"Repeated runs: seeds={seeds}  data={config.data_source}  split={config.split_mode}  "
          f"norm={config.normalization}  max_seq_len={max_seq_len}\n-> {out_dir}")

    rows, all_preds = [], []
    for i, seed in enumerate(seeds):
        if config.split_mode == "pooled":
            train, val, test = split_pooled(all_data, config.train_ratio, config.val_ratio, seed)
        elif config.split_mode == "per_session":
            train, val, test = split_per_session(sessions, config.train_ratio,
                                                 config.val_ratio, seed)
        else:
            raise ValueError("split_mode must be 'pooled' or 'per_session'")

        run_dir = os.path.join(out_dir, f"seed_{seed}")
        print(f"\n### run {i + 1}/{len(seeds)}  seed={seed}  "
              f"train={_counts(train)}  val={_counts(val)}  test={_counts(test)}")
        if LSTMClassifier.is_complete(run_dir, "test_predictions.csv"):
            print("  already finished — loading saved model/predictions (resume)")
            clf = LSTMClassifier.load(config, run_dir)
            te = pd.read_csv(os.path.join(run_dir, "test_predictions.csv"))
        else:
            os.makedirs(run_dir, exist_ok=True)
            write_run_config(os.path.join(run_dir, "run_config.json"), config,
                             protocol="repeated", seed=seed, max_seq_len=max_seq_len)
            clf = LSTMClassifier(config).fit(train, val, max_seq_len, out_dir=run_dir, seed=seed)
            te = predictions_frame(clf, test)
            te.insert(0, "seed", seed)
            te.to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)
            plot_training_history(run_dir)
        tr = predictions_frame(clf, train)
        all_preds.append(te)

        m_tr = compute_metrics(tr.ground_truth, tr.pred, tr.score)
        m_te = compute_metrics(te.ground_truth, te.pred, te.score)
        row = {"seed": seed, "epochs_run": len(clf.history.get("loss", []))}
        row.update({f"train_{k}": v for k, v in m_tr.items()})
        row.update({f"test_{k}": v for k, v in m_te.items()})
        rows.append(row)
        print(f"  train acc={m_tr['accuracy']:.4f} f1={m_tr['f1']:.4f} | "
              f"test acc={m_te['accuracy']:.4f} f1={m_te['f1']:.4f} AP={m_te['auc_pr']:.4f}")

    preds = pd.concat(all_preds, ignore_index=True)
    preds.to_csv(os.path.join(out_dir, "pooled_test_predictions.csv"), index=False)
    pooled_ap = average_precision_score(preds.ground_truth, preds.score)

    summary = pd.DataFrame(rows)
    num = summary.drop(columns="seed")
    summary = pd.concat([summary,
                         pd.DataFrame([{"seed": "mean", **num.mean().to_dict()}]),
                         pd.DataFrame([{"seed": "std", **num.std(ddof=0).to_dict()}])],
                        ignore_index=True)
    summary.to_csv(os.path.join(out_dir, "repeated_runs_summary.csv"), index=False)

    report = (f"LSTM repeated runs  [{config.data_source}, {config.split_mode}, "
              f"{config.normalization}]  "
              f"seeds={seeds}\n\nTRAIN\n{mean_std_table(rows, 'train_')}\n\n"
              f"TEST\n{mean_std_table(rows, 'test_')}\n\n"
              f"Pooled test AP (Fig 7) = {pooled_ap:.4f}   "
              f"positive rate = {preds.ground_truth.mean():.3f}\n")
    with open(os.path.join(out_dir, "repeated_runs_report.txt"), "w") as f:
        f.write(report)
    plot_pr_curve(out_dir)
    print("\n" + report)
    print(f"Plots: {out_dir}/pr_curve.png, seed_*/training_history.png")
    return summary, preds


# ─────────────────────────────────────────────────────────────────────────────
# Protocol 2 — leave-one-file-out  (Table III)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_lofo(sessions: Sessions, config, out_dir: Optional[str] = None):
    """
    Each session file is the test set once; the other files are pooled and
    split into train / val (config.val_ratio, config.lofo_seed). Normalization
    stats come from the fold's train part only. max_seq_len is fixed across
    folds (max over all sessions). Std is np.std (ddof=0).
    """
    if len(sessions) < 2:
        raise ValueError("LOFO needs at least 2 session files")
    out_dir = out_dir or next_run_dir(config.output_dir, "lofo")
    os.makedirs(out_dir, exist_ok=True)
    max_seq_len = find_max_seq_len(pool(sessions))
    write_run_config(os.path.join(out_dir, "run_config.json"), config,
                     protocol="lofo", max_seq_len=max_seq_len)
    print(f"LOFO: {len(sessions)} files  norm={config.normalization}  "
          f"val_ratio={config.val_ratio}  max_seq_len={max_seq_len}\n-> {out_dir}")

    rows = []
    for k, (held_name, test) in enumerate(sessions):
        train_pool = {}
        for name, data in sessions:
            if name != held_name:
                train_pool.update(data)
        train, val = split_train_val(train_pool, config.val_ratio, config.lofo_seed)

        fold_dir = os.path.join(out_dir, f"fold_{k + 1:02d}_{held_name}")
        print(f"\n### fold {k + 1}/{len(sessions)}  held-out={held_name}  "
              f"train={_counts(train)}  val={_counts(val)}  test={_counts(test)}")

        if LSTMClassifier.is_complete(fold_dir, "predictions.csv"):
            print("  already finished — loading saved model/predictions (resume)")
            clf = LSTMClassifier.load(config, fold_dir)
            te = pd.read_csv(os.path.join(fold_dir, "predictions.csv"))
        else:
            clf = LSTMClassifier(config).fit(train, val, max_seq_len, out_dir=fold_dir,
                                             seed=config.lofo_seed)
            te = predictions_frame(clf, test)
            te.to_csv(os.path.join(fold_dir, "predictions.csv"), index=False)
            plot_training_history(fold_dir)
        va = predictions_frame(clf, val)

        m_te = compute_metrics(te.ground_truth, te.pred, te.score)
        m_va = compute_metrics(va.ground_truth, va.pred, va.score)
        row = {"fold": k + 1, "file_id": held_name, "n_train": len(train),
               "n_val": len(val), "epochs_run": len(clf.history.get("loss", []))}
        row.update({f"test_{kk}": v for kk, v in m_te.items()})
        row.update({f"val_{kk}": v for kk, v in m_va.items()})
        rows.append(row)
        print(f"  test acc={m_te['accuracy']:.4f} f1={m_te['f1']:.4f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, "lofo_summary.csv"), index=False)

    lines = [f"LSTM LOFO  [{config.normalization}]  files={len(sessions)}", "",
             "TEST (held-out file), mean ± std over folds",
             mean_std_table(rows, "test_"), "", "Per fold:",
             f"{'fold':<5}{'file_id':<36}{'n':>5}{'acc':>8}{'f1':>8}"]
    for r in rows:
        lines.append(f"{r['fold']:<5}{r['file_id']:<36}{r['test_n']:>5}"
                     f"{r['test_accuracy']:>8.4f}{r['test_f1']:>8.4f}")
    report = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "lofo_aggregate.txt"), "w") as f:
        f.write(report)
    print("\n" + report)
    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Entry point — edit the settings below, then run:  python src/lstm_evaluation.py
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import LSTMConfig

    PROTOCOL   = "repeated"   # "repeated"  or "lofo" 
    RESUME_DIR = None         # after a crash: e.g. "C:/.../results/lstm/repeated_1"

    # --- Default: same data, QA and test splits as grid / SVM ---
    config = LSTMConfig(
        data_source   = "shared",        # data_parser + trajectory_qa
        split_mode    = "per_session",   # DataLoader.split_train_test per session
        normalization = "standard_scaler",   # sklearn StandardScaler (z-score); "demean" = ICMLA
        lstm_units    = 64,
        dense_units   = 16,
        dropout       = 0.1,
        learning_rate = 1e-3,
        batch_size    = 16,
        num_epochs    = 2,             # set to 2 for a quick smoke test
        early_stop_patience = 15,
        val_ratio     = 0.10,
        min_track_length              = 15,
        entry_margin_ratio            = 0.25,
        exit_margin_ratio             = 0.25,
        min_frames_for_exit_exception = 100,
        max_total_missing_frames      = 2,
        train_ratio   = 0.8,
        random_seed   = 42,              # seeds used: 42, 43, 44, 45, 46
        n_runs        = 5,
        data_dir      = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/data/control_icmla",
        output_dir    = "C:/Users/mushfika_rahman1/Documents/ostracod_motility/results/lstm",
    )

    # --- To reproduce the ICMLA LSTM runs instead, uncomment these 4 lines ---
    # config.data_source   = "legacy"                  # old LSTM loader
    # config.split_mode    = "pooled"                  # one shuffle over all trajectories
    # config.seeds         = [42, 123, 256, 789, 1024]
    # config.normalization = "demean"                  # ICMLA runs subtracted the mean only

    sessions = load(config)

    if PROTOCOL == "repeated":
        evaluate_repeated_runs(sessions, config, out_dir=RESUME_DIR)
    elif PROTOCOL == "lofo":
        evaluate_lofo(sessions, config, out_dir=RESUME_DIR)
    else:
        raise ValueError("PROTOCOL must be 'repeated' or 'lofo'")
