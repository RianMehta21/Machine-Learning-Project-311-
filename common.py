"""Shared helpers for the CSC311 project: data, folds, metrics, CV loop.

Every model is evaluated the same way:

    from common import load_trainval, run_cv
    results = run_cv("softmax", make_model, settings_list)

`make_model(setting)` must return an object with fit(X, y) and
predict_proba(X), where predict_proba's columns are in CLASSES order.
Features come from features.Featurizer (fit on training folds only).
"""
import json
import os
import time
from itertools import permutations

import numpy as np
import pandas as pd

import features

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "csc311_project_training_202609.csv")
CLASSES = ["Baseball", "Basketball", "Soccer"]       # predict_proba column order
SEED = 311
N_FOLDS = 5


# ---------------------------------------------------------------- data

def load_all():
    """All 870 rows with short column names, plus `split` and `fold` columns.

    fold is -1 for the 44 test respondents.
    """
    df = features.load_data(DATA_FILE, os.path.join(HERE, "split.csv"),
                            os.path.join(HERE, "folds.csv"))
    df["label"] = df["label"].str.strip()
    return df


def load_trainval():
    """The 738 train + val rows used for cross-validation (no test rows)."""
    df = load_all()
    return df[df["split"] != "test"].reset_index(drop=True)


def assign_folds(ids, seed=SEED, n_folds=N_FOLDS):
    """Same rule as make_folds() in split.py; other seeds give the repeat-CV folds."""
    ids = np.sort(np.unique(ids))
    ids = np.random.default_rng(seed).permutation(ids)
    return dict(zip(ids, np.arange(len(ids)) % n_folds))


def labels_to_index(y):
    lookup = {c: i for i, c in enumerate(CLASSES)}
    return np.array([lookup[v] for v in y])


# ---------------------------------------------------------------- metrics

def confusion_matrix(y_true, y_pred):
    """Rows = true class, columns = predicted class, in CLASSES order."""
    t, p = labels_to_index(y_true), labels_to_index(y_pred)
    M = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(M, (t, p), 1)
    return M


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class(y_true, y_pred):
    """Precision, recall and F1 for each class."""
    M = confusion_matrix(y_true, y_pred)
    tp = np.diag(M).astype(float)
    precision = tp / np.maximum(M.sum(axis=0), 1)
    recall = tp / np.maximum(M.sum(axis=1), 1)
    f1 = np.where(precision + recall > 0,
                  2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    return pd.DataFrame({"precision": precision, "recall": recall, "f1": f1},
                        index=CLASSES)


def macro_f1(y_true, y_pred):
    return float(per_class(y_true, y_pred)["f1"].mean())


def predict_labels(proba):
    return np.array(CLASSES)[np.argmax(proba, axis=1)]


# ---------------------------------------------------------------- CV loop

def run_cv(model_name, make_model, settings_list, df=None, fold_col="fold",
           out_dir=os.path.join(HERE, "results"), save=True, verbose=True):
    """Grouped K-fold CV over a list of hyperparameter settings.

    Features are re-fitted on the training folds of each split, so the
    held-out fold never influences preprocessing. Returns (results, oof):
      results : one row per (setting, fold) in the agreed column format
      oof     : out-of-fold class probabilities for every setting
    """
    if df is None:
        df = load_trainval()
    rows, oof = [], []
    for k in sorted(df[fold_col].unique()):
        tr, va = df[df[fold_col] != k], df[df[fold_col] == k]
        fz = features.Featurizer().fit(tr)
        X_tr, X_va = fz.transform(tr), fz.transform(va)
        y_tr, y_va = tr["label"].to_numpy(), va["label"].to_numpy()
        for setting in settings_list:
            start = time.time()
            model = make_model(setting)
            model.fit(X_tr, y_tr)
            p_tr, p_va = model.predict_proba(X_tr), model.predict_proba(X_va)
            pred_tr, pred_va = predict_labels(p_tr), predict_labels(p_va)
            row = {"model": model_name,
                   "settings": json.dumps(setting, sort_keys=True),
                   "fold": int(k),
                   "train_acc": accuracy(y_tr, pred_tr),
                   "val_acc": accuracy(y_va, pred_va),
                   "val_macro_f1": macro_f1(y_va, pred_va),
                   "seconds": round(time.time() - start, 3)}
            row.update(getattr(model, "info", {}))
            rows.append(row)
            o = pd.DataFrame(p_va, columns=CLASSES)
            o.insert(0, "settings", row["settings"])
            o.insert(1, "id", va["id"].to_numpy())
            o.insert(2, "fold", int(k))
            o.insert(3, "label", y_va)
            oof.append(o)
        if verbose:
            print(f"  fold {k} done ({len(settings_list)} settings)")
    results, oof = pd.DataFrame(rows), pd.concat(oof, ignore_index=True)
    if save:
        os.makedirs(out_dir, exist_ok=True)
        results.to_csv(os.path.join(out_dir, f"{model_name}.csv"), index=False)
    return results, oof


def summarize(results):
    """Mean and std across folds for each setting, best val_acc first."""
    g = results.groupby("settings")
    out = pd.DataFrame({
        "train_acc": g["train_acc"].mean(),
        "val_acc": g["val_acc"].mean(),
        "val_acc_std": g["val_acc"].std(ddof=1),
        "val_macro_f1": g["val_macro_f1"].mean(),
        "val_macro_f1_std": g["val_macro_f1"].std(ddof=1),
    })
    return out.sort_values("val_acc", ascending=False)


def joint_assignment(oof):
    """Extra (not in proposal): give each respondent's 3 rows 3 different sports,
    choosing the assignment with the highest total log-probability."""
    preds = {}
    for _, g in oof.groupby("id"):
        if len(g) != 3:
            for idx, row in g.iterrows():
                preds[idx] = CLASSES[int(np.argmax(row[CLASSES].to_numpy()))]
            continue
        logp = np.log(g[CLASSES].to_numpy(dtype=float) + 1e-12)
        best = max(permutations(range(3)), key=lambda p: logp[[0, 1, 2], p].sum())
        for idx, k in zip(g.index, best):
            preds[idx] = CLASSES[k]
    return pd.Series(preds).reindex(oof.index).to_numpy()
