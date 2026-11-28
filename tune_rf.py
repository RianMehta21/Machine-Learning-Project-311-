"""Random forest grid on the shared CV setup, in the same format as the other
models (uses Rian's random_forest.py settings). Run: python tune_rf.py

  * grid: n_estimators {100, 300, 500} x max_depth {4, 8, 16, None}
          x max_features {sqrt, 0.2} x min_samples_leaf {1, 3, 5}  (72 settings)
  * shared folds (folds.csv) plus fold seeds 312 and 313; Featurizer re-fit per fold
Outputs: results/rf.csv, rf_summary.csv, rf_seeds.csv, rf_oof.csv,
rf_confusion.csv, rf_report.txt, figures/rf_depth.png
"""
import io
import itertools
import json
import os
from contextlib import redirect_stdout

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CLASSES, HERE, accuracy, assign_folds, confusion_matrix,
                    joint_assignment, load_trainval, macro_f1, per_class,
                    predict_labels, run_cv, summarize)
from random_forest import GRID, make_rf

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
SETTINGS = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def norm(v):
    """Comparable text for a grid value (None/NaN -> 'None', 300.0 -> '300')."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    if isinstance(v, float) and v.is_integer() and v > 1:
        return str(int(v))
    return str(v)


def match(table, s, keys):
    m = np.ones(len(table), dtype=bool)
    for k in keys:
        m &= table[k].map(norm).to_numpy() == norm(s[k])
    return table[m]


def make_model(s):
    return make_rf(**s)


def table_of(results):
    s = summarize(results)
    s["train_acc_std"] = results.groupby("settings")["train_acc"].std(ddof=1)
    p = pd.DataFrame([json.loads(i) for i in s.index], index=s.index)
    return pd.concat([p, s], axis=1).reset_index()


def main():
    os.makedirs(RESULTS, exist_ok=True)
    df = load_trainval()
    print(f"Train + val rows: {len(df)} (test rows used: 0); {len(SETTINGS)} settings")
    tables, all_r = [], []
    for seed in [311, 312, 313]:
        d = df if seed == 311 else df.assign(fold=df["id"].map(assign_folds(df["id"], seed=seed)))
        r, _ = run_cv("rf", make_model, SETTINGS, df=d, save=False, verbose=False)
        all_r.append(r.assign(fold_seed=seed))
        t = table_of(r).assign(fold_seed=seed)
        tables.append(t)
        top = t.sort_values("val_acc", ascending=False).iloc[0]
        print(f"seed {seed}: best {top['settings']} val acc {top['val_acc']:.4f}")
    pd.concat(all_r).query("fold_seed == 311").drop(columns="fold_seed").to_csv(
        os.path.join(RESULTS, "rf.csv"), index=False)
    seeds = pd.concat(tables, ignore_index=True)
    seeds.to_csv(os.path.join(RESULTS, "rf_seeds.csv"), index=False)
    main_t = tables[0].sort_values("val_acc", ascending=False)
    main_t.to_csv(os.path.join(RESULTS, "rf_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.4f}".format):
        print("\nTop 10 on shared folds:")
        print(main_t.drop(columns=["settings", "fold_seed"]).head(10).to_string(index=False))
    avg = seeds.groupby("settings")["val_acc"].mean().sort_values(ascending=False)
    best = avg.index[0]
    print("\nTop 5 averaged over 3 fold seeds:")
    print(avg.head(5).round(4).to_string())
    print(f"chosen (best over 3 fold seeds x 5 folds): {best}")
    s = json.loads(best)

    # one-at-a-time sensitivity around the chosen setting (shared folds)
    print("\nVarying one hyperparameter at a time from the chosen setting (shared folds):")
    for k in GRID:
        sub = match(main_t, s, [o for o in GRID if o != k])
        print(f"  {k}: " + ", ".join(f"{norm(v)}->{a:.3f}" for v, a in
                                      zip(sub[k], sub["val_acc"])))

    _, oof = run_cv("rf", make_model, [s], df=df, save=False, verbose=False)
    oof.to_csv(os.path.join(RESULTS, "rf_oof.csv"), index=False)
    pred = predict_labels(oof[CLASSES].to_numpy())
    print(f"\nOOF accuracy {accuracy(oof['label'], pred):.4f}, macro-F1 {macro_f1(oof['label'], pred):.4f}")
    cm = pd.DataFrame(confusion_matrix(oof["label"], pred),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    cm.to_csv(os.path.join(RESULTS, "rf_confusion.csv"))
    print(cm.to_string())
    print(per_class(oof["label"], pred).round(3).to_string())
    print(f"joint assignment OOF accuracy {accuracy(oof['label'], joint_assignment(oof)):.4f}")

    # depth curve with the other settings fixed at the chosen values
    sub = match(main_t, s, ["n_estimators", "max_features", "min_samples_leaf"])
    sub = sub.assign(d=sub["max_depth"].fillna(64)).sort_values("d")
    labels = ["None" if pd.isna(v) else str(int(v)) for v in sub["max_depth"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = range(len(sub))
    ax.errorbar(x, sub["train_acc"], yerr=sub["train_acc_std"], marker="o", color="black",
                linestyle="--", capsize=3, label="training")
    ax.errorbar(x, sub["val_acc"], yerr=sub["val_acc_std"], marker="s", color="black",
                capsize=3, label="validation (5-fold CV)")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_xlabel("max depth (None = grow until leaves are pure)")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Random forest: accuracy vs. depth ({s['n_estimators']} trees, "
                 f"max_features={s['max_features']}, leaf={s['min_samples_leaf']})", fontsize=9)
    ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "rf_depth.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    print(buf.getvalue())
    with open(os.path.join(RESULTS, "rf_report.txt"), "w") as f:
        f.write(buf.getvalue())
