"""Tune the k-nearest-neighbours baseline with grouped 5-fold CV. Run: python tune_knn.py

Follows the proposal (Sections 2.1-2.3):
  * k-NN predicts the most common sport among the k most similar training
    responses, using Euclidean distance on the Featurizer's features
    (scikit-learn KNeighborsClassifier, uniform votes)
  * k in {1, 3, 5, ..., 25}; extended automatically if the best is at the top edge
  * same shared folds (folds.csv) as every other model; features re-fit per fold
  * repeated with two more fold seeds to check the choice is stable
Uses only the 738 train + val rows. The 132 test rows are never loaded here.

Outputs:
  results/knn.csv             one row per (k, fold), agreed format
  results/knn_summary.csv     mean / std per k
  results/knn_seeds.csv       the same grid on two other fold seeds
  results/knn_oof.csv         out-of-fold class probabilities at the best k
  results/knn_confusion.csv   confusion matrix at the best k
  results/knn_report.txt      everything printed below
  figures/knn_k.png           train vs validation accuracy against k
"""
import io
import json
import os
from contextlib import redirect_stdout

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from common import (CLASSES, HERE, accuracy, assign_folds, confusion_matrix,
                    joint_assignment, load_trainval, macro_f1, per_class,
                    predict_labels, run_cv, summarize)

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
GRID = list(range(1, 26, 2))          # 1, 3, ..., 25 (odd k avoids some ties)
EXTRA_SEEDS = [312, 313]
MAX_K = 301


def make_model(setting):
    return KNeighborsClassifier(n_neighbors=setting["k"])


def k_of(settings_json):
    return json.loads(settings_json)["k"]


def tune(df, grid):
    """Run the grid; while the best k is the largest tried, add 10 more odd k."""
    grid = sorted(grid)
    results, todo = [], list(grid)
    while todo:
        r, _ = run_cv("knn", make_model, [{"k": k} for k in todo], df=df,
                      save=False, verbose=True)
        results.append(r)
        best = k_of(summarize(pd.concat(results)).index[0])
        todo = []
        if best == max(grid) and best < MAX_K:
            todo = list(range(best + 2, best + 22, 2))
            print(f"  best k = {best} is at the edge -> adding k = {todo[0]}..{todo[-1]}")
            grid = sorted(grid + todo)
    return pd.concat(results, ignore_index=True), grid


def summary_table(results):
    s = summarize(results)
    s.insert(0, "k", [k_of(i) for i in s.index])
    s["train_acc_std"] = results.groupby("settings")["train_acc"].std(ddof=1)
    return s.sort_values("k").reset_index(drop=True)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    df = load_trainval()
    print(f"Train + val rows: {len(df)}  (respondents: {df['id'].nunique()}, "
          f"test rows used: 0)")

    # 1. main grid on the shared folds --------------------------------------
    print("\n== Grid search on shared folds (folds.csv) ==")
    results, grid = tune(df, GRID)
    results.to_csv(os.path.join(RESULTS, "knn.csv"), index=False)
    table = summary_table(results)
    table.to_csv(os.path.join(RESULTS, "knn_summary.csv"), index=False)
    best_k = int(table.loc[table["val_acc"].idxmax(), "k"])
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.drop(columns="train_acc_std").to_string(index=False))
    print(f"\nBest k: {best_k}  (searched k = {grid[0]}..{grid[-1]}, odd values)")

    # 2. repeat with different fold seeds ------------------------------------
    print("\n== Repeat with other fold seeds (same grid) ==")
    seed_rows = []
    for seed in EXTRA_SEEDS:
        fmap = assign_folds(df["id"], seed=seed)
        d = df.assign(fold=df["id"].map(fmap))
        r, _ = run_cv("knn", make_model, [{"k": k} for k in grid], df=d,
                      save=False, verbose=False)
        t = summary_table(r)
        t.insert(0, "fold_seed", seed)
        seed_rows.append(t)
        top = t.loc[t["val_acc"].idxmax()]
        print(f"seed {seed}: best k = {int(top['k'])}, val acc {top['val_acc']:.3f}")
    main_t = table.copy()
    main_t.insert(0, "fold_seed", 311)
    seeds = pd.concat([main_t] + seed_rows, ignore_index=True)
    seeds.to_csv(os.path.join(RESULTS, "knn_seeds.csv"), index=False)
    avg = seeds.groupby("k")["val_acc"].mean()
    print(f"best k averaged over the 3 seeds: {int(avg.idxmax())} "
          f"(mean val acc {avg.max():.3f}); k = {best_k}: {avg[best_k]:.3f}")

    # 3. out-of-fold diagnostics at the best k ------------------------------
    print(f"\n== Out-of-fold diagnostics at k = {best_k} ==")
    _, oof = run_cv("knn", make_model, [{"k": best_k}], df=df, save=False,
                    verbose=False)
    oof.to_csv(os.path.join(RESULTS, "knn_oof.csv"), index=False)
    pred = predict_labels(oof[CLASSES].to_numpy())
    print(f"OOF accuracy (all 738 rows predicted once): {accuracy(oof['label'], pred):.4f}")
    print(f"OOF macro-F1: {macro_f1(oof['label'], pred):.4f}")
    cm = pd.DataFrame(confusion_matrix(oof["label"], pred),
                      index=[f"true {c}" for c in CLASSES],
                      columns=[f"pred {c}" for c in CLASSES])
    print("\nConfusion matrix:\n" + cm.to_string())
    cm.to_csv(os.path.join(RESULTS, "knn_confusion.csv"))
    print("\nPer-class precision / recall / F1:\n"
          + per_class(oof["label"], pred).round(3).to_string())
    print(f"\n[extra, not in proposal] one-sport-per-row-per-respondent constraint: "
          f"OOF accuracy {accuracy(oof['label'], joint_assignment(oof)):.4f}")

    plot_k(table, best_k)
    print("\nSaved results/ and figures/")


def plot_k(table, best_k):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.errorbar(table["k"], table["train_acc"], yerr=table["train_acc_std"],
                marker="o", color="black", linestyle="--", capsize=3, label="training")
    ax.errorbar(table["k"], table["val_acc"], yerr=table["val_acc_std"],
                marker="s", color="black", capsize=3, label="validation (5-fold CV)")
    ax.axvline(best_k, color="grey", linestyle=":", label=f"best k = {best_k}")
    ax.set_xticks(table["k"])
    ax.set_xlabel("number of neighbours k")
    ax.set_ylabel("accuracy")
    ax.set_title("k-NN baseline: accuracy vs. k (mean $\\pm$ std over folds)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "knn_k.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(RESULTS, "knn_report.txt"), "w") as f:
        f.write(text)
