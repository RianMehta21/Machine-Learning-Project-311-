"""Tune softmax regression (L2) with grouped 5-fold CV. Run: python tune_softmax.py

Follows the proposal (Sections 2.2-2.4):
  * lambda grid {1e-4, ..., 1e1}; extended automatically if the best is at an edge
  * learning rate = largest of {0.5, 0.1, 0.01} with a steadily decreasing cost
  * full-batch GD, <= 3000 iterations, early stop when improvement < 1e-6
  * same shared folds (folds.csv) as every other model; features re-fit per fold
  * repeated with two more fold seeds to check the choice is stable
Uses only the 738 train + val rows. The 132 test rows are never loaded here.

Outputs:
  results/softmax.csv               one row per (lambda, fold), agreed format
  results/softmax_summary.csv       mean / std per lambda
  results/softmax_seeds.csv         the same grid on two other fold seeds
  results/softmax_oof.csv           out-of-fold probabilities at the best lambda
  results/softmax_top_features.csv  largest weights per sport (fit on all 738 rows)
  results/softmax_report.txt        everything printed below
  figures/softmax_lambda.png        train vs validation accuracy against lambda
  figures/softmax_lr.png            cost curves behind the learning-rate choice
"""
import io
import json
import os
from contextlib import redirect_stdout
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import features
from common import (CLASSES, HERE, accuracy, assign_folds, confusion_matrix,
                    load_trainval, macro_f1, per_class, predict_labels, run_cv,
                    summarize)
from softmax import LR_CANDIDATES, SoftmaxRegression, one_hot

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1]
EXTRA_SEEDS = [312, 313]


def make_model(setting):
    return SoftmaxRegression(lam=setting["lam"])


def lam_of(settings_json):
    return json.loads(settings_json)["lam"]


def tune(df, grid, verbose=True):
    """Run the grid; while the best lambda is at an edge, extend and rerun."""
    grid = sorted(grid)
    results = []
    todo = list(grid)
    while todo:
        r, _ = run_cv("softmax", make_model, [{"lam": l} for l in todo],
                      df=df, save=False, verbose=verbose)
        results.append(r)
        summary = summarize(pd.concat(results))
        best = lam_of(summary.index[0])
        todo = []
        if best == min(grid) and best > 1e-8:
            todo = [best / 10]
        elif best == max(grid) and best < 1e4:
            todo = [best * 10]
        if todo:
            print(f"  best lambda {best:g} is at the edge -> adding {todo[0]:g}")
            grid = sorted(grid + todo)
    return pd.concat(results, ignore_index=True), grid


def summary_table(results):
    s = summarize(results)
    extra = results.groupby("settings").agg(
        lr=("lr", lambda v: "/".join(f"{x:g}" for x in sorted(set(v)))),
        mean_iter=("n_iter", "mean"),
        hit_max_iter=("hit_max_iter", "sum"))
    s = s.join(extra)
    s.insert(0, "lam", [lam_of(i) for i in s.index])
    return s.sort_values("lam").reset_index(drop=True)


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


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    df = load_trainval()
    print(f"Train + val rows: {len(df)}  (respondents: {df['id'].nunique()}, "
          f"test rows used: 0)")

    # 1. main grid on the shared folds --------------------------------------
    print("\n== Grid search on shared folds (folds.csv) ==")
    results, grid = tune(df, GRID)
    results.to_csv(os.path.join(RESULTS, "softmax.csv"), index=False)
    table = summary_table(results)
    table.to_csv(os.path.join(RESULTS, "softmax_summary.csv"), index=False)
    best_lam = table.loc[table["val_acc"].idxmax(), "lam"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    print(f"\nBest lambda: {best_lam:g}  (searched {', '.join(f'{g:g}' for g in grid)})")

    # 2. repeat with different fold seeds ------------------------------------
    print("\n== Repeat with other fold seeds (same grid) ==")
    seed_rows = []
    for seed in EXTRA_SEEDS:
        fmap = assign_folds(df["id"], seed=seed)
        d = df.assign(fold=df["id"].map(fmap))
        r, _ = run_cv("softmax", make_model, [{"lam": l} for l in grid],
                      df=d, save=False, verbose=False)
        t = summary_table(r)
        t.insert(0, "fold_seed", seed)
        seed_rows.append(t)
        print(f"seed {seed}: best lambda {t.loc[t['val_acc'].idxmax(), 'lam']:g}, "
              f"val acc " + ", ".join(f"{l:g}:{a:.3f}" for l, a in zip(t['lam'], t['val_acc'])))
    main_t = table.copy()
    main_t.insert(0, "fold_seed", 311)
    seeds = pd.concat([main_t] + seed_rows, ignore_index=True)
    seeds.to_csv(os.path.join(RESULTS, "softmax_seeds.csv"), index=False)
    avg = seeds.groupby("lam")["val_acc"].mean()
    print("mean val acc over the 3 seeds: "
          + ", ".join(f"{l:g}:{a:.3f}" for l, a in avg.items()))

    # 3. out-of-fold diagnostics at the best lambda -------------------------
    print(f"\n== Out-of-fold diagnostics at lambda = {best_lam:g} ==")
    _, oof = run_cv("softmax", make_model, [{"lam": best_lam}], df=df,
                    save=False, verbose=False)
    oof.to_csv(os.path.join(RESULTS, "softmax_oof.csv"), index=False)
    pred = predict_labels(oof[CLASSES].to_numpy())
    print(f"OOF accuracy (all 738 rows predicted once): {accuracy(oof['label'], pred):.4f}")
    print(f"OOF macro-F1: {macro_f1(oof['label'], pred):.4f}")
    cm = pd.DataFrame(confusion_matrix(oof["label"], pred),
                      index=[f"true {c}" for c in CLASSES],
                      columns=[f"pred {c}" for c in CLASSES])
    print("\nConfusion matrix:\n" + cm.to_string())
    cm.to_csv(os.path.join(RESULTS, "softmax_confusion.csv"))
    print("\nPer-class precision / recall / F1:\n"
          + per_class(oof["label"], pred).round(3).to_string())
    joint = joint_assignment(oof)
    print(f"\n[extra, not in proposal] one-sport-per-row-per-respondent constraint: "
          f"OOF accuracy {accuracy(oof['label'], joint):.4f}")

    # 4. what the model learned: biggest weights per sport (all 738 rows) ----
    fz = features.Featurizer().fit(df)
    X = fz.transform(df)
    model = SoftmaxRegression(lam=best_lam).fit(X, df["label"].to_numpy())
    names = np.array(fz.feature_names)
    top = []
    for k, c in enumerate(CLASSES):
        order = np.argsort(-model.W_[:, k])[:12]
        top += [{"sport": c, "rank": r + 1, "feature": names[j],
                 "weight": round(float(model.W_[j, k]), 4)}
                for r, j in enumerate(order)]
    top = pd.DataFrame(top)
    top.to_csv(os.path.join(RESULTS, "softmax_top_features.csv"), index=False)
    print("\nTop features per sport (fit on all 738 train+val rows):")
    for c in CLASSES:
        t = top[top["sport"] == c]
        print(f"  {c}: " + ", ".join(t["feature"].head(8)))
    print(f"  (training info: lr {model.info['lr']}, iterations {model.info['n_iter']})")

    # 5. figures ---------------------------------------------------------------
    plot_lambda(table, best_lam)
    plot_lr(df, best_lam, max(grid))
    print("\nSaved results/ and figures/")


def plot_lambda(table, best_lam):
    g = pd.read_csv(os.path.join(RESULTS, "softmax.csv"))
    g["lam"] = g["settings"].apply(lam_of)
    tr_std = g.groupby("lam")["train_acc"].std(ddof=1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.errorbar(table["lam"], table["train_acc"], yerr=tr_std.reindex(table["lam"]).values,
                marker="o", color="black", linestyle="--", capsize=3, label="training")
    ax.errorbar(table["lam"], table["val_acc"], yerr=table["val_acc_std"],
                marker="s", color="black", capsize=3, label="validation (5-fold CV)")
    ax.axvline(best_lam, color="grey", linestyle=":", label=f"best $\\lambda$ = {best_lam:g}")
    ax.set_xscale("log")
    ax.set_xlabel("L2 strength $\\lambda$ (log scale)")
    ax.set_ylabel("accuracy")
    ax.set_title("Softmax regression: accuracy vs. $\\lambda$ (mean $\\pm$ std over folds)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "softmax_lambda.png"), dpi=200)
    plt.close(fig)


def plot_lr(df, best_lam, big_lam):
    """Cost curves on fold 0 for each candidate learning rate."""
    tr = df[df["fold"] != 0]
    fz = features.Featurizer().fit(tr)
    X, y = fz.transform(tr), tr["label"].to_numpy()
    styles = {0.5: "-", 0.1: "--", 0.01: ":"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, lam in zip(axes, [best_lam, big_lam]):
        for lr in LR_CANDIDATES:
            m = SoftmaxRegression(lam=lam, lr=lr).fit(X, y)
            h = m.history_
            label = f"lr {lr}" + ("" if m.info["lr_steady"] else " (cost rose: rejected)")
            ax.plot(np.arange(1, len(h) + 1), h, styles[lr], color="black", label=label)
        ax.set_xscale("log")
        if lam == best_lam:
            ax.set_ylim(0.3, 1.15)
        else:
            ax.set_ylim(1.07, 1.13)
        ax.set_xlabel("iteration + 1 (log scale)")
        ax.set_ylabel("training cost")
        ax.set_title(f"$\\lambda$ = {lam:g} (fold 0)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "softmax_lr.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(RESULTS, "softmax_report.txt"), "w") as f:
        f.write(text)
