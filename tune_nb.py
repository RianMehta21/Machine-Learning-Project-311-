"""Tune the mixed Naive Bayes model (naive_bayes.py) with grouped 5-fold CV.
Run: python tune_nb.py

  * alpha (Laplace pseudo-count for the Bernoulli and multinomial blocks)
    in {0.001, 0.003, 0.01, ..., 10}; extended if the best is at an edge
  * same shared folds (folds.csv); Featurizer re-fit on each training part
  * repeated with fold seeds 312 and 313
  * block ablation at the best alpha: which feature block carries the signal
Uses only the 738 train + val rows. No test rows.

Outputs: results/nb.csv, nb_summary.csv, nb_seeds.csv, nb_oof.csv,
nb_confusion.csv, nb_report.txt, figures/nb_alpha.png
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

import features
from common import (CLASSES, HERE, accuracy, assign_folds, confusion_matrix,
                    joint_assignment, load_trainval, macro_f1, per_class,
                    predict_labels, run_cv, summarize)
from naive_bayes import NaiveBayes, log_softmax

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]
EXTRA_SEEDS = [312, 313]


class BlockNB(NaiveBayes):
    """NB that only adds up the chosen feature blocks (for the ablation)."""
    def __init__(self, alpha, use):
        super().__init__(alpha=alpha)
        self.use = use

    def joint_log_proba(self, X):
        parts = self.block_log_likelihoods(X)
        return self.log_prior_[None, :] + sum(parts[b] for b in self.use)

    def predict_proba(self, X):
        return np.exp(log_softmax(self.joint_log_proba(X)))


def make_model(s):
    if "use" in s:
        return BlockNB(s["alpha"], s["use"])
    return NaiveBayes(alpha=s["alpha"])


def alpha_of(js):
    return json.loads(js)["alpha"]


def table_of(results):
    s = summarize(results)
    s.insert(0, "alpha", [alpha_of(i) for i in s.index])
    s["train_acc_std"] = results.groupby("settings")["train_acc"].std(ddof=1)
    return s.sort_values("alpha").reset_index(drop=True)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    df = load_trainval()
    print(f"Train + val rows: {len(df)} (respondents {df['id'].nunique()}, test rows used: 0)")

    grid = list(GRID)
    print("\n== Grid search on shared folds ==")
    while True:
        results, _ = run_cv("nb", make_model, [{"alpha": a} for a in grid], df=df,
                            save=False, verbose=False)
        table = table_of(results)
        best = float(table.loc[table["val_acc"].idxmax(), "alpha"])
        if best == min(grid) and best > 1e-6:
            grid = sorted(grid + [best / 3, best / 10]); continue
        if best == max(grid) and best < 1e4:
            grid = sorted(grid + [best * 3, best * 10]); continue
        break
    results.to_csv(os.path.join(RESULTS, "nb.csv"), index=False)
    table.to_csv(os.path.join(RESULTS, "nb_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.drop(columns="train_acc_std").to_string(index=False))
    print(f"\nBest alpha: {best:g}")

    print("\n== Other fold seeds ==")
    rows = [table.assign(fold_seed=311)]
    for seed in EXTRA_SEEDS:
        d = df.assign(fold=df["id"].map(assign_folds(df["id"], seed=seed)))
        r, _ = run_cv("nb", make_model, [{"alpha": a} for a in grid], df=d,
                      save=False, verbose=False)
        t = table_of(r).assign(fold_seed=seed)
        rows.append(t)
        top = t.loc[t["val_acc"].idxmax()]
        print(f"seed {seed}: best alpha {top['alpha']:g}, val acc {top['val_acc']:.3f}")
    seeds = pd.concat(rows, ignore_index=True)
    seeds.to_csv(os.path.join(RESULTS, "nb_seeds.csv"), index=False)
    avg = seeds.groupby("alpha")["val_acc"].mean()
    print(f"best alpha averaged over 3 seeds: {avg.idxmax():g} ({avg.max():.3f}); "
          f"alpha={best:g}: {avg[best]:.3f}")
    # selection rule shared by all models: best mean val acc over all 15 folds
    best = float(avg.idxmax())
    print(f"chosen alpha (best over 3 fold seeds x 5 folds): {best:g}")

    print(f"\n== Block ablation at alpha = {best:g} (which feature types matter) ==")
    combos = [["numeric"], ["binary"], ["text"], ["numeric", "binary"],
              ["binary", "text"], ["numeric", "text"], ["numeric", "binary", "text"]]
    r, _ = run_cv("nb", make_model, [{"alpha": best, "use": c} for c in combos], df=df,
                  save=False, verbose=False)
    s = summarize(r)
    for c in combos:
        key = json.dumps({"alpha": best, "use": c}, sort_keys=True)
        print(f"  {' + '.join(c):<24} val acc {s.loc[key, 'val_acc']:.3f} "
              f"± {s.loc[key, 'val_acc_std']:.3f}, macro-F1 {s.loc[key, 'val_macro_f1']:.3f}")

    print(f"\n== Out-of-fold diagnostics at alpha = {best:g} ==")
    _, oof = run_cv("nb", make_model, [{"alpha": best}], df=df, save=False, verbose=False)
    oof.to_csv(os.path.join(RESULTS, "nb_oof.csv"), index=False)
    pred = predict_labels(oof[CLASSES].to_numpy())
    print(f"OOF accuracy {accuracy(oof['label'], pred):.4f}, macro-F1 {macro_f1(oof['label'], pred):.4f}")
    cm = pd.DataFrame(confusion_matrix(oof["label"], pred),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    cm.to_csv(os.path.join(RESULTS, "nb_confusion.csv"))
    print(cm.to_string())
    print(per_class(oof["label"], pred).round(3).to_string())
    print(f"joint assignment OOF accuracy {accuracy(oof['label'], joint_assignment(oof)):.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.errorbar(table["alpha"], table["train_acc"], yerr=table["train_acc_std"], marker="o",
                color="black", linestyle="--", capsize=3, label="training")
    ax.errorbar(table["alpha"], table["val_acc"], yerr=table["val_acc_std"], marker="s",
                color="black", capsize=3, label="validation (5-fold CV)")
    ax.axvline(best, color="grey", linestyle=":", label=f"chosen $\\alpha$ = {best:g}")
    ax.set_xscale("log")
    ax.set_xlabel("smoothing pseudo-count $\\alpha$")
    ax.set_ylabel("accuracy")
    ax.set_title("Naive Bayes: accuracy vs. $\\alpha$ (mean $\\pm$ std over folds)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "nb_alpha.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    print(buf.getvalue())
    with open(os.path.join(RESULTS, "nb_report.txt"), "w") as f:
        f.write(buf.getvalue())
