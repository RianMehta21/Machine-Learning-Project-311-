"""Compare the tuned models on the same folds. Run after the tune_*.py scripts:
python compare_models.py   ->  results/comparison.csv, comparison_report.txt,
                               figures/compare_folds.png
Uses only out-of-fold (validation) results; no test rows.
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

from common import (CLASSES, HERE, accuracy, joint_assignment, macro_f1, per_class,
                    predict_labels)

R = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")


def rf_choice():
    for line in open(os.path.join(R, "rf_report.txt")):
        if line.startswith("chosen"):
            return json.loads(line.split(": ", 1)[1])


MODELS = {   # name -> (results file, seeds file, key column(s), chosen setting)
    "Softmax regression": ("softmax", {"lam": 0.01}),
    "Naive Bayes": ("nb", {"alpha": 0.3}),
    "Random forest": ("rf", rf_choice()),
    "k-NN (baseline)": ("knn", {"k": 19}),
}


def seed_mean(name, setting):
    s = pd.read_csv(os.path.join(R, f"{name}_seeds.csv"))
    if name == "rf":
        s = s[s["settings"] == json.dumps(setting, sort_keys=True)]
    else:
        (k, v), = setting.items()
        s = s[np.isclose(s[k], v)]
    return s.sort_values("fold_seed")["val_acc"].to_numpy()


def main():
    rows, folds, oofs = [], {}, {}
    for title, (name, setting) in MODELS.items():
        res = pd.read_csv(os.path.join(R, f"{name}.csv"))
        res = res[res["settings"] == json.dumps(setting, sort_keys=True)].sort_values("fold")
        oof = pd.read_csv(os.path.join(R, f"{name}_oof.csv"))
        oof = oof[oof["settings"] == json.dumps(setting, sort_keys=True)].reset_index(drop=True)
        assert len(res) == 5 and len(oof) == 738, (name, len(res), len(oof))
        pred = predict_labels(oof[CLASSES].to_numpy())
        pc = per_class(oof["label"], pred)
        sm = seed_mean(name, setting)
        folds[title], oofs[title] = res["val_acc"].to_numpy(), oof
        rows.append({"model": title, "setting": json.dumps(setting),
                     "train_acc": res["train_acc"].mean(),
                     "val_acc": res["val_acc"].mean(), "val_acc_std": res["val_acc"].std(ddof=1),
                     "val_macro_f1": res["val_macro_f1"].mean(),
                     "seed_312": sm[1], "seed_313": sm[2], "mean_3_seeds": sm.mean(),
                     **{f"f1_{c}": pc.loc[c, "f1"] for c in CLASSES},
                     **{f"recall_{c}": pc.loc[c, "recall"] for c in CLASSES},
                     "oof_joint_acc": accuracy(oof["label"], joint_assignment(oof))})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(R, "comparison.csv"), index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(table.drop(columns="setting").to_string(index=False))

    print("\nPer-fold validation accuracy on the shared folds:")
    print(pd.DataFrame(folds).round(3).to_string())
    names = list(folds)
    print("\nPaired differences (row minus column), mean over 5 folds [folds won]:")
    for a in names[:3]:
        for b in names[:3]:
            if a < b:
                d = folds[a] - folds[b]
                print(f"  {a} - {b}: {d.mean():+.3f} (std {d.std(ddof=1):.3f}), "
                      f"{a} better on {(d > 0).sum()}/5 folds")

    # extra: equal-weight average of the three main models' OOF probabilities
    base = oofs["Softmax regression"][["id", "label"]]
    for combo in [["Naive Bayes", "Random forest"],
                  ["Softmax regression", "Naive Bayes", "Random forest"]]:
        avg = sum(oofs[m][CLASSES].to_numpy() for m in combo) / len(combo)
        assert all((oofs[m]["id"].to_numpy() == base["id"].to_numpy()).all() for m in combo)
        e = base.copy(); e[CLASSES] = avg
        p = predict_labels(avg)
        print(f"\n[extra] average of {' + '.join(combo)}: OOF acc {accuracy(e['label'], p):.4f}, "
              f"macro-F1 {macro_f1(e['label'], p):.4f}, joint {accuracy(e['label'], joint_assignment(e)):.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    styles = ["-o", "-s", "-^", ":x"]
    for (t, v), st in zip(folds.items(), styles):
        ax.plot(range(5), v, st, color="black", label=f"{t} (mean {v.mean():.3f})",
                markerfacecolor="white" if "o" in st or "s" in st else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"fold {k}" for k in range(5)])
    ax.set_ylabel("validation accuracy")
    ax.set_title("Tuned models on the same 5 grouped folds")
    ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    ax.set_ylim(0.76, 0.96)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "compare_folds.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    print(buf.getvalue())
    with open(os.path.join(R, "comparison_report.txt"), "w") as f:
        f.write(buf.getvalue())
