"""Data-exploration figures for the report, from the TRAINING split only.
Run: python make_eda_figures.py   ->  figures/eda_numeric.png, figures/eda_categorical.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import features
from common import CLASSES, HERE, load_all

FIGURES = os.path.join(HERE, "figures")
train = load_all().query("split == 'train'").reset_index(drop=True)
fz = features.Featurizer().fit(train)
p = fz._parse(train)
y = train["label"].to_numpy()
print("training rows per sport:", pd.Series(y).value_counts().to_dict())

# 1. numeric / ordinal features by sport ------------------------------------
cols = [("ease", "ease of starting (0-10)"), ("strategy", "strategy matters (1-5)"),
        ("injury", "injury risk (1-5)"), ("individual", "individual > team (1-5)"),
        ("price", "log(1 + price $)")]
fig, axes = plt.subplots(1, 5, figsize=(13, 2.9))
for ax, (c, title) in zip(axes, cols):
    v = p[c] if c != "price" else np.log1p(np.clip(p[c], 0, fz.price_clip))
    data = [v[(y == k) & ~np.isnan(v)] for k in CLASSES]
    ax.boxplot(data, widths=0.55, showmeans=True, medianprops=dict(color="black"),
               meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=4))
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Base", "Bask", "Socc"])
    ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "eda_numeric.png"), dpi=200); plt.close(fig)

# 2. % of each sport's rows choosing each option ------------------------------
rows = {}
for col, keep in [("where", None), ("seasons", None), ("music", None)]:
    opts = sorted({o for s in p[col] for o in s})
    for o in opts:
        rows[f"{col}: {o}"] = [100 * np.mean([o in s for s, l in zip(p[col], y) if l == k]) for k in CLASSES]
buckets = [fz._colour_bucket(c) if c else "other" for c in p["colour"]]
for c in fz.colours + ["other"]:
    rows[f"colour: {c}"] = [100 * np.mean([b == c for b, l in zip(buckets, y) if l == k]) for k in CLASSES]
rows["song missing"] = [100 * p["song_missing"][y == k].mean() for k in CLASSES]
tab = pd.DataFrame(rows, index=CLASSES).T
spread = tab.max(axis=1) - tab.min(axis=1)
tab = tab.loc[spread.sort_values(ascending=False).index[:13]]   # most class-dependent options
tab.round(1).to_csv(os.path.join(HERE, "results", "eda_option_by_sport.csv"))
fig, ax = plt.subplots(figsize=(5.0, 4.4))
ax.imshow(tab.to_numpy(), cmap="Greys", vmin=0, vmax=140, aspect="auto")
for i in range(tab.shape[0]):
    for j in range(3):
        v = tab.iat[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                color="white" if v > 85 else "black")
ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES)
ax.set_yticks(range(tab.shape[0])); ax.set_yticklabels(tab.index, fontsize=8)
ax.xaxis.tick_top()
fig.tight_layout()
fig.savefig(os.path.join(FIGURES, "eda_categorical.png"), dpi=200); plt.close(fig)
print(tab.round(1).to_string())
