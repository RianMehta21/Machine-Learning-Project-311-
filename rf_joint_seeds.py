"""Stability evidence for the final model: RF (chosen setting) on 3 fold seeds,
plain vs. joint assignment, per fold. Run: python rf_joint_seeds.py"""
import numpy as np
from common import accuracy, assign_folds, joint_assignment, load_trainval, predict_labels, run_cv, CLASSES
from random_forest import make_rf

S = {"n_estimators": 300, "max_depth": None, "max_features": "sqrt", "min_samples_leaf": 1}
df = load_trainval()
plain, joint = [], []
for seed in [311, 312, 313]:
    d = df if seed == 311 else df.assign(fold=df["id"].map(assign_folds(df["id"], seed=seed)))
    _, oof = run_cv("rf", lambda s: make_rf(**s), [S], df=d, save=False, verbose=False)
    j = joint_assignment(oof); p = predict_labels(oof[CLASSES].to_numpy())
    for k, g in oof.groupby("fold"):
        plain.append(accuracy(g["label"], p[g.index])); joint.append(accuracy(g["label"], j[g.index]))
    print(f"seed {seed}: plain {accuracy(oof['label'], p):.4f}, joint {accuracy(oof['label'], j):.4f}")
for n, v in [("plain", plain), ("joint", joint)]:
    v = np.array(v)
    print(f"{n}: 15 folds mean {v.mean():.4f}, std {v.std(ddof=1):.4f}, min {v.min():.3f}, max {v.max():.3f}")
