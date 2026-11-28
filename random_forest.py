import itertools
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from features import Featurizer, labels_to_int, load_data, LABELS

SEED = 311
N_FOLDS = 5
MIN_POSSIBLE = {"min_samples_leaf": 1}
GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [4, 8, 16, None],
    "max_features": ["sqrt", 0.2],
    "min_samples_leaf": [1, 3, 5],
}


# Build an untrained sklearn random forest with the given hyperparameters.
def make_rf(n_estimators=300, max_depth=None, max_features="sqrt",
            min_samples_leaf=1, seed=SEED):
    return RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        max_features=max_features, min_samples_leaf=min_samples_leaf,
        random_state=seed, n_jobs=-1)


# Yield (fold, train rows, validation rows) for the shared grouped CV folds.
def iter_folds(df):
    trainval = df[df["split"] != "test"]
    for k in range(N_FOLDS):
        yield k, trainval[trainval["fold"] != k], trainval[trainval["fold"] == k]


# Fit the Featurizer on train rows only and return feature matrices and labels.
def featurize(train, val, featurizer_args=None):
    f = Featurizer(**(featurizer_args or {})).fit(train)
    return (f.transform(train), labels_to_int(train["label"]),
            f.transform(val), labels_to_int(val["label"]), f)


# Run grouped 5-fold CV for one setting and return per-fold train/val metrics.
def cv_score(df, params, seed=SEED, cached=None):
    rows = []
    for k, train, val in iter_folds(df):
        X_tr, y_tr, X_va, y_va, _ = cached[k] if cached else featurize(train, val)
        model = make_rf(**params, seed=seed).fit(X_tr, y_tr)
        pred_va = model.predict(X_va)
        rows.append({
            "fold": k,
            "train_acc": accuracy_score(y_tr, model.predict(X_tr)),
            "val_acc": accuracy_score(y_va, pred_va),
            "val_f1": f1_score(y_va, pred_va, average="macro"),
        })
    return pd.DataFrame(rows)


# Try every combination in GRID with the same folds and save the results table.
def grid_search(df, grid=GRID, out="results/cv_random_forest.csv"):
    cached = {k: featurize(tr, va) for k, tr, va in iter_folds(df)}
    keys = list(grid)
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        start = time.time()
        scores = cv_score(df, params, cached=cached)
        results.append({
            **params,
            "train_acc": scores["train_acc"].mean(),
            "val_acc": scores["val_acc"].mean(),
            "val_acc_std": scores["val_acc"].std(),
            "val_f1": scores["val_f1"].mean(),
            "seconds": time.time() - start,
        })
        print({k: v for k, v in results[-1].items() if k != "seconds"})
    table = pd.DataFrame(results).sort_values("val_acc", ascending=False)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    table.to_csv(out, index=False)
    return table


# Pull the best setting out of the grid-search table as a params dict.
def best_params(table):
    row = table.sort_values(["val_acc", "val_f1"], ascending=False).iloc[0]
    params = {k: row[k] for k in GRID}
    params["n_estimators"] = int(params["n_estimators"])
    params["min_samples_leaf"] = int(params["min_samples_leaf"])
    params["max_depth"] = None if pd.isna(params["max_depth"]) else int(params["max_depth"])
    mf = params["max_features"]
    params["max_features"] = mf if mf == "sqrt" else float(mf)
    return params


# Warn if the best value of any hyperparameter sits at the edge of its range.
def check_edges(params, grid=GRID):
    for k, values in grid.items():
        numeric = [v for v in values if isinstance(v, (int, float)) and v is not None]
        edges = {max(numeric)} | ({min(numeric)} - {MIN_POSSIBLE.get(k)})
        if len(numeric) > 1 and params[k] in edges:
            print(f"Note: best {k}={params[k]} is at the edge of {values}; consider extending.")


# Re-run the best setting with several forest seeds to show the score is stable.
def seed_stability(df, params, seeds=(311, 1, 2, 3, 4)):
    cached = {k: featurize(tr, va) for k, tr, va in iter_folds(df)}
    accs = [cv_score(df, params, seed=s, cached=cached)["val_acc"].mean() for s in seeds]
    print(f"Val acc over seeds {seeds}: mean {np.mean(accs):.4f}, std {np.std(accs):.4f}")
    return accs


# Plot mean train and validation accuracy against max depth for the best other settings.
def plot_depth_curve(table, params, out="figs/rf_depth_curve.png"):
    mask = np.ones(len(table), dtype=bool)
    for k in ["n_estimators", "max_features", "min_samples_leaf"]:
        mask &= table[k].astype(str).values == str(params[k])
    sub = table[mask].copy()
    sub["depth_label"] = sub["max_depth"].apply(lambda d: "None" if pd.isna(d) else str(int(d)))
    order = ["4", "8", "16", "None"]
    sub = sub.set_index("depth_label").reindex([o for o in order if o in set(sub["depth_label"])])
    plt.figure(figsize=(6, 4))
    plt.plot(sub.index, sub["train_acc"], marker="o", label="train")
    plt.errorbar(sub.index, sub["val_acc"], yerr=sub["val_acc_std"], marker="o",
                 capsize=4, label="validation (±1 SD over folds)")
    plt.xlabel("max depth")
    plt.ylabel("accuracy")
    plt.title("Random forest: accuracy vs max depth")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()


# Fit the forest on the given rows and return the model and its Featurizer.
def fit_rf(train, params, seed=SEED):
    f = Featurizer().fit(train)
    model = make_rf(**params, seed=seed).fit(f.transform(train), labels_to_int(train["label"]))
    return model, f


# Print and save the features the forest relies on most (mean impurity decrease).
def top_features(model, featurizer, k=20, out="results/rf_feature_importance.csv"):
    imp = pd.Series(model.feature_importances_, index=featurizer.feature_names)
    imp = imp.sort_values(ascending=False)
    imp.to_csv(out, header=["importance"])
    print(imp.head(k).round(4).to_string())
    return imp


# Convert a fitted sklearn forest into flat numpy arrays that pred.py can load.
def export_forest(model):
    feature, threshold, left, right, value, offsets = [], [], [], [], [], [0]
    for est in model.estimators_:
        t = est.tree_
        base = offsets[-1]
        feature.append(t.feature)
        threshold.append(t.threshold)
        left.append(np.where(t.children_left >= 0, t.children_left + base, -1))
        right.append(np.where(t.children_right >= 0, t.children_right + base, -1))
        v = t.value[:, 0, :]
        value.append(v / v.sum(axis=1, keepdims=True))
        offsets.append(base + t.node_count)
    return {
        "rf_feature": np.concatenate(feature).astype(np.int32),
        "rf_threshold": np.concatenate(threshold).astype(np.float64),
        "rf_left": np.concatenate(left).astype(np.int32),
        "rf_right": np.concatenate(right).astype(np.int32),
        "rf_value": np.concatenate(value).astype(np.float64),
        "rf_roots": np.array(offsets[:-1], dtype=np.int32),
    }


# Predict class probabilities from exported forest arrays using numpy only.
def forest_predict_proba(params, X):
    feature, threshold = params["rf_feature"], params["rf_threshold"]
    left, right, value = params["rf_left"], params["rf_right"], params["rf_value"]
    roots = params["rf_roots"]
    X = np.asarray(X, dtype=np.float32).astype(np.float64)
    n = X.shape[0]
    rows = np.arange(n)
    proba = np.zeros((n, value.shape[1]))
    for root in roots:
        node = np.full(n, root)
        active = left[node] >= 0
        while active.any():
            idx = node[active]
            go_left = X[rows[active], feature[idx]] <= threshold[idx]
            node[active] = np.where(go_left, left[idx], right[idx])
            active = left[node] >= 0
        proba += value[node]
    return proba / len(roots)


# Check the numpy forest gives the same probabilities as sklearn.
def check_export(model, X):
    exported = export_forest(model)
    ours = forest_predict_proba(exported, X)
    theirs = model.predict_proba(X)
    print(f"Max prob difference vs sklearn: {np.abs(ours - theirs).max():.2e}, "
          f"same predictions: {(ours.argmax(1) == theirs.argmax(1)).all()}")
    return exported


# Tune on train+val folds, report the best setting, and check the numpy export.
def main():
    df = load_data()
    table = grid_search(df)
    params = best_params(table)
    print("\nTop 5 settings:")
    print(table.head(5).round(4).to_string(index=False))
    print("\nBest:", params)
    check_edges(params)
    seed_stability(df, params)
    plot_depth_curve(table, params)

    trainval = df[df["split"] != "test"]
    model, f = fit_rf(trainval, params)
    top_features(model, f)
    check_export(model, f.transform(trainval))


if __name__ == "__main__":
    main()
