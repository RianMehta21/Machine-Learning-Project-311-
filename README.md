# Machine-Learning-Project-311

CSC311 project: classify a survey response as Soccer, Basketball or Baseball.

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install numpy pandas scikit-learn matplotlib
```
Run every script from the repo root (the data CSV is already here).

## Shared files (everyone uses these, nobody remakes them)
| File | What it is |
|---|---|
| `split.csv` | train / val / test per respondent (made by `split.py`, seed 311) |
| `folds.csv` | CV fold 0–4 for the 246 train+val respondents (also made by `split.py`, seed 311) |
| `features.py` | `fit(train_df)` → settings, `transform(df, settings)` → the 676 features. numpy + pandas only. |
| `common.py` | data loading, metrics (accuracy, macro-F1, confusion matrix), and `run_cv` |

## The 3 rules
1. Use `split.csv` and `folds.csv`. Never use the 132 test rows.
2. Models have `fit(X, y)` and `predict_proba(X)`; columns are in the order **Baseball, Basketball, Soccer**.
3. Fit features on the training folds only. `run_cv` does this for you.

## How to tune your model (example)
```python
from common import run_cv, summarize
from sklearn.ensemble import RandomForestClassifier

def make_model(s):
    return RandomForestClassifier(n_estimators=s["trees"], max_depth=s["depth"], random_state=311)

grid = [{"trees": t, "depth": d} for t in [100, 300] for d in [4, 8, 16, None]]
results, oof = run_cv("random_forest", make_model, grid)   # writes results/random_forest.csv
print(summarize(results))
```
sklearn's classifiers sort the labels alphabetically, so `predict_proba` is already in the right order.

For Naive Bayes, `features.fit(...)["groups"]` gives each feature type's column range:
`numeric` (Gaussian), `multihot` / `colour` / `flag` (Bernoulli), `tfidf_food` / `tfidf_song` / `tfidf_feeling` (multinomial).

Then write `notes/<name>.md`: what you tried, the ranges, the best setting, CV accuracy ± std, macro-F1, and anything surprising. See `notes/aadi.md` for an example.

## Softmax (done)
- `notes/softmax_plan.md`: the plan; `notes/aadi.md`: results explained for the report
- `softmax.py`: the model (numpy)
- `check_softmax_sklearn.py`: checks it against sklearn
- `check_features.py`: checks the features against the proposal and sklearn
- `tune_softmax.py`: the tuning run → `results/softmax*.csv`, `figures/softmax_*.png`
- Best: **λ = 0.01, CV accuracy 0.900 ± 0.026, macro-F1 0.899**
