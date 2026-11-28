# Softmax Regression: Work Plan (Aadi)

> **Update:** the group switched the shared feature pipeline to Rian's `features.py` (`Featurizer`). Softmax was re-tuned on it. The results and the changes from the proposal are in `notes/aadi.md`.

*What I'm building for the softmax part of the project, in what order, and how each piece is checked. Everything lives in `CSC311/final/`.*

---

## Goal

Tune **softmax regression with L2 regularization** exactly as the submitted proposal promised, and produce everything the report and `pred.py` will need from it:
- a numpy model
- tuning results on the shared folds
- plots
- notes for Harry

## What the proposal promised (so I must do exactly this)

| Promise (proposal §2.2–2.4) | How I'll do it |
|---|---|
| Softmax written in **numpy** | `softmax.py`: no sklearn inside the model |
| Cost = average cross-entropy + **(λ/2)‖W‖²**, weights only, **not biases** | the bias is excluded from the penalty and its gradient |
| **Full-batch gradient descent** | every step uses all training rows of the fold |
| Up to **3,000 iterations**, **stop early** when the cost improves by < 10⁻⁶ | `max_iter=3000`, `tol=1e-6` |
| Learning rate = **largest of {0.01, 0.1, 0.5}** where the cost decreases steadily | try 0.5 → 0.1 → 0.01 and keep the first whose cost never goes up |
| **Check against scikit-learn's LogisticRegression** | separate check script: same data, matching penalty, compare predictions and probabilities |
| λ ∈ {10⁻⁴, 10⁻³, …, 10¹}; **extend the range if the best is at an edge** | automatic: if the best λ is the smallest or largest, add the next power of 10 and rerun |
| Grouped 5-fold CV on train+val, **same folds for every model** | uses the shared `folds.csv` |
| Preprocessing **re-learned inside each fold** (vocabulary, colours, medians, clip value, mean/std) | `features.py`: `fit` on the 4 training folds, `transform` the 5th |
| **Repeat with different fold seeds** | extra runs with 2 more fold seeds, reported separately |
| Plot **training vs. validation accuracy** against λ | `figures/softmax_lambda.png` |
| Accuracy + **macro-F1** (+ precision/recall, confusion matrix) | metrics written in numpy in `common.py` |
| Seeds fixed at **311** | everywhere |

## Steps

1. **Environment.** Create `final/.venv` with numpy, pandas, scikit-learn and matplotlib. scikit-learn is only for checks and other models, never inside `softmax.py`, `features.py` or `pred.py`.

2. **`features.py` (the shared pipeline).** Turns raw answers into the 676 features from proposal Table 1, using numpy and pandas only:
   - `fit(train_df)` learns the settings: TF-IDF vocabulary + IDF weights, top-7 colours, multi-select options, medians, price clip value, means/stds.
   - `transform(df, settings)` returns the feature matrix.
   - It works on a CSV **without** the `label` column, so `pred.py` can reuse it later.

   **Checks:**
   - the train split gives the proposal's numbers (676 features, the song-missing rates, the clip value of $3,000)
   - the TF-IDF matches sklearn's `TfidfVectorizer`
   - there's no leakage (validation rows never change what `fit` learns)

3. **`common.py` (shared helpers for everyone):**
   - load the data with short column names
   - load the splits and folds
   - accuracy, macro-F1, confusion matrix
   - a `run_cv(model, settings)` loop that writes `results/<model>.csv` in the agreed format

   Rian and Prabeer can reuse this so all models are evaluated identically.

4. **`softmax.py` (the model).** It follows the shared interface: `fit(X, y)` and `predict_proba(X)`, with columns in the order **Baseball, Basketball, Soccer**. It also records the cost history and iterations used, and can save/load its weights (needed for `pred.py`).

5. **`check_softmax_sklearn.py` (correctness).** On one fold, at a few values of λ, train ours to full convergence and sklearn's `LogisticRegression` with the equivalent penalty (C = 1/(λN)). Compare the costs, the predicted classes and the probabilities.

6. **`tune_softmax.py` (the actual tuning):**
   - for every λ and every fold: fit the features → choose the learning rate → train → score
   - output `results/softmax.csv` (agreed columns, plus learning rate and iteration count)
   - output `results/softmax_summary.csv` (mean ± std per λ)
   - also: the 2 extra fold seeds, and the learning-rate choice evidence (cost curves)

7. **Figures** in `figures/`:
   - training vs. validation accuracy against λ (log scale)
   - cost curves showing the learning-rate choice

8. **`notes/aadi.md` (for Harry):** in plain words, what was tried, the ranges, the best λ, CV accuracy ± std, macro-F1, the training/validation gap (over- or underfitting), anything surprising, and any change from the proposal.

## What this does NOT do

- **No use of the 132 test rows.** That's the single final check after all 4 models are tuned.
- No picking of the overall winning model. That happens once Rian's and Prabeer's results are in, on the same folds.

## Done when

- [x] Features reproduce the proposal's numbers and match sklearn's TF-IDF
- [x] Softmax matches sklearn (same predictions, near-identical probabilities)
- [x] Every λ tuned on all 5 folds; the best λ is not at the edge of the range
- [x] `results/softmax.csv`, the summary, the figures and `notes/aadi.md` written
- [x] `features.py` + `common.py` ready to share with the group
