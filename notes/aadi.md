# Softmax regression: notes for the report (Aadi)

All numbers come from `python tune_softmax.py`. Full output: `results/softmax_report.txt`.
Only the 738 train + val rows (246 respondents) were used. **The 132 test rows were not touched.**
Features come from Rian's `features.py` (`Featurizer`), re-fitted on the training folds of every split.

## What we did (Methodology)
- **Model:** softmax regression written in numpy (`softmax.py`).
  - Cost = average cross-entropy + (λ/2)‖W‖²; the biases are not penalized.
  - Trained with full-batch gradient descent from W = 0.
  - At most 3,000 iterations; stops early when the cost improves by less than 10⁻⁶.
- **Learning rate:** for each fold and λ, we tried 0.5 → 0.1 → 0.01 and kept the largest one whose cost went down at every step.
  - 0.5 was kept in every run except λ = 10, where the cost went up with 0.5, so 0.1 was used.
  - Evidence: `figures/softmax_lr.png`. At λ = 0.01, lr 0.01 hadn't converged after 3,000 iterations (cost 0.364 vs 0.337), which is why the largest steady rate is the right choice.
- **Correctness check** (`check_softmax_sklearn.py`):
  - The analytic gradient matches finite differences (max error 4×10⁻¹⁰).
  - Run to convergence, our model reaches the same optimum as sklearn's `LogisticRegression` with C = 1/(λN): costs equal to 7 decimals, probabilities within 3×10⁻⁵, and 100% identical predictions at λ = 0.01, 0.1 and 1.
- **Search:**
  - λ ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, 10}, grid search on the shared grouped 5-fold split (`folds.csv`).
  - The best value was in the interior, so the range didn't need extending.
  - Repeated with two more fold seeds (312, 313).

## Features: what changed from the proposal (the report must say this)
Rian's `Featurizer` follows the proposal's plan but cleans the text more. `check_features.py` checks it: TF-IDF matches sklearn, no leakage, works without a label column, handles odd answers.

What it adds:
- Extra "no answer" placeholders ("no song", "not sure", "none in particular", …).
- Stopwords removed ("the", "and", …).
- Plural "s" stripped ("hotdogs" → "hotdog").
- Spellings unified ("hot-dogs" → "hot dog", "coca-cola" → "coke").
- For a price range, the midpoint; otherwise the first number.
- Colour matched by word ("light blue" → blue).
- Ease clipped to 0–10.

So some Data Exploration numbers change. These are on the training split (old proposal value in brackets):

| | now | proposal |
|---|---|---|
| features | 605 (584–614 across CV folds, since the vocabulary is re-learned each time) | 676 |
| vocabulary (food / song / feeling) | 150 / 180 / 240 | 181 / 192 / 268 |
| price clip (99th percentile) | $2,130 | $3,000 |
| unusable prices | 21 | 23 |
| song missing | 16.9% (Baseball 24.6%, Basketball 19.7%, Soccer 6.4%) | 12.8% (18.7 / 15.3 / 4.4%) |
| food missing | 4.6% | 3.4% |
| top-7 colours cover | 94.3% (with word matching) | 75% |

Unchanged: the price median ($100), ease mean (5.45), and the top-7 colours (blue, orange, green, red, white, brown, yellow).

The proposal's features gave the same accuracy (0.900 vs 0.897 at λ = 0.01; the difference is well within noise), so the extra cleaning neither helps nor hurts.

## Results (5-fold CV, mean ± std over folds)

| λ | train acc | val acc | val macro-F1 |
|---|---|---|---|
| 0.0001 | 0.989 | 0.892 ± 0.008 | 0.892 |
| 0.001 | 0.982 | 0.890 ± 0.013 | 0.890 |
| **0.01** | **0.940** | **0.897 ± 0.024** | **0.897** |
| 0.1 | 0.898 | 0.883 ± 0.012 | 0.883 |
| 1 | 0.841 | 0.828 ± 0.022 | 0.827 |
| 10 | 0.824 | 0.808 ± 0.026 | 0.806 |

**Best: λ = 0.01, CV accuracy 0.897 ± 0.024, macro-F1 0.897.** See `figures/softmax_lambda.png`.

## What it means
- **Small λ overfits:** 98–99% training accuracy but only 89% validation, a 9–10 point gap.
  - At λ = 10⁻⁴ gradient descent hit the 3,000-iteration cap on all 5 folds, so the iteration cap (early stopping) was doing some of the regularizing.
- **Large λ underfits:** training and validation both drop to 81–84%.
- **λ = 0.01 is the sweet spot:** best validation score, with the gap shrunk to about 4 points.
- **Stability:** λ from 10⁻⁴ to 10⁻² are within one standard deviation of each other (a plateau).
  - Seed 312 also picks 0.01; seed 313 picks 10⁻³ (0.909 vs 0.901).
  - Averaged over the 3 seeds, 0.01 is best (0.900 vs 0.896 for 10⁻³), so we keep 0.01.

## Mistakes (out-of-fold predictions at λ = 0.01, every row predicted once)

| | pred Baseball | pred Basketball | pred Soccer |
|---|---|---|---|
| **true Baseball** | 224 | 9 | 13 |
| **true Basketball** | 9 | 228 | 9 |
| **true Soccer** | 19 | 17 | 210 |

- Per-class F1: Baseball 0.900, Basketball 0.912, **Soccer 0.879 (weakest)**.
- Soccer has the lowest recall (0.854): Soccer answers get called Baseball 19 times and Basketball 17 times.
- Soccer is the hardest to recognize when its strongest clues (Waka Waka, Latin music, green) are missing.

## What the model learned (biggest weights; fit on all 738 rows)
- **Baseball:** colour blue/white, "hot dog", Country music, "Take Me Out to the Ball Game" (out / take / game / ball), *song missing*, "peanut".
- **Basketball:** colour orange/brown/red, indoor facility, Winter, hip-hop/rap, plays at home, higher ease rating, higher injury rating.
- **Soccer:** "waka", Shakira, "Wavin' Flag", "dai", "[a competition]", colour green, Latin and electronic music, beer, "excited", outdoor public space.

These match the clues found in Data Exploration.

## Extra idea for `pred.py` (NOT in the proposal; needs a group decision)
- Every respondent answers once per sport. If we force each respondent's 3 rows to get 3 *different* sports (choosing the most probable assignment), out-of-fold accuracy goes from **0.897 to 0.968**.
- This only helps if the TAs' test file also has 3 rows per id. `pred.py` should fall back to normal predictions otherwise.
- If we use it, the report must describe it, and it must be confirmed on the test rows during the final once-only test.

---

# k-NN baseline: notes for the report (Aadi)

All numbers come from `python tune_knn.py`. Full output: `results/knn_report.txt`.
Same 738 train + val rows, same `folds.csv`, same `Featurizer` re-fitted per fold. **No test rows used.**

## What we did (Methodology)
- **Model:** scikit-learn `KNeighborsClassifier`. To classify an answer, it finds the k closest training answers by Euclidean distance on the Featurizer's features and takes a majority vote (each neighbour counts equally).
- **Search:** k ∈ {1, 3, 5, …, 25}, grid search on the shared grouped 5-fold split, repeated with fold seeds 312 and 313. Odd k avoids some voting ties. (The code would have extended the range if the best k had been 25.)
- **Check** (`check_knn.py`): a hand-written numpy k-NN gives exactly the same vote shares as sklearn on every row, except where two training answers are at exactly the same distance from the k-th neighbour. That happens because 7 of the 738 answers have an identical twin; the two libraries just pick a different twin. Ties change at most 4 of 738 predictions.

## Results (5-fold CV, mean ± std over folds)

| k | train acc | val acc | val macro-F1 |
|---|---|---|---|
| 1 | 0.995 | 0.793 ± 0.021 | 0.791 |
| 3 | 0.879 | 0.821 ± 0.016 | 0.819 |
| 5 | 0.877 | 0.844 ± 0.007 | 0.843 |
| 7 | 0.870 | 0.847 ± 0.008 | 0.845 |
| 9–17 | 0.857–0.866 | 0.833–0.844 | 0.832–0.842 |
| **19** | **0.856** | **0.847 ± 0.029** | **0.845** |
| 21–25 | 0.857–0.858 | 0.836–0.843 | 0.834–0.840 |

**Best: k = 19, CV accuracy 0.847 ± 0.029, macro-F1 0.845** (also best when averaged over the 3 fold seeds, 0.844). See `figures/knn_k.png`.

## What it means
- **k = 1 overfits:** it gets 99.5% on training (each answer's nearest neighbour is itself) but only 79% on validation. A single neighbour is noisy.
- **From k = 5 to 25 the curve is flat** (83–85%). All of these are within about one standard deviation of each other, so the exact best k is partly luck: the other fold seeds chose k = 7 and k = 21. We report k = 19 because it's the best on the shared folds and averaged over all three seeds.
- **k-NN is clearly worse than softmax** (0.847 vs 0.897), even after tuning. The reason:
  - k-NN treats every feature as equally important when measuring distance.
  - On average, the 5 numeric columns (ease, the Likert answers, price) make up 44% of the distance between two answers, the 30 yes/no columns 35%, and the 549 word columns only 20%.
  - But the words carry the strongest clues ("waka", "hot dog", "take me out…").
  - Softmax *learns* a weight per feature and can lean on those words; k-NN can't.
- **Soccer is the weak spot again, and worse here:** recall 0.732 vs 0.854 for softmax.

## Mistakes (out-of-fold predictions at k = 19)

| | pred Baseball | pred Basketball | pred Soccer |
|---|---|---|---|
| **true Baseball** | 219 | 14 | 13 |
| **true Basketball** | 15 | 226 | 5 |
| **true Soccer** | 29 | 37 | 180 |

Per-class F1: Baseball 0.861, Basketball 0.864, **Soccer 0.811**.

## Comparison point
The course's starter k-NN (`project_baseline.py`) reported about 63% test accuracy using only ease, the Likert questions and seasons, on a different split. Our full feature set lifts k-NN to about 85%. The tuned k-NN is the reference the three main models have to beat.

## Extra (not in proposal)
Forcing each respondent's 3 rows to get 3 different sports raises k-NN's out-of-fold accuracy from 0.847 to 0.936 (softmax: 0.897 → 0.968).
