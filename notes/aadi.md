# Softmax regression: notes for the report (Aadi)

All numbers come from `python tune_softmax.py`. Full output: `results/softmax_report.txt`.
Only the 738 train + val rows (246 respondents) were used. **The 132 test rows were not touched.**

## What we did (Methodology)
- **Model:** softmax regression written in numpy (`softmax.py`).
  - Cost = average cross-entropy + (λ/2)‖W‖²; the biases are not penalized.
  - Trained with full-batch gradient descent from W = 0.
  - At most 3,000 iterations; stops early when the cost improves by less than 10⁻⁶.
- **Learning rate:** for each fold and λ, we tried 0.5 → 0.1 → 0.01 and kept the largest one whose cost went down at every step.
  - 0.5 was kept in every run except λ = 10, where the cost went up with 0.5, so 0.1 was used.
  - Evidence: `figures/softmax_lr.png`. At λ = 0.01, lr 0.01 hadn't converged after 3,000 iterations (cost 0.39 vs 0.36), which is why the largest steady rate is the right choice.
- **Correctness check** (`check_softmax_sklearn.py`):
  - The analytic gradient matches finite differences (max error 3×10⁻¹⁰).
  - Run to convergence, our model reaches the same optimum as sklearn's `LogisticRegression` with C = 1/(λN): costs equal to 7 decimals, probabilities within 2×10⁻⁵, and 100% identical predictions at λ = 0.01, 0.1 and 1.
- **Search:**
  - λ ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1, 10}, grid search on the shared grouped 5-fold split (`folds.csv`).
  - Features were re-fitted on the 4 training folds every time.
  - The best value was in the interior, so the range didn't need extending.
  - Repeated with two more fold seeds (312, 313).
- **Features** (`features.py`): exactly the proposal's 676 features. `check_features.py` confirms it reproduces every number in the proposal.
  - Detail to state in the report: TF-IDF uses words of 2+ letters, lowercased, a separate vocabulary per question (words in ≥2 training answers), smoothed IDF = ln((1+n)/(1+df)) + 1, and each question's vector scaled to length 1. This is identical to sklearn's `TfidfVectorizer(min_df=2)`, which we checked.

## Results (5-fold CV, mean ± std over folds)

| λ | train acc | val acc | val macro-F1 |
|---|---|---|---|
| 0.0001 | 0.988 | 0.894 ± 0.016 | 0.894 |
| 0.001 | 0.981 | 0.894 ± 0.018 | 0.894 |
| **0.01** | **0.934** | **0.900 ± 0.026** | **0.899** |
| 0.1 | 0.891 | 0.874 ± 0.008 | 0.874 |
| 1 | 0.835 | 0.823 ± 0.020 | 0.822 |
| 10 | 0.805 | 0.797 ± 0.026 | 0.796 |

**Best: λ = 0.01, CV accuracy 0.900 ± 0.026, macro-F1 0.899.** See `figures/softmax_lambda.png`.

## What it means
- **Small λ overfits:** 98–99% training accuracy but only 89% validation, a 9–10 point gap.
  - At λ = 10⁻⁴ gradient descent hit the 3,000-iteration cap on all 5 folds, so the iteration cap (early stopping) was doing some of the regularizing.
- **Large λ underfits:** training and validation both drop to about 80%.
- **λ = 0.01 is the sweet spot:** best validation score, with the gap shrunk to about 3 points.
- **Stability:** λ from 10⁻⁴ to 10⁻² are within one standard deviation of each other (a plateau).
  - Seed 312 also picks 0.01; seed 313 picks 10⁻⁴ (0.898 vs 0.892 for 0.01).
  - Averaged over all 3 seeds, 0.01 is best (0.896), and it's also the most regularized value on the plateau, so we keep 0.01.

## Mistakes (out-of-fold predictions at λ = 0.01, every row predicted once)

| | pred Baseball | pred Basketball | pred Soccer |
|---|---|---|---|
| **true Baseball** | 226 | 11 | 9 |
| **true Basketball** | 9 | 225 | 12 |
| **true Soccer** | 18 | 15 | 213 |

- Per-class F1: Baseball 0.906, Basketball 0.905, **Soccer 0.888 (weakest)**.
- Soccer has the lowest recall (0.866): Soccer answers get called Baseball 18 times and Basketball 15 times.
- Soccer is the hardest to recognize when its strongest clues (Waka Waka, Latin music, green) are missing.

## What the model learned (biggest weights; fit on all 738 rows)
- **Baseball:** colour blue/white, Country music, "hot dogs"/"hotdogs", "peanuts", *song missing*, "Take Me Out to the Ball Game".
- **Basketball:** colour orange/brown/red, indoor facility, Winter, hip-hop/rap, plays at home, higher ease rating, "nachos".
- **Soccer:** "waka", Shakira, "Wavin' Flag", "dai", "[a competition]", Latin and electronic music, colour green, beer, "excited".

These match the clues found in Data Exploration (and the "song missing" flag really is used).

## Extra idea for `pred.py` (NOT in the proposal; needs a group decision)
- Every respondent answers once per sport. If we force each respondent's 3 rows to get 3 *different* sports (choosing the most probable assignment), out-of-fold accuracy goes from **0.900 to 0.959**.
- This only helps if the TAs' test file also has 3 rows per id. `pred.py` should fall back to normal predictions otherwise.
- If we use it, the report must describe it, and it must be confirmed on the test rows during the final once-only test.
