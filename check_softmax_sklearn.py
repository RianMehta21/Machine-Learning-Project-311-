"""Check our numpy softmax regression. Run: python check_softmax_sklearn.py

1. Gradient check: the analytic gradient matches a finite-difference estimate.
2. Same optimum as sklearn: our cost  mean CE + (lambda/2)||W||^2  equals
   sklearn's  C * sum CE + (1/2)||W||^2  divided by C*N, so the two have the
   same minimizer when C = 1 / (lambda * N). We run our gradient descent to
   full convergence and compare costs, probabilities and predictions on the
   held-out fold.
Uses fold 0 of the shared folds (train + val only; test rows untouched).
"""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression

import features
from common import load_trainval
from softmax import SoftmaxRegression, one_hot, softmax

df = load_trainval()
tr, va = df[df["fold"] != 0], df[df["fold"] == 0]
fs = features.fit(tr)
X_tr, X_va = features.transform(tr, fs), features.transform(va, fs)
y_tr = tr["label"].to_numpy()
T = one_hot(y_tr)
N = len(X_tr)
ok = True

# 1. gradient check -----------------------------------------------------------
rng = np.random.default_rng(311)
m = SoftmaxRegression(lam=0.1)
W = rng.normal(scale=0.1, size=(X_tr.shape[1], 3))
b = rng.normal(scale=0.1, size=3)
P = softmax(X_tr @ W + b)
gW = X_tr.T @ (P - T) / N + m.lam * W
gb = (P - T).mean(axis=0)
eps, worst = 1e-6, 0.0
for _ in range(30):
    i, k = rng.integers(X_tr.shape[1]), rng.integers(3)
    Wp, Wm = W.copy(), W.copy()
    Wp[i, k] += eps
    Wm[i, k] -= eps
    num = (m.cost(X_tr, T, Wp, b) - m.cost(X_tr, T, Wm, b)) / (2 * eps)
    worst = max(worst, abs(num - gW[i, k]))
for k in range(3):
    bp, bm = b.copy(), b.copy()
    bp[k] += eps
    bm[k] -= eps
    num = (m.cost(X_tr, T, W, bp) - m.cost(X_tr, T, W, bm)) / (2 * eps)
    worst = max(worst, abs(num - gb[k]))
ok &= worst < 1e-7
print(f"[{'PASS' if worst < 1e-7 else 'FAIL'}] gradient check: max |analytic - numeric| = {worst:.2e}")

# 2. same optimum as sklearn ------------------------------------------------
print("\n lambda | our cost   sk cost    | max|dP| (val) | same val preds | our iters")
for lam in [0.01, 0.1, 1.0]:
    t0 = time.time()
    ours = SoftmaxRegression(lam=lam, lr=0.5 if lam < 1 else 0.1,
                             max_iter=200_000, tol=1e-12).fit(X_tr, y_tr)
    sk = LogisticRegression(C=1 / (lam * N), max_iter=20_000, tol=1e-12).fit(X_tr, y_tr)
    assert list(sk.classes_) == ["Baseball", "Basketball", "Soccer"]
    W_sk, b_sk = sk.coef_.T, sk.intercept_
    cost_ours = ours.cost(X_tr, T, ours.W_, ours.b_)
    cost_sk = ours.cost(X_tr, T, W_sk, b_sk)
    dP = np.abs(ours.predict_proba(X_va) - sk.predict_proba(X_va)).max()
    agree = np.mean(ours.predict(X_va) == sk.predict(X_va))
    passed = abs(cost_ours - cost_sk) < 1e-6 and dP < 1e-3 and agree == 1.0
    ok &= passed
    print(f" {lam:<6} | {cost_ours:.7f}  {cost_sk:.7f}  | {dP:.1e}       | {agree:.0%}"
          f"           | {ours.info['n_iter']}  [{'PASS' if passed else 'FAIL'}]"
          f"  ({time.time() - t0:.0f}s)")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
