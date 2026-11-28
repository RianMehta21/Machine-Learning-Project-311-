"""Softmax regression with L2 regularization, in numpy (no sklearn).

Model (course notation): z = W x + b,  y = softmax(z)
Cost:  J(W, b) = (1/N) sum_i CE(y_i, t_i) + (lambda/2) ||W||^2
       (the biases b are not penalized)
Training: full-batch gradient descent from W = 0, b = 0.
          Stop after max_iter iterations, or early when the cost improves
          by less than tol in one step.
Learning rate: if lr is None, try the candidates from largest to smallest
          and keep the largest one for which the cost decreases at every
          step ("decreases steadily", as in the proposal).

Interface shared by all project models:
    model.fit(X, y)          y = array of 'Baseball' / 'Basketball' / 'Soccer'
    model.predict_proba(X)   columns in CLASSES order
"""
import numpy as np

CLASSES = ["Baseball", "Basketball", "Soccer"]
LR_CANDIDATES = (0.5, 0.1, 0.01)


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)          # numerical stability
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def one_hot(y):
    lookup = {c: i for i, c in enumerate(CLASSES)}
    T = np.zeros((len(y), len(CLASSES)))
    T[np.arange(len(y)), [lookup[v] for v in y]] = 1.0
    return T


class SoftmaxRegression:
    def __init__(self, lam=0.01, lr=None, lr_candidates=LR_CANDIDATES,
                 max_iter=3000, tol=1e-6):
        self.lam = lam
        self.lr = lr
        self.lr_candidates = lr_candidates
        self.max_iter = max_iter
        self.tol = tol

    # ------------------------------------------------------------ cost
    def cost(self, X, T, W, b):
        P = softmax(X @ W + b)
        ce = -np.mean(np.sum(T * np.log(np.clip(P, 1e-300, None)), axis=1))
        return ce + 0.5 * self.lam * np.sum(W * W)

    def _gradient_descent(self, X, T, lr):
        """Returns W, b, cost history, and whether the cost never went up."""
        N, D = X.shape
        W, b = np.zeros((D, T.shape[1])), np.zeros(T.shape[1])
        history = [self.cost(X, T, W, b)]
        steady = True
        for _ in range(self.max_iter):
            P = softmax(X @ W + b)
            grad_W = X.T @ (P - T) / N + self.lam * W
            grad_b = (P - T).mean(axis=0)
            W -= lr * grad_W
            b -= lr * grad_b
            history.append(self.cost(X, T, W, b))
            improvement = history[-2] - history[-1]
            if not np.isfinite(history[-1]) or improvement < -1e-12:
                steady = False          # cost went up: learning rate too big
                break
            if improvement < self.tol:
                break                   # early stopping
        return W, b, np.array(history), steady

    # ------------------------------------------------------------ interface
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        T = one_hot(y)
        candidates = [self.lr] if self.lr is not None else list(self.lr_candidates)
        tried = []
        for lr in candidates:
            W, b, history, steady = self._gradient_descent(X, T, lr)
            tried.append({"lr": lr, "steady": steady})
            if steady or lr == candidates[-1]:
                break
        self.W_, self.b_, self.history_ = W, b, history
        self.info = {
            "lr": lr,
            "lr_steady": steady,
            "lrs_rejected": ",".join(str(t["lr"]) for t in tried if not t["steady"]),
            "n_iter": len(history) - 1,
            "hit_max_iter": len(history) - 1 == self.max_iter,
            "final_cost": float(history[-1]),
        }
        return self

    def predict_proba(self, X):
        return softmax(np.asarray(X, dtype=float) @ self.W_ + self.b_)

    def predict(self, X):
        return np.array(CLASSES)[np.argmax(self.predict_proba(X), axis=1)]

    # ------------------------------------------------------------ save/load (for pred.py)
    def save(self, path):
        np.savez(path, W=self.W_, b=self.b_, lam=self.lam)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(lam=float(data["lam"]))
        model.W_, model.b_ = data["W"], data["b"]
        return model
