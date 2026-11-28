"""Mixed Naive Bayes, in numpy (no sklearn).

Model: features are independent given the sport, so
    log p(k | x) = log pi_k + sum over feature blocks of log p(x_block | k) + const
with one class prior pi_k and three blocks (from features.Featurizer):
    numeric (ease, 3 Likert, price; standardized) -> Gaussian
        p(x_j | k) = N(x_j; mu_kj, var_kj)
    binary (multi-hot, colour one-hot, song missing) -> Bernoulli
        theta_kj = (count of x_j = 1 in class k + alpha) / (N_k + 2 alpha)
    text (TF-IDF for food, song, feeling) -> Multinomial
        theta_kj = (sum of x_j in class k + alpha) / (sum of all text in class k + alpha V)
alpha is the Laplace smoothing pseudo-count (the hyperparameter we tune).
Training is closed form: count, average and smooth. No gradient descent.

Interface shared by all project models:
    model.fit(X, y)          y = array of 'Baseball' / 'Basketball' / 'Soccer'
    model.predict_proba(X)   columns in CLASSES order

Column blocks: by default the model uses the Featurizer layout
(5 numeric, then 30 binary, then text) and checks it in fit(). To be explicit,
pass the Featurizer's slices: NaiveBayes(alpha=1, blocks=fz.blocks).
"""
import numpy as np

CLASSES = ["Baseball", "Basketball", "Soccer"]

# Featurizer layout: ease + 3 Likert + price, then the binary columns:
# where (7 options) + seasons (4) + music (10) + top 7 colours + "other" + song missing
N_NUMERIC = 5
N_BINARY = 7 + 4 + 10 + 7 + 1 + 1
VAR_SMOOTHING = 1e-9      # same as sklearn's GaussianNB default


def default_blocks(n_features):
    return {"numeric": slice(0, N_NUMERIC),
            "binary": slice(N_NUMERIC, N_NUMERIC + N_BINARY),
            "text": slice(N_NUMERIC + N_BINARY, n_features)}


def log_softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)          # numerical stability
    return Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))


class NaiveBayes:
    def __init__(self, alpha=1.0, blocks=None):
        self.alpha = alpha
        self.blocks = blocks

    # ------------------------------------------------------------ blocks
    def _slices(self, n_features):
        blocks = self.blocks if self.blocks is not None else default_blocks(n_features)
        return {name: (s.start, s.stop) if isinstance(s, slice) else tuple(s)
                for name, s in blocks.items()}

    @staticmethod
    def _cols(X, bounds):
        return X[:, bounds[0]:bounds[1]]

    def _check_layout(self, X, b):
        binary = self._cols(X, b["binary"])
        if not np.isin(binary, (0.0, 1.0)).all():
            raise ValueError("binary block has values other than 0/1: the column "
                             "layout is not the Featurizer's. Pass blocks=fz.blocks.")
        if (self._cols(X, b["text"]) < 0).any():
            raise ValueError("text block has negative values: it is not TF-IDF. "
                             "Pass blocks=fz.blocks.")

    # ------------------------------------------------------------ interface
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.blocks_ = self._slices(X.shape[1])
        self._check_layout(X, self.blocks_)
        a = self.alpha
        K = len(CLASSES)

        counts = np.array([np.sum(y == c) for c in CLASSES], dtype=float)
        self.log_prior_ = np.log(counts / counts.sum())

        # Gaussian: per-class mean and variance (MLE), plus a tiny variance floor
        num = self._cols(X, self.blocks_["numeric"])
        eps = VAR_SMOOTHING * num.var(axis=0).max() if num.size else 0.0
        self.mu_ = np.array([num[y == c].mean(axis=0) for c in CLASSES])
        self.var_ = np.array([num[y == c].var(axis=0) for c in CLASSES]) + eps

        # Bernoulli: smoothed probability that each binary feature is 1
        bin_ = self._cols(X, self.blocks_["binary"])
        ones = np.array([bin_[y == c].sum(axis=0) for c in CLASSES])
        theta = (ones + a) / (counts[:, None] + 2 * a)
        self.log_theta_bin_ = np.log(theta)
        self.log_1m_theta_bin_ = np.log(1 - theta)

        # Multinomial: smoothed share of each word's TF-IDF mass within the class
        text = self._cols(X, self.blocks_["text"])
        mass = np.array([text[y == c].sum(axis=0) for c in CLASSES])
        V = text.shape[1]
        self.log_theta_text_ = np.log((mass + a) / (mass.sum(axis=1, keepdims=True) + a * V))

        self.info = {"alpha": a, "n_numeric": num.shape[1], "n_binary": bin_.shape[1],
                     "n_text": V, "n_classes": K}
        return self

    def block_log_likelihoods(self, X):
        """log p(x_block | k) for each block, each of shape (n, 3). Useful to see
        which feature type drives a prediction."""
        X = np.asarray(X, dtype=float)
        num = self._cols(X, self.blocks_["numeric"])
        gauss = -0.5 * (np.log(2 * np.pi * self.var_)[None, :, :]
                        + (num[:, None, :] - self.mu_[None, :, :]) ** 2
                        / self.var_[None, :, :]).sum(axis=2)
        bin_ = self._cols(X, self.blocks_["binary"])
        bern = bin_ @ self.log_theta_bin_.T + (1 - bin_) @ self.log_1m_theta_bin_.T
        text = self._cols(X, self.blocks_["text"])
        multi = text @ self.log_theta_text_.T
        return {"numeric": gauss, "binary": bern, "text": multi}

    def joint_log_proba(self, X):
        """log p(k) + log p(x | k), up to a constant that is the same for every class."""
        parts = self.block_log_likelihoods(X)
        return self.log_prior_[None, :] + parts["numeric"] + parts["binary"] + parts["text"]

    def predict_proba(self, X):
        return np.exp(log_softmax(self.joint_log_proba(X)))

    def predict(self, X):
        return np.array(CLASSES)[np.argmax(self.joint_log_proba(X), axis=1)]

    # ------------------------------------------------------------ save/load (for pred.py)
    def save(self, path):
        b = self.blocks_
        np.savez(path, alpha=self.alpha, log_prior=self.log_prior_, mu=self.mu_,
                 var=self.var_, log_theta_bin=self.log_theta_bin_,
                 log_1m_theta_bin=self.log_1m_theta_bin_,
                 log_theta_text=self.log_theta_text_,
                 blocks=np.array([b["numeric"], b["binary"], b["text"]]))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(alpha=float(data["alpha"]))
        bounds = [tuple(int(v) for v in row) for row in data["blocks"]]
        model.blocks_ = dict(zip(["numeric", "binary", "text"], bounds))
        model.log_prior_, model.mu_, model.var_ = data["log_prior"], data["mu"], data["var"]
        model.log_theta_bin_ = data["log_theta_bin"]
        model.log_1m_theta_bin_ = data["log_1m_theta_bin"]
        model.log_theta_text_ = data["log_theta_text"]
        return model
