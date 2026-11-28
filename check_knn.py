"""Check the k-NN baseline. Run: python check_knn.py

sklearn's KNeighborsClassifier is compared with a direct numpy version of
the rule we describe in the report: Euclidean distance on the Featurizer's
features, the k closest training rows vote, and predict_proba is the share
of votes per sport. They must agree exactly on every row except where the
k-th and (k+1)-th closest training rows are at exactly the same distance
(duplicate feature vectors); there either neighbour is a valid choice and
the two libraries break the tie differently. Those rows are counted.
Uses only the train + val rows (test rows untouched).
"""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

import features
from common import CLASSES, load_trainval, labels_to_index

df = load_trainval()
ok = True


def numpy_knn(X_tr, y_tr, X, k):
    """Returns vote shares and, per row, whether the k-th neighbour is tied."""
    d = np.sqrt(((X[:, None, :] - X_tr[None, :, :]) ** 2).sum(-1))
    order = np.argsort(d, axis=1, kind="stable")
    d_sorted = np.take_along_axis(d, order, axis=1)
    tied = np.isclose(d_sorted[:, k - 1], d_sorted[:, k], rtol=0, atol=1e-9)
    votes = labels_to_index(y_tr)[order[:, :k]]
    proba = np.stack([(votes == c).mean(axis=1) for c in range(len(CLASSES))], axis=1)
    return proba, tied


for k in [1, 5, 15]:
    n_rows = n_tied = n_diff_untied = n_pred_diff = 0
    for fold in range(5):
        tr, va = df[df["fold"] != fold], df[df["fold"] == fold]
        fz = features.Featurizer().fit(tr)
        X_tr, X_va = fz.transform(tr), fz.transform(va)
        y_tr = tr["label"].to_numpy()
        sk = KNeighborsClassifier(n_neighbors=k).fit(X_tr, y_tr)
        assert list(sk.classes_) == CLASSES
        p_sk = sk.predict_proba(X_va)
        p_np, tied = numpy_knn(X_tr, y_tr, X_va, k)
        differs = np.abs(p_sk - p_np).max(axis=1) > 1e-9
        n_rows += len(va)
        n_tied += int(tied.sum())
        n_diff_untied += int((differs & ~tied).sum())
        n_pred_diff += int((sk.predict(X_va) != np.array(CLASSES)[p_np.argmax(1)]).sum())
    passed = n_diff_untied == 0
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] k = {k}: sklearn = numpy on every untied row "
          f"({n_rows - n_tied} rows); {n_tied} rows have a distance tie at the k-th "
          f"neighbour, changing {n_pred_diff} predictions")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
