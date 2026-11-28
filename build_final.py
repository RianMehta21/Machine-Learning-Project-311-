"""Train the final model on all 738 train + val rows, write pred.py and
pred_params.npz, check them, and evaluate ONCE on the 132 held-out test rows.
Run: python build_final.py

The final choice (FINAL_MODELS, USE_JOINT) was fixed from cross-validation
(results/comparison_report.txt) before this script touched the test rows.
"""
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

import features
from common import (CLASSES, DATA_FILE, HERE, accuracy, confusion_matrix, joint_assignment,
                    load_all, macro_f1, per_class, predict_labels)
from naive_bayes import NaiveBayes
from random_forest import export_forest, make_rf
from softmax import SoftmaxRegression

FINAL_MODELS = json.loads(os.environ.get("FINAL_MODELS", '["rf"]'))
RF_PARAMS = json.loads(os.environ.get("RF_PARAMS", '{"n_estimators": 300, "max_depth": null, '
                                      '"max_features": "sqrt", "min_samples_leaf": 1}'))
SM_LAMBDA, NB_ALPHA = 0.01, 0.3
USE_JOINT = True
OUT = os.path.join(HERE, "final_submission")


def inference_featurizer_source():
    """features.py without the training-only parts (fit, load_data, ...), so that
    pred.py runs the exact same preprocessing code as the training scripts."""
    src = open(os.path.join(HERE, "features.py")).read()
    helpers, cls = src[src.index("LABELS = "):src.index("class Featurizer")], src[src.index("class Featurizer"):]
    for fn in ["load_data", "labels_to_int", "int_to_labels"]:
        m = re.search(r"\n# [^\n]*\ndef " + fn + r"\(.*?(?=\n# |\nclass |\Z)", helpers, re.S)
        helpers = helpers.replace(m.group(0), "")
    keep = {"__init__", "_parse", "_ngrams", "_numeric_raw", "_colour_bucket", "_tfidf",
            "transform", "from_dict"}
    parts = re.split(r"(\n    # [^\n]*\n(?:    @\w+\n)?    def )", cls)
    body = parts[0]
    for i in range(1, len(parts), 2):
        if re.match(r"(\w+)", parts[i + 1]).group(1) in keep:
            body += parts[i] + parts[i + 1]
    return helpers + body


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_all()
    trainval = df[df["split"] != "test"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    print(f"final training rows {len(trainval)} ({trainval['id'].nunique()} respondents), "
          f"held-out test rows {len(test)} ({test['id'].nunique()} respondents)")
    print(f"final model: {FINAL_MODELS}, joint assignment: {USE_JOINT}")

    fz = features.Featurizer().fit(trainval)
    X, y = fz.transform(trainval), trainval["label"].to_numpy()
    params, fitted = {}, {}
    if "softmax" in FINAL_MODELS:
        m = SoftmaxRegression(lam=SM_LAMBDA).fit(X, y); fitted["softmax"] = m
        params.update(sm_W=m.W_, sm_b=m.b_)
    if "nb" in FINAL_MODELS:
        m = NaiveBayes(alpha=NB_ALPHA).fit(X, y); fitted["nb"] = m
        b = m.blocks_
        params.update(nb_log_prior=m.log_prior_, nb_mu=m.mu_, nb_var=m.var_,
                      nb_log_theta_bin=m.log_theta_bin_, nb_log_1m_theta_bin=m.log_1m_theta_bin_,
                      nb_log_theta_text=m.log_theta_text_,
                      nb_blocks=np.array([b["numeric"], b["binary"], b["text"]]))
    if "rf" in FINAL_MODELS:
        m = make_rf(**RF_PARAMS).fit(X, y); fitted["rf"] = m
        assert list(m.classes_) == CLASSES
        params.update(export_forest(m))
    np.savez_compressed(os.path.join(OUT, "pred_params.npz"),
                        featurizer_json=np.array(json.dumps(fz.to_dict())),
                        models_json=np.array(json.dumps(FINAL_MODELS)),
                        use_joint=np.array(USE_JOINT), **params)

    template = open(os.path.join(HERE, "pred_template.py")).read()
    inline = inference_featurizer_source()
    with open(os.path.join(OUT, "pred.py"), "w") as f:
        f.write(template.replace("__FEATURIZER__", inline))

    # ---- checks on pred.py (train + val rows only) ----
    sys.path.insert(0, OUT)
    import pred
    p_lib = sum(fitted[k].predict_proba(X) for k in FINAL_MODELS) / len(FINAL_MODELS)
    p_pred = pred.predict_proba_df(trainval)
    print(f"[check] pred.py vs training code, max prob diff on 738 rows: "
          f"{np.abs(p_lib - p_pred).max():.1e}; same argmax: {(p_lib.argmax(1) == p_pred.argmax(1)).all()}")
    raw = pd.read_csv(DATA_FILE, dtype=str, keep_default_na=False)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "nolabel.csv")
        raw.drop(columns=raw.columns[-1]).head(60).to_csv(path, index=False)
        code = (f"import sys, time; sys.path.insert(0, {OUT!r}); t = time.time(); "
                f"from pred import predict_all; p = predict_all({path!r}); "
                f"print(len(p), sorted(set(p)), round(time.time() - t, 2))")
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        print(f"[check] fresh process, 60 rows without label column -> n, labels, seconds: "
              f"{out.stdout.strip() or out.stderr[-400:]}")
        mods = subprocess.run([sys.executable, "-I", "-c",
                               f"import sys; sys.path.insert(0, {OUT!r}); import pred; "
                               "print(sorted(m for m in sys.modules if m.split('.')[0] in "
                               "('sklearn','torch','tensorflow','scipy')))"],
                              capture_output=True, text=True)
        print(f"[check] forbidden libraries imported by pred.py: {mods.stdout.strip()}")
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in ["pred.py", "pred_params.npz"])
    print(f"[check] pred.py + pred_params.npz size: {size / 1e6:.2f} MB (limit 10 MB)")

    # ---- the one-time test evaluation ----
    test_csv = os.path.join(tempfile.mkdtemp(), "test_rows.csv")
    raw_ids = raw[raw.columns[0]].astype(int)
    raw[raw_ids.isin(set(test["id"]))].to_csv(test_csv, index=False)
    y_test = features.load_raw(test_csv)["label"].to_numpy()
    preds = np.array(pred.predict_all(test_csv))
    proba = pred.predict_proba_df(features.load_raw(test_csv))
    plain = predict_labels(proba)
    print("\n== ONE-TIME TEST EVALUATION (132 held-out rows, 44 respondents) ==")
    print(f"pred.py output (joint assignment): accuracy {accuracy(y_test, preds):.4f}, "
          f"macro-F1 {macro_f1(y_test, preds):.4f}")
    print(f"row-by-row argmax (no joint):      accuracy {accuracy(y_test, plain):.4f}, "
          f"macro-F1 {macro_f1(y_test, plain):.4f}")
    for name, pr in [("pred.py output", preds), ("row-by-row", plain)]:
        cm = pd.DataFrame(confusion_matrix(y_test, pr), index=[f"true {c}" for c in CLASSES],
                          columns=[f"pred {c}" for c in CLASSES])
        print(f"\n{name} confusion matrix:\n{cm.to_string()}")
        print(per_class(y_test, pr).round(3).to_string())


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    print(buf.getvalue())
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "test_report.txt"), "w") as f:
        f.write(buf.getvalue())
