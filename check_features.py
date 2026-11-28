"""Checks for features.py. Run: python check_features.py

1. The training split reproduces the numbers reported in the proposal.
2. Our numpy TF-IDF matches sklearn's TfidfVectorizer(min_df=2).
3. Transforming rows one at a time equals transforming them together
   (each row's features depend only on that row + the fitted settings).
4. fit() only looks at the rows it is given (no leakage from val/test).
5. A CSV without the label column works (as in the real test file).
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import features
from common import load_all

df = load_all()
train = df[df["split"] == "train"].reset_index(drop=True)
s = features.fit(train)
X = features.transform(train, s)
c = features.clean(train)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


# 1. proposal numbers -------------------------------------------------------
check("676 features", X.shape == (609, 676), str(X.shape))
check("price median $100", s["medians"]["price"] == 100.0, str(s["medians"]["price"]))
check("price clip $3,000", round(s["price_clip"]) == 3000, f"{s['price_clip']:.1f}")
n_bad = int(c["price"].isna().sum())
check("23 unusable prices (3.8%)", n_bad == 23, f"{n_bad} ({n_bad / 609:.1%})")
miss = c["song"].isna().groupby(c["label"]).mean().round(3).to_dict()
check("song missing 18.7/15.3/4.4%",
      miss == {"Baseball": 0.187, "Basketball": 0.153, "Soccer": 0.044}, str(miss))
check("song missing 12.8% overall", round(c["song"].isna().mean(), 3) == 0.128)
check("food missing 3.4%", round(c["food"].isna().mean(), 3) == 0.034)
col = features.clean_colour(c["colour"])
cover = col.isin(s["colours"]).sum() / col.notna().sum()
check("top-7 colours cover ~75%", abs(cover - 0.75) < 0.01,
      f"{cover:.1%} {s['colours']}")
check("ease mean 5.45", round(c["ease"].mean(), 2) == 5.45)
check("21 multi-hot columns",
      s["groups"]["multihot"][1] - s["groups"]["multihot"][0] == 21)
check("no NaN / inf in features", np.isfinite(X).all())
num = X[:, :5]
check("numeric columns standardized on train",
      np.allclose(num.mean(0), 0, atol=1e-9) and np.allclose(num.std(0), 1))

# 2. TF-IDF vs sklearn --------------------------------------------------------
for col_name in features.TFIDF_COLS:
    a, b = s["groups"][f"tfidf_{col_name}"]
    vec = TfidfVectorizer(min_df=2).fit(c[col_name].fillna("").astype(str))
    ref = vec.transform(c[col_name].fillna("").astype(str)).toarray()
    same_vocab = list(vec.get_feature_names_out()) == s["tfidf"][col_name]["vocab"]
    check(f"TF-IDF {col_name} matches sklearn",
          same_vocab and np.allclose(ref, X[:, a:b]),
          f"vocab {b - a}, max diff {np.abs(ref - X[:, a:b]).max():.2e}")
    va = df[df["split"] == "val"]
    cv_ = features.clean(va)
    ref_va = vec.transform(cv_[col_name].fillna("").astype(str)).toarray()
    check(f"TF-IDF {col_name} matches sklearn on unseen val rows",
          np.allclose(ref_va, features.transform(va, s)[:, a:b]))

# 3. row-by-row == batch ----------------------------------------------------
others = df[df["split"] != "train"]
batch = features.transform(others, s)
single = np.vstack([features.transform(others.iloc[[i]], s) for i in range(len(others))])
check("row-by-row transform equals batch", np.allclose(batch, single))

# 4. fit uses only its own rows ----------------------------------------------
s2 = features.fit(train.copy())
check("fit is deterministic", json.dumps(s, sort_keys=True) == json.dumps(s2, sort_keys=True))
s_all = features.fit(df)
check("fitting on more rows changes settings (so fit really sees only its input)",
      s_all["price_clip"] != s["price_clip"] or s_all["tfidf"] != s["tfidf"])

# 5. CSV without label --------------------------------------------------------
from common import DATA_FILE
raw = pd.read_csv(DATA_FILE)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "nolabel.csv")
    raw.drop(columns=raw.columns[-1]).head(60).to_csv(path, index=False)
    X_nl = features.transform(features.load_csv(path), s)
    X_ref = features.transform(features.rename_columns(raw.head(60)), s)
    check("works without label column", np.allclose(X_nl, X_ref), str(X_nl.shape))

# settings are JSON-serializable (pred.py will load them from a file)
check("settings JSON round-trip",
      features.transform(train, json.loads(json.dumps(s))).tolist() == X.tolist())

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
