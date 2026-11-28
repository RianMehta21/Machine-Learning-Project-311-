"""Checks for features.py (the Featurizer). Run: python check_features.py

1. Prints the training-split numbers the report needs (they differ a little
   from the proposal because this pipeline also removes stopwords, strips
   plural "s", fixes spellings and recognises more placeholders).
2. Our numpy TF-IDF matches sklearn's TfidfVectorizer given the same tokens.
3. Transforming rows one at a time equals transforming them together.
4. fit() only looks at the rows it is given (no leakage from val/test).
5. A CSV without the label column works (as in the real test file).
6. to_dict() / from_dict() through JSON reproduces the same features.
7. Odd answers (blank row, unknown Likert, weird price/colour) don't break it.
"""
import json
import os
import tempfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import features
from common import DATA_FILE, load_all

df = load_all()
train = df[df["split"] == "train"].reset_index(drop=True)
fz = features.Featurizer().fit(train)
X = fz.transform(train)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


# 1. numbers for the report -----------------------------------------------------
p = fz._parse(train)
song_missing = pd.Series(p["song_missing"]).groupby(train["label"]).mean()
food_missing = np.mean([features.clean_text(v) is None for v in train["food"]])
colours = [c for c in p["colour"] if c]
cover = np.mean([fz._colour_bucket(c) != "other" for c in colours])
raw_colours = train["colour"].replace("", np.nan).dropna()
print("Training-split numbers (proposal value in brackets):")
print(f"  features: {X.shape[1]}  [676]")
print(f"  blocks: numeric {fz.blocks['numeric']}, binary {fz.blocks['binary']}, "
      f"text {fz.blocks['text']}")
print(f"  vocabulary sizes: " + ", ".join(f"{c} {len(fz.vocab[c])}" for c in features.TEXT))
print(f"  price median {fz.medians['price']:g} [100], clip {fz.price_clip:g} [3000], "
      f"unusable {int(np.isnan(p['price']).sum())} [23]")
print(f"  song missing {np.mean(p['song_missing']):.1%} [12.8%]: "
      + ", ".join(f"{k} {v:.1%}" for k, v in song_missing.items())
      + "  [Baseball 18.7%, Basketball 15.3%, Soccer 4.4%]")
print(f"  food missing {food_missing:.1%} [3.4%]")
print(f"  colours: {raw_colours.nunique()} raw -> {len(set(colours))} cleaned [153 -> 125]; "
      f"top 7 {fz.colours} cover {cover:.1%} [75%] (with word matching, e.g. 'light blue' -> blue)")
print(f"  ease mean {np.nanmean(p['ease']):.2f} [5.45]\n")

check("no NaN / inf in features", np.isfinite(X).all(), str(X.shape))
num = X[:, fz.blocks["numeric"]]
check("numeric columns standardized on train",
      np.allclose(num.mean(0), 0, atol=1e-9) and np.allclose(num.std(0), 1))
b = X[:, fz.blocks["binary"]]
check("binary block is 0/1", set(np.unique(b)) <= {0.0, 1.0})
check("exactly one colour column set per row",
      np.all(X[:, fz.blocks["binary"].stop - len(fz.colours) - 2:
               fz.blocks["binary"].stop - 1].sum(1) == 1))
check("blocks cover every column once",
      fz.blocks["text"].stop == X.shape[1] == len(fz.feature_names))

# 2. TF-IDF vs sklearn -------------------------------------------------------
start = fz.blocks["text"].start
val = df[df["split"] == "val"].reset_index(drop=True)
X_val = fz.transform(val)
for col in features.TEXT:
    n = len(fz.vocab[col])
    vec = TfidfVectorizer(analyzer=lambda v: fz._ngrams(features.tokenize(v)),
                          min_df=fz.min_df).fit(train[col])
    same_vocab = list(vec.get_feature_names_out()) == fz.vocab[col]
    ref, ref_val = vec.transform(train[col]).toarray(), vec.transform(val[col]).toarray()
    check(f"TF-IDF {col} matches sklearn (train + unseen val rows)",
          same_vocab and np.allclose(ref, X[:, start:start + n])
          and np.allclose(ref_val, X_val[:, start:start + n]),
          f"vocab {n}, max diff {np.abs(ref - X[:, start:start + n]).max():.1e}")
    start += n

# 3. row-by-row == batch --------------------------------------------------------
others = df[df["split"] != "train"].reset_index(drop=True)
batch = fz.transform(others)
single = np.vstack([fz.transform(others.iloc[[i]]) for i in range(len(others))])
check("row-by-row transform equals batch", np.allclose(batch, single))

# 4. fit uses only its own rows -----------------------------------------------------
fz2 = features.Featurizer().fit(train.copy())
check("fit is deterministic",
      json.dumps(fz.to_dict(), sort_keys=True) == json.dumps(fz2.to_dict(), sort_keys=True))
fz_all = features.Featurizer().fit(df)
check("fitting on more rows changes what is learned (fit sees only its input)",
      fz_all.vocab != fz.vocab or fz_all.medians != fz.medians)
check("val/test rows don't change the training fit",
      features.Featurizer().fit(df[df["split"] == "train"]).to_dict() == fz.to_dict())

# 5. CSV without label -----------------------------------------------------------
raw = pd.read_csv(DATA_FILE, dtype=str, keep_default_na=False)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "nolabel.csv")
    raw.drop(columns=raw.columns[-1]).head(60).to_csv(path, index=False)
    X_nl = fz.transform(features.load_raw(path))
    X_ref = fz.transform(df.head(60))
    check("works without label column", np.allclose(X_nl, X_ref), str(X_nl.shape))

# 6. JSON round trip ------------------------------------------------------------
fz_json = features.Featurizer.from_dict(json.loads(json.dumps(fz.to_dict())))
check("to_dict/from_dict JSON round-trip", np.array_equal(fz_json.transform(train), X))

# 7. odd answers ----------------------------------------------------------------
odd = train.head(4).copy()
odd.loc[0, features.SHORT_NAMES[1:-1]] = ""                      # completely blank row
odd.loc[1, "strategy"] = "Somewhat agree"                        # unknown Likert
odd.loc[2, "price"] = "$5,000 - $10,000 CAD"                     # range with symbols
odd.loc[3, "colour"] = "Light Blue!!"                            # colour with extra word
X_odd = fz.transform(odd)
check("odd answers give finite features", np.isfinite(X_odd).all())
check("price range parsed to midpoint", features.parse_price("$5,000 - $10,000 CAD") == 7500.0)
check("'Light Blue!!' maps to the blue column",
      fz._colour_bucket(features.parse_colour("Light Blue!!")) == "blue")

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
