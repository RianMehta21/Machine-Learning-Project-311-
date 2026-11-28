"""Shared feature pipeline for the CSC311 project (numpy + pandas only).

Turns raw survey answers into the 676 features described in the proposal
(Table 1). Usage:

    settings = fit(train_df)          # learn everything from training rows only
    X = transform(any_df, settings)   # apply to train / val / test / new data

`settings` is a plain dict of lists and numbers, so it can be saved to JSON
and loaded by pred.py. Nothing here imports sklearn, so pred.py can reuse
this file unchanged.

Feature groups (in this column order):
    numeric  : ease, strategy, injury, individual, price      (standardized)
    multihot : where_*, seasons_*, music_*                    (0/1)
    colour   : colour_<top 7>, colour_other                   (0/1 one-hot)
    flag     : song_missing                                   (0/1)
    tfidf    : food_*, song_*, feeling_*                      (TF-IDF, rows L2-normalized per question)
"""
import json
import re

import numpy as np
import pandas as pd

# Short names for the long question columns (same order as the CSV)
SHORT_NAMES = ["id", "ease", "strategy", "injury", "individual", "where",
               "seasons", "music", "food", "colour", "song", "feeling",
               "price", "label"]
LIKERT = ["strategy", "injury", "individual"]
LIKERT_MAP = {"Strongly disagree": 1, "Disagree": 2, "Neutral": 3,
              "Agree": 4, "Strongly agree": 5}
MULTI = ["where", "seasons", "music"]
TEXT = ["food", "colour", "song", "feeling"]
TFIDF_COLS = ["food", "song", "feeling"]
NUMERIC = ["ease"] + LIKERT + ["price"]
N_COLOURS = 7
MIN_DF = 2                      # a word must appear in >= 2 training answers
PRICE_CLIP_Q = 0.99             # clip price at the training 99th percentile

# Text answers that mean "no answer"
PLACEHOLDERS = {"", "none", "no", "idk", "nil", "n/a", "-", "no idea"}
# Price answers with no number that mean "would not pay" (-> 0)
ZERO_WORDS = r"free|zero|none|nothing|not|unwilling|no willing|don.?t|wouldn.?t"
# Same tokenizer as sklearn's default: words of 2+ letters/digits
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


# ---------------------------------------------------------------- cleaning

def load_csv(path):
    """Read a project CSV and give its columns short names.

    Works with or without the `label` column (the test file may lack it).
    """
    df = pd.read_csv(path)
    return rename_columns(df)


def rename_columns(df):
    df = df.copy()
    n = len(df.columns)
    if n not in (13, 14):
        raise ValueError(f"expected 13 or 14 columns, got {n}")
    df.columns = SHORT_NAMES[:n]
    return df


def clean(df):
    """Normalize missing values and types (no learning happens here)."""
    df = df.copy()
    df["ease"] = pd.to_numeric(df["ease"], errors="coerce")
    for col in LIKERT:
        df[col] = df[col].astype("string").str.strip().map(LIKERT_MAP).astype(float)
    for col in MULTI:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    for col in TEXT:
        s = df[col].astype("string").str.strip()
        df[col] = s.mask(s.str.lower().isin(PLACEHOLDERS))
    df["price"] = df["price"].apply(parse_price)
    return df


def parse_price(value):
    """Turn a free-text price into a number (ranges -> midpoint)."""
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace(",", "")
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)  # "10 000" -> "10000"
    numbers = re.findall(r"\d+\.?\d*", text)
    if numbers:
        return float(np.mean([float(n) for n in numbers[:2]]))
    if re.search(ZERO_WORDS, text):
        return 0.0
    return np.nan


def clean_colour(s):
    """Lowercase, strip punctuation: 'Orange.' -> 'orange'."""
    s = s.str.lower().str.replace(r"[^\w\s]", "", regex=True).str.strip()
    return s.replace("", pd.NA)


def split_options(s):
    """'Pop,Rock' -> ['Pop', 'Rock'];  missing -> []."""
    return s.fillna("").apply(
        lambda v: [o.strip() for o in str(v).split(",") if o.strip()])


def tokenize(text):
    if pd.isna(text):
        return []
    return TOKEN_RE.findall(str(text).lower())


# ---------------------------------------------------------------- fit / transform

def fit(train_df):
    """Learn every data-dependent setting from the training rows only."""
    df = clean(train_df)
    settings = {}

    # Medians for imputation, price clip value, then mean/std for scaling
    medians = {col: float(df[col].median()) for col in NUMERIC}
    clip = float(df["price"].quantile(PRICE_CLIP_Q))
    settings["medians"] = medians
    settings["price_clip"] = clip
    numeric = _numeric_block(df, medians, clip)
    settings["mean"] = numeric.mean(axis=0).tolist()
    std = numeric.std(axis=0)
    settings["std"] = np.where(std > 0, std, 1.0).tolist()

    # Multi-select options seen in training (sorted for a fixed order)
    settings["options"] = {
        col: sorted(set(o for opts in split_options(df[col]) for o in opts))
        for col in MULTI}

    # Top colours by training frequency (ties broken alphabetically)
    counts = clean_colour(df["colour"]).value_counts()
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    settings["colours"] = [c for c, _ in ranked[:N_COLOURS]]

    # TF-IDF vocabulary and IDF weights, one per text question
    n_docs = len(df)
    settings["tfidf"] = {}
    for col in TFIDF_COLS:
        doc_freq = {}
        for tokens in df[col].apply(tokenize):
            for word in set(tokens):
                doc_freq[word] = doc_freq.get(word, 0) + 1
        vocab = sorted(w for w, c in doc_freq.items() if c >= MIN_DF)
        # smoothed IDF, same formula as sklearn: ln((1 + n) / (1 + df)) + 1
        idf = [float(np.log((1 + n_docs) / (1 + doc_freq[w])) + 1) for w in vocab]
        settings["tfidf"][col] = {"vocab": vocab, "idf": idf}

    settings["feature_names"] = _feature_names(settings)
    settings["groups"] = _groups(settings)
    return settings


def transform(raw_df, settings):
    """Apply learned settings to any rows. Returns a float numpy array."""
    df = clean(raw_df)
    blocks = []

    numeric = _numeric_block(df, settings["medians"], settings["price_clip"])
    blocks.append((numeric - np.array(settings["mean"])) / np.array(settings["std"]))

    for col in MULTI:
        chosen = split_options(df[col])
        opts = settings["options"][col]
        blocks.append(np.array([[1.0 if o in c else 0.0 for o in opts]
                                for c in chosen]).reshape(len(df), len(opts)))

    colour = clean_colour(df["colour"])
    top = settings["colours"]
    onehot = np.zeros((len(df), len(top) + 1))
    for i, c in enumerate(colour):
        onehot[i, top.index(c) if (not pd.isna(c) and c in top) else len(top)] = 1.0
    blocks.append(onehot)

    blocks.append(df["song"].isna().to_numpy(dtype=float).reshape(-1, 1))

    for col in TFIDF_COLS:
        blocks.append(_tfidf_block(df[col], settings["tfidf"][col]))

    X = np.hstack(blocks)
    assert X.shape[1] == len(settings["feature_names"])
    return X


# ---------------------------------------------------------------- helpers

def _numeric_block(df, medians, clip):
    cols = []
    for col in NUMERIC:
        v = df[col].astype(float).fillna(medians[col]).to_numpy()
        if col == "price":
            v = np.log1p(np.clip(v, 0, clip))
        cols.append(v)
    return np.column_stack(cols)


def _tfidf_block(texts, spec):
    vocab = spec["vocab"]
    index = {w: j for j, w in enumerate(vocab)}
    idf = np.array(spec["idf"])
    M = np.zeros((len(texts), len(vocab)))
    for i, tokens in enumerate(texts.apply(tokenize)):
        for w in tokens:
            j = index.get(w)
            if j is not None:          # words unseen in training are ignored
                M[i, j] += 1.0
    M *= idf
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms > 0, norms, 1.0)


def _feature_names(s):
    names = list(NUMERIC)
    for col in MULTI:
        names += [f"{col}={o}" for o in s["options"][col]]
    names += [f"colour={c}" for c in s["colours"]] + ["colour=other"]
    names += ["song_missing"]
    for col in TFIDF_COLS:
        names += [f"{col}:{w}" for w in s["tfidf"][col]["vocab"]]
    return names


def _groups(s):
    """Column index ranges [start, end) per feature type (useful for Naive Bayes)."""
    sizes = [("numeric", len(NUMERIC)),
             ("multihot", sum(len(s["options"][c]) for c in MULTI)),
             ("colour", len(s["colours"]) + 1),
             ("flag", 1)]
    sizes += [(f"tfidf_{c}", len(s["tfidf"][c]["vocab"])) for c in TFIDF_COLS]
    groups, start = {}, 0
    for name, size in sizes:
        groups[name] = [start, start + size]
        start += size
    return groups


def save_settings(settings, path):
    with open(path, "w") as f:
        json.dump(settings, f)


def load_settings(path):
    with open(path) as f:
        return json.load(f)
