import re

import numpy as np
import pandas as pd

LABELS = ["Baseball", "Basketball", "Soccer"]

COLUMNS = {
    "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.": "ease",
    "Success in this sport depends heavily on strategy and planning.": "strategy",
    "Players must be comfortable with a high risk of injury.": "injury",
    "Individual brilliance can outweigh teamwork in this sport.": "individual",
    "Where might you play this sport?": "where",
    "During which seasons would you be most likely to play this sport recreationally in Toronto?": "seasons",
    "What types of music do you most associate with this sport?": "music",
    "What foods and drinks do you associate with watching this sport in the place or culture you know best?": "food",
    "What colour do you associate with this sport?": "colour",
    "Which song do you associate with this sport?": "song",
    "How do you feel when you watch this sport?": "feeling",
    "How much would you be willing to pay for a decent seat at a professional competition of this sport?": "price",
}
SHORT_NAMES = ["id"] + list(COLUMNS.values()) + ["label"]

LIKERT = ["strategy", "injury", "individual"]
LIKERT_MAP = {"strongly disagree": 1, "disagree": 2, "neutral": 3,
              "agree": 4, "strongly agree": 5}
MULTI = ["where", "seasons", "music"]
TEXT = ["food", "song", "feeling"]
NUMERIC = ["ease"] + LIKERT + ["price"]

PLACEHOLDERS = {
    "", "none", "no", "nope", "nil", "na", "n/a", "-", "idk", "unsure",
    "not sure", "no idea", "i don't know", "i dont know", "#name",
    "none in particular", "nothing in particular", "no particular song",
    "no song", "no song in particular",
}
STRIP_CHARS = " .!?*"
STOPWORDS = {
    "a", "an", "and", "the", "of", "to", "in", "on", "for", "with", "is",
    "it", "i", "my", "me", "or", "at", "by", "this", "that", "be", "are",
    "as", "so", "but", "very", "really", "s", "t", "when", "its", "im",
}
TEXT_FIXES = [
    (r"hot\s*-?\s*dogs?", "hot dog"),
    (r"&", " and "),
    (r"coca\s*-?\s*cola", "coke"),
    (r"\bpop\s*corn", "popcorn"),
]

ZERO_WORDS = r"free|zero|none|nothing|not|unwilling|no willing|don.?t|wouldn.?t"
RANGE = re.compile(r"(\d+\.?\d*)\s*\$?\s*(?:-|–|to)\s*\$?\s*(\d+\.?\d*)")


# Read a CSV (with or without a label column) and give it short column names.
def load_raw(filename):
    df = pd.read_csv(filename, dtype=str, keep_default_na=False)
    renamed = {c: COLUMNS.get(c.strip(), c) for c in df.columns}
    df = df.rename(columns=renamed)
    if not set(COLUMNS.values()).issubset(df.columns):
        names = SHORT_NAMES if df.shape[1] == len(SHORT_NAMES) else SHORT_NAMES[:-1]
        df.columns = names[:df.shape[1]]
    for col in COLUMNS.values():
        if col not in df.columns:
            df[col] = ""
    return df.reset_index(drop=True)


# Load the training CSV with its split (train/val/test) and CV fold columns attached.
def load_data(data_file="csc311_project_training_202609.csv",
              split_file="split.csv", folds_file="folds.csv"):
    df = load_raw(data_file)
    df["id"] = df["id"].astype(int)
    df = df.merge(pd.read_csv(split_file), on="id", how="left")
    df = df.merge(pd.read_csv(folds_file), on="id", how="left")
    df["fold"] = df["fold"].fillna(-1).astype(int)
    return df


# Map sport names to integer class indices 0, 1, 2.
def labels_to_int(labels):
    index = {name: i for i, name in enumerate(LABELS)}
    return np.array([index[str(l).strip()] for l in labels])


# Map integer class indices back to sport names.
def int_to_labels(y):
    return [LABELS[int(i)] for i in y]


# Return a stripped string, or None if the answer is blank or a placeholder.
def clean_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    if text.lower().strip(STRIP_CHARS) in PLACEHOLDERS:
        return None
    return text


# Lowercase, normalize spellings, split into words and drop stopwords and plural s.
def tokenize(value):
    text = clean_text(value)
    if text is None:
        return []
    text = text.lower()
    for pattern, repl in TEXT_FIXES:
        text = re.sub(pattern, repl, text)
    words = re.findall(r"[a-z0-9]+", text)
    out = []
    for w in words:
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w not in STOPWORDS:
            out.append(w)
    return out


# Turn a free-text price into a number (ranges become their midpoint), or NaN.
def parse_price(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).lower().replace(",", "").strip()
    if text == "":
        return np.nan
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "", text)
    if "scale" in text:
        return np.nan
    match = RANGE.search(text)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2
    numbers = re.findall(r"\d+\.?\d*", text)
    if numbers:
        return float(numbers[0])
    if re.search(ZERO_WORDS, text):
        return 0.0
    return np.nan


# Map a Likert answer to 1-5, or NaN if missing or unrecognised.
def parse_likert(value):
    return LIKERT_MAP.get(str(value).strip().lower(), np.nan)


# Parse the 0-10 ease rating, clipping to the valid range, or NaN.
def parse_ease(value):
    match = re.search(r"\d+\.?\d*", str(value))
    if not match:
        return np.nan
    return float(np.clip(float(match.group()), 0, 10))


# Split a multi-select answer into a set of option strings.
def parse_multi(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {opt.strip() for opt in str(value).split(",") if opt.strip()}


# Lowercase a colour answer and strip punctuation, or None if missing.
def parse_colour(value):
    text = clean_text(value)
    if text is None:
        return None
    text = re.sub(r"[^\w\s]", "", text.lower()).strip()
    return text or None


class Featurizer:
    # Store the preprocessing settings; nothing is learned until fit().
    def __init__(self, min_df=2, n_colours=7, clip_quantile=0.99, ngram=1):
        self.min_df = min_df
        self.n_colours = n_colours
        self.clip_quantile = clip_quantile
        self.ngram = ngram

    # Parse every raw column into clean numbers, sets, and token lists.
    def _parse(self, df):
        parsed = {
            "ease": np.array([parse_ease(v) for v in df["ease"]], dtype=float),
            "price": np.array([parse_price(v) for v in df["price"]], dtype=float),
            "colour": [parse_colour(v) for v in df["colour"]],
            "song_missing": np.array([clean_text(v) is None for v in df["song"]],
                                     dtype=float),
        }
        for col in LIKERT:
            parsed[col] = np.array([parse_likert(v) for v in df[col]], dtype=float)
        for col in MULTI:
            parsed[col] = [parse_multi(v) for v in df[col]]
        for col in TEXT:
            parsed[col] = [self._ngrams(tokenize(v)) for v in df[col]]
        return parsed

    # Add n-grams up to self.ngram to a token list.
    def _ngrams(self, tokens):
        out = list(tokens)
        for n in range(2, self.ngram + 1):
            out += [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        return out

    # Learn medians, clip value, scaling, options, colours and TF-IDF vocab from training rows.
    def fit(self, df):
        p = self._parse(df)
        n = len(df)

        valid_price = p["price"][~np.isnan(p["price"])]
        self.price_clip = float(np.quantile(valid_price, self.clip_quantile))
        self.medians = {}
        for col in NUMERIC:
            values = p[col][~np.isnan(p[col])]
            self.medians[col] = float(np.median(values)) if len(values) else 0.0

        numeric = self._numeric_raw(p)
        self.mean = numeric.mean(axis=0).tolist()
        std = numeric.std(axis=0)
        self.std = np.where(std > 0, std, 1.0).tolist()

        self.options = {col: sorted(set().union(*p[col])) for col in MULTI}

        colour_counts = pd.Series([c for c in p["colour"] if c]).value_counts()
        self.colours = colour_counts.head(self.n_colours).index.tolist()

        self.vocab, self.idf = {}, {}
        for col in TEXT:
            doc_freq = pd.Series([w for toks in p[col] for w in set(toks)]).value_counts()
            words = sorted(doc_freq[doc_freq >= self.min_df].index)
            self.vocab[col] = words
            df_counts = doc_freq.reindex(words).values.astype(float)
            self.idf[col] = (np.log((1 + n) / (1 + df_counts)) + 1).tolist()

        self.feature_names = self._build_names()
        return self

    # Impute, clip and log-transform the numeric columns into an (n, 5) array.
    def _numeric_raw(self, p):
        cols = []
        for col in NUMERIC:
            x = np.where(np.isnan(p[col]), self.medians[col], p[col])
            if col == "price":
                x = np.log1p(np.clip(x, 0, self.price_clip))
            cols.append(x)
        return np.column_stack(cols)

    # Map a cleaned colour to one of the top colours, or "other".
    def _colour_bucket(self, colour):
        if colour is None:
            return "other"
        if colour in self.colours:
            return colour
        for word in colour.split():
            if word in self.colours:
                return word
        return "other"

    # Build the TF-IDF matrix for one text column using the fitted vocabulary.
    def _tfidf(self, docs, col):
        index = {w: j for j, w in enumerate(self.vocab[col])}
        X = np.zeros((len(docs), len(index)))
        for i, toks in enumerate(docs):
            for w in toks:
                j = index.get(w)
                if j is not None:
                    X[i, j] += 1
        X *= np.array(self.idf[col])
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        return X / np.where(norms > 0, norms, 1.0)

    # Turn a raw DataFrame into the feature matrix (numeric | binary | TF-IDF).
    def transform(self, df):
        p = self._parse(df)
        n = len(df)

        numeric = (self._numeric_raw(p) - np.array(self.mean)) / np.array(self.std)

        binary = []
        for col in MULTI:
            for opt in self.options[col]:
                binary.append([opt in s for s in p[col]])
        buckets = [self._colour_bucket(c) for c in p["colour"]]
        for c in self.colours + ["other"]:
            binary.append([b == c for b in buckets])
        binary.append(p["song_missing"])
        binary = np.array(binary, dtype=float).T.reshape(n, -1)

        text = [self._tfidf(p[col], col) for col in TEXT]
        return np.hstack([numeric, binary] + text)

    # Fit on df and return its feature matrix.
    def fit_transform(self, df):
        return self.fit(df).transform(df)

    # Names of every output column, in the same order as transform().
    def _build_names(self):
        names = list(NUMERIC)
        for col in MULTI:
            names += [f"{col}={opt}" for opt in self.options[col]]
        names += [f"colour={c}" for c in self.colours + ["other"]]
        names.append("song_missing")
        for col in TEXT:
            names += [f"{col}:{w}" for w in self.vocab[col]]
        return names

    # Column slices for each feature type (used by the mixed Naive Bayes).
    @property
    def blocks(self):
        n_num = len(NUMERIC)
        n_bin = sum(len(self.options[c]) for c in MULTI) + len(self.colours) + 2
        return {"numeric": slice(0, n_num),
                "binary": slice(n_num, n_num + n_bin),
                "text": slice(n_num + n_bin, len(self.feature_names))}

    # Export everything learned in fit() as plain JSON-safe Python types.
    def to_dict(self):
        keys = ["min_df", "n_colours", "clip_quantile", "ngram", "price_clip",
                "medians", "mean", "std", "options", "colours", "vocab", "idf",
                "feature_names"]
        return {k: getattr(self, k) for k in keys}

    # Rebuild a fitted Featurizer from to_dict() output.
    @classmethod
    def from_dict(cls, d):
        f = cls(d["min_df"], d["n_colours"], d["clip_quantile"], d["ngram"])
        for k, v in d.items():
            setattr(f, k, v)
        return f
