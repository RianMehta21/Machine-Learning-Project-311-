import os
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "csc311_project_training_202609.csv"

SHORT_NAMES = ["id", "ease", "strategy", "injury", "individual", "where",
               "seasons", "music", "food", "colour", "song", "feeling",
               "price", "label"]
LIKERT = ["strategy", "injury", "individual"]
LIKERT_ORDER = ["Strongly disagree", "Disagree", "Neutral", "Agree",
                "Strongly agree"]
MULTI = ["where", "seasons", "music"]
TEXT = ["food", "colour", "song", "feeling"]
SPORTS = ["Baseball", "Basketball", "Soccer"]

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
    "as", "so", "but", "very", "feel", "really", "s", "t", "like", "when",
}

ZERO_WORDS = r"free|zero|none|nothing|not|unwilling|no willing|don.?t|wouldn.?t"
RANGE = re.compile(r"(\d+\.?\d*)\s*\$?\s*(?:-|–|to)\s*\$?\s*(\d+\.?\d*)")


def load_train():
    df = pd.read_csv(DATA_FILE)
    df.columns = SHORT_NAMES
    for col in MULTI + LIKERT:
        df[col] = df[col].str.strip().replace("", np.nan)
    for col in TEXT:
        df[col] = df[col].str.strip()
        normalized = df[col].str.lower().str.strip(STRIP_CHARS)
        df.loc[normalized.isin(PLACEHOLDERS), col] = np.nan

    split = pd.read_csv("split.csv")
    df = df.merge(split, on="id")
    return df[df["split"] == "train"].copy()


def parse_price(value):
    if pd.isna(value):
        return np.nan
    text = str(value).lower().replace(",", "")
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


def likert_numeric(train):
    return train[LIKERT].apply(lambda s: s.map(
        {a: i + 1 for i, a in enumerate(LIKERT_ORDER)}))


def clean_colour(train):
    return (train["colour"].str.lower()
            .str.replace(r"[^\w\s]", "", regex=True).str.strip()
            .replace("", np.nan))


def tokenize(text):
    if pd.isna(text):
        return set()
    words = re.findall(r"[a-z]+", str(text).lower())
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
    return {w for w in words if w not in STOPWORDS}


def by_sport_percent(indicators, labels):
    return (indicators.groupby(labels).mean() * 100).round(1).T


def missing_values(train):
    print("\nMissing values:")
    missing = pd.DataFrame({
        "count": train.isna().sum(),
        "percent": (train.isna().mean() * 100).round(1),
    })
    print(missing.drop(["id", "label", "split"]).to_string())

    print("\nSong missing % by sport:")
    print(train["song"].isna().groupby(train["label"]).mean().mul(100).round(1)
          .to_string())

    features = train.drop(columns=["id", "label", "split"])
    print(f"\nRows with every feature missing: {features.isna().all(axis=1).sum()}")


def numeric_and_likert(train):
    print(f"\nEase: mean {train['ease'].mean():.2f}, median {train['ease'].median()}")

    for col in LIKERT:
        print(f"\n{col}:")
        print(train[col].value_counts().reindex(LIKERT_ORDER).to_string())
        agree = train[col].isin(["Agree", "Strongly agree"]).sum()
        print(f"Agree or strongly agree: {agree / train[col].notna().sum() * 100:.0f}%")

    print("\nCorrelation of ease and Likert features:")
    print(pd.concat([train["ease"], likert_numeric(train)], axis=1)
          .corr().round(2).to_string())


def colour(train):
    lower = train["colour"].str.lower()
    clean = clean_colour(train)
    print(f"\nColour: {train['colour'].nunique()} distinct raw, "
          f"{lower.nunique()} after lowercasing, "
          f"{clean.nunique()} after removing punctuation")
    top7 = clean.value_counts().head(7)
    print(top7.to_string())
    print(f"Top 7 cover {top7.sum() / clean.notna().sum() * 100:.1f}% of answers")


def price(train):
    price = train["price"].apply(parse_price)
    print(f"\nPrice: {train['price'].isna().sum()} blank, "
          f"{price.isna().sum()} with no usable number (incl. blanks), "
          f"{price.isna().mean() * 100:.1f}% of rows")
    print(f"Valid: {price.notna().sum()}, median {price.median()}, "
          f"mean {price.mean():.0f}, 75th percentile {price.quantile(0.75)}, "
          f"max {price.max()}")
    print(f"Exactly $0: {(price == 0).sum() / price.notna().sum() * 100:.1f}%")
    print(f"Clip value (99th percentile): {price.quantile(0.99):.0f}")
    return price


def numeric_by_sport(train, price):
    num = pd.concat([train["ease"], likert_numeric(train)], axis=1)
    num["log_price"] = np.log1p(price.clip(upper=price.quantile(0.99)))
    print("\nPer-sport mean and SD of numeric features:")
    print(num.groupby(train["label"]).agg(["mean", "std"]).round(2).T.to_string())
    print("\nPer-sport median price:")
    print(price.groupby(train["label"]).median().to_string())
    return num


def multiselect_by_sport(train):
    tables = {}
    for col in MULTI:
        dummies = train[col].str.get_dummies(sep=",")
        tables[col] = by_sport_percent(dummies, train["label"])
        print(f"\n{col}: % of rows selecting each option, by sport")
        print(tables[col].to_string())
    return tables


def colour_by_sport(train):
    clean = clean_colour(train)
    top7 = clean.value_counts().head(7).index
    grouped = clean.where(clean.isin(top7), "other").fillna("other")
    table = pd.crosstab(grouped, train["label"], normalize="columns").mul(100).round(1)
    print("\nColour: % of each sport's rows, by colour")
    print(table.to_string())
    return table


def top_words_by_sport(train, col, k=8, min_rows=5):
    tokens = train[col].apply(tokenize)
    vocab = sorted({w for t in tokens for w in t})
    hits = pd.DataFrame({w: tokens.apply(lambda t, w=w: w in t) for w in vocab})
    hits = hits.loc[:, hits.sum() >= min_rows]
    per_sport = hits.groupby(train["label"]).mean()
    overall = hits.mean()
    print(f"\n{col}: most sport-specific words "
          f"(% of that sport's rows / % of all rows)")
    result = {}
    for sport in SPORTS:
        lift = (per_sport.loc[sport] / overall).round(2)
        order = pd.DataFrame({"lift": lift, "pct": per_sport.loc[sport]})
        top = order.sort_values(["lift", "pct"], ascending=False).head(k).index
        result[sport] = pd.DataFrame({
            "pct_in_sport": (per_sport.loc[sport, top] * 100).round(1),
            "pct_overall": (overall[top] * 100).round(1),
            "lift": lift[top].round(2),
        })
        print(f"  {sport}:")
        print(result[sport].to_string())
    return result


def mutual_information(feature, labels):
    joint = pd.crosstab(feature, labels, normalize=True).values
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (px @ py)[nz])).sum())


def feature_ranking(train, price, top=25):
    feats = {}
    feats["ease"] = train["ease"].fillna(-1)
    for col in LIKERT:
        feats[col] = train[col].fillna("missing")
    feats["price_bin"] = pd.qcut(price.rank(method="first"), 5,
                                 labels=False).fillna(-1)
    feats["song_missing"] = train["song"].isna()
    clean = clean_colour(train)
    for c in clean.value_counts().head(7).index:
        feats[f"colour={c}"] = clean == c
    for col in MULTI:
        dummies = train[col].str.get_dummies(sep=",")
        for opt in dummies.columns:
            feats[f"{col}={opt}"] = dummies[opt]
    for col in ["food", "song", "feeling"]:
        tokens = train[col].apply(tokenize)
        counts = pd.Series([w for t in tokens for w in t]).value_counts()
        for w in counts[counts >= 5].index:
            feats[f"{col}:{w}"] = tokens.apply(lambda t, w=w: w in t)

    scores = pd.Series({name: mutual_information(f, train["label"])
                        for name, f in feats.items()}).sort_values(ascending=False)
    print(f"\nTop {top} features by mutual information with the label (bits, max 1.585):")
    print(scores.head(top).round(3).to_string())
    print(f"\nBottom 10 features:")
    print(scores.tail(10).round(4).to_string())
    return scores


def plots(train, price, num, multi_tables, colour_table, scores):
    os.makedirs("figs", exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes[0, 0].hist(train["ease"].dropna(), bins=11, edgecolor="black")
    axes[0, 0].set_title("Ease (0-10)")
    axes[0, 0].set_xlabel("Rating")
    axes[0, 0].set_ylabel("Count")
    for ax, col in zip([axes[0, 1], axes[0, 2], axes[1, 0]], LIKERT):
        counts = train[col].value_counts().reindex(LIKERT_ORDER)
        ax.bar(range(5), counts.values)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["SD", "D", "N", "A", "SA"])
        ax.set_title(col)
        ax.set_ylabel("Count")
    axes[1, 1].hist(price.dropna(), bins=30, edgecolor="black")
    axes[1, 1].set_title("Price (raw)")
    axes[1, 1].set_xlabel("$")
    clip = price.quantile(0.99)
    axes[1, 2].hist(np.log1p(price.dropna().clip(upper=clip)), bins=30,
                    edgecolor="black")
    axes[1, 2].set_title("Price (clipped at 99th percentile, log1p)")
    axes[1, 2].set_xlabel("log(1 + $)")
    plt.tight_layout()
    plt.savefig("figs/distributions.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    for ax, col in zip(axes, num.columns):
        data = [num.loc[train["label"] == s, col].dropna() for s in SPORTS]
        ax.boxplot(data)
        ax.set_xticks(range(1, 4))
        ax.set_xticklabels(SPORTS)
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig("figs/numeric_by_sport.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                             gridspec_kw={"width_ratios": [1, 1, 1], "wspace": 0.9})
    for ax, col in zip(axes, MULTI):
        table = multi_tables[col]
        im = ax.imshow(table.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(3))
        ax.set_xticklabels(table.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(table)))
        ax.set_yticklabels(table.index, fontsize=8)
        ax.set_title(col)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                v = table.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 60 else "black")
    fig.colorbar(im, ax=axes, shrink=0.6, label="% of sport's rows")
    plt.savefig("figs/multiselect_by_sport.png", dpi=150, bbox_inches="tight")
    plt.close()

    colour_table.T.plot(kind="bar", stacked=True, figsize=(7, 5), colormap="tab10")
    plt.title("Colour by sport")
    plt.ylabel("% of sport's rows")
    plt.xticks(rotation=0)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig("figs/colour_by_sport.png", dpi=150)
    plt.close()

    top = scores.head(20)[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top.index, top.values)
    plt.xlabel("Mutual information with label (bits)")
    plt.title("Most predictive features (train split)")
    plt.tight_layout()
    plt.savefig("figs/feature_ranking.png", dpi=150)
    plt.close()

    print("\nSaved plots to figs/")


def main():
    train = load_train()
    missing_values(train)
    numeric_and_likert(train)
    colour(train)
    p = price(train)
    num = numeric_by_sport(train, p)
    multi_tables = multiselect_by_sport(train)
    colour_table = colour_by_sport(train)
    for col in ["food", "song", "feeling"]:
        top_words_by_sport(train, col)
    scores = feature_ranking(train, p)
    plots(train, p, num, multi_tables, colour_table, scores)


if __name__ == "__main__":
    main()
