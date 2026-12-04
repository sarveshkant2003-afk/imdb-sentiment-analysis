"""
Step 1: load the 50,000 raw IMDB reviews, clean them and save one tidy CSV.

Input : data/aclImdb/{train,test}/{pos,neg}/*.txt   (Stanford Large Movie Review Dataset)
Output: data/reviews_clean.csv   columns -> review, clean_review, sentiment (1 = positive, 0 = negative)
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "aclImdb"
OUT_FILE = ROOT / "data" / "reviews_clean.csv"


def load_reviews(raw_dir: Path) -> pd.DataFrame:
    """Read every review file into a DataFrame (the official train/test split is merged on purpose:
    we de-duplicate first and then make our own split, so no review can sit in both sets)."""
    rows = []
    for split in ("train", "test"):
        for label_name, label in (("pos", 1), ("neg", 0)):
            for path in sorted((raw_dir / split / label_name).glob("*.txt")):
                rows.append({"review": path.read_text(encoding="utf-8"), "sentiment": label})
    return pd.DataFrame(rows)


def clean_text(text: str) -> str:
    """Light, explainable cleaning with regular expressions only."""
    text = text.lower()
    text = re.sub(r"<br\s*/?>", " ", text)          # IMDB uses <br /> for line breaks
    text = re.sub(r"<[^>]+>", " ", text)            # any other leftover HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"n't\b", " not", text)           # keep negation visible: "didn't" -> "did not"
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    text = re.sub(r"\s+", " ", text).strip()        # collapse whitespace
    return text


def main() -> None:
    df = load_reviews(RAW_DIR)
    print(f"Loaded reviews           : {len(df):,}")

    before = len(df)
    df = df.drop_duplicates(subset="review").reset_index(drop=True)
    print(f"Exact duplicates removed : {before - len(df):,}")

    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() > 0]

    df["n_words"] = df["clean_review"].str.split().str.len()
    print(f"Reviews kept             : {len(df):,}")
    print(f"Class balance (positive) : {df['sentiment'].mean():.1%}")
    print(f"Median review length     : {int(df['n_words'].median())} words")

    df[["review", "clean_review", "sentiment"]].to_csv(OUT_FILE, index=False)
    print(f"Saved -> {OUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
