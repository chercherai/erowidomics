"""Shared helpers for the Erowid pipeline."""

import re
from pathlib import Path

import polars as pl
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

REPO = Path(__file__).resolve().parent.parent
A = REPO / "artifacts"

# English word tokens: letters, internal apostrophes/hyphens; drop pure numbers
TOKEN = re.compile(r"[a-z][a-z'\-]{1,}")
# generic report-writing filler on top of sklearn's English list, so it doesn't
# surface as "concepts"
STOP = set(ENGLISH_STOP_WORDS) | {
    "just", "like", "really", "got", "get", "went", "know", "started", "started",
    "felt", "feeling", "feel", "time", "back", "did", "didn", "don", "ve", "ll",
    "thing", "things", "way", "little", "bit", "lot", "going", "come", "came",
    "took", "take", "began", "started", "minutes", "hours", "hour", "minute",
    "day", "night", "www", "http", "https", "com", "org", "erowid",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 2]


def read_reports(min_words: int = 30) -> pl.DataFrame:
    """Reports in stable uid order, long enough to carry vocabulary."""
    df = pl.read_parquet(A / "reports.parquet")
    return df.filter(pl.col("n_words") >= min_words).sort("uid")
