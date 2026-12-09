"""Data acquisition, preprocessing, and per-user temporal splitting for MovieLens 100K."""

from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None

from src.config import (
    BAYESIAN_PRIOR_WEIGHT,
    GENRE_COLUMNS,
    MOVIELENS_DIR,
    MOVIELENS_URL,
    RAW_DATA_DIR,
    TEST_RATIO,
)


def download_movielens(
    target_dir: Path = MOVIELENS_DIR,
    url: str = MOVIELENS_URL,
) -> Path:
    """Download and extract MovieLens 100K if it is not already present locally."""
    data_file = target_dir / "u.data"
    item_file = target_dir / "u.item"
    if data_file.exists() and item_file.exists():
        return target_dir

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ssl_ctx = (
        ssl.create_default_context(cafile=certifi.where())
        if certifi is not None
        else ssl.create_default_context()
    )
    with urllib.request.urlopen(url, timeout=60, context=ssl_ctx) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        zf.extractall(RAW_DATA_DIR)

    if not data_file.exists() or not item_file.exists():
        raise FileNotFoundError(
            f"Expected MovieLens files u.data and u.item in {target_dir} after extraction."
        )
    return target_dir


def load_ratings(data_dir: Path = MOVIELENS_DIR) -> pd.DataFrame:
    """Load MovieLens 100K ratings (u.data)."""
    data_dir = download_movielens(data_dir)
    ratings = pd.read_csv(
        data_dir / "u.data",
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        dtype={"user_id": int, "movie_id": int, "rating": float, "timestamp": int},
    )
    return ratings


def load_movies(data_dir: Path = MOVIELENS_DIR) -> pd.DataFrame:
    """Load MovieLens 100K movie metadata (u.item) with structured genre fields."""
    data_dir = download_movielens(data_dir)
    raw_cols = [
        "movie_id",
        "title",
        "release_date",
        "video_release_date",
        "imdb_url",
        *GENRE_COLUMNS,
    ]
    movies = pd.read_csv(
        data_dir / "u.item",
        sep="|",
        names=raw_cols,
        encoding="latin-1",
    )

    movies["release_year"] = (
        movies["release_date"]
        .astype(str)
        .str.extract(r"(\d{4})", expand=False)
        .astype(float)
    )

    def _extract_genres(row: pd.Series) -> list[str]:
        active = [g for g in GENRE_COLUMNS if g != "unknown" and int(row[g]) == 1]
        return active if active else ["unknown"]

    movies["genres"] = movies.apply(_extract_genres, axis=1)
    movies["genre_text"] = movies["genres"].apply(lambda gs: "|".join(gs))

    keep_cols = [
        "movie_id",
        "title",
        "release_date",
        "release_year",
        "genres",
        "genre_text",
        *GENRE_COLUMNS,
    ]
    return movies[keep_cols].copy()


def temporal_user_split(
    ratings: pd.DataFrame,
    test_ratio: float = TEST_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings chronologically into earliest (train) and most recent (test).

    Guarantees:
    - No future leakage: for every user, max(train.timestamp) <= min(test.timestamp).
    - Every user with at least 2 ratings appears in both train and test.
    - Deterministic tie-breaking by movie_id when timestamps are identical.
    """
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")

    ordered = ratings.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    ).reset_index(drop=True)

    train_parts = []
    test_parts = []
    for _, group in ordered.groupby("user_id", sort=False):
        n = len(group)
        if n < 2:
            train_parts.append(group)
            continue
        n_test = max(1, min(n - 1, int(round(n * test_ratio))))
        split_idx = n - n_test
        train_parts.append(group.iloc[:split_idx])
        test_parts.append(group.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = (
        pd.concat(test_parts, ignore_index=True)
        if test_parts
        else ordered.iloc[0:0].copy()
    )
    return train_df, test_df


def compute_movie_stats(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    prior_weight: float = BAYESIAN_PRIOR_WEIGHT,
) -> pd.DataFrame:
    """Attach rating_count, mean_rating, and bayesian_rating to the movies DataFrame."""
    global_mean = float(ratings["rating"].mean()) if len(ratings) > 0 else 3.0
    stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(rating_count="count", mean_rating="mean")
        .reset_index()
    )
    base_movies = movies.drop(
        columns=["rating_count", "mean_rating", "bayesian_rating"], errors="ignore"
    )
    enriched = base_movies.merge(stats, on="movie_id", how="left")
    enriched["rating_count"] = enriched["rating_count"].fillna(0).astype(int)
    enriched["mean_rating"] = enriched["mean_rating"].fillna(global_mean).astype(float)
    v = enriched["rating_count"].astype(float)
    r = enriched["mean_rating"].astype(float)
    enriched["bayesian_rating"] = (
        (v / (v + prior_weight)) * r + (prior_weight / (v + prior_weight)) * global_mean
    )
    return enriched


def get_available_genres() -> list[str]:
    """Return user-facing MovieLens genres (excluding 'unknown')."""
    return [g for g in GENRE_COLUMNS if g != "unknown"]
