"""Tests for per-user temporal split integrity and zero future leakage."""

import pandas as pd
import pytest

from src.data import temporal_user_split


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    for uid in range(1, 6):
        for step in range(1, 11):
            rows.append(
                {
                    "user_id": uid,
                    "movie_id": (uid * 100) + step,
                    "rating": float((step % 5) + 1),
                    "timestamp": 1_000_000 + step * 100 + uid,
                }
            )
    return pd.DataFrame(rows)


def test_temporal_split_no_future_leakage():
    ratings = _synthetic_ratings()
    train_df, test_df = temporal_user_split(ratings, test_ratio=0.20)

    assert len(train_df) + len(test_df) == len(ratings)
    for uid in ratings["user_id"].unique():
        u_train = train_df[train_df["user_id"] == uid]
        u_test = test_df[test_df["user_id"] == uid]
        assert len(u_train) == 8
        assert len(u_test) == 2
        assert u_train["timestamp"].max() <= u_test["timestamp"].min()
        assert set(u_train["movie_id"]).isdisjoint(set(u_test["movie_id"]))


def test_temporal_split_invalid_ratio_raises():
    ratings = _synthetic_ratings()
    with pytest.raises(ValueError):
        temporal_user_split(ratings, test_ratio=0.0)
    with pytest.raises(ValueError):
        temporal_user_split(ratings, test_ratio=1.0)
