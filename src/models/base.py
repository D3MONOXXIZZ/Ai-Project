"""Base interface and shared utilities for movie recommenders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import MAX_RATING, MIN_RATING


def clip_ratings(values: np.ndarray | float) -> np.ndarray | float:
    """Clip predicted ratings to the valid MovieLens [1.0, 5.0] scale."""
    return np.clip(values, MIN_RATING, MAX_RATING)


class BaseRecommender(ABC):
    """Abstract base class for all recommender models."""

    name: str = "BaseRecommender"

    def __init__(self) -> None:
        self.user_id_to_idx: Dict[int, int] = {}
        self.idx_to_user_id: np.ndarray = np.array([], dtype=int)
        self.movie_id_to_idx: Dict[int, int] = {}
        self.idx_to_movie_id: np.ndarray = np.array([], dtype=int)
        self.user_seen_indices: Dict[int, np.ndarray] = {}
        self.global_mean: float = 3.0

    def _init_mappings(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
        movie_ids = np.sort(movies["movie_id"].unique().astype(int))
        user_ids = np.sort(train_ratings["user_id"].unique().astype(int))
        self.idx_to_movie_id = movie_ids
        self.movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(movie_ids)}
        self.idx_to_user_id = user_ids
        self.user_id_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
        self.global_mean = (
            float(train_ratings["rating"].mean()) if len(train_ratings) > 0 else 3.0
        )

        self.user_seen_indices = {}
        for uid, group in train_ratings.groupby("user_id", sort=False):
            idxs = [
                self.movie_id_to_idx[int(m)]
                for m in group["movie_id"].values
                if int(m) in self.movie_id_to_idx
            ]
            self.user_seen_indices[int(uid)] = np.array(idxs, dtype=int)

    @abstractmethod
    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> "BaseRecommender":
        """Fit the model on training ratings and movie metadata."""

    @abstractmethod
    def predict_user_all(self, user_id: int) -> np.ndarray:
        """Predict ratings for all movies in idx_to_movie_id order for an Existing User."""

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict a single 1.0–5.0 rating for a (user_id, movie_id) pair."""
        if movie_id not in self.movie_id_to_idx:
            return float(clip_ratings(self.global_mean))
        all_preds = self.predict_user_all(user_id)
        return float(all_preds[self.movie_id_to_idx[movie_id]])

    def recommend_top_n(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[int, float]]:
        """Return top-N (movie_id, predicted_rating) pairs from the user's Candidate Pool."""
        scores = self.predict_user_all(user_id).astype(np.float64, copy=True)
        if exclude_seen and user_id in self.user_seen_indices:
            scores[self.user_seen_indices[user_id]] = -np.inf

        n_items = len(scores)
        top_n = min(n, n_items)
        if top_n <= 0:
            return []

        top_indices = np.argsort(-scores, kind="mergesort")[:top_n]
        results: List[Tuple[int, float]] = []
        for idx in top_indices:
            if not np.isfinite(scores[idx]):
                continue
            results.append((int(self.idx_to_movie_id[idx]), float(scores[idx])))
        return results
