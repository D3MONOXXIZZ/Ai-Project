"""Item-Item Collaborative Filtering with adjusted cosine similarity and shrinkage."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import ITEM_CF_NEIGHBORS, ITEM_CF_SHRINKAGE
from src.models.base import BaseRecommender, clip_ratings


class ItemItemCFRecommender(BaseRecommender):
    """Item-Item Collaborative Filtering using user-centered cosine similarity."""

    name = "Item-Item CF"

    def __init__(
        self,
        n_neighbors: int = ITEM_CF_NEIGHBORS,
        shrinkage: float = ITEM_CF_SHRINKAGE,
        bias_reg: float = 5.0,
    ) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.shrinkage = shrinkage
        self.bias_reg = bias_reg

        self.rating_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.user_bias: np.ndarray = np.array([], dtype=np.float32)
        self.item_bias: np.ndarray = np.array([], dtype=np.float32)
        self.item_similarity: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> "ItemItemCFRecommender":
        self._init_mappings(train_ratings, movies)
        n_users = len(self.idx_to_user_id)
        n_movies = len(self.idx_to_movie_id)

        R = np.zeros((n_users, n_movies), dtype=np.float32)
        for uid, mid, rating in zip(
            train_ratings["user_id"].values,
            train_ratings["movie_id"].values,
            train_ratings["rating"].values,
        ):
            u_idx = self.user_id_to_idx.get(int(uid))
            m_idx = self.movie_id_to_idx.get(int(mid))
            if u_idx is not None and m_idx is not None:
                R[u_idx, m_idx] = float(rating)

        mask = R > 0
        user_counts = mask.sum(axis=1).astype(np.float32)
        user_sums = R.sum(axis=1).astype(np.float32)
        user_means = np.where(user_counts > 0, user_sums / np.maximum(user_counts, 1.0), self.global_mean)

        # Regularized user and item biases
        self.user_bias = np.where(
            user_counts > 0,
            (user_sums - user_counts * self.global_mean) / (user_counts + self.bias_reg),
            0.0,
        ).astype(np.float32)

        item_counts = mask.sum(axis=0).astype(np.float32)
        residuals_for_item = np.where(mask, R - self.global_mean - self.user_bias[:, None], 0.0)
        self.item_bias = np.where(
            item_counts > 0,
            residuals_for_item.sum(axis=0) / (item_counts + self.bias_reg),
            0.0,
        ).astype(np.float32)

        # Adjusted cosine similarity: center each user's ratings by their mean
        R_centered = np.where(mask, R - user_means[:, None], 0.0).astype(np.float32)
        sim = cosine_similarity(R_centered.T).astype(np.float32)

        # Apply co-rating shrinkage so items with 1-2 co-raters don't get spurious 1.0 similarity
        mask_f = mask.astype(np.float32)
        co_counts = mask_f.T @ mask_f
        sim *= co_counts / (co_counts + self.shrinkage)
        np.fill_diagonal(sim, 0.0)
        sim = np.maximum(sim, 0.0)

        # Keep top-K positive neighbors per target item
        if 0 < self.n_neighbors < n_movies:
            pruned = np.zeros_like(sim)
            top_k_idx = np.argpartition(-sim, kth=self.n_neighbors, axis=1)[:, : self.n_neighbors]
            rows = np.arange(n_movies)[:, None]
            pruned[rows, top_k_idx] = sim[rows, top_k_idx]
            sim = pruned

        self.rating_matrix = R
        self.item_similarity = sim
        return self

    def _predict_from_rated_arrays(
        self,
        rated_indices: np.ndarray,
        rated_values: np.ndarray,
        u_bias: float,
    ) -> np.ndarray:
        baseline = self.global_mean + u_bias + self.item_bias
        if len(rated_indices) == 0:
            return clip_ratings(baseline).astype(np.float32)

        rated_baselines = self.global_mean + u_bias + self.item_bias[rated_indices]
        deviations = rated_values - rated_baselines

        sim_sub = self.item_similarity[:, rated_indices]
        numer = sim_sub @ deviations
        denom = np.abs(sim_sub).sum(axis=1)

        # Damped denominator prevents low-support 1-neighbor items from getting extreme scores
        preds = baseline + numer / (denom + 1.0)
        return clip_ratings(preds).astype(np.float32)

    def predict_user_all(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_id_to_idx:
            return clip_ratings(self.global_mean + self.item_bias).astype(np.float32)
        u_idx = self.user_id_to_idx[user_id]
        user_row = self.rating_matrix[u_idx]
        rated_indices = np.flatnonzero(user_row > 0)
        rated_values = user_row[rated_indices]
        return self._predict_from_rated_arrays(
            rated_indices, rated_values, float(self.user_bias[u_idx])
        )

    def predict_from_session_ratings(self, session_ratings: Dict[int, float]) -> np.ndarray:
        """Predict 1.0–5.0 ratings for all movies given a Cold-Start User's session ratings."""
        valid_pairs = [
            (self.movie_id_to_idx[mid], float(r))
            for mid, r in session_ratings.items()
            if mid in self.movie_id_to_idx
        ]
        if not valid_pairs:
            return clip_ratings(self.global_mean + self.item_bias).astype(np.float32)

        rated_indices = np.array([p[0] for p in valid_pairs], dtype=int)
        rated_values = np.array([p[1] for p in valid_pairs], dtype=np.float32)
        n = float(len(rated_values))
        u_bias = float((rated_values.sum() - n * self.global_mean) / (n + self.bias_reg))
        return self._predict_from_rated_arrays(rated_indices, rated_values, u_bias)

    def get_user_ratings_dict(self, user_id: int) -> Dict[int, float]:
        """Return {movie_id: rating} for an Existing User's training history."""
        if user_id not in self.user_id_to_idx:
            return {}
        u_idx = self.user_id_to_idx[user_id]
        row = self.rating_matrix[u_idx]
        idxs = np.flatnonzero(row > 0)
        return {int(self.idx_to_movie_id[i]): float(row[i]) for i in idxs}

    def get_top_contributors(
        self,
        user_ratings: Dict[int, float],
        target_movie_id: int,
        top_m: int = 2,
    ) -> List[Tuple[int, float, float]]:
        """Return top-m (source_movie_id, user_rating, similarity) explaining a recommendation."""
        if target_movie_id not in self.movie_id_to_idx or not user_ratings:
            return []
        t_idx = self.movie_id_to_idx[target_movie_id]
        sim_row = self.item_similarity[t_idx]

        candidates: List[Tuple[float, int, float, float]] = []
        for mid, rating in user_ratings.items():
            if mid == target_movie_id or mid not in self.movie_id_to_idx:
                continue
            s = float(sim_row[self.movie_id_to_idx[mid]])
            if s <= 0.0:
                continue
            # Prefer movies the user liked (>= 4.0) with high item-item similarity
            weight = s * max(0.1, rating - 2.5)
            candidates.append((weight, int(mid), float(rating), s))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(mid, r, s) for _, mid, r, s in candidates[:top_m]]
