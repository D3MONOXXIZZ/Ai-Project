"""Matrix Factorization recommender via truncated SVD on baseline-centered ratings."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from src.config import RANDOM_SEED, SVD_DEFAULT_FACTORS
from src.models.base import BaseRecommender, clip_ratings


class SVDRecommender(BaseRecommender):
    """Low-rank Matrix Factorization using SciPy truncated SVD."""

    name = "SVD (Matrix Factorization)"

    def __init__(
        self,
        n_factors: int = SVD_DEFAULT_FACTORS,
        bias_reg: float = 5.0,
        random_seed: int = RANDOM_SEED,
    ) -> None:
        super().__init__()
        self.n_factors = n_factors
        self.bias_reg = bias_reg
        self.random_seed = random_seed

        self.user_bias: np.ndarray = np.array([], dtype=np.float32)
        self.item_bias: np.ndarray = np.array([], dtype=np.float32)
        self.user_factors: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.item_factors_t: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> "SVDRecommender":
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
        self.user_bias = np.where(
            user_counts > 0,
            (user_sums - user_counts * self.global_mean) / (user_counts + self.bias_reg),
            0.0,
        ).astype(np.float32)

        item_counts = mask.sum(axis=0).astype(np.float32)
        residuals_item = np.where(mask, R - self.global_mean - self.user_bias[:, None], 0.0)
        self.item_bias = np.where(
            item_counts > 0,
            residuals_item.sum(axis=0) / (item_counts + self.bias_reg),
            0.0,
        ).astype(np.float32)

        baseline = self.global_mean + self.user_bias[:, None] + self.item_bias[None, :]
        centered = np.where(mask, R - baseline, 0.0).astype(np.float64)

        max_k = min(n_users, n_movies) - 1
        k = max(1, min(self.n_factors, max_k))
        rng = np.random.default_rng(self.random_seed)
        v0 = rng.standard_normal(min(centered.shape))

        U, sigma, Vt = svds(centered, k=k, v0=v0)
        order = np.argsort(-sigma)
        U = U[:, order]
        sigma = sigma[order]
        Vt = Vt[order, :]

        self.user_factors = (U * sigma[None, :]).astype(np.float32)
        self.item_factors_t = Vt.astype(np.float32)
        return self

    def predict_user_all(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_id_to_idx:
            return clip_ratings(self.global_mean + self.item_bias).astype(np.float32)
        u_idx = self.user_id_to_idx[user_id]
        baseline = self.global_mean + self.user_bias[u_idx] + self.item_bias
        latent = self.user_factors[u_idx] @ self.item_factors_t
        return clip_ratings(baseline + latent).astype(np.float32)

    def predict_from_session_ratings(self, session_ratings: Dict[int, float]) -> np.ndarray:
        """Fold-in a Cold-Start User's session ratings onto the learned item latent space."""
        valid = [
            (self.movie_id_to_idx[mid], float(r))
            for mid, r in session_ratings.items()
            if mid in self.movie_id_to_idx
        ]
        if not valid:
            return clip_ratings(self.global_mean + self.item_bias).astype(np.float32)

        n = float(len(valid))
        u_bias = float(
            (sum(r for _, r in valid) - n * self.global_mean) / (n + self.bias_reg)
        )
        residual_row = np.zeros(len(self.idx_to_movie_id), dtype=np.float32)
        for m_idx, r in valid:
            residual_row[m_idx] = r - (self.global_mean + u_bias + self.item_bias[m_idx])

        # Orthogonal projection onto orthonormal rows of Vt
        u_latent = residual_row @ self.item_factors_t.T
        preds = self.global_mean + u_bias + self.item_bias + (u_latent @ self.item_factors_t)
        return clip_ratings(preds).astype(np.float32)
