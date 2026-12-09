"""Weighted Hybrid recommender combining Item-Item CF and Content-Based TF-IDF."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import COLD_START_RAMP_RATINGS
from src.models.base import BaseRecommender, clip_ratings
from src.models.content_based import ContentBasedRecommender
from src.models.item_cf import ItemItemCFRecommender


class WeightedHybridRecommender(BaseRecommender):
    """Blends Item-Item CF and Content-Based predictions on the unified 1.0–5.0 scale."""

    name = "Weighted Hybrid"

    def __init__(
        self,
        cf_model: Optional[ItemItemCFRecommender] = None,
        cb_model: Optional[ContentBasedRecommender] = None,
        alpha: float = 0.7,
        ramp_ratings: int = COLD_START_RAMP_RATINGS,
    ) -> None:
        super().__init__()
        self.cf_model = cf_model or ItemItemCFRecommender()
        self.cb_model = cb_model or ContentBasedRecommender()
        self.alpha = float(alpha)
        self.ramp_ratings = int(ramp_ratings)

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> "WeightedHybridRecommender":
        self._init_mappings(train_ratings, movies)
        self.cf_model.fit(train_ratings, movies)
        self.cb_model.fit(train_ratings, movies)
        return self

    def attach_fitted_components(
        self,
        cf_model: ItemItemCFRecommender,
        cb_model: ContentBasedRecommender,
        alpha: float,
    ) -> "WeightedHybridRecommender":
        """Attach already-fitted CF and Content-Based models without re-fitting."""
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.alpha = float(alpha)
        self.user_id_to_idx = cf_model.user_id_to_idx
        self.idx_to_user_id = cf_model.idx_to_user_id
        self.movie_id_to_idx = cf_model.movie_id_to_idx
        self.idx_to_movie_id = cf_model.idx_to_movie_id
        self.user_seen_indices = cf_model.user_seen_indices
        self.global_mean = cf_model.global_mean
        return self

    def effective_alpha(self, n_session_ratings: int, alpha_override: Optional[float] = None) -> float:
        """Compute α_eff for a Cold-Start User ramping linearly over their first N ratings."""
        base_alpha = self.alpha if alpha_override is None else float(alpha_override)
        if n_session_ratings <= 0:
            return 0.0
        ramp = min(1.0, float(n_session_ratings) / float(max(1, self.ramp_ratings)))
        return float(base_alpha * ramp)

    def predict_user_all(
        self,
        user_id: int,
        alpha_override: Optional[float] = None,
    ) -> np.ndarray:
        a = self.alpha if alpha_override is None else float(alpha_override)
        cf_scores = self.cf_model.predict_user_all(user_id)
        cb_scores = self.cb_model.predict_user_all(user_id)
        return clip_ratings(a * cf_scores + (1.0 - a) * cb_scores).astype(np.float32)

    def recommend_top_n(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        alpha_override: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        scores = self.predict_user_all(user_id, alpha_override=alpha_override).astype(
            np.float64, copy=True
        )
        if exclude_seen and user_id in self.user_seen_indices:
            scores[self.user_seen_indices[user_id]] = -np.inf

        top_indices = np.argsort(-scores, kind="mergesort")[: min(n, len(scores))]
        return [
            (int(self.idx_to_movie_id[idx]), float(scores[idx]))
            for idx in top_indices
            if np.isfinite(scores[idx])
        ]

    def recommend_cold_start_session(
        self,
        selected_genres: Sequence[str],
        session_ratings: Dict[int, float],
        n: int = 10,
        alpha_override: Optional[float] = None,
    ) -> Tuple[List[Tuple[int, float]], float, str]:
        """Recommend top-N movies for a Cold-Start User (0 ratings -> CB; >=1 ratings -> Hybrid ramp).

        Returns:
            (recommendations, alpha_eff, score_mode)
            where score_mode is 'genre_match' (0 ratings) or 'predicted_rating' (>=1 ratings).
        """
        n_ratings = len(session_ratings)
        if n_ratings == 0:
            recs = self.cb_model.recommend_cold_start(selected_genres=selected_genres, n=n)
            return recs, 0.0, "genre_match"

        a_eff = self.effective_alpha(n_ratings, alpha_override=alpha_override)
        cf_scores = self.cf_model.predict_from_session_ratings(session_ratings)
        cb_scores = self.cb_model.predict_from_session_ratings(session_ratings)

        # Incorporate a gentle boost for selected onboarding genres during early warm-up
        if selected_genres and n_ratings < self.ramp_ratings:
            match_scores, _ = self.cb_model.score_cold_start_genres(selected_genres)
            genre_bonus = (1.0 - n_ratings / float(self.ramp_ratings)) * 0.25 * match_scores
        else:
            genre_bonus = 0.0

        scores = clip_ratings(
            a_eff * cf_scores + (1.0 - a_eff) * cb_scores + genre_bonus
        ).astype(np.float64)

        for mid in session_ratings:
            if mid in self.movie_id_to_idx:
                scores[self.movie_id_to_idx[mid]] = -np.inf

        top_indices = np.argsort(-scores, kind="mergesort")[: min(n, len(scores))]
        recs = [
            (int(self.idx_to_movie_id[idx]), float(scores[idx]))
            for idx in top_indices
            if np.isfinite(scores[idx])
        ]
        return recs, a_eff, "predicted_rating"
