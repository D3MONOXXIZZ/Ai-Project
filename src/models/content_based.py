"""Content-Based Filtering using TF-IDF over MovieLens genre metadata."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data import compute_movie_stats
from src.models.base import BaseRecommender, clip_ratings


class ContentBasedRecommender(BaseRecommender):
    """TF-IDF genre Content-Based recommender supporting 1–5 rating prediction and cold-start."""

    name = "Content-Based (TF-IDF)"

    def __init__(self) -> None:
        super().__init__()
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            token_pattern=r"[^\s|]+",
            lowercase=False,
        )
        self.tfidf_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.genre_similarity: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.rating_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.user_means: np.ndarray = np.array([], dtype=np.float32)
        self.bayesian_ratings: np.ndarray = np.array([], dtype=np.float32)
        self.movie_genres: Dict[int, List[str]] = {}

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> "ContentBasedRecommender":
        self._init_mappings(train_ratings, movies)
        n_users = len(self.idx_to_user_id)
        n_movies = len(self.idx_to_movie_id)

        movies_sorted = movies.set_index("movie_id").loc[self.idx_to_movie_id].reset_index()
        movies_with_stats = compute_movie_stats(train_ratings, movies_sorted)
        self.bayesian_ratings = movies_with_stats["bayesian_rating"].to_numpy(dtype=np.float32)
        self.movie_genres = {
            int(row["movie_id"]): list(row["genres"])
            for _, row in movies_sorted.iterrows()
        }

        tfidf_sparse = self.vectorizer.fit_transform(movies_sorted["genre_text"].fillna("unknown"))
        self.tfidf_matrix = tfidf_sparse.toarray().astype(np.float32)

        sim = cosine_similarity(tfidf_sparse).astype(np.float32)
        np.fill_diagonal(sim, 0.0)
        self.genre_similarity = np.maximum(sim, 0.0)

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
        counts = mask.sum(axis=1).astype(np.float32)
        self.user_means = np.where(
            counts > 0, R.sum(axis=1) / np.maximum(counts, 1.0), self.global_mean
        ).astype(np.float32)
        self.rating_matrix = R
        return self

    def _predict_from_rated_arrays(
        self,
        rated_indices: np.ndarray,
        rated_values: np.ndarray,
        fallback_mean: float,
    ) -> np.ndarray:
        if len(rated_indices) == 0:
            return clip_ratings(
                np.full(len(self.idx_to_movie_id), fallback_mean, dtype=np.float32)
            )

        sim_sub = self.genre_similarity[:, rated_indices]
        numer = sim_sub @ rated_values
        denom = sim_sub.sum(axis=1)
        # Shrink lightly toward fallback_mean when total genre similarity support is low
        preds = (numer + 1.0 * fallback_mean) / (denom + 1.0)
        return clip_ratings(preds).astype(np.float32)

    def predict_user_all(self, user_id: int) -> np.ndarray:
        if user_id not in self.user_id_to_idx:
            return clip_ratings(self.bayesian_ratings).astype(np.float32)
        u_idx = self.user_id_to_idx[user_id]
        row = self.rating_matrix[u_idx]
        rated_indices = np.flatnonzero(row > 0)
        rated_values = row[rated_indices]
        return self._predict_from_rated_arrays(
            rated_indices, rated_values, float(self.user_means[u_idx])
        )

    def predict_from_session_ratings(self, session_ratings: Dict[int, float]) -> np.ndarray:
        """Predict 1.0–5.0 ratings for all movies from a Cold-Start User's session ratings."""
        valid = [
            (self.movie_id_to_idx[mid], float(r))
            for mid, r in session_ratings.items()
            if mid in self.movie_id_to_idx
        ]
        if not valid:
            return clip_ratings(self.bayesian_ratings).astype(np.float32)

        rated_indices = np.array([p[0] for p in valid], dtype=int)
        rated_values = np.array([p[1] for p in valid], dtype=np.float32)
        fallback = float(rated_values.mean())
        return self._predict_from_rated_arrays(rated_indices, rated_values, fallback)

    def score_cold_start_genres(
        self,
        selected_genres: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (genre_match_scores, tie_broken_rank_scores) for a 0-rating Cold-Start User."""
        cleaned = [g.strip() for g in selected_genres if g and g.strip()]
        if not cleaned:
            match_scores = np.zeros(len(self.idx_to_movie_id), dtype=np.float32)
            rank_scores = self.bayesian_ratings.copy()
            return match_scores, rank_scores

        query_vec = self.vectorizer.transform(["|".join(cleaned)]).toarray().astype(np.float32)
        match_scores = cosine_similarity(self.tfidf_matrix, query_vec).ravel().astype(np.float32)
        # Tie-break identical genre matches using Bayesian-smoothed community rating
        bayesian_tie = 0.05 * ((self.bayesian_ratings - 3.0) / 2.0)
        rank_scores = match_scores + bayesian_tie
        return match_scores, rank_scores

    def recommend_cold_start(
        self,
        selected_genres: Sequence[str],
        n: int = 10,
        exclude_movie_ids: Sequence[int] = (),
    ) -> List[Tuple[int, float]]:
        """Return top-N (movie_id, genre_match_score) for a 0-rating Cold-Start User."""
        match_scores, rank_scores = self.score_cold_start_genres(selected_genres)
        rank_scores = rank_scores.astype(np.float64, copy=True)

        for mid in exclude_movie_ids:
            if mid in self.movie_id_to_idx:
                rank_scores[self.movie_id_to_idx[mid]] = -np.inf

        top_indices = np.argsort(-rank_scores, kind="mergesort")[: min(n, len(rank_scores))]
        return [
            (int(self.idx_to_movie_id[idx]), float(match_scores[idx]))
            for idx in top_indices
            if np.isfinite(rank_scores[idx])
        ]

    def get_top_user_genres(self, user_ratings: Dict[int, float], top_g: int = 3) -> List[str]:
        """Infer an Existing User's preferred genres from their positively rated movies."""
        genre_weights: Dict[str, float] = {}
        for mid, rating in user_ratings.items():
            if rating < 3.5:
                continue
            weight = rating - 2.5
            for g in self.movie_genres.get(mid, []):
                if g == "unknown":
                    continue
                genre_weights[g] = genre_weights.get(g, 0.0) + weight
        ranked = sorted(genre_weights.items(), key=lambda x: x[1], reverse=True)
        return [g for g, _ in ranked[:top_g]]

    def get_top_contributors(
        self,
        user_ratings: Dict[int, float],
        target_movie_id: int,
        top_m: int = 2,
    ) -> List[Tuple[int, float, float]]:
        """Return top-m (source_movie_id, user_rating, genre_similarity) for explanations."""
        if target_movie_id not in self.movie_id_to_idx or not user_ratings:
            return []
        t_idx = self.movie_id_to_idx[target_movie_id]
        sim_row = self.genre_similarity[t_idx]

        candidates: List[Tuple[float, int, float, float]] = []
        for mid, rating in user_ratings.items():
            if mid == target_movie_id or mid not in self.movie_id_to_idx:
                continue
            s = float(sim_row[self.movie_id_to_idx[mid]])
            if s <= 0.0:
                continue
            weight = s * max(0.1, rating - 2.5)
            candidates.append((weight, int(mid), float(rating), s))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(mid, r, s) for _, mid, r, s in candidates[:top_m]]
