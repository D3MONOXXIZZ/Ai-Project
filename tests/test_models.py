"""Tests for all 4 recommender models: bounds, unseen filtering, and cold-start ramp."""

import numpy as np
import pandas as pd

from src.models import (
    ContentBasedRecommender,
    ItemItemCFRecommender,
    SVDRecommender,
    WeightedHybridRecommender,
)


def _toy_dataset():
    movies = pd.DataFrame(
        [
            {"movie_id": 1, "title": "Space Wars (1990)", "release_year": 1990.0, "genres": ["Sci-Fi", "Action"], "genre_text": "Sci-Fi|Action"},
            {"movie_id": 2, "title": "Galaxy Quest (1995)", "release_year": 1995.0, "genres": ["Sci-Fi", "Comedy"], "genre_text": "Sci-Fi|Comedy"},
            {"movie_id": 3, "title": "Laser Runner (1992)", "release_year": 1992.0, "genres": ["Sci-Fi", "Thriller"], "genre_text": "Sci-Fi|Thriller"},
            {"movie_id": 4, "title": "Love Story (1991)", "release_year": 1991.0, "genres": ["Romance", "Drama"], "genre_text": "Romance|Drama"},
            {"movie_id": 5, "title": "Autumn Heart (1993)", "release_year": 1993.0, "genres": ["Romance"], "genre_text": "Romance"},
            {"movie_id": 6, "title": "Dark Alley (1994)", "release_year": 1994.0, "genres": ["Thriller", "Crime"], "genre_text": "Thriller|Crime"},
        ]
    )
    ratings = pd.DataFrame(
        [
            # User 1 loves Sci-Fi
            {"user_id": 1, "movie_id": 1, "rating": 5.0, "timestamp": 10},
            {"user_id": 1, "movie_id": 2, "rating": 4.0, "timestamp": 20},
            {"user_id": 1, "movie_id": 4, "rating": 1.0, "timestamp": 30},
            # User 2 also loves Sci-Fi & Thriller
            {"user_id": 2, "movie_id": 1, "rating": 5.0, "timestamp": 10},
            {"user_id": 2, "movie_id": 2, "rating": 5.0, "timestamp": 20},
            {"user_id": 2, "movie_id": 3, "rating": 5.0, "timestamp": 30},
            {"user_id": 2, "movie_id": 4, "rating": 2.0, "timestamp": 40},
            # User 3 loves Romance
            {"user_id": 3, "movie_id": 4, "rating": 5.0, "timestamp": 10},
            {"user_id": 3, "movie_id": 5, "rating": 5.0, "timestamp": 20},
            {"user_id": 3, "movie_id": 1, "rating": 1.0, "timestamp": 30},
            # User 4 mixed
            {"user_id": 4, "movie_id": 3, "rating": 4.0, "timestamp": 10},
            {"user_id": 4, "movie_id": 6, "rating": 5.0, "timestamp": 20},
            {"user_id": 4, "movie_id": 5, "rating": 2.0, "timestamp": 30},
        ]
    )
    return ratings, movies


def test_all_models_bounds_and_unseen_filtering():
    ratings, movies = _toy_dataset()
    cf = ItemItemCFRecommender(n_neighbors=5, shrinkage=1.0).fit(ratings, movies)
    svd = SVDRecommender(n_factors=2).fit(ratings, movies)
    cb = ContentBasedRecommender().fit(ratings, movies)
    hybrid = WeightedHybridRecommender().attach_fitted_components(cf, cb, alpha=0.7)

    seen_u1 = {1, 2, 4}
    for model in (cf, svd, cb, hybrid):
        preds = model.predict_user_all(1)
        assert len(preds) == len(movies)
        assert not np.isnan(preds).any()
        assert preds.min() >= 1.0 and preds.max() <= 5.0

        recs = model.recommend_top_n(1, n=3, exclude_seen=True)
        rec_ids = [mid for mid, _ in recs]
        assert len(rec_ids) == 3
        assert set(rec_ids).isdisjoint(seen_u1)


def test_cold_start_zero_ratings_and_hybrid_ramp():
    ratings, movies = _toy_dataset()
    cf = ItemItemCFRecommender(n_neighbors=5, shrinkage=1.0).fit(ratings, movies)
    cb = ContentBasedRecommender().fit(ratings, movies)
    hybrid = WeightedHybridRecommender(ramp_ratings=5).attach_fitted_components(cf, cb, alpha=0.8)

    # 0 ratings -> pure Content-Based Genre Match
    recs_0, alpha_0, mode_0 = hybrid.recommend_cold_start_session(
        selected_genres=["Sci-Fi", "Action"],
        session_ratings={},
        n=3,
    )
    assert alpha_0 == 0.0
    assert mode_0 == "genre_match"
    assert recs_0[0][0] == 1  # Space Wars has exact Sci-Fi|Action match

    # 2 ratings -> ramped α_eff = 0.8 * (2/5) = 0.32
    recs_2, alpha_2, mode_2 = hybrid.recommend_cold_start_session(
        selected_genres=["Sci-Fi", "Action"],
        session_ratings={1: 5.0, 2: 5.0},
        n=3,
    )
    assert np.isclose(alpha_2, 0.32)
    assert mode_2 == "predicted_rating"
    rec_ids_2 = [mid for mid, _ in recs_2]
    assert 1 not in rec_ids_2 and 2 not in rec_ids_2

    # 5+ ratings -> full α_eff = 0.8
    assert np.isclose(hybrid.effective_alpha(5), 0.8)
    assert np.isclose(hybrid.effective_alpha(8), 0.8)
