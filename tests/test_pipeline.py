"""Tests for deterministic explanations and Joblib artifact save/load round-trip."""

from pathlib import Path

import joblib
import pandas as pd

from src.data import compute_movie_stats
from src.explanations import (
    build_movies_lookup,
    explain_cold_start_recommendation,
    explain_existing_recommendation,
)
from src.models import ContentBasedRecommender, ItemItemCFRecommender, WeightedHybridRecommender


def test_explanations_and_joblib_roundtrip(tmp_path: Path):
    movies = pd.DataFrame(
        [
            {"movie_id": 1, "title": "Star Wars (1977)", "release_year": 1977.0, "genres": ["Action", "Sci-Fi"], "genre_text": "Action|Sci-Fi"},
            {"movie_id": 2, "title": "Blade Runner (1982)", "release_year": 1982.0, "genres": ["Sci-Fi", "Thriller"], "genre_text": "Sci-Fi|Thriller"},
            {"movie_id": 3, "title": "Alien (1979)", "release_year": 1979.0, "genres": ["Sci-Fi", "Horror"], "genre_text": "Sci-Fi|Horror"},
        ]
    )
    ratings = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 1, "rating": 5.0, "timestamp": 1},
            {"user_id": 1, "movie_id": 2, "rating": 4.0, "timestamp": 2},
            {"user_id": 2, "movie_id": 1, "rating": 5.0, "timestamp": 1},
            {"user_id": 2, "movie_id": 2, "rating": 5.0, "timestamp": 2},
            {"user_id": 2, "movie_id": 3, "rating": 5.0, "timestamp": 3},
        ]
    )

    movies_stats = compute_movie_stats(ratings, movies)
    cf = ItemItemCFRecommender(n_neighbors=3, shrinkage=1.0).fit(ratings, movies_stats)
    cb = ContentBasedRecommender().fit(ratings, movies_stats)
    hybrid = WeightedHybridRecommender().attach_fitted_components(cf, cb, alpha=0.7)

    bundle_path = tmp_path / "test_bundle.joblib"
    joblib.dump({"cf": cf, "cb": cb, "hybrid": hybrid, "movies": movies_stats}, bundle_path)
    loaded = joblib.load(bundle_path)

    lookup = build_movies_lookup(loaded["movies"])
    user_ratings = loaded["cf"].get_user_ratings_dict(1)

    expl_existing = explain_existing_recommendation(
        movie_id=3,
        predicted_rating=4.5,
        model_key="hybrid",
        user_ratings=user_ratings,
        movies_lookup=lookup,
        cf_model=loaded["cf"],
        cb_model=loaded["cb"],
        alpha_eff=0.7,
    )
    assert "Predicted: 4.50★" in expl_existing["score_badge"]
    assert "CF 70% / Content 30%" in expl_existing["score_badge"]
    assert "Sci-Fi" in expl_existing["explanation"] or "Star Wars" in expl_existing["explanation"]

    expl_cold = explain_cold_start_recommendation(
        movie_id=1,
        genre_match_score=0.95,
        selected_genres=["Action", "Sci-Fi"],
        movies_lookup=lookup,
    )
    assert "Genre Match: 95%" in expl_cold["score_badge"]
    assert "2 of 2" in expl_cold["explanation"]
