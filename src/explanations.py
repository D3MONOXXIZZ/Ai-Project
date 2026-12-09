"""Deterministic, evidence-backed Recommendation Explanations."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from src.models.content_based import ContentBasedRecommender
from src.models.item_cf import ItemItemCFRecommender


def build_movies_lookup(movies_df) -> Dict[int, Dict[str, Any]]:
    """Build a fast movie_id -> metadata dict lookup for explanations and UI cards."""
    lookup: Dict[int, Dict[str, Any]] = {}
    for _, row in movies_df.iterrows():
        mid = int(row["movie_id"])
        year_val = row.get("release_year")
        year = int(year_val) if year_val == year_val and year_val is not None else None
        lookup[mid] = {
            "movie_id": mid,
            "title": str(row["title"]),
            "release_year": year,
            "genres": list(row["genres"]),
            "rating_count": int(row.get("rating_count", 0)),
            "mean_rating": float(row.get("mean_rating", 0.0)),
            "bayesian_rating": float(row.get("bayesian_rating", 0.0)),
        }
    return lookup


def explain_existing_recommendation(
    movie_id: int,
    predicted_rating: float,
    model_key: str,
    user_ratings: Dict[int, float],
    movies_lookup: Dict[int, Dict[str, Any]],
    cf_model: ItemItemCFRecommender,
    cb_model: ContentBasedRecommender,
    alpha_eff: float | None = None,
) -> Dict[str, str]:
    """Generate a concise explanation and score badge for an Existing or Session-Rated User."""
    movie_info = movies_lookup.get(movie_id, {"title": f"Movie #{movie_id}", "genres": []})
    movie_genres = [g for g in movie_info.get("genres", []) if g != "unknown"]
    preferred_genres = cb_model.get_top_user_genres(user_ratings, top_g=4)
    overlapping_genres = [g for g in movie_genres if g in preferred_genres]

    cf_contribs = cf_model.get_top_contributors(user_ratings, movie_id, top_m=2)
    cb_contribs = cb_model.get_top_contributors(user_ratings, movie_id, top_m=2)

    def _format_movie_refs(contribs: List[tuple[int, float, float]]) -> str:
        parts = []
        for src_id, rating, _ in contribs:
            title = movies_lookup.get(src_id, {}).get("title", f"Movie #{src_id}")
            parts.append(f"**{title}** ({rating:.0f}★)")
        return " and ".join(parts)

    if model_key == "hybrid":
        a = cf_model.global_mean * 0 + (0.7 if alpha_eff is None else float(alpha_eff))
        cf_pct = int(round(a * 100))
        cb_pct = 100 - cf_pct
        badge = f"Predicted: {predicted_rating:.2f}★ · CF {cf_pct}% / Content {cb_pct}%"
        contribs = cf_contribs if cf_contribs else cb_contribs
        parts = []
        if contribs:
            parts.append(f"you rated {_format_movie_refs(contribs)} highly")
        if overlapping_genres:
            parts.append(f"it fits your interest in **{', '.join(overlapping_genres[:3])}**")
        if parts:
            text = "Recommended because " + ", and ".join(parts) + "."
        else:
            text = "Recommended based on your overall rating profile and community preferences."
        return {"explanation": text, "score_badge": badge}

    if model_key == "item_cf":
        badge = f"Predicted: {predicted_rating:.2f}★ · Item-Item CF"
        if cf_contribs:
            text = (
                f"Viewers with similar tastes who liked {_format_movie_refs(cf_contribs)} "
                f"also rated this film highly."
            )
        else:
            text = "Recommended from collaborative rating patterns across similar viewers."
        return {"explanation": text, "score_badge": badge}

    if model_key == "svd":
        badge = f"Predicted: {predicted_rating:.2f}★ · SVD Latent Factors"
        if cf_contribs:
            text = (
                f"Matches hidden preference patterns linked to {_format_movie_refs(cf_contribs)}"
                + (
                    f" ({', '.join(overlapping_genres[:2])})."
                    if overlapping_genres
                    else "."
                )
            )
        else:
            text = "Matches latent taste factors learned from your rating history."
        return {"explanation": text, "score_badge": badge}

    # Content-Based
    badge = f"Predicted: {predicted_rating:.2f}★ · Content-Based TF-IDF"
    parts = []
    if overlapping_genres:
        parts.append(f"matches your preferred genres (**{', '.join(overlapping_genres[:3])}**)")
    if cb_contribs:
        parts.append(f"shares genre DNA with {_format_movie_refs(cb_contribs)}")
    if parts:
        text = "Recommended because it " + " and ".join(parts) + "."
    else:
        text = "Recommended based on TF-IDF genre similarity to your rating history."
    return {"explanation": text, "score_badge": badge}


def explain_cold_start_recommendation(
    movie_id: int,
    genre_match_score: float,
    selected_genres: Sequence[str],
    movies_lookup: Dict[int, Dict[str, Any]],
) -> Dict[str, str]:
    """Generate an explanation and badge for a 0-rating Cold-Start User."""
    movie_info = movies_lookup.get(movie_id, {})
    movie_genres = [g for g in movie_info.get("genres", []) if g != "unknown"]
    selected_set = [g for g in selected_genres if g]
    matched = [g for g in selected_set if g in movie_genres]

    avg_r = float(movie_info.get("mean_rating", 0.0))
    count = int(movie_info.get("rating_count", 0))
    match_pct = int(round(max(0.0, min(1.0, genre_match_score)) * 100))

    badge = f"Genre Match: {match_pct}% · Community: {avg_r:.1f}★ ({count} ratings)"
    if matched:
        text = (
            f"Matches **{len(matched)} of {len(selected_set)}** selected genres "
            f"(**{', '.join(matched)}**) · Community average: {avg_r:.1f}★ ({count} ratings)."
        )
    else:
        text = (
            f"Top community-rated film ({avg_r:.1f}★ across {count} ratings) "
            f"while you explore genres."
        )
    return {"explanation": text, "score_badge": badge}
