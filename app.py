"""Streamlit web application for the Hybrid Movie Recommendation System."""

from __future__ import annotations

import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import streamlit as st

from src.config import (
    COLD_START_RAMP_RATINGS,
    MODEL_BUNDLE_PATH,
    PLOTS_DIR,
    TOP_K,
)
from src.data import get_available_genres
from src.explanations import (
    build_movies_lookup,
    explain_cold_start_recommendation,
    explain_existing_recommendation,
)
from src.pipeline import run_pipeline

st.set_page_config(
    page_title="Hybrid Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.rec-card {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    background: rgba(128, 128, 128, 0.04);
}
.rec-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.75rem;
    flex-wrap: wrap;
}
.rec-title {
    font-size: 1.08rem;
    font-weight: 700;
}
.rec-badge {
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    background: rgba(37, 99, 235, 0.14);
    color: #2563eb;
    white-space: nowrap;
}
.rec-genres {
    font-size: 0.82rem;
    opacity: 0.78;
    margin: 0.25rem 0 0.45rem 0;
}
.rec-expl {
    font-size: 0.92rem;
    line-height: 1.45;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained recommender bundle...")
def load_bundle() -> Dict[str, Any]:
    if not MODEL_BUNDLE_PATH.exists():
        run_pipeline()
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    bundle["movies_lookup"] = build_movies_lookup(bundle["movies"])
    return bundle


def _get_survey_url() -> str:
    env_url = os.environ.get("SURVEY_FORM_URL", "").strip()
    if env_url:
        return env_url
    try:
        return str(st.secrets.get("SURVEY_FORM_URL", "")).strip()
    except Exception:
        return ""


def _render_movie_card(
    rank: int,
    movie_info: Dict[str, Any],
    score_badge: str,
    explanation: str,
) -> None:
    genres_str = " · ".join(g for g in movie_info.get("genres", []) if g != "unknown")
    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rec-header">
                <div class="rec-title">#{rank} &nbsp;{movie_info['title']}</div>
                <div class="rec-badge">{score_badge}</div>
            </div>
            <div class="rec-genres">{genres_str or 'General'}</div>
            <div class="rec-expl">{explanation}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    bundle = load_bundle()
    cf_model = bundle["cf_model"]
    svd_model = bundle["svd_model"]
    cb_model = bundle["cb_model"]
    hybrid_model = bundle["hybrid_model"]
    movies_lookup = bundle["movies_lookup"]
    popular_movies = bundle["popular_movies"]
    evaluation = bundle["evaluation"]
    default_alpha = float(bundle["best_alpha"])

    if "survey_responses" not in st.session_state:
        st.session_state["survey_responses"] = []
    if "cold_start_ratings" not in st.session_state:
        st.session_state["cold_start_ratings"] = {}

    st.title("🎬 Hybrid Movie Recommendation System")
    st.caption(
        "Item-Item Collaborative Filtering · Matrix Factorization (SVD) · "
        "Content-Based Filtering (TF-IDF) · Weighted Hybrid — MovieLens 100K"
    )

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("User & Model Controls")
        user_mode = st.radio(
            "User Mode",
            options=["Existing User (MovieLens 100K)", "New User (Cold-Start)"],
            index=0,
        )

        st.divider()

        if user_mode == "Existing User (MovieLens 100K)":
            user_ids = list(cf_model.idx_to_user_id)
            if "selected_user_id" not in st.session_state:
                st.session_state["selected_user_id"] = int(user_ids[0])

            col_u1, col_u2 = st.columns([2, 1])
            with col_u2:
                st.write("")
                if st.button("🎲 Random", width="stretch"):
                    st.session_state["selected_user_id"] = int(random.choice(user_ids))
            with col_u1:
                selected_user_id = st.selectbox(
                    "MovieLens User ID",
                    options=user_ids,
                    index=user_ids.index(st.session_state["selected_user_id"]),
                )
                st.session_state["selected_user_id"] = int(selected_user_id)

            model_label = st.selectbox(
                "Recommender Model",
                options=[
                    "Weighted Hybrid",
                    "Item-Item CF",
                    "SVD (Matrix Factorization)",
                    "Content-Based (TF-IDF)",
                ],
                index=0,
            )

            alpha_slider = default_alpha
            if model_label == "Weighted Hybrid":
                alpha_slider = st.slider(
                    "Blend Weight α (CF share)",
                    min_value=0.0,
                    max_value=1.0,
                    value=default_alpha,
                    step=0.1,
                    help=(
                        f"Validation-tuned α = {default_alpha:.1f}. "
                        "0.0 = pure Content-Based, 1.0 = pure Item-Item CF."
                    ),
                )
        else:
            all_genres = get_available_genres()
            selected_genres = st.multiselect(
                "1. Pick Your Favorite Genres",
                options=all_genres,
                default=["Sci-Fi", "Action", "Thriller"],
                help="Used immediately by Content-Based TF-IDF when you have 0 ratings.",
            )

            alpha_slider = st.slider(
                "Target Hybrid α (after warm-up)",
                min_value=0.0,
                max_value=1.0,
                value=default_alpha,
                step=0.1,
                help="Effective α_eff ramps linearly from 0 to α over your first 5 ratings.",
            )

            st.subheader("2. Optional Quick Ratings")
            st.caption(
                f"Rate 1–{COLD_START_RAMP_RATINGS} films to watch the system transition "
                "from pure Content-Based to Weighted Hybrid."
            )
            pop_options = {
                f"{m['title']} ({m['mean_rating']:.1f}★)": int(m["movie_id"])
                for m in popular_movies
            }
            chosen_label = st.selectbox("Select a movie to rate", options=list(pop_options.keys()))
            chosen_rating = st.select_slider("Your rating", options=[1, 2, 3, 4, 5], value=5)

            c_add, c_clear = st.columns(2)
            with c_add:
                if st.button("Add Rating", width="stretch"):
                    mid = pop_options[chosen_label]
                    st.session_state["cold_start_ratings"][mid] = float(chosen_rating)
            with c_clear:
                if st.button("Clear Ratings", width="stretch"):
                    st.session_state["cold_start_ratings"] = {}

            if st.session_state["cold_start_ratings"]:
                st.write("**Your Session Ratings:**")
                for mid, r in st.session_state["cold_start_ratings"].items():
                    title = movies_lookup.get(mid, {}).get("title", f"Movie #{mid}")
                    st.caption(f"• {title} — **{r:.0f}★**")

    # ── Main 3-Tab Layout ─────────────────────────────────────────────────────
    tab_recs, tab_eval, tab_survey = st.tabs(
        ["🎯 Recommendations", "📊 Model Evaluation", "📝 User Survey & About"]
    )

    # ── Tab 1: Recommendations ────────────────────────────────────────────────
    with tab_recs:
        if user_mode == "Existing User (MovieLens 100K)":
            uid = int(st.session_state["selected_user_id"])
            user_ratings = cf_model.get_user_ratings_dict(uid)
            top_genres = cb_model.get_top_user_genres(user_ratings, top_g=4)

            c1, c2, c3 = st.columns(3)
            c1.metric("Selected User", f"User #{uid}")
            c2.metric("Training Ratings", f"{len(user_ratings)} movies")
            c3.metric("Top Preferred Genres", ", ".join(top_genres[:3]) or "N/A")

            with st.expander("View User's Top-Rated Movie History (Training Split)", expanded=False):
                hist_rows = sorted(user_ratings.items(), key=lambda x: (-x[1], x[0]))[:15]
                hist_df = pd.DataFrame(
                    [
                        {
                            "Movie": movies_lookup[mid]["title"],
                            "Genres": ", ".join(movies_lookup[mid]["genres"]),
                            "User Rating": f"{r:.0f}★",
                        }
                        for mid, r in hist_rows
                        if mid in movies_lookup
                    ]
                )
                st.dataframe(hist_df, width="stretch", hide_index=True)

            model_map = {
                "Weighted Hybrid": ("hybrid", hybrid_model),
                "Item-Item CF": ("item_cf", cf_model),
                "SVD (Matrix Factorization)": ("svd", svd_model),
                "Content-Based (TF-IDF)": ("content_based", cb_model),
            }
            model_key, active_model = model_map[model_label]

            if model_key == "hybrid":
                recs = hybrid_model.recommend_top_n(
                    uid, n=TOP_K, exclude_seen=True, alpha_override=alpha_slider
                )
            else:
                recs = active_model.recommend_top_n(uid, n=TOP_K, exclude_seen=True)

            st.subheader(f"Top-{TOP_K} Unseen Recommendations ({model_label})")
            for rank, (mid, score) in enumerate(recs, start=1):
                expl = explain_existing_recommendation(
                    movie_id=mid,
                    predicted_rating=score,
                    model_key=model_key,
                    user_ratings=user_ratings,
                    movies_lookup=movies_lookup,
                    cf_model=cf_model,
                    cb_model=cb_model,
                    alpha_eff=alpha_slider if model_key == "hybrid" else None,
                )
                _render_movie_card(rank, movies_lookup[mid], expl["score_badge"], expl["explanation"])

        else:
            session_ratings: Dict[int, float] = st.session_state["cold_start_ratings"]
            n_sess = len(session_ratings)
            recs, alpha_eff, score_mode = hybrid_model.recommend_cold_start_session(
                selected_genres=selected_genres,
                session_ratings=session_ratings,
                n=TOP_K,
                alpha_override=alpha_slider,
            )

            c1, c2, c3 = st.columns(3)
            c1.metric("Selected Genres", str(len(selected_genres)))
            c2.metric("Session Ratings", f"{n_sess} / {COLD_START_RAMP_RATINGS}")
            c3.metric(
                "Active Blend (α_eff)",
                f"{int(round(alpha_eff * 100))}% CF / {100 - int(round(alpha_eff * 100))}% Content",
            )

            ramp_progress = min(1.0, n_sess / float(COLD_START_RAMP_RATINGS))
            if n_sess == 0:
                st.info(
                    "**Cold-Start Mode Active (0 ratings):** Ranking movies by TF-IDF **Genre Match Score** "
                    "tie-broken by Bayesian-smoothed community rating. Add 1–5 ratings in the sidebar to "
                    "transition smoothly into the **Weighted Hybrid** model."
                )
            else:
                st.progress(
                    ramp_progress,
                    text=(
                        f"Hybrid Warm-Up Progress: {n_sess}/{COLD_START_RAMP_RATINGS} ratings "
                        f"(α_eff = {alpha_eff:.2f})"
                    ),
                )

            st.subheader(
                f"Top-{TOP_K} Recommendations ("
                + ("Content-Based Cold-Start" if score_mode == "genre_match" else "Weighted Hybrid Warm-Up")
                + ")"
            )
            for rank, (mid, score) in enumerate(recs, start=1):
                if score_mode == "genre_match":
                    expl = explain_cold_start_recommendation(
                        movie_id=mid,
                        genre_match_score=score,
                        selected_genres=selected_genres,
                        movies_lookup=movies_lookup,
                    )
                else:
                    expl = explain_existing_recommendation(
                        movie_id=mid,
                        predicted_rating=score,
                        model_key="hybrid",
                        user_ratings=session_ratings,
                        movies_lookup=movies_lookup,
                        cf_model=cf_model,
                        cb_model=cb_model,
                        alpha_eff=alpha_eff,
                    )
                _render_movie_card(rank, movies_lookup[mid], expl["score_badge"], expl["explanation"])

    # ── Tab 2: Model Evaluation ───────────────────────────────────────────────
    with tab_eval:
        ds = evaluation["dataset"]
        proto = evaluation["protocol"]
        tuning = evaluation["tuning"]

        st.subheader("Offline Evaluation Summary (MovieLens 100K)")
        st.info(
            f"**Evaluation Protocol:** Per-User Temporal 80/20 Split "
            f"({ds['n_ratings_train']:,} train / {ds['n_ratings_test']:,} test ratings across "
            f"{ds['n_users']} users and {ds['n_movies']:,} movies). "
            f"Top-{proto['k']} ranking is evaluated over each user's **full Candidate Pool** "
            f"(all unseen movies, Relevant Item threshold ≥ {proto['relevance_threshold']:.1f}★). "
            f"Validation-tuned **α = {tuning['best_alpha']:.1f}** and **SVD rank = {tuning['best_svd_factors']}**."
        )

        metrics_df = pd.DataFrame(evaluation["models"])[
            ["model", "rmse", "mae", "precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k"]
        ].rename(
            columns={
                "model": "Model",
                "rmse": "RMSE ↓",
                "mae": "MAE ↓",
                "precision_at_k": f"Precision@{proto['k']} ↑",
                "recall_at_k": f"Recall@{proto['k']} ↑",
                "f1_at_k": f"F1@{proto['k']} ↑",
                "ndcg_at_k": f"NDCG@{proto['k']} ↑",
            }
        )
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        st.caption(
            "Note: Evaluating Top-10 ranking over the full unseen Candidate Pool (~1,500+ movies per user) "
            "is much harder — and far more realistic — than ranking only held-out test movies, which is why "
            "authentic full-catalog Precision@10 and NDCG@10 values sit in the 0.05–0.20 range on MovieLens 100K."
        )

        col_p1, col_p2 = st.columns(2)
        err_plot = Path(PLOTS_DIR) / "error_metrics.png"
        rank_plot = Path(PLOTS_DIR) / "ranking_metrics.png"
        alpha_plot = Path(PLOTS_DIR) / "alpha_tuning.png"

        if err_plot.exists():
            col_p1.image(str(err_plot), caption="RMSE & MAE Comparison", width="stretch")
        if rank_plot.exists():
            col_p2.image(str(rank_plot), caption="Top-10 Ranking Metrics Comparison", width="stretch")
        if alpha_plot.exists():
            st.image(str(alpha_plot), caption="Validation Blend Weight (α) Tuning Curve", width="stretch")

    # ── Tab 3: User Survey & About ────────────────────────────────────────────
    with tab_survey:
        col_left, col_right = st.columns([3, 2])

        with col_left:
            st.subheader("Quick User Evaluation Survey")
            st.write(
                "Help evaluate the recommender! Rate the recommendations and explanations you just explored."
            )

            survey_url = _get_survey_url()
            if survey_url:
                st.link_button("🔗 Open Persistent Google Form Survey", survey_url)

            with st.form("user_survey_form", clear_on_submit=True):
                q_rel = st.slider("1. How relevant were the top-10 recommendations?", 1, 5, 4)
                q_exp = st.slider("2. How clear and helpful were the explanations?", 1, 5, 4)
                q_sat = st.slider("3. Overall satisfaction with the recommender demo?", 1, 5, 4)
                q_mode = st.selectbox(
                    "Which mode did you test?",
                    ["Existing User (MovieLens 100K)", "New User (Cold-Start)", "Both"],
                )
                q_comment = st.text_area("Optional feedback or suggestions", height=80)
                submitted = st.form_submit_button("Submit Feedback")

                if submitted:
                    st.session_state["survey_responses"].append(
                        {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "mode_tested": q_mode,
                            "relevance_1_5": q_rel,
                            "explanation_clarity_1_5": q_exp,
                            "overall_satisfaction_1_5": q_sat,
                            "comment": q_comment.strip(),
                        }
                    )
                    st.success("Thank you! Your response has been recorded for this session.")

            if st.session_state["survey_responses"]:
                resp_df = pd.DataFrame(st.session_state["survey_responses"])
                st.write(f"**Recorded Session Responses ({len(resp_df)}):**")
                st.dataframe(resp_df, width="stretch", hide_index=True)
                st.download_button(
                    "⬇️ Download Responses as CSV",
                    data=resp_df.to_csv(index=False).encode("utf-8"),
                    file_name="movie_recommender_survey_responses.csv",
                    mime="text/csv",
                )

        with col_right:
            st.subheader("About This Project")
            st.markdown(
                """
                **Course:** Introduction to Artificial Intelligence (IT6A, Fall 2026)  
                **Instructor:** Farwa Kazmi  
                **Group Members:**
                - Zain Kashif (`01-135232-107`)
                - Huraira Minhas (`01-135232-030`)

                **Models Implemented:**
                1. **Item-Item Collaborative Filtering** (adjusted cosine similarity + co-rating shrinkage)
                2. **Matrix Factorization (SVD)** (truncated SVD on baseline-centered ratings)
                3. **Content-Based Filtering** (TF-IDF over 19 MovieLens genre features)
                4. **Weighted Hybrid** (`α · CF + (1 - α) · CB` with dynamic Cold-Start ramp-up)

                **Dataset:** [MovieLens 100K](https://grouplens.org/datasets/movielens/) — GroupLens Research, University of Minnesota.
                """
            )


if __name__ == "__main__":
    main()
