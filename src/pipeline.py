"""End-to-end training, validation tuning, offline evaluation, and artifact export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ALPHA_GRID,
    ARTIFACTS_DIR,
    EVAL_RESULTS_PATH,
    MODEL_BUNDLE_PATH,
    PLOTS_DIR,
    RELEVANCE_THRESHOLD,
    TEST_RATIO,
    TOP_K,
    VAL_RATIO,
)
from src.data import compute_movie_stats, load_movies, load_ratings, temporal_user_split
from src.evaluation import evaluate_model, tune_hybrid_alpha
from src.models import (
    ContentBasedRecommender,
    ItemItemCFRecommender,
    SVDRecommender,
    WeightedHybridRecommender,
)


def _generate_plots(
    model_results: List[Dict[str, Any]],
    alpha_curve: List[Dict[str, Any]],
    best_alpha: float,
    plots_dir: Path,
) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    df = pd.DataFrame(model_results)

    # 1. Error metrics comparison (RMSE & MAE)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    err_melted = df.melt(
        id_vars="model", value_vars=["rmse", "mae"], var_name="Metric", value_name="Score"
    )
    err_melted["Metric"] = err_melted["Metric"].str.upper()
    sns.barplot(data=err_melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_title("Rating Prediction Error Comparison (Lower is Better)")
    ax.set_xlabel("")
    ax.set_ylabel("Error (1–5 Rating Scale)")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(plots_dir / "error_metrics.png", dpi=160)
    plt.close(fig)

    # 2. Top-K ranking metrics comparison
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    rank_melted = df.melt(
        id_vars="model",
        value_vars=["precision_at_k", "recall_at_k", "f1_at_k", "ndcg_at_k"],
        var_name="Metric",
        value_name="Score",
    )
    metric_labels = {
        "precision_at_k": f"Precision@{TOP_K}",
        "recall_at_k": f"Recall@{TOP_K}",
        "f1_at_k": f"F1@{TOP_K}",
        "ndcg_at_k": f"NDCG@{TOP_K}",
    }
    rank_melted["Metric"] = rank_melted["Metric"].map(metric_labels)
    sns.barplot(data=rank_melted, x="model", y="Score", hue="Metric", ax=ax)
    ax.set_title(f"Full Candidate Pool Top-{TOP_K} Ranking Metrics (Higher is Better)")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "ranking_metrics.png", dpi=160)
    plt.close(fig)

    # 3. Hybrid Blend Weight (α) tuning curve
    curve_df = pd.DataFrame(alpha_curve)
    fig, ax1 = plt.subplots(figsize=(8.5, 4.8))
    color_rmse = "#2563eb"
    color_ndcg = "#16a34a"

    ax1.plot(curve_df["alpha"], curve_df["rmse"], marker="o", color=color_rmse, label="Val RMSE")
    ax1.set_xlabel("Blend Weight α (0 = Content-Based, 1 = Item-Item CF)")
    ax1.set_ylabel("Validation RMSE (Lower is Better)", color=color_rmse)
    ax1.tick_params(axis="y", labelcolor=color_rmse)
    ax1.axvline(best_alpha, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Best α = {best_alpha:.1f}")

    ax2 = ax1.twinx()
    ax2.plot(
        curve_df["alpha"],
        curve_df["ndcg_at_k"],
        marker="s",
        linestyle="-.",
        color=color_ndcg,
        label=f"Val NDCG@{TOP_K}",
    )
    ax2.set_ylabel(f"Validation NDCG@{TOP_K} (Higher is Better)", color=color_ndcg)
    ax2.tick_params(axis="y", labelcolor=color_ndcg)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="best")
    ax1.set_title("Weighted Hybrid Blend Weight (α) Validation Tuning Curve")
    fig.tight_layout()
    fig.savefig(plots_dir / "alpha_tuning.png", dpi=160)
    plt.close(fig)


def run_pipeline(
    bundle_path: Path = MODEL_BUNDLE_PATH,
    eval_path: Path = EVAL_RESULTS_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> Dict[str, Any]:
    """Execute full MovieLens 100K training, tuning, evaluation, and artifact export."""
    print("[1/6] Loading MovieLens 100K dataset...")
    ratings = load_ratings()
    movies_raw = load_movies()

    print("[2/6] Running per-user temporal 80/20 split (plus inner validation split)...")
    train_df, test_df = temporal_user_split(ratings, test_ratio=TEST_RATIO)
    inner_train_df, val_df = temporal_user_split(train_df, test_ratio=VAL_RATIO)
    movies_enriched = compute_movie_stats(train_df, movies_raw)

    print("[3/6] Tuning Weighted Hybrid α and SVD rank on inner validation split...")
    inner_cf = ItemItemCFRecommender().fit(inner_train_df, movies_raw)
    inner_cb = ContentBasedRecommender().fit(inner_train_df, movies_raw)
    best_alpha, alpha_curve = tune_hybrid_alpha(
        inner_cf,
        inner_cb,
        val_df,
        alphas=ALPHA_GRID,
        k=TOP_K,
        relevance_threshold=RELEVANCE_THRESHOLD,
    )

    best_svd_k = 20
    best_svd_rmse = float("inf")
    for k_factors in (15, 20, 30):
        cand_svd = SVDRecommender(n_factors=k_factors).fit(inner_train_df, movies_raw)
        val_m = evaluate_model(cand_svd, val_df, k=TOP_K, relevance_threshold=RELEVANCE_THRESHOLD)
        if val_m["rmse"] < best_svd_rmse:
            best_svd_rmse = val_m["rmse"]
            best_svd_k = k_factors
    print(f"      Selected best α = {best_alpha:.1f}, best SVD n_factors = {best_svd_k}")

    print("[4/6] Training final 4 models on full training split...")
    cf_model = ItemItemCFRecommender().fit(train_df, movies_raw)
    svd_model = SVDRecommender(n_factors=best_svd_k).fit(train_df, movies_raw)
    cb_model = ContentBasedRecommender().fit(train_df, movies_raw)
    hybrid_model = WeightedHybridRecommender().attach_fitted_components(
        cf_model, cb_model, alpha=best_alpha
    )

    print("[5/6] Evaluating all 4 models on held-out temporal test split...")
    results = [
        evaluate_model(cf_model, test_df, k=TOP_K, relevance_threshold=RELEVANCE_THRESHOLD),
        evaluate_model(svd_model, test_df, k=TOP_K, relevance_threshold=RELEVANCE_THRESHOLD),
        evaluate_model(cb_model, test_df, k=TOP_K, relevance_threshold=RELEVANCE_THRESHOLD),
        evaluate_model(hybrid_model, test_df, k=TOP_K, relevance_threshold=RELEVANCE_THRESHOLD),
    ]

    for row in results:
        print(
            f"      {row['model']:<28} | RMSE={row['rmse']:.4f} | MAE={row['mae']:.4f} | "
            f"P@10={row['precision_at_k']:.4f} | R@10={row['recall_at_k']:.4f} | "
            f"F1@10={row['f1_at_k']:.4f} | NDCG@10={row['ndcg_at_k']:.4f}"
        )

    print("[6/6] Exporting Joblib bundle, JSON evaluation report, and plots...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    _generate_plots(results, alpha_curve, best_alpha, plots_dir)

    evaluation_payload = {
        "dataset": {
            "name": "MovieLens 100K",
            "n_users": int(ratings["user_id"].nunique()),
            "n_movies": int(movies_raw["movie_id"].nunique()),
            "n_ratings_total": int(len(ratings)),
            "n_ratings_train": int(len(train_df)),
            "n_ratings_test": int(len(test_df)),
        },
        "protocol": {
            "split": "per_user_temporal_80_20",
            "k": TOP_K,
            "relevance_threshold": RELEVANCE_THRESHOLD,
            "ranking_scope": "full_candidate_pool",
        },
        "tuning": {
            "best_alpha": best_alpha,
            "best_svd_factors": best_svd_k,
            "alpha_curve": alpha_curve,
        },
        "models": results,
    }

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    # Popular movies list for quick Cold-Start onboarding ratings in the Streamlit app
    popular_movies = (
        movies_enriched.sort_values(["rating_count", "bayesian_rating"], ascending=False)
        .head(40)[["movie_id", "title", "genres", "mean_rating", "rating_count"]]
        .to_dict(orient="records")
    )

    bundle = {
        "cf_model": cf_model,
        "svd_model": svd_model,
        "cb_model": cb_model,
        "hybrid_model": hybrid_model,
        "movies": movies_enriched,
        "popular_movies": popular_movies,
        "best_alpha": best_alpha,
        "evaluation": evaluation_payload,
    }
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Done! Saved {bundle_path.name} ({size_mb:.2f} MB) and {eval_path.name}.")
    return evaluation_payload


if __name__ == "__main__":
    run_pipeline()
