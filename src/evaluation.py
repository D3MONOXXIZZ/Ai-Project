"""Offline evaluation metrics (RMSE, MAE, Precision@K, Recall@K, F1@K, NDCG@K) and tuning."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd

from src.config import ALPHA_GRID, RELEVANCE_THRESHOLD, TOP_K
from src.models.base import BaseRecommender
from src.models.content_based import ContentBasedRecommender
from src.models.hybrid import WeightedHybridRecommender
from src.models.item_cf import ItemItemCFRecommender


def compute_rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) == 0:
        return 0.0
    return float(np.mean(np.abs(yt - yp)))


def precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Fraction of top-k recommended items that are Relevant Items."""
    if k <= 0:
        return 0.0
    top_k = list(recommended)[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return float(hits / k)


def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Fraction of all Relevant Items that appear in the top-k recommendations."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = list(recommended)[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return float(hits / len(relevant))


def f1_at_k(precision: float, recall: float) -> float:
    """Harmonic mean of Precision@K and Recall@K."""
    if precision + recall <= 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K with binary relevance."""
    if k <= 0 or not relevant:
        return 0.0
    top_k = list(recommended)[:k]
    dcg = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def evaluate_model(
    model: BaseRecommender,
    test_ratings: pd.DataFrame,
    k: int = TOP_K,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
    alpha_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate a recommender on RMSE, MAE, and full Candidate Pool Top-K ranking metrics."""
    y_true: List[float] = []
    y_pred: List[float] = []

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    ndcgs: List[float] = []

    for uid, group in test_ratings.groupby("user_id", sort=False):
        uid_int = int(uid)
        if isinstance(model, WeightedHybridRecommender) and alpha_override is not None:
            all_scores = model.predict_user_all(uid_int, alpha_override=alpha_override)
        else:
            all_scores = model.predict_user_all(uid_int)

        # Rating prediction error on held-out test ratings
        for mid, actual in zip(group["movie_id"].values, group["rating"].values):
            m_idx = model.movie_id_to_idx.get(int(mid))
            pred = float(all_scores[m_idx]) if m_idx is not None else float(model.global_mean)
            y_true.append(float(actual))
            y_pred.append(pred)

        # Full Candidate Pool top-K ranking evaluation
        relevant: Set[int] = {
            int(mid)
            for mid, actual in zip(group["movie_id"].values, group["rating"].values)
            if float(actual) >= relevance_threshold
        }
        if not relevant:
            continue

        candidate_scores = all_scores.astype(np.float64, copy=True)
        seen = model.user_seen_indices.get(uid_int)
        if seen is not None and len(seen) > 0:
            candidate_scores[seen] = -np.inf

        top_indices = np.argsort(-candidate_scores, kind="mergesort")[: min(k, len(candidate_scores))]
        rec_ids = [
            int(model.idx_to_movie_id[idx])
            for idx in top_indices
            if np.isfinite(candidate_scores[idx])
        ]

        p = precision_at_k(rec_ids, relevant, k)
        r = recall_at_k(rec_ids, relevant, k)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1_at_k(p, r))
        ndcgs.append(ndcg_at_k(rec_ids, relevant, k))

    return {
        "model": model.name,
        "rmse": round(compute_rmse(y_true, y_pred), 4),
        "mae": round(compute_mae(y_true, y_pred), 4),
        "precision_at_k": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "recall_at_k": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "f1_at_k": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "ndcg_at_k": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "k": int(k),
        "relevance_threshold": float(relevance_threshold),
        "evaluated_users": len(precisions),
        "evaluated_ratings": len(y_true),
    }


def tune_hybrid_alpha(
    cf_model: ItemItemCFRecommender,
    cb_model: ContentBasedRecommender,
    val_ratings: pd.DataFrame,
    alphas: Sequence[float] = ALPHA_GRID,
    k: int = TOP_K,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> tuple[float, List[Dict[str, Any]]]:
    """Grid-search Blend Weight α on the validation split and return (best_alpha, curve)."""
    hybrid = WeightedHybridRecommender().attach_fitted_components(cf_model, cb_model, alpha=0.5)
    curve: List[Dict[str, Any]] = []
    for a in alphas:
        metrics = evaluate_model(
            hybrid,
            val_ratings,
            k=k,
            relevance_threshold=relevance_threshold,
            alpha_override=float(a),
        )
        curve.append(
            {
                "alpha": float(a),
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "precision_at_k": metrics["precision_at_k"],
                "recall_at_k": metrics["recall_at_k"],
                "f1_at_k": metrics["f1_at_k"],
                "ndcg_at_k": metrics["ndcg_at_k"],
            }
        )

    # Select the Blend Weight α that maximizes validation Top-K ranking (NDCG@K),
    # breaking ties by lowest validation RMSE.
    best_entry = max(curve, key=lambda row: (row["ndcg_at_k"], -row["rmse"]))
    return float(best_entry["alpha"]), curve
