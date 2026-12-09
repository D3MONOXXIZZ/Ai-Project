"""Hand-verified unit tests for RMSE, MAE, Precision@K, Recall@K, F1@K, and NDCG@K."""

import math

import pytest

from src.evaluation import (
    compute_mae,
    compute_rmse,
    f1_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_rmse_and_mae():
    y_true = [4.0, 2.0, 5.0, 3.0]
    y_pred = [3.0, 2.0, 4.0, 5.0]
    # Errors: [1, 0, 1, -2] -> sq: [1, 0, 1, 4] -> mean=1.5 -> sqrt(1.5)
    assert compute_rmse(y_true, y_pred) == pytest.approx(math.sqrt(1.5))
    # Abs errors: [1, 0, 1, 2] -> mean=1.0
    assert compute_mae(y_true, y_pred) == pytest.approx(1.0)


def test_ranking_metrics_hand_verified():
    recommended = [10, 20, 30, 40, 50]
    relevant = {20, 40, 99}  # 2 hits in top-5 at ranks 2 and 4

    p = precision_at_k(recommended, relevant, k=5)
    r = recall_at_k(recommended, relevant, k=5)
    f1 = f1_at_k(p, r)
    ndcg = ndcg_at_k(recommended, relevant, k=5)

    assert p == pytest.approx(2 / 5)
    assert r == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 * (2 / 5) * (2 / 3) / ((2 / 5) + (2 / 3)))

    expected_dcg = (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(4 + 1))
    expected_idcg = (1.0 / math.log2(1 + 1)) + (1.0 / math.log2(2 + 1)) + (1.0 / math.log2(3 + 1))
    assert ndcg == pytest.approx(expected_dcg / expected_idcg)


def test_ranking_metrics_edge_cases():
    assert precision_at_k([], {1, 2}, k=5) == 0.0
    assert recall_at_k([1, 2], set(), k=5) == 0.0
    assert f1_at_k(0.0, 0.0) == 0.0
    assert ndcg_at_k([1, 2], set(), k=5) == 0.0
    assert ndcg_at_k([1, 2], {1, 2}, k=2) == pytest.approx(1.0)
