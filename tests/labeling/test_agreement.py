"""Tests for :mod:`beliefwm.labeling.agreement`."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from beliefwm.labeling.agreement import (
    average_ranks,
    cohens_kappa,
    compare_all,
    compare_pair,
    correlation_matrix,
    majority_sign,
    pearson,
    rank_normalize,
    spearman,
    trichotomize,
)

RNG = np.random.default_rng(0)
A = RNG.normal(size=50)
B = A + RNG.normal(scale=0.5, size=50)


def test_trichotomize() -> None:
    signs = trichotomize(np.array([-0.5, -0.1, 0.0, 0.15, 0.2]), 0.15)
    assert signs.tolist() == [-1, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="non-negative"):
        trichotomize(np.array([0.0]), -1)


def test_correlations_match_scipy() -> None:
    assert pearson(A, B) == pytest.approx(stats.pearsonr(A, B).statistic)
    tied = np.round(B, 0)
    assert spearman(A, tied) == pytest.approx(stats.spearmanr(A, tied).statistic)
    assert average_ranks(np.array([3.0, 1.0, 3.0])).tolist() == [2.5, 1.0, 2.5]


@pytest.mark.parametrize(("left", "right"), [([1.0], [2.0]), ([1.0, 1.0], [1.0, 2.0])])
def test_degenerate_correlation_is_nan(left: list[float], right: list[float]) -> None:
    assert np.isnan(pearson(np.array(left), np.array(right)))


def test_kappa() -> None:
    left = np.array([1, 1, -1, 0], dtype=np.int8)
    assert cohens_kappa(left, left) == pytest.approx(1.0)
    assert cohens_kappa(np.ones(3, np.int8), np.ones(3, np.int8)) == 0.0
    assert np.isnan(cohens_kappa(np.array([], np.int8), np.array([], np.int8)))


def test_rank_normalize_spans_the_scale() -> None:
    assert rank_normalize(np.array([5.0, -2.0, 0.3])).tolist() == [1.0, -1.0, 0.0]
    assert rank_normalize(np.array([4.0])).tolist() == [0.0]


def test_compare_pair_and_all() -> None:
    pair = compare_pair("a", A, "b", A + 0.1)
    assert pair.pearson == pytest.approx(1.0)
    assert pair.mean_diff == pytest.approx(-0.1)
    assert pair.to_dict()["left"] == "a"
    assert [(p.left, p.right) for p in compare_all({"c": A, "a": A, "b": B})] == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    ]
    with pytest.raises(ValueError, match="differ in shape"):
        compare_pair("a", A, "b", A[:3])


def test_correlation_matrix() -> None:
    names, matrix = correlation_matrix({"b": B, "a": A}, method="spearman")
    assert names == ["a", "b"]
    assert matrix[0, 1] == matrix[1, 0] == pytest.approx(spearman(A, B))
    assert np.diag(matrix).tolist() == [1.0, 1.0]


def test_majority_sign_breaks_ties_to_neutral() -> None:
    scores = {"a": np.array([0.9, 0.9]), "b": np.array([0.9, -0.9])}
    winner, votes = majority_sign(scores)
    assert winner.tolist() == [1, 0]
    assert votes.tolist() == [2, 1]
