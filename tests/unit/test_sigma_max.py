"""Regression coverage for largest-singular-value diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from flowcell_1d.linear_algebra import compute_sigma_max


def test_compute_sigma_max_dense_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((40, 40))
    result = compute_sigma_max(matrix, method="dense_svd")
    expected = np.linalg.svd(matrix, compute_uv=False)[0]

    assert result.method == "dense_svd"
    assert result.converged
    assert result.value == pytest.approx(expected)
    assert result.epsilon_threshold > 0.0


def test_compute_sigma_max_svds_matches_dense_on_sparse_matrix() -> None:
    matrix = sp.random(300, 300, density=0.02, random_state=1, format="csr")
    matrix = matrix + sp.eye(300, format="csr")
    result = compute_sigma_max(matrix, method="svds_lanczos_largest")
    expected = np.linalg.svd(matrix.toarray(), compute_uv=False)[0]

    assert result.method.endswith("_lanczos_largest")
    assert result.converged
    assert result.value == pytest.approx(expected, rel=1.0e-6)


def test_compute_sigma_max_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="sigma-max method"):
        compute_sigma_max(np.eye(3), method="dense_svd_typo")
