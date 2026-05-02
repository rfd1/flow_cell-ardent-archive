"""Regression coverage for smallest-singular-value diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from flowcell_1d.linear_algebra import compute_sigma_min


def _reference_matrix() -> np.ndarray:
    return np.array(
        [
            [3.0, 1.0, 0.0],
            [0.0, -2.0, 0.5],
            [1.0, 0.0, 1.5],
        ],
        dtype=float,
    )


def test_compute_sigma_min_dense_matches_numpy() -> None:
    matrix = _reference_matrix()
    result = compute_sigma_min(matrix, method="dense_svd")
    expected = np.linalg.svd(matrix, compute_uv=False)[-1]

    assert result.method == "dense_svd"
    assert result.converged
    assert result.value == pytest.approx(expected)
    assert result.epsilon_threshold > 0.0


def test_compute_sigma_min_slepc_shift_invert_matches_dense() -> None:
    pytest.importorskip("slepc4py")
    matrix = sp.csr_matrix(_reference_matrix())
    dense = compute_sigma_min(matrix, method="dense_svd")
    sparse = compute_sigma_min(matrix, method="slepc_shift_invert_lanczos")

    assert sparse.method == "slepc_shift_invert_lanczos"
    assert sparse.converged
    assert sparse.value == pytest.approx(dense.value, rel=1.0e-9, abs=1.0e-12)
    assert sparse.value > sparse.epsilon_threshold


def test_compute_sigma_min_sparse_lu_normal_shift_invert_matches_dense() -> None:
    matrix = sp.csr_matrix(_reference_matrix())
    dense = compute_sigma_min(matrix, method="dense_svd")
    sparse = compute_sigma_min(
        matrix,
        method="sparse_lu_normal_shift_invert_lanczos",
    )

    assert sparse.method == "sparse_lu_normal_shift_invert_lanczos"
    assert sparse.converged
    assert sparse.value == pytest.approx(dense.value, rel=1.0e-9, abs=1.0e-12)
