"""Linear-algebra diagnostics shared by solver workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp


SigmaMinMethod = Literal[
    "auto",
    "dense_svd",
    "slepc_shift_invert_lanczos",
    "sparse_lu_normal_shift_invert_lanczos",
    "svds_lanczos_smallest",
]


@dataclass(frozen=True)
class SigmaMinResult:
    """Smallest-singular-value diagnostic with reproducibility metadata."""

    value: float
    method: str
    nrows: int
    ncols: int
    estimated_dense_bytes: int
    frobenius_norm: float
    epsilon_threshold: float
    converged: bool
    iterations: int | None = None
    nconv: int | None = None
    message: str = ""

    def as_dict(self, prefix: str = "linearized_sigma_min") -> dict[str, float | int | str | bool | None]:
        return {
            prefix: self.value,
            f"{prefix}_method": self.method,
            f"{prefix}_nrows": self.nrows,
            f"{prefix}_ncols": self.ncols,
            f"{prefix}_estimated_dense_bytes": self.estimated_dense_bytes,
            f"{prefix}_frobenius_norm": self.frobenius_norm,
            f"{prefix}_epsilon_threshold": self.epsilon_threshold,
            f"{prefix}_converged": self.converged,
            f"{prefix}_iterations": self.iterations,
            f"{prefix}_nconv": self.nconv,
            f"{prefix}_message": self.message,
        }


def _is_petsc_mat(matrix: object) -> bool:
    return matrix.__class__.__module__.startswith("petsc4py")


def _shape(matrix: object) -> tuple[int, int]:
    if _is_petsc_mat(matrix):
        return tuple(int(v) for v in matrix.getSize())
    return tuple(int(v) for v in matrix.shape)


def _estimated_dense_bytes(nrows: int, ncols: int) -> int:
    return int(nrows) * int(ncols) * np.dtype(np.float64).itemsize


def _petsc_to_csr(matrix: object) -> sp.csr_matrix:
    indptr, indices, data = matrix.getValuesCSR()
    nrows, ncols = _shape(matrix)
    return sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(nrows, ncols),
    )


def _as_dense(matrix: object) -> np.ndarray:
    if isinstance(matrix, np.ndarray):
        return np.asarray(matrix, dtype=np.float64)
    if sp.issparse(matrix):
        return matrix.toarray().astype(np.float64, copy=False)
    if _is_petsc_mat(matrix):
        try:
            return np.asarray(matrix.getDenseArray(), dtype=np.float64)
        except Exception:
            return _petsc_to_csr(matrix).toarray().astype(np.float64, copy=False)
    return np.asarray(matrix, dtype=np.float64)


def _as_csr(matrix: object) -> sp.csr_matrix:
    if sp.issparse(matrix):
        return matrix.tocsr().astype(np.float64, copy=False)
    if _is_petsc_mat(matrix):
        return _petsc_to_csr(matrix)
    return sp.csr_matrix(np.asarray(matrix, dtype=np.float64))


def _frobenius_norm(matrix: object) -> float:
    if _is_petsc_mat(matrix):
        from petsc4py import PETSc

        return float(matrix.norm(PETSc.NormType.FROBENIUS))
    if sp.issparse(matrix):
        return float(sp.linalg.norm(matrix, ord="fro"))
    return float(np.linalg.norm(np.asarray(matrix, dtype=np.float64), ord="fro"))


def _epsilon_threshold(frobenius_norm: float) -> float:
    del frobenius_norm
    return float(10.0 * np.finfo(np.float64).eps)


def _dense_sigma_min(matrix: object, *, method: str) -> SigmaMinResult:
    nrows, ncols = _shape(matrix)
    dense = _as_dense(matrix)
    frob = float(np.linalg.norm(dense, ord="fro"))
    try:
        singular_values = np.linalg.svd(dense, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        return SigmaMinResult(
            value=float("nan"),
            method=method,
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            message=str(exc),
        )
    value = float(singular_values[-1]) if singular_values.size else float("nan")
    return SigmaMinResult(
        value=value,
        method=method,
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=bool(np.isfinite(value)),
    )


def _csr_to_petsc(matrix: sp.csr_matrix):
    from petsc4py import PETSc

    csr = matrix.tocsr().astype(np.float64, copy=False)
    petsc_matrix = PETSc.Mat().createAIJ(
        size=csr.shape,
        csr=(
            csr.indptr.astype(PETSc.IntType, copy=False),
            csr.indices.astype(PETSc.IntType, copy=False),
            csr.data,
        ),
        comm=PETSc.COMM_SELF,
    )
    if csr.shape[0] == csr.shape[1]:
        petsc_matrix.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
        for diagonal_index in range(csr.shape[0]):
            petsc_matrix.setValue(diagonal_index, diagonal_index, 0.0)
    petsc_matrix.assemble()
    return petsc_matrix


def _slepc_sigma_min(matrix: object, *, tol: float, max_it: int) -> SigmaMinResult:
    from petsc4py import PETSc
    from slepc4py import SLEPc

    nrows, ncols = _shape(matrix)
    csr = _as_csr(matrix)
    frob = _frobenius_norm(csr)
    zero_m = sp.csr_matrix((nrows, nrows), dtype=np.float64)
    zero_n = sp.csr_matrix((ncols, ncols), dtype=np.float64)
    augmented = sp.bmat([[zero_m, csr], [csr.T, zero_n]], format="csr")
    petsc_augmented = _csr_to_petsc(augmented)

    eps = SLEPc.EPS().create(comm=petsc_augmented.getComm())
    eps.setOperators(petsc_augmented)
    eps.setProblemType(SLEPc.EPS.ProblemType.HEP)
    # Krylov-Schur is SLEPc's restarted Lanczos implementation for Hermitian
    # problems and is more reliable than the explicitly restarted LANCZOS type.
    eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
    eps.setDimensions(1)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
    eps.setTarget(0.0)
    eps.setTolerances(tol=tol, max_it=max_it)
    st = eps.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    ksp = st.getKSP()
    ksp.setType(PETSc.KSP.Type.PREONLY)
    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.LU)
    try:
        pc.setFactorSolverType("mumps")
    except PETSc.Error:
        pass
    try:
        eps.solve()
    except Exception as exc:
        return SigmaMinResult(
            value=float("nan"),
            method="slepc_shift_invert_lanczos",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            iterations=None,
            nconv=0,
            message=str(exc),
        )

    nconv = int(eps.getConverged())
    iterations = int(eps.getIterationNumber())
    if nconv < 1:
        return SigmaMinResult(
            value=float("nan"),
            method="slepc_shift_invert_lanczos",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            iterations=iterations,
            nconv=nconv,
            message="SLEPc EPS returned no converged eigenpairs",
        )

    eigenvalue = eps.getEigenvalue(0)
    value = float(abs(complex(eigenvalue).real))
    return SigmaMinResult(
        value=value,
        method="slepc_shift_invert_lanczos",
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=bool(np.isfinite(value)),
        iterations=iterations,
        nconv=nconv,
    )


def _svds_sigma_min(matrix: object, *, tol: float, max_it: int) -> SigmaMinResult:
    nrows, ncols = _shape(matrix)
    csr = _as_csr(matrix)
    frob = _frobenius_norm(csr)
    last_error = ""
    for solver in ("propack", "arpack"):
        try:
            singular_values = sp.linalg.svds(
                csr,
                k=1,
                which="SM",
                return_singular_vectors=False,
                solver=solver,
                tol=tol,
                maxiter=max_it,
                random_state=0,
            )
        except Exception as exc:
            last_error = f"{solver}: {exc}"
            continue
        value = float(np.min(np.abs(singular_values))) if singular_values.size else float("nan")
        return SigmaMinResult(
            value=value,
            method=f"{solver}_lanczos_smallest",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=bool(np.isfinite(value)),
            iterations=None,
            nconv=1 if np.isfinite(value) else 0,
        )
    return SigmaMinResult(
        value=float("nan"),
        method="svds_lanczos_smallest",
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=False,
        iterations=None,
        nconv=0,
        message=last_error,
    )


def _sparse_lu_normal_shift_invert_sigma_min(
    matrix: object,
    *,
    tol: float,
    max_it: int,
) -> SigmaMinResult:
    nrows, ncols = _shape(matrix)
    csr = _as_csr(matrix)
    frob = _frobenius_norm(csr)
    if nrows != ncols:
        return _svds_sigma_min(matrix, tol=tol, max_it=max_it)
    try:
        lu = sp.linalg.splu(csr.tocsc())
    except Exception as exc:
        return SigmaMinResult(
            value=float("nan"),
            method="sparse_lu_normal_shift_invert_lanczos",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            nconv=0,
            message=f"sparse LU failed: {exc}",
        )

    def matvec(values: np.ndarray) -> np.ndarray:
        return lu.solve(lu.solve(values, trans="T"), trans="N")

    operator = sp.linalg.LinearOperator((nrows, ncols), matvec=matvec, dtype=np.float64)
    try:
        eigenvalues = sp.linalg.eigsh(
            operator,
            k=1,
            which="LM",
            return_eigenvectors=False,
            tol=tol,
            maxiter=max_it,
            v0=np.ones(ncols, dtype=np.float64),
        )
    except Exception as exc:
        return SigmaMinResult(
            value=float("nan"),
            method="sparse_lu_normal_shift_invert_lanczos",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            nconv=0,
            message=f"eigsh failed: {exc}",
        )
    lambda_max = float(np.max(np.abs(eigenvalues))) if eigenvalues.size else float("nan")
    value = float(1.0 / np.sqrt(lambda_max)) if lambda_max > 0.0 else float("nan")
    return SigmaMinResult(
        value=value,
        method="sparse_lu_normal_shift_invert_lanczos",
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=bool(np.isfinite(value)),
        iterations=None,
        nconv=1 if np.isfinite(value) else 0,
    )


def _dense_sigma_max(matrix: object) -> SigmaMinResult:
    nrows, ncols = _shape(matrix)
    dense = _as_dense(matrix)
    frob = float(np.linalg.norm(dense, ord="fro"))
    try:
        singular_values = np.linalg.svd(dense, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        return SigmaMinResult(
            value=float("nan"),
            method="dense_svd",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=False,
            message=str(exc),
        )
    value = float(singular_values[0]) if singular_values.size else float("nan")
    return SigmaMinResult(
        value=value,
        method="dense_svd",
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=bool(np.isfinite(value)),
    )


def _svds_sigma_max(matrix: object, *, tol: float, max_it: int) -> SigmaMinResult:
    nrows, ncols = _shape(matrix)
    csr = _as_csr(matrix)
    frob = _frobenius_norm(csr)
    last_error = ""
    for solver in ("propack", "arpack"):
        try:
            singular_values = sp.linalg.svds(
                csr,
                k=1,
                which="LM",
                return_singular_vectors=False,
                solver=solver,
                tol=tol,
                maxiter=max_it,
                random_state=0,
            )
        except Exception as exc:
            last_error = f"{solver}: {exc}"
            continue
        value = float(np.max(np.abs(singular_values))) if singular_values.size else float("nan")
        return SigmaMinResult(
            value=value,
            method=f"{solver}_lanczos_largest",
            nrows=nrows,
            ncols=ncols,
            estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
            frobenius_norm=frob,
            epsilon_threshold=_epsilon_threshold(frob),
            converged=bool(np.isfinite(value)),
            iterations=None,
            nconv=1 if np.isfinite(value) else 0,
        )
    return SigmaMinResult(
        value=float("nan"),
        method="svds_lanczos_largest",
        nrows=nrows,
        ncols=ncols,
        estimated_dense_bytes=_estimated_dense_bytes(nrows, ncols),
        frobenius_norm=frob,
        epsilon_threshold=_epsilon_threshold(frob),
        converged=False,
        iterations=None,
        nconv=0,
        message=last_error,
    )


def compute_sigma_max(
    A: object,
    *,
    method: str = "auto",
    dense_max_dofs: int = 2048,
    dense_max_bytes: int = 256 * 1024**2,
    tol: float = 1.0e-8,
    max_it: int = 1000,
) -> SigmaMinResult:
    """Compute the largest singular value (spectral norm) of a matrix.

    Accepts the same dense/scipy-sparse/PETSc inputs as
    :func:`compute_sigma_min` and returns the same result dataclass so the
    reproducibility metadata can be serialized with a caller-chosen prefix.
    """

    if method not in {"auto", "dense_svd", "svds_lanczos_largest"}:
        raise ValueError(f"Unsupported sigma-max method {method!r}")
    nrows, ncols = _shape(A)
    dense_bytes = _estimated_dense_bytes(nrows, ncols)
    if method == "dense_svd" or (
        method == "auto"
        and max(nrows, ncols) <= dense_max_dofs
        and dense_bytes <= dense_max_bytes
    ):
        return _dense_sigma_max(A)
    return _svds_sigma_max(A, tol=tol, max_it=max_it)


def compute_sigma_min(
    A: object,
    *,
    method: SigmaMinMethod = "auto",
    dense_max_dofs: int = 2048,
    dense_max_bytes: int = 256 * 1024**2,
    tol: float = 1.0e-10,
    max_it: int = 1000,
) -> SigmaMinResult:
    """Compute the smallest singular value of a dense, sparse, or PETSc matrix."""

    if method not in {
        "auto",
        "dense_svd",
        "slepc_shift_invert_lanczos",
        "sparse_lu_normal_shift_invert_lanczos",
        "svds_lanczos_smallest",
    }:
        raise ValueError(f"Unsupported sigma-min method {method!r}")
    nrows, ncols = _shape(A)
    dense_bytes = _estimated_dense_bytes(nrows, ncols)
    if method == "dense_svd" or (
        method == "auto"
        and max(nrows, ncols) <= dense_max_dofs
        and dense_bytes <= dense_max_bytes
    ):
        return _dense_sigma_min(A, method="dense_svd")
    if method == "sparse_lu_normal_shift_invert_lanczos":
        return _sparse_lu_normal_shift_invert_sigma_min(A, tol=tol, max_it=max_it)
    if method == "svds_lanczos_smallest":
        return _svds_sigma_min(A, tol=tol, max_it=max_it)
    if method == "auto":
        result = _sparse_lu_normal_shift_invert_sigma_min(A, tol=tol, max_it=max_it)
        if not result.converged:
            return _svds_sigma_min(A, tol=tol, max_it=max_it)
        return result
    result = _slepc_sigma_min(A, tol=tol, max_it=max_it)
    return result
