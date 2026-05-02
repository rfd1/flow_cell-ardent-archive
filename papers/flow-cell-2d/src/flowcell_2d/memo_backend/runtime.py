"""Runtime selection for memo backend acceleration kernels and linear solves."""

from __future__ import annotations

import importlib
import os
from functools import lru_cache


_VALID_KERNEL_BACKENDS = {"auto", "python", "native"}
_VALID_LINEAR_SOLVER_BACKENDS = {"auto", "dense", "sparse", "iterative"}
_VALID_IMPLEMENTATION_BACKENDS = {"reference", "multiphenicsx"}
_SPARSE_FACTOR_SOLVER_CANDIDATES = ("mumps", "superlu_dist")
_DEFAULT_KERNEL_BACKEND = "native"
_DEFAULT_LINEAR_SOLVER_BACKEND = "sparse"
_DEFAULT_IMPLEMENTATION_BACKEND = "multiphenicsx"


def resolve_kernel_backend() -> tuple[str, object | None]:
    env_requested = os.environ.get("FLOWCELL_MEMO_KERNEL_BACKEND")
    requested = (env_requested or _DEFAULT_KERNEL_BACKEND).strip().lower()
    if requested not in _VALID_KERNEL_BACKENDS:
        raise ValueError(
            "FLOWCELL_MEMO_KERNEL_BACKEND must be one of "
            f"{sorted(_VALID_KERNEL_BACKENDS)}, got {requested!r}"
        )

    if requested == "python":
        return "python", None

    try:
        native_module = importlib.import_module("flowcell_2d._memo_kernels")
    except Exception as exc:
        if requested == "native" and env_requested is not None:
            raise RuntimeError(
                "Requested native memo kernels, but flowcell_2d._memo_kernels is unavailable. "
                "Build the extension or set FLOWCELL_MEMO_KERNEL_BACKEND=python."
            ) from exc
        return "python", None

    return "native", native_module


def resolve_implementation_backend(requested: str | None = None) -> str:
    env_requested = os.environ.get("FLOWCELL_MEMO_IMPLEMENTATION_BACKEND") if requested is None else None
    requested = (requested or env_requested or _DEFAULT_IMPLEMENTATION_BACKEND).strip().lower()
    if requested not in _VALID_IMPLEMENTATION_BACKENDS:
        raise ValueError(
            "FLOWCELL_MEMO_IMPLEMENTATION_BACKEND must be one of "
            f"{sorted(_VALID_IMPLEMENTATION_BACKENDS)}, got {requested!r}"
        )
    return requested


@lru_cache(maxsize=None)
def _factor_solver_available(name: str) -> bool:
    from petsc4py import PETSc

    A = PETSc.Mat().createAIJ([1, 1], nnz=1, comm=PETSc.COMM_SELF)
    A.setUp()
    A[0, 0] = 1.0
    A.assemble()

    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOperators(A)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    try:
        pc.setFactorSolverType(name)
        ksp.setUp()
    except Exception:
        return False
    return True


def available_sparse_factor_solvers() -> tuple[str, ...]:
    return tuple(
        factor_solver
        for factor_solver in _SPARSE_FACTOR_SOLVER_CANDIDATES
        if _factor_solver_available(factor_solver)
    )


def resolve_linear_solver_backend(requested: str | None = None) -> tuple[str, str | None]:
    env_requested = os.environ.get("FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND") if requested is None else None
    explicit_request = requested is not None or env_requested is not None
    requested = (requested or env_requested or _DEFAULT_LINEAR_SOLVER_BACKEND).strip().lower()
    if requested not in _VALID_LINEAR_SOLVER_BACKENDS:
        raise ValueError(
            "FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND must be one of "
            f"{sorted(_VALID_LINEAR_SOLVER_BACKENDS)}, got {requested!r}"
        )

    if requested == "dense":
        return "dense", None

    if requested == "iterative":
        return "iterative", None

    available = available_sparse_factor_solvers()
    if available:
        return "sparse", available[0]

    if requested == "sparse" and explicit_request:
        raise RuntimeError(
            "Requested sparse memo linear solver backend, but no supported PETSc "
            "factor solver is available. Tried: "
            f"{', '.join(_SPARSE_FACTOR_SOLVER_CANDIDATES)}. "
            "Set FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND=dense to force the legacy path."
        )
    return "dense", None


def configure_solver_runtime(solver) -> None:
    solver.memo_requested_implementation_backend = resolve_implementation_backend()
    solver.memo_implementation_backend = "reference"
    solver.memo_allow_dense_fallback = solver.memo_requested_implementation_backend == "reference"

    kernel_backend_name, native_module = resolve_kernel_backend()
    solver.memo_kernel_backend = kernel_backend_name
    solver.memo_native_kernels = native_module

    linear_backend_name, factor_solver = resolve_linear_solver_backend()
    solver.memo_linear_solver_backend = linear_backend_name
    solver.memo_factor_solver_type = factor_solver
    if linear_backend_name == "iterative":
        solver.memo_sparse_factor_solver_candidates = ()
    else:
        solver.memo_sparse_factor_solver_candidates = (
            available_sparse_factor_solvers() if linear_backend_name == "sparse" else ()
        )


def apply_solver_runtime_overrides(
    solver,
    *,
    implementation_backend: str | None = None,
    linear_solver_backend: str | None = None,
) -> None:
    """Override the runtime-selected live solver configuration on one solver.

    ``FlowCellPETSc2D`` still initializes from environment defaults so existing
    entry points remain stable. The public ``MemoFlowCell`` wrapper uses this
    helper to expose explicit backend choices without forcing the whole process
    to share one environment-level setting.
    """

    implementation_backend_name = resolve_implementation_backend(implementation_backend)
    linear_backend_name, factor_solver = resolve_linear_solver_backend(linear_solver_backend)

    solver.memo_requested_implementation_backend = implementation_backend_name
    solver.memo_implementation_backend = "reference"
    solver.memo_allow_dense_fallback = implementation_backend_name == "reference"
    solver.memo_linear_solver_backend = linear_backend_name
    solver.memo_factor_solver_type = factor_solver
    if linear_backend_name == "iterative":
        solver.memo_sparse_factor_solver_candidates = ()
    else:
        solver.memo_sparse_factor_solver_candidates = (
            available_sparse_factor_solvers() if linear_backend_name == "sparse" else ()
        )
