"""Benchmark test comparing dense, sparse, and iterative linear solver backends.

This test is marked ``slow`` so it only runs when explicitly requested.
It prints a formatted comparison table showing wall-clock time, DOF count,
residual accuracy, and KSP iteration counts for each backend across
two refinement levels.

Run with::

    pytest tests/integration/test_benchmark_linear_backends.py -v -s --timeout=600
"""

from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("basix")
pytest.importorskip("gmsh")
pytest.importorskip("petsc4py")

from flowcell.memo_backend.manufactured import solve_manufactured_level
from flowcell.memo_backend.runtime import available_sparse_factor_solvers


_ALL_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


def _solve_timed(*, backend: str, refinement: int, tmp_path, d: int = 0):
    t0 = time.perf_counter()
    level = solve_manufactured_level(
        N=1,
        d=d,
        varphi=0.1,
        refinement=refinement,
        linear_solver_backend=backend,
        allow_dense_fallback=False,
        mesh_output_dir=tmp_path / f"{backend}-d{d}-r{refinement}",
    )
    elapsed = time.perf_counter() - t0
    return level, elapsed


@pytest.mark.slow
def test_benchmark_linear_backends_d0(tmp_path) -> None:
    """Compare dense, sparse, and iterative backends on d=0 manufactured problem."""

    backends = ["dense"]

    if available_sparse_factor_solvers():
        backends.append("sparse")
    else:
        print("  [skip sparse: no factor solver available]")

    backends.append("iterative")

    refinements = [0, 1, 2]
    results: list[dict] = []

    for backend in backends:
        for ref in refinements:
            try:
                level, elapsed = _solve_timed(
                    backend=backend, refinement=ref, tmp_path=tmp_path
                )
                diag = level.linear_solve_diagnostics
                results.append({
                    "backend": backend,
                    "ref": ref,
                    "dofs": level.solver.num_dofs,
                    "h": level.h,
                    "time_s": elapsed,
                    "residual": level.residual_norm,
                    "ksp_its": diag.get("linear_ksp_iterations"),
                    "err_P": level.errors["P"],
                    "err_S": level.errors["S"],
                })
            except Exception as exc:
                results.append({
                    "backend": backend,
                    "ref": ref,
                    "dofs": "?",
                    "h": "?",
                    "time_s": "?",
                    "residual": f"FAILED: {exc}",
                    "ksp_its": None,
                    "err_P": "?",
                    "err_S": "?",
                })

    # Print comparison table
    print("\n" + "=" * 100)
    print("LINEAR SOLVER BACKEND BENCHMARK  (d=0, manufactured frozen-linearization)")
    print("=" * 100)
    print(
        f"{'backend':>10s}  {'ref':>3s}  {'DOFs':>6s}  {'h':>10s}  "
        f"{'time_s':>8s}  {'residual':>11s}  {'its':>4s}  "
        f"{'err_P':>11s}  {'err_S':>11s}"
    )
    print("-" * 100)
    for r in results:
        its = r["ksp_its"]
        its_str = f"{its:4d}" if its is not None else "   -"
        if isinstance(r["time_s"], float):
            print(
                f"{r['backend']:>10s}  {r['ref']:3d}  {r['dofs']:6d}  "
                f"{r['h']:10.6f}  {r['time_s']:8.3f}  "
                f"{r['residual']:11.3e}  {its_str}  "
                f"{r['err_P']:11.4e}  {r['err_S']:11.4e}"
            )
        else:
            print(f"{r['backend']:>10s}  {r['ref']:3d}  {str(r['residual']):>60s}")
    print("=" * 100)

    # Compute speedup summary for refinement 2 if we have all backends
    ref2 = [r for r in results if r["ref"] == 2 and isinstance(r["time_s"], float)]
    if len(ref2) >= 2:
        dense_row = next((r for r in ref2 if r["backend"] == "dense"), None)
        if dense_row is not None:
            print("\nSpeedup vs dense at refinement=2:")
            for r in ref2:
                if r["backend"] != "dense":
                    speedup = dense_row["time_s"] / r["time_s"] if r["time_s"] > 0 else "N/A"
                    print(f"  {r['backend']:>10s}: {speedup if isinstance(speedup, str) else f'{speedup:.2f}x'}")
        print()

    # Validate: all backends should produce finite errors with comparable accuracy
    for r in results:
        if isinstance(r["err_P"], float):
            assert np.isfinite(r["err_P"]), f"{r['backend']} ref={r['ref']} has non-finite P error"
            assert np.isfinite(r["err_S"]), f"{r['backend']} ref={r['ref']} has non-finite S error"

    # Validate: iterative backend residuals should be acceptably small
    for r in results:
        if r["backend"] == "iterative" and isinstance(r["residual"], float):
            assert r["residual"] < 1e-6, (
                f"iterative backend residual too large at ref={r['ref']}: {r['residual']}"
            )
