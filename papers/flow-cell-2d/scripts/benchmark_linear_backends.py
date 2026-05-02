#!/usr/bin/env python3
"""Benchmark dense vs sparse vs iterative linear solver backends.

Runs the manufactured frozen-linearization solve on a ladder of mesh
refinement levels for each backend, recording wall-clock time, peak RSS,
DOF count, residual norm, and solution accuracy.  Results are printed as
a formatted table and optionally written to a CSV file.

Usage (inside the dolfinx container or CI):

    python scripts/benchmark_linear_backends.py
    python scripts/benchmark_linear_backends.py --refinement-max 4
    python scripts/benchmark_linear_backends.py --csv artifacts/benchmark.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_2d.memo_backend.manufactured import solve_manufactured_level
from flowcell_2d.memo_backend.runtime import available_sparse_factor_solvers


_BACKENDS = ("dense", "sparse", "iterative")
_FIELDS = ("P", "S", "V_G", "V_S", "T", "U_G", "U_L")


def _rss_mb() -> float:
    """Return current resident set size in MiB (Linux only)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0  # KiB -> MiB
    except (OSError, ValueError):
        pass
    return 0.0


def _run_level(
    *,
    backend: str,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    mesh_output_dir: Path,
) -> dict[str, object]:
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    level = solve_manufactured_level(
        N=N,
        d=d,
        varphi=varphi,
        refinement=refinement,
        linear_solver_backend=backend,
        allow_dense_fallback=False,
        mesh_output_dir=mesh_output_dir,
    )
    elapsed = time.perf_counter() - t0
    rss_after = _rss_mb()

    diag = level.linear_solve_diagnostics
    return {
        "backend": backend,
        "refinement": refinement,
        "num_dofs": level.solver.num_dofs,
        "num_q_dofs": level.solver.num_q_dofs,
        "num_w_dofs": level.solver.num_w_dofs,
        "h": level.h,
        "elapsed_s": round(elapsed, 4),
        "rss_mb": round(rss_after, 1),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 1),
        "residual_norm": f"{level.residual_norm:.3e}",
        "backend_used": diag.get("linear_backend_used"),
        "ksp_reason": diag.get("linear_ksp_reason_name"),
        "ksp_iterations": diag.get("linear_ksp_iterations"),
        **{f"err_{f}": f"{level.errors[f]:.4e}" for f in _FIELDS},
    }


def _print_table(rows: list[dict[str, object]]) -> None:
    header = (
        f"{'backend':>10s}  {'ref':>3s}  {'DOFs':>7s}  {'h':>10s}  "
        f"{'time_s':>8s}  {'RSS_MB':>8s}  {'ΔRSS_MB':>8s}  "
        f"{'residual':>10s}  {'used':>10s}  {'reason':>14s}  {'its':>4s}  "
        f"{'err_P':>10s}  {'err_S':>10s}"
    )
    print()
    print(header)
    print("-" * len(header))
    for r in rows:
        its = r.get("ksp_iterations")
        its_str = f"{its:4d}" if its is not None else "   -"
        print(
            f"{r['backend']:>10s}  {r['refinement']:3d}  {r['num_dofs']:7d}  "
            f"{r['h']:10.6f}  {r['elapsed_s']:8.4f}  {r['rss_mb']:8.1f}  "
            f"{r['rss_delta_mb']:8.1f}  {r['residual_norm']:>10s}  "
            f"{str(r['backend_used']):>10s}  {str(r['ksp_reason']):>14s}  "
            f"{its_str}  {r['err_P']:>10s}  {r['err_S']:>10s}"
        )
    print()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=1)
    parser.add_argument("--d", type=int, default=0)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--refinement-min", type=int, default=0)
    parser.add_argument("--refinement-max", type=int, default=3)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=_BACKENDS,
        default=list(_BACKENDS),
        help="Which backends to benchmark (default: all three).",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Write results to CSV.")
    parser.add_argument(
        "--mesh-output-dir",
        type=Path,
        default=None,
        help="Mesh output directory (default: temp).",
    )
    args = parser.parse_args()

    backends = list(args.backends)
    if "sparse" in backends and not available_sparse_factor_solvers():
        print("WARNING: no sparse factor solver available, skipping 'sparse' backend")
        backends.remove("sparse")

    import tempfile

    mesh_base = args.mesh_output_dir or Path(tempfile.mkdtemp(prefix="bench_linear_"))

    rows: list[dict[str, object]] = []
    for backend in backends:
        for refinement in range(args.refinement_min, args.refinement_max + 1):
            mesh_dir = mesh_base / f"{backend}-r{refinement}"
            print(f"Running: backend={backend}  refinement={refinement} ...", end="", flush=True)
            try:
                row = _run_level(
                    backend=backend,
                    N=args.N,
                    d=args.d,
                    varphi=args.varphi,
                    refinement=refinement,
                    mesh_output_dir=mesh_dir,
                )
                rows.append(row)
                print(f"  done ({row['elapsed_s']}s, {row['num_dofs']} DOFs)")
            except Exception as exc:
                print(f"  FAILED: {exc}")
                rows.append({
                    "backend": backend,
                    "refinement": refinement,
                    "num_dofs": "?",
                    "num_q_dofs": "?",
                    "num_w_dofs": "?",
                    "h": "?",
                    "elapsed_s": "?",
                    "rss_mb": _rss_mb(),
                    "rss_delta_mb": "?",
                    "residual_norm": "FAILED",
                    "backend_used": backend,
                    "ksp_reason": str(exc)[:40],
                    "ksp_iterations": None,
                    **{f"err_{f}": "?" for f in _FIELDS},
                })

    _print_table(rows)

    if args.csv is not None:
        _write_csv(args.csv, rows)


if __name__ == "__main__":
    main()
