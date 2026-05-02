"""Run the active 1D nonlinear diagnostic solves used for test-results-k*.txt."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import traceback

from petsc4py import PETSc


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.legacy_1d_artifacts import diagnostics_log_name
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")


def run_diagnostic_solve(*, N: int, k: int, varphi: float, num_refinements: int) -> Path:
    output_path = SIMULATION_DIR / diagnostics_log_name(
        k=k,
        N=N,
        varphi=varphi,
        num_refinements=num_refinements,
    )
    params = Parameters()
    params.scale()
    kwargs = dict(k=k, varphi=varphi, structured=False, **params.make_kwargs())

    with output_path.open("w", encoding="utf-8") as handle:
        with redirect_stdout(handle), redirect_stderr(handle):
            print(
                "Running active 1D diagnostic solve "
                f"(N={N}, k={k}, varphi={varphi:0.2f}, num_refinements={num_refinements})"
            )
            solver = FlowCell(N=N, num_refinements=num_refinements, **kwargs)
            solver.assemble()
            try:
                solver.solve_iteratively()
            except Exception:
                traceback.print_exc()
                raise

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=10, help="Base unstructured-mesh resolution.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated polynomial degrees.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument(
        "--num-refinements",
        type=int,
        default=0,
        help="Uniform refinement level for the single diagnostic solve.",
    )
    args = parser.parse_args()

    ks = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())
    for k in ks:
        output_path = run_diagnostic_solve(
            N=args.N,
            k=k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
        )
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
