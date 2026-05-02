#!/usr/bin/env python3
"""Benchmark the reduced memo convergence path used for backend tuning."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "python", "native"), default="native")
    parser.add_argument("--linear-backend", choices=("auto", "dense", "sparse", "iterative"), default="sparse")
    parser.add_argument(
        "--N",
        type=int,
        default=4,
        help="Shared 1D Y-mesh parameter: N active-layer intervals before uniform refinement.",
    )
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--refinement-min", type=int, default=0)
    parser.add_argument("--refinement-max", type=int, default=1)
    args = parser.parse_args()

    os.environ["FLOWCELL_MEMO_KERNEL_BACKEND"] = args.backend
    os.environ["FLOWCELL_MEMO_LINEAR_SOLVER_BACKEND"] = args.linear_backend

    from run_flow_cell_unstructured_convergence import write_convergence_csv

    started = time.perf_counter()
    csv_file = write_convergence_csv(
        N=args.N,
        k=args.k,
        varphi=args.varphi,
        num_refinements_min=args.refinement_min,
        num_refinements_max=args.refinement_max,
    )
    elapsed = time.perf_counter() - started
    print(
        {
            "backend": args.backend,
            "linear_backend": args.linear_backend,
            "N": args.N,
            "k": args.k,
            "refinements": (args.refinement_min, args.refinement_max),
            "elapsed_s": round(elapsed, 3),
            "csv": csv_file,
        }
    )


if __name__ == "__main__":
    main()
