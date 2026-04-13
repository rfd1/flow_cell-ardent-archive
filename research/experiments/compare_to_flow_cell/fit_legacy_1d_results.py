"""Fit the legacy 1D flow-cell scales against the tracked experiment data."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from petsc4py import PETSc
from scipy.optimize import minimize


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.flow_cell import FlowCell, Parameters
from flowcell.legacy_1d_artifacts import fit_filename
from flowcell.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.units import psig_to_Pa


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_K_YY_SCALE = 0.76262665
DEFAULT_PI_SCALE = 0.76627054
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def objective(x, *, k: int = 3, varphi: float = 0.1, num_refinements: int = 4) -> float:
    k_yy_scale = x[0]
    pi_scale = x[1]

    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    p_fin = df_exp["Pfin (psig)"][0]
    p_ws = df_exp["Pw (psig)"].to_numpy()

    max_err_gas = 0.0
    max_err_water = 0.0
    for index in range(3):
        p_w = float(np.mean(p_ws[index * 3:(index + 1) * 3]))
        u_g = float(np.mean(u_gas[index * 3:(index + 1) * 3]))
        u_w = float(np.mean(u_water[index * 3:(index + 1) * 3]))

        params = Parameters(p_f__psig=p_fin, p_w__psig=p_w)
        params.scale()
        params.K_yy *= k_yy_scale

        try:
            with _quiet_solver_output():
                solver = FlowCell(
                    k=k,
                    varphi=varphi,
                    structured=False,
                    num_refinements=num_refinements,
                    parameter_update="fixed",
                    theta_fixed=1.0,
                    mu_fixed=0.0,
                    nu_fixed=DEFAULT_OUTLET_REGULARIZATION,
                    **params.make_kwargs(),
                )
                solver.assemble()
                _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        except AssertionError:
            penalty = 1.0e6 + 1.0e3 * (index + 1)
            print("Objective penalty, x:", penalty, x)
            return penalty

        pi = params.pi * pi_scale
        characteristic_flux = pi * params.p_f * params.l_x * params.l_y
        u_water_dimensionless = u_w / characteristic_flux
        u_gas_dimensionless = u_g / characteristic_flux
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        max_err_gas = max(max_err_gas, abs(u_gas_dimensionless - solver.Ug_out))
        max_err_water = max(max_err_water, abs(u_water_dimensionless - solver.Ul_out))

    objective_value = max_err_gas + max_err_water
    print("Objective, x:", objective_value, x)
    return float(objective_value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="Polynomial degree.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--num-refinements", type=int, default=4, help="Refinement level used during fitting.")
    args = parser.parse_args()
    fit_file = OUTPUT_DIR / fit_filename(
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )

    result = minimize(
        lambda x: objective(x, k=args.k, varphi=args.varphi, num_refinements=args.num_refinements),
        [DEFAULT_K_YY_SCALE, DEFAULT_PI_SCALE],
        method="Nelder-Mead",
        bounds=[(0.7, 0.8), (0.75, 0.9)],
    )
    payload = {
        "k_yy_scale": float(result.x[0]),
        "pi_scale": float(result.x[1]),
        "objective": float(result.fun),
        "success": bool(result.success),
        "message": str(result.message),
        "k": args.k,
        "varphi": args.varphi,
        "num_refinements": args.num_refinements,
    }
    fit_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {fit_file}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
