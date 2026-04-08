"""Drive the legacy 1D compare-to-measurement sweep."""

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


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.flow_cell import FlowCell, Parameters
from flowcell.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
FIT_FILE = OUTPUT_DIR / "fit-legacy-1d.json"
RESULTS_FILE = OUTPUT_DIR / "results.csv"
DEFAULT_K_YY_SCALE = 0.76262665
DEFAULT_PI_SCALE = 0.76627054


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _load_scales() -> tuple[float, float]:
    if FIT_FILE.exists():
        payload = json.loads(FIT_FILE.read_text())
        return float(payload["k_yy_scale"]), float(payload["pi_scale"])
    return DEFAULT_K_YY_SCALE, DEFAULT_PI_SCALE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DATA_DIR / "sept3_conditions.csv", help="Experimental conditions CSV.")
    parser.add_argument("--num-points", type=int, default=10, help="Number of simulated pressure-drop samples.")
    parser.add_argument("--k", type=int, default=3, help="Polynomial degree.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--num-refinements", type=int, default=4, help="Refinement level for the legacy solver.")
    args = parser.parse_args()

    k_yy_scale, pi_scale = _load_scales()
    df = pd.read_csv(args.file)
    p_fin = df["Pfin (psig)"][0]
    p_ws = np.linspace(20.0, df["Pw (psig)"].max(), args.num_points).tolist()
    p_ws = np.array(sorted(p_ws))[::-1]

    data = {
        "Pfin (psig)": np.full((len(p_ws),), fill_value=p_fin),
        "Pw (psig)": p_ws.copy(),
        "Vg out": np.zeros((len(p_ws),)),
        "Vl out": np.zeros((len(p_ws),)),
        "Vg bot": np.zeros((len(p_ws),)),
        "Vl bot": np.zeros((len(p_ws),)),
        "s out": np.zeros((len(p_ws),)),
        "Vg out mixed": np.zeros((len(p_ws),)),
        "Vl out mixed": np.zeros((len(p_ws),)),
    }

    for index, p_w in enumerate(p_ws):
        params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
        params.scale()
        params.K_yy *= k_yy_scale
        pi = params.pi * pi_scale
        characteristic_flux = pi * params.p_f * params.l_x * params.l_y

        try:
            with _quiet_solver_output():
                solver = FlowCell(
                    k=args.k,
                    varphi=args.varphi,
                    structured=False,
                    num_refinements=args.num_refinements,
                    **params.make_kwargs(),
                )
                solver.assemble()
                _, _, ug, _, _, ul, trace = solver.solve_iteratively()
            solver.compute_dimensionless_outlet_velocities(ug, ul)
            solver.compute_s_out(trace)

            data["Vg out"][index] = np.nan
            data["Vl out"][index] = np.nan
            data["s out"][index] = solver.s_out
            data["Vg bot"][index] = np.nan
            data["Vl bot"][index] = np.nan
            data["Vg out mixed"][index] = solver.Ug_out * characteristic_flux
            data["Vl out mixed"][index] = solver.Ul_out * characteristic_flux
        except AssertionError:
            data["Vg out"][index] = np.nan
            data["Vl out"][index] = np.nan
            data["s out"][index] = np.nan
            data["Vg out mixed"][index] = np.nan
            data["Vl out mixed"][index] = np.nan

    pd.DataFrame(data).to_csv(RESULTS_FILE, index=False)
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()
