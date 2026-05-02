"""Smooth-sweep at the wide-bounds VGM optimum and the three-trace Figure 10 overlay.

Reuses the existing Corey and narrow-bounds VGM smooth-sweep CSVs produced by
``compare_corey_vs_vgm.py``. Adds a smooth sweep at the wide-bounds VGM
optimum and produces ``figure10-corey-vs-vgm-widebounds.png`` with all three
traces.
"""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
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
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.units import psig_to_Pa


SIM_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def solve_outlet(*, p_fin, p_w, k, varphi, num_refinements, k_yy_scale, pi_scale, gas_mobility):
    params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
    params.scale()
    params.K_yy *= k_yy_scale
    pi = params.pi * pi_scale
    characteristic_flux = pi * params.p_f * params.l_x * params.l_y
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
            gas_mobility=gas_mobility,
            **params.make_kwargs(),
        )
        solver.assemble()
        _, _, ug, _, _, ul, _ = solver.solve_iteratively()
    solver.compute_dimensionless_outlet_velocities(ug, ul)
    return {
        "Vg_out_mixed_mol_per_s": float(solver.Ug_out * characteristic_flux),
        "Vl_out_mixed_mol_per_min": float(solver.Ul_out * characteristic_flux),
    }


def smooth_sweep(*, p_fin, fit, gas_mobility, num_points=10):
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    p_w_max = float(df_exp["Pw (psig)"].max())
    p_ws = sorted(np.linspace(20.0, p_w_max, num_points).tolist(), reverse=True)
    rows = []
    for p_w in p_ws:
        try:
            r = solve_outlet(
                p_fin=p_fin,
                p_w=p_w,
                k=int(fit["k"]),
                varphi=float(fit["varphi"]),
                num_refinements=int(fit["num_refinements"]),
                k_yy_scale=float(fit["k_yy_scale"]),
                pi_scale=float(fit["pi_scale"]),
                gas_mobility=gas_mobility,
            )
            rows.append(
                {
                    "Pw (psig)": p_w,
                    "Vg out mixed": r["Vg_out_mixed_mol_per_s"],
                    "Vl out mixed": r["Vl_out_mixed_mol_per_min"],
                }
            )
        except AssertionError:
            rows.append(
                {"Pw (psig)": p_w, "Vg out mixed": np.nan, "Vl out mixed": np.nan}
            )
    return pd.DataFrame(rows)


def main():
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    p_fin = float(df_exp["Pfin (psig)"][0])
    dps = df_exp["Pw (psig)"]
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02

    corey_smooth = pd.read_csv(SIM_DIR / "results-corey-smooth.csv")
    vgm_narrow_smooth = pd.read_csv(SIM_DIR / "results-vgm-smooth.csv")

    vgm_wide_fit = json.loads((SIM_DIR / "fit-legacy-1d-vgm-widebounds.json").read_text())
    print("Running 10-point smooth pressure sweep at wide-bounds VGM optimum")
    vgm_wide_smooth = smooth_sweep(p_fin=p_fin, fit=vgm_wide_fit, gas_mobility="vgm")
    vgm_wide_smooth.to_csv(SIM_DIR / "results-vgm-widebounds-smooth.csv", index=False)

    fig, ax = plt.subplots(nrows=2, figsize=(5.5, 5.5), sharex=True)
    ax[0].plot(dps, u_gas * 60.0, "o", label="Experiment", mfc="None", color="black")
    ax[1].plot(dps, u_water, "o", label="Experiment", mfc="None", color="black")
    ax[0].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="Corey",
        mfc="None",
        color="tab:blue",
    )
    ax[1].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vl out mixed"],
        "--d",
        label="Corey",
        mfc="None",
        color="tab:blue",
    )
    ax[0].plot(
        vgm_narrow_smooth["Pw (psig)"],
        vgm_narrow_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="VGM (narrow bounds)",
        mfc="None",
        color="tab:red",
    )
    ax[1].plot(
        vgm_narrow_smooth["Pw (psig)"],
        vgm_narrow_smooth["Vl out mixed"],
        "--d",
        label="VGM (narrow bounds)",
        mfc="None",
        color="tab:red",
    )
    ax[0].plot(
        vgm_wide_smooth["Pw (psig)"],
        vgm_wide_smooth["Vg out mixed"] * 60.0,
        "--s",
        label="VGM (wide bounds)",
        mfc="None",
        color="tab:green",
    )
    ax[1].plot(
        vgm_wide_smooth["Pw (psig)"],
        vgm_wide_smooth["Vl out mixed"],
        "--s",
        label="VGM (wide bounds)",
        mfc="None",
        color="tab:green",
    )
    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Outlet flow rate (mol/s)")
    ax[1].set_ylabel("Outlet flow rate (mol/min)")
    ax[0].grid()
    ax[1].grid()
    ax[0].set_xlim([10.0, 70.0])
    ax[0].legend(facecolor="None", fontsize=8)
    ax[1].legend(facecolor="None", fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.98, top=0.98, hspace=0.04)
    figure_path = FIGURE_DIR / "figure10-corey-vs-vgm-widebounds.png"
    fig.savefig(figure_path, transparent=True, dpi=150)
    plt.close(fig)
    print(f"Wrote {figure_path}")


if __name__ == "__main__":
    main()
