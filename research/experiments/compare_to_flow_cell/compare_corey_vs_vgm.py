"""Build the Corey-vs-VGM parameter-identification comparison artifacts.

Reads the two fit JSONs (`fit-legacy-1d.json`, `fit-legacy-1d-vgm.json`),
re-evaluates each at the three averaged experiments used in the manuscript
objective (eq. 60), runs the 10-point smooth pressure sweep used for
Figure 10, and produces:

* `compare-corey-vs-vgm-experiments.csv` -- per-experiment outlet flows for
  both gas-mobility models at their respective optima, alongside the
  experimental values.
* `compare-corey-vs-vgm-objective.json` -- objective value (eq. 60) at each
  optimum, recomputed in this run for parity.
* `results-vgm-smooth.csv` -- 10-point smooth sweep at the VGM optimum
  (mirrors the existing Corey `results.csv`).
* `figure10-corey-vs-vgm.png` -- overlay figure (Corey + VGM simulation
  traces on the same axes as the published Figure 10).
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


def solve_outlet(
    *,
    p_fin: float,
    p_w: float,
    k: int,
    varphi: float,
    num_refinements: int,
    k_yy_scale: float,
    pi_scale: float,
    gas_mobility: str,
):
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
        "Ug_out": float(solver.Ug_out),
        "Ul_out": float(solver.Ul_out),
        "Vg_out_mixed_mol_per_s": float(solver.Ug_out * characteristic_flux),
        "Vl_out_mixed_mol_per_min": float(solver.Ul_out * characteristic_flux),
        "characteristic_flux": float(characteristic_flux),
        "K": float(params.K_yy),
        "Pi": float(pi),
    }


def load_experiment_averages():
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = (df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas).to_numpy()
    u_water = (df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02).to_numpy()
    p_fin = float(df_exp["Pfin (psig)"][0])
    p_ws = df_exp["Pw (psig)"].to_numpy()
    averaged = []
    for index in range(3):
        averaged.append(
            {
                "experiment_index": index + 1,
                "Pw_psig_avg": float(np.mean(p_ws[index * 3:(index + 1) * 3])),
                "Vgas_mol_per_s": float(np.mean(u_gas[index * 3:(index + 1) * 3])),
                "Vwater_mol_per_min": float(np.mean(u_water[index * 3:(index + 1) * 3])),
            }
        )
    return p_fin, averaged


def evaluate_objective(*, p_fin, averaged, fit, gas_mobility):
    rows = []
    max_err_gas = 0.0
    max_err_water = 0.0
    for entry in averaged:
        result = solve_outlet(
            p_fin=p_fin,
            p_w=entry["Pw_psig_avg"],
            k=fit["k"],
            varphi=fit["varphi"],
            num_refinements=fit["num_refinements"],
            k_yy_scale=fit["k_yy_scale"],
            pi_scale=fit["pi_scale"],
            gas_mobility=gas_mobility,
        )
        # Replicate objective formulation: dimensionless residuals.
        u_gas_dimensionless = entry["Vgas_mol_per_s"] / result["characteristic_flux"]
        u_water_dimensionless = entry["Vwater_mol_per_min"] / result["characteristic_flux"]
        err_gas = abs(u_gas_dimensionless - result["Ug_out"])
        err_water = abs(u_water_dimensionless - result["Ul_out"])
        max_err_gas = max(max_err_gas, err_gas)
        max_err_water = max(max_err_water, err_water)
        rows.append(
            {
                "experiment_index": entry["experiment_index"],
                "Pw_psig_avg": entry["Pw_psig_avg"],
                "Vgas_exp_mol_per_s": entry["Vgas_mol_per_s"],
                "Vgas_sim_mol_per_s": result["Vg_out_mixed_mol_per_s"],
                "Vwater_exp_mol_per_min": entry["Vwater_mol_per_min"],
                "Vwater_sim_mol_per_min": result["Vl_out_mixed_mol_per_min"],
                "Ug_exp_dimensionless": u_gas_dimensionless,
                "Ug_sim_dimensionless": result["Ug_out"],
                "Ul_exp_dimensionless": u_water_dimensionless,
                "Ul_sim_dimensionless": result["Ul_out"],
                "err_gas_dimensionless": err_gas,
                "err_water_dimensionless": err_water,
                "K": result["K"],
                "Pi": result["Pi"],
            }
        )
    objective = max_err_gas + max_err_water
    return objective, rows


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
                k=fit["k"],
                varphi=fit["varphi"],
                num_refinements=fit["num_refinements"],
                k_yy_scale=fit["k_yy_scale"],
                pi_scale=fit["pi_scale"],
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
                {
                    "Pw (psig)": p_w,
                    "Vg out mixed": np.nan,
                    "Vl out mixed": np.nan,
                }
            )
    return pd.DataFrame(rows)


def main():
    corey_fit = json.loads((SIM_DIR / "fit-legacy-1d.json").read_text())
    vgm_fit = json.loads((SIM_DIR / "fit-legacy-1d-vgm.json").read_text())

    p_fin, averaged = load_experiment_averages()

    print("Evaluating Corey optimum on the 3 experiments")
    corey_obj, corey_rows = evaluate_objective(
        p_fin=p_fin, averaged=averaged, fit=corey_fit, gas_mobility="corey"
    )
    print(f"  Corey objective (eq. 60) at optimum: {corey_obj:.6e}")

    print("Evaluating VGM optimum on the 3 experiments")
    vgm_obj, vgm_rows = evaluate_objective(
        p_fin=p_fin, averaged=averaged, fit=vgm_fit, gas_mobility="vgm"
    )
    print(f"  VGM objective (eq. 60) at optimum: {vgm_obj:.6e}")

    # Write side-by-side per-experiment CSV.
    combined_rows = []
    for c_row, v_row in zip(corey_rows, vgm_rows):
        combined_rows.append(
            {
                "experiment_index": c_row["experiment_index"],
                "Pw_psig_avg": c_row["Pw_psig_avg"],
                "Vgas_exp_mol_per_s": c_row["Vgas_exp_mol_per_s"],
                "Vgas_sim_corey_mol_per_s": c_row["Vgas_sim_mol_per_s"],
                "Vgas_sim_vgm_mol_per_s": v_row["Vgas_sim_mol_per_s"],
                "Vwater_exp_mol_per_min": c_row["Vwater_exp_mol_per_min"],
                "Vwater_sim_corey_mol_per_min": c_row["Vwater_sim_mol_per_min"],
                "Vwater_sim_vgm_mol_per_min": v_row["Vwater_sim_mol_per_min"],
                "err_gas_corey": c_row["err_gas_dimensionless"],
                "err_gas_vgm": v_row["err_gas_dimensionless"],
                "err_water_corey": c_row["err_water_dimensionless"],
                "err_water_vgm": v_row["err_water_dimensionless"],
            }
        )
    pd.DataFrame(combined_rows).to_csv(
        SIM_DIR / "compare-corey-vs-vgm-experiments.csv", index=False
    )

    objective_payload = {
        "corey": {
            "k_yy_scale": corey_fit["k_yy_scale"],
            "pi_scale": corey_fit["pi_scale"],
            "objective_recomputed": corey_obj,
            "objective_from_fit_json": corey_fit["objective"],
        },
        "vgm": {
            "k_yy_scale": vgm_fit["k_yy_scale"],
            "pi_scale": vgm_fit["pi_scale"],
            "objective_recomputed": vgm_obj,
            "objective_from_fit_json": vgm_fit["objective"],
        },
    }
    (SIM_DIR / "compare-corey-vs-vgm-objective.json").write_text(
        json.dumps(objective_payload, indent=2) + "\n"
    )

    # Smooth pressure sweeps for the overlay figure.
    print("Running 10-point smooth pressure sweep at Corey optimum")
    corey_smooth = smooth_sweep(p_fin=p_fin, fit=corey_fit, gas_mobility="corey")
    corey_smooth.to_csv(SIM_DIR / "results-corey-smooth.csv", index=False)
    print("Running 10-point smooth pressure sweep at VGM optimum")
    vgm_smooth = smooth_sweep(p_fin=p_fin, fit=vgm_fit, gas_mobility="vgm")
    vgm_smooth.to_csv(SIM_DIR / "results-vgm-smooth.csv", index=False)

    # Overlay figure with same structure as compare_legacy_1d.py.
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02
    dps = df_exp["Pw (psig)"]

    fig, ax = plt.subplots(nrows=2, figsize=(5.0, 5.0), sharex=True)
    ax[0].plot(dps, u_gas * 60.0, "o", label="Experiment", mfc="None", color="black")
    ax[1].plot(dps, u_water, "o", label="Experiment", mfc="None", color="black")
    ax[0].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="Simulation (Corey)",
        mfc="None",
        color="tab:blue",
    )
    ax[1].plot(
        corey_smooth["Pw (psig)"],
        corey_smooth["Vl out mixed"],
        "--d",
        label="Simulation (Corey)",
        mfc="None",
        color="tab:blue",
    )
    ax[0].plot(
        vgm_smooth["Pw (psig)"],
        vgm_smooth["Vg out mixed"] * 60.0,
        "--d",
        label="Simulation (VGM)",
        mfc="None",
        color="tab:red",
    )
    ax[1].plot(
        vgm_smooth["Pw (psig)"],
        vgm_smooth["Vl out mixed"],
        "--d",
        label="Simulation (VGM)",
        mfc="None",
        color="tab:red",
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
    figure_path = FIGURE_DIR / "figure10-corey-vs-vgm.png"
    fig.savefig(figure_path, transparent=True, dpi=150)
    plt.close(fig)
    print(f"Wrote {figure_path}")


if __name__ == "__main__":
    main()
