"""Per-experiment dimensional outlet flows for the wide-bounds VGM optimum.

Mirrors ``compare-corey-vs-vgm-experiments.csv`` but for the new
``fit-legacy-1d-vgm-widebounds.json`` so the report can show
side-by-side dimensional gas/liquid flow rates at each averaged
operating point.
"""

from __future__ import annotations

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
from flowcell.units import psig_to_Pa


SIM_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def main():
    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = (df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas).to_numpy()
    u_water = (df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1.0 / 18.02).to_numpy()
    p_fin = float(df_exp["Pfin (psig)"][0])
    p_ws = df_exp["Pw (psig)"].to_numpy()

    existing = pd.read_csv(SIM_DIR / "compare-corey-vs-vgm-experiments.csv")
    fit = json.loads((SIM_DIR / "fit-legacy-1d-vgm-widebounds.json").read_text())

    rows = []
    for index in range(3):
        Pw_avg = float(np.mean(p_ws[index * 3 : (index + 1) * 3]))
        Vg_exp = float(np.mean(u_gas[index * 3 : (index + 1) * 3]))
        Vl_exp = float(np.mean(u_water[index * 3 : (index + 1) * 3]))

        params = Parameters(p_f__psig=p_fin, p_w__psig=Pw_avg)
        params.scale()
        params.K_yy *= float(fit["k_yy_scale"])
        pi = params.pi * float(fit["pi_scale"])
        characteristic_flux = pi * params.p_f * params.l_x * params.l_y
        with _quiet_solver_output():
            solver = FlowCell(
                k=int(fit["k"]),
                varphi=float(fit["varphi"]),
                structured=False,
                num_refinements=int(fit["num_refinements"]),
                parameter_update="fixed",
                theta_fixed=1.0,
                mu_fixed=0.0,
                nu_fixed=DEFAULT_OUTLET_REGULARIZATION,
                gas_mobility="vgm",
                **params.make_kwargs(),
            )
            solver.assemble()
            _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        Vg_sim = float(solver.Ug_out * characteristic_flux)
        Vl_sim = float(solver.Ul_out * characteristic_flux)
        rows.append(
            {
                "experiment_index": index + 1,
                "Pw_psig_avg": Pw_avg,
                "Vgas_exp_mol_per_s": Vg_exp,
                "Vgas_sim_corey_mol_per_s": float(existing.loc[index, "Vgas_sim_corey_mol_per_s"]),
                "Vgas_sim_vgm_narrow_mol_per_s": float(existing.loc[index, "Vgas_sim_vgm_mol_per_s"]),
                "Vgas_sim_vgm_wide_mol_per_s": Vg_sim,
                "Vwater_exp_mol_per_min": Vl_exp,
                "Vwater_sim_corey_mol_per_min": float(existing.loc[index, "Vwater_sim_corey_mol_per_min"]),
                "Vwater_sim_vgm_narrow_mol_per_min": float(existing.loc[index, "Vwater_sim_vgm_mol_per_min"]),
                "Vwater_sim_vgm_wide_mol_per_min": Vl_sim,
                "err_gas_corey": float(existing.loc[index, "err_gas_corey"]),
                "err_gas_vgm_narrow": float(existing.loc[index, "err_gas_vgm"]),
                "err_gas_vgm_wide": abs(Vg_exp / characteristic_flux - solver.Ug_out),
                "err_water_corey": float(existing.loc[index, "err_water_corey"]),
                "err_water_vgm_narrow": float(existing.loc[index, "err_water_vgm"]),
                "err_water_vgm_wide": abs(Vl_exp / characteristic_flux - solver.Ul_out),
            }
        )
    out = SIM_DIR / "compare-corey-vs-vgm-experiments-widebounds.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
