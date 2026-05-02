"""Evaluate parameter-identification objectives at given optima.

Reads one or more fit JSONs (Corey, narrow-bounds VGM, wide-bounds VGM, etc.)
and recomputes the objective at each fit's (k_yy_scale, pi_scale) under
max-/sum-/RMS-norms applied to the manuscript eq. 60 residuals, plus the
dimensional relative-error objective. The gas term weight is 10 in all
columns.

Output: ``compare-three-norms.json`` and ``compare-three-norms.csv``.
"""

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
from flowcell.units import psig_to_Pa


SIM_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4
GAS_WEIGHT = 10.0  # Manuscript eq. 60.
RELATIVE_DENOMINATOR_FLOOR = 1.0e-30


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def validate_relative_denominators(gas_flows: np.ndarray, water_flows: np.ndarray) -> dict[str, float]:
    gas_min = float(np.min(np.abs(gas_flows)))
    water_min = float(np.min(np.abs(water_flows)))
    if gas_min <= RELATIVE_DENOMINATOR_FLOOR or water_min <= RELATIVE_DENOMINATOR_FLOOR:
        raise ValueError(
            "Relative objective is undefined for zero or near-zero experimental "
            f"flows: min(|Q_g|)={gas_min:.6e}, min(|Q_L|)={water_min:.6e}, "
            f"floor={RELATIVE_DENOMINATOR_FLOOR:.6e}"
        )
    return {"min_abs_gas_flow": gas_min, "min_abs_water_flow": water_min}


def relative_residual(experimental_flow: float, modeled_flow: float) -> float:
    denominator = abs(float(experimental_flow))
    if denominator <= RELATIVE_DENOMINATOR_FLOOR:
        raise ValueError(
            "Relative objective is undefined for a zero or near-zero experimental "
            f"flow: |Q_exp|={denominator:.6e}, floor={RELATIVE_DENOMINATOR_FLOOR:.6e}"
        )
    return float(abs(float(experimental_flow) - float(modeled_flow)) / denominator)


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
    gas_averages = np.asarray([entry["Vgas_mol_per_s"] for entry in averaged], dtype=float)
    water_averages = np.asarray([entry["Vwater_mol_per_min"] for entry in averaged], dtype=float)
    denominator_report = validate_relative_denominators(gas_averages, water_averages)
    return p_fin, averaged, denominator_report


def per_experiment_residuals(*, p_fin, averaged, fit, gas_mobility):
    err_gas, err_water = [], []
    rel_err_gas, rel_err_water = [], []
    for entry in averaged:
        params = Parameters(p_f__psig=p_fin, p_w__psig=float(entry["Pw_psig_avg"]))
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
                gas_mobility=gas_mobility,
                **params.make_kwargs(),
            )
            solver.assemble()
            _, _, ug, _, _, ul, _ = solver.solve_iteratively()
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        u_g_dim = entry["Vgas_mol_per_s"] / characteristic_flux
        u_l_dim = entry["Vwater_mol_per_min"] / characteristic_flux
        err_gas.append(abs(u_g_dim - solver.Ug_out))
        err_water.append(abs(u_l_dim - solver.Ul_out))
        rel_err_gas.append(
            relative_residual(
                float(entry["Vgas_mol_per_s"]),
                solver.Ug_out * characteristic_flux,
            )
        )
        rel_err_water.append(
            relative_residual(
                float(entry["Vwater_mol_per_min"]),
                solver.Ul_out * characteristic_flux,
            )
        )
    return (
        np.asarray(err_gas, dtype=float),
        np.asarray(err_water, dtype=float),
        np.asarray(rel_err_gas, dtype=float),
        np.asarray(rel_err_water, dtype=float),
    )


def aggregate(arr: np.ndarray, norm: str) -> float:
    if norm == "max":
        return float(np.max(np.abs(arr)))
    if norm == "sum":
        return float(np.sum(np.abs(arr)))
    if norm == "rms":
        return float(np.sqrt(np.mean(arr * arr)))
    raise ValueError(f"Unknown norm: {norm}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fit",
        action="append",
        nargs=3,
        metavar=("LABEL", "GAS_MOBILITY", "PATH"),
        required=True,
        help="Repeat: --fit LABEL {corey|vgm} path/to/fit.json",
    )
    parser.add_argument(
        "--out-json",
        default=str(SIM_DIR / "compare-three-norms.json"),
    )
    parser.add_argument(
        "--out-csv",
        default=str(SIM_DIR / "compare-three-norms.csv"),
    )
    args = parser.parse_args()

    p_fin, averaged, denominator_report = load_experiment_averages()
    print(
        "Relative-objective experimental denominator minima: "
        f"min(|Q_g|)={denominator_report['min_abs_gas_flow']:.6e}, "
        f"min(|Q_L|)={denominator_report['min_abs_water_flow']:.6e}"
    )
    norms = ("max", "sum", "rms")
    rows = []
    payload = {
        "gas_weight": GAS_WEIGHT,
        "relative_denominator_report": denominator_report,
        "fits": {},
    }
    for label, gas_mobility, path in args.fit:
        fit = json.loads(Path(path).read_text())
        print(f"Evaluating '{label}' ({gas_mobility}) from {path}")
        err_gas, err_water, rel_err_gas, rel_err_water = per_experiment_residuals(
            p_fin=p_fin, averaged=averaged, fit=fit, gas_mobility=gas_mobility
        )
        per_norm = {}
        for norm in norms:
            gas_term = aggregate(err_gas, norm)
            water_term = aggregate(err_water, norm)
            obj = water_term + GAS_WEIGHT * gas_term
            per_norm[norm] = {
                "gas_term": gas_term,
                "water_term": water_term,
                "objective": obj,
            }
            rows.append(
                {
                    "label": label,
                    "gas_mobility": gas_mobility,
                    "norm": norm,
                    "objective_formulation": "eq60",
                    "gas_term": gas_term,
                    "water_term": water_term,
                    "gas_weight": GAS_WEIGHT,
                    "objective": obj,
                    "k_yy_scale": float(fit["k_yy_scale"]),
                    "pi_scale": float(fit["pi_scale"]),
                }
            )
        gas_term = aggregate(rel_err_gas, "max")
        water_term = aggregate(rel_err_water, "max")
        obj = water_term + GAS_WEIGHT * gas_term
        per_norm["relative"] = {
            "gas_term": gas_term,
            "water_term": water_term,
            "objective": obj,
        }
        rows.append(
            {
                "label": label,
                "gas_mobility": gas_mobility,
                "norm": "relative",
                "objective_formulation": "relative",
                "gas_term": gas_term,
                "water_term": water_term,
                "gas_weight": GAS_WEIGHT,
                "objective": obj,
                "k_yy_scale": float(fit["k_yy_scale"]),
                "pi_scale": float(fit["pi_scale"]),
            }
        )
        payload["fits"][label] = {
            "path": path,
            "gas_mobility": gas_mobility,
            "k_yy_scale": float(fit["k_yy_scale"]),
            "pi_scale": float(fit["pi_scale"]),
            "err_gas_per_experiment": err_gas.tolist(),
            "err_water_per_experiment": err_water.tolist(),
            "relative_err_gas_per_experiment": rel_err_gas.tolist(),
            "relative_err_water_per_experiment": rel_err_water.tolist(),
            "by_norm": per_norm,
        }
    Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_csv}")


if __name__ == "__main__":
    main()
