"""Evaluate the relative-w10 objective surface for legacy 1D flow-cell fits."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import csv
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
FIG_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_OUTLET_REGULARIZATION = 1.0e-4
GAS_WEIGHT = 10.0
RELATIVE_DENOMINATOR_FLOOR = 1.0e-30


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def relative_residual(experimental_flow: float, modeled_flow: float) -> float:
    denominator = abs(float(experimental_flow))
    if denominator <= RELATIVE_DENOMINATOR_FLOOR:
        raise ValueError(
            "Relative objective is undefined for a zero or near-zero experimental "
            f"flow: |Q_exp|={denominator:.6e}, floor={RELATIVE_DENOMINATOR_FLOOR:.6e}"
        )
    return float(abs(float(experimental_flow) - float(modeled_flow)) / denominator)


def load_experiment_averages() -> tuple[float, list[dict[str, float]], dict[str, float]]:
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
                "Vgas_exp": float(np.mean(u_gas[index * 3:(index + 1) * 3])),
                "Vwater_exp": float(np.mean(u_water[index * 3:(index + 1) * 3])),
            }
        )
    gas_min = float(min(abs(entry["Vgas_exp"]) for entry in averaged))
    water_min = float(min(abs(entry["Vwater_exp"]) for entry in averaged))
    if gas_min <= RELATIVE_DENOMINATOR_FLOOR or water_min <= RELATIVE_DENOMINATOR_FLOOR:
        raise ValueError(
            "Relative objective is undefined for zero or near-zero experimental "
            f"flows: min(|Q_g|)={gas_min:.6e}, min(|Q_L|)={water_min:.6e}, "
            f"floor={RELATIVE_DENOMINATOR_FLOOR:.6e}"
        )
    return p_fin, averaged, {"min_abs_gas_flow": gas_min, "min_abs_water_flow": water_min}


def solve_point(
    *,
    p_fin: float,
    averaged: list[dict[str, float]],
    gas_mobility: str,
    k_yy_scale: float,
    pi_scale: float,
    k: int,
    varphi: float,
    num_refinements: int,
) -> tuple[dict[str, float | str], list[dict[str, float | int | str]]]:
    per_experiment = []
    gas_errors = []
    water_errors = []
    for entry in averaged:
        params = Parameters(p_f__psig=p_fin, p_w__psig=float(entry["Pw_psig_avg"]))
        params.scale()
        params.K_yy *= float(k_yy_scale)
        pi = params.pi * float(pi_scale)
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
        gas_model = float(solver.Ug_out * characteristic_flux)
        water_model = float(solver.Ul_out * characteristic_flux)
        gas_rel = relative_residual(float(entry["Vgas_exp"]), gas_model)
        water_rel = relative_residual(float(entry["Vwater_exp"]), water_model)
        gas_errors.append(gas_rel)
        water_errors.append(water_rel)
        per_experiment.append(
            {
                "experiment_index": int(entry["experiment_index"]),
                "Pw_psig_avg": float(entry["Pw_psig_avg"]),
                "Vgas_exp": float(entry["Vgas_exp"]),
                "Vgas_model": gas_model,
                "Vgas_relative_error": gas_rel,
                "Vwater_exp": float(entry["Vwater_exp"]),
                "Vwater_model": water_model,
                "Vwater_relative_error": water_rel,
            }
        )
    gas_term = float(np.max(gas_errors))
    water_term = float(np.max(water_errors))
    summary = {
        "gas_mobility": gas_mobility,
        "k_yy_scale": float(k_yy_scale),
        "pi_scale": float(pi_scale),
        "gas_term": gas_term,
        "water_term": water_term,
        "gas_weight": GAS_WEIGHT,
        "objective": float(water_term + GAS_WEIGHT * gas_term),
    }
    return summary, per_experiment


def load_fit(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text())
    return {
        "k_yy_scale": float(payload["k_yy_scale"]),
        "pi_scale": float(payload["pi_scale"]),
        "k": int(payload["k"]),
        "varphi": float(payload["varphi"]),
        "num_refinements": int(payload["num_refinements"]),
    }


def plot_heatmap(
    *,
    grid_rows: list[dict[str, float | str]],
    optima: dict[str, dict[str, float | str]],
    output: Path,
) -> None:
    frame = pd.DataFrame(grid_rows)
    k_values = sorted(frame["k_yy_scale"].unique())
    pi_values = sorted(frame["pi_scale"].unique())
    z = np.empty((len(pi_values), len(k_values)), dtype=float)
    for i, pi_scale in enumerate(pi_values):
        for j, k_yy_scale in enumerate(k_values):
            match = frame[
                (frame["k_yy_scale"] == k_yy_scale)
                & (frame["pi_scale"] == pi_scale)
            ]
            z[i, j] = float(match.iloc[0]["objective"])

    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    mesh = ax.contourf(k_values, pi_values, z, levels=16, cmap="viridis")
    ax.contour(k_values, pi_values, z, levels=8, colors="white", linewidths=0.6, alpha=0.7)
    fig.colorbar(mesh, ax=ax, label="relative-w10 objective")
    markers = {
        "corey-w10": ("o", "white"),
        "vgm-narrow-w1": ("^", "#ffcf33"),
        "vgm-wide-w1": ("s", "#ff6f61"),
    }
    for label, optimum in optima.items():
        marker, color = markers[label]
        ax.scatter(
            float(optimum["k_yy_scale"]),
            float(optimum["pi_scale"]),
            marker=marker,
            s=85,
            edgecolor="black",
            facecolor=color,
            linewidth=0.8,
            label=label,
        )
    ax.set_xlabel("K* (k_yy_scale)")
    ax.set_ylabel("Pi* (pi_scale)")
    ax.set_title("VGM relative-w10 objective surface")
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-suffix", default="-rel-w10-surface")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--varphi", type=float, default=0.1)
    parser.add_argument("--num-refinements", type=int, default=4)
    parser.add_argument(
        "--k-grid",
        type=float,
        nargs="+",
        default=[0.2, 0.35, 0.5, 0.65, 0.8],
        help="K* grid values for the VGM surface map.",
    )
    parser.add_argument(
        "--pi-grid",
        type=float,
        nargs="+",
        default=[0.7, 0.9, 1.1, 1.3, 1.5],
        help="Pi* grid values for the VGM surface map.",
    )
    args = parser.parse_args()

    p_fin, averaged, denominator_report = load_experiment_averages()
    print(
        "Relative-objective experimental denominator minima: "
        f"min(|Q_g|)={denominator_report['min_abs_gas_flow']:.6e}, "
        f"min(|Q_L|)={denominator_report['min_abs_water_flow']:.6e}"
    )

    fit_specs = {
        "corey-w10": ("corey", SIM_DIR / "fit-legacy-1d-w10.json"),
        "vgm-narrow-w1": ("vgm", SIM_DIR / "fit-legacy-1d-vgm.json"),
        "vgm-wide-w1": ("vgm", SIM_DIR / "fit-legacy-1d-vgm-widebounds.json"),
    }
    point_rows = []
    experiment_rows = []
    existing_optima = {}
    for label, (gas_mobility, path) in fit_specs.items():
        fit = load_fit(path)
        print(f"Evaluating existing optimum {label}: {fit}")
        summary, per_experiment = solve_point(
            p_fin=p_fin,
            averaged=averaged,
            gas_mobility=gas_mobility,
            k_yy_scale=fit["k_yy_scale"],
            pi_scale=fit["pi_scale"],
            k=int(fit["k"]),
            varphi=float(fit["varphi"]),
            num_refinements=int(fit["num_refinements"]),
        )
        summary.update({"label": label, "point_kind": "existing_optimum"})
        point_rows.append(summary)
        existing_optima[label] = summary
        for row in per_experiment:
            row.update({"label": label, "point_kind": "existing_optimum"})
            experiment_rows.append(row)
        print(
            f"  objective={summary['objective']:.6g}, "
            f"gas_term={summary['gas_term']:.6g}, water_term={summary['water_term']:.6g}"
        )

    k_grid = [float(value) for value in args.k_grid]
    pi_grid = [float(value) for value in args.pi_grid]
    grid_rows = []
    for k_yy_scale in k_grid:
        for pi_scale in pi_grid:
            label = f"vgm-grid-K{k_yy_scale:g}-Pi{pi_scale:g}"
            print(f"Evaluating {label}")
            summary, per_experiment = solve_point(
                p_fin=p_fin,
                averaged=averaged,
                gas_mobility="vgm",
                k_yy_scale=k_yy_scale,
                pi_scale=pi_scale,
                k=args.k,
                varphi=args.varphi,
                num_refinements=args.num_refinements,
            )
            summary.update({"label": label, "point_kind": "vgm_grid"})
            point_rows.append(summary)
            grid_rows.append(summary)
            for row in per_experiment:
                row.update({"label": label, "point_kind": "vgm_grid"})
                experiment_rows.append(row)
            print(
                f"  objective={summary['objective']:.6g}, "
                f"gas_term={summary['gas_term']:.6g}, water_term={summary['water_term']:.6g}"
            )

    point_csv = SIM_DIR / f"relative-objective-points{args.output_suffix}.csv"
    surface_csv = SIM_DIR / f"relative-objective-surface{args.output_suffix}.csv"
    experiment_csv = SIM_DIR / f"relative-objective-experiments{args.output_suffix}.csv"
    json_path = SIM_DIR / f"relative-objective-surface{args.output_suffix}.json"
    heatmap = FIG_DIR / f"relative-objective-surface{args.output_suffix}.png"

    with point_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(point_rows[0]))
        writer.writeheader()
        writer.writerows(point_rows)
    with surface_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grid_rows[0]))
        writer.writeheader()
        writer.writerows(grid_rows)
    with experiment_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(experiment_rows[0]))
        writer.writeheader()
        writer.writerows(experiment_rows)
    payload = {
        "gas_weight": GAS_WEIGHT,
        "relative_denominator_report": denominator_report,
        "k_grid": k_grid,
        "pi_grid": pi_grid,
        "existing_optima": existing_optima,
        "vgm_grid": grid_rows,
        "point_csv": str(point_csv),
        "surface_csv": str(surface_csv),
        "experiment_csv": str(experiment_csv),
        "heatmap": str(heatmap),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    plot_heatmap(grid_rows=grid_rows, optima=existing_optima, output=heatmap)

    print(f"Wrote {point_csv}")
    print(f"Wrote {surface_csv}")
    print(f"Wrote {experiment_csv}")
    print(f"Wrote {json_path}")
    print(f"Wrote {heatmap}")


if __name__ == "__main__":
    main()
