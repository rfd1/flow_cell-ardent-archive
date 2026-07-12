"""One-at-a-time sensitivity of the manuscript observables to regularization.

Re-solves the three averaged flow-cell operating conditions at the fitted
calibration point while varying the constitutive regularization parameters
(dry-end cap splice ``s_c``, wet-end junction ``s_ell``, and the junction
curvatures ``M1``/``M2``) one at a time about the manuscript baseline, and
reports the relative change of the dimensional outlet flows Q_G and Q_L.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from petsc4py import PETSc


PETSc.Sys.pushErrorHandler("python")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


DEFAULT_FIT_FILE = (
    SIMULATION_ARTIFACTS_DIR
    / "flow-cell-1d"
    / "compare_to_flow_cell"
    / "fit-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.json"
)
DEFAULT_CONDITIONS_FILE = PROJECT_ROOT / "data" / "compare_to_flow_cell" / "sept3_conditions.csv"
DEFAULT_OUTPUT_DIR = SIMULATION_ARTIFACTS_DIR / "flow-cell-1d"
MANUSCRIPT_RAW_VGM_B = -0.18

PARAMETER_NAMES = ("s_c", "s_ell", "M1", "M2")
BASELINE_CONFIG = (0.15, 0.995, 5000.0, 10000.0)


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def _parse_values(text: str) -> list[float]:
    values = [float(token) for token in text.split(",") if token.strip()]
    if not values:
        raise ValueError(f"No values parsed from {text!r}")
    return values


def _load_fit_scales(fit_file: Path) -> tuple[float, float]:
    payload = json.loads(fit_file.read_text())
    k_yy_scale = payload.get("k_yy_scale", payload.get("final_k_yy_scale"))
    pi_scale = payload.get("pi_scale", payload.get("final_pi_scale"))
    if k_yy_scale is None or pi_scale is None:
        raise KeyError(
            f"{fit_file} is missing k_yy_scale/pi_scale "
            "(and the final_k_yy_scale/final_pi_scale fallbacks)"
        )
    return float(k_yy_scale), float(pi_scale)


def _load_averaged_conditions(conditions_file: Path) -> tuple[float, list[float]]:
    """Build the three averaged operating conditions used by the fit.

    Prefers ``run_relative_bounded_refit._load_experiment_averages`` (which
    averages the replicate triples of ``sept3.csv``); otherwise replicates the
    same triple-averaging on the conditions CSV, treating a deduplicated
    conditions file (one row per condition) as already averaged.
    """
    try:
        if str(EXPERIMENTS_DIR) not in sys.path:
            sys.path.insert(0, str(EXPERIMENTS_DIR))
        from run_relative_bounded_refit import _load_experiment_averages

        p_fin, averaged, _ = _load_experiment_averages()
        return float(p_fin), [float(entry["Pw_psig_avg"]) for entry in averaged]
    except Exception as error:  # pragma: no cover - fallback path
        print(f"Falling back to {conditions_file} for the averaged conditions ({error})")
        df = pd.read_csv(conditions_file)
        p_fin = float(df["Pfin (psig)"][0])
        p_ws = df["Pw (psig)"].to_numpy()
        if len(p_ws) >= 9:
            averaged = [float(np.mean(p_ws[index * 3:(index + 1) * 3])) for index in range(3)]
        else:
            averaged = [float(value) for value in p_ws[:3]]
        return p_fin, averaged


def _config_id(config: tuple[float, ...]) -> str:
    if config == BASELINE_CONFIG:
        return "baseline"
    parts = [
        f"{name}={value:g}"
        for name, value, base in zip(PARAMETER_NAMES, config, BASELINE_CONFIG)
        if value != base
    ]
    return ",".join(parts)


def _build_configs(
    mode: str,
    s_c_values: list[float],
    s_ell_values: list[float],
    m1_values: list[float],
    m2_values: list[float],
) -> list[tuple[float, ...]]:
    value_lists = (s_c_values, s_ell_values, m1_values, m2_values)
    configs: list[tuple[float, ...]] = [BASELINE_CONFIG]

    def _add(config: tuple[float, ...]) -> None:
        if config not in configs:
            configs.append(config)

    if mode == "full":
        for config in product(*value_lists):
            _add(tuple(float(value) for value in config))
        return configs
    for axis, values in enumerate(value_lists):
        for value in values:
            if value == BASELINE_CONFIG[axis]:
                continue
            variant = list(BASELINE_CONFIG)
            variant[axis] = float(value)
            _add(tuple(variant))
    if mode == "corner":
        # Worst-direction corner: the sharpest (least-regularized) admissible
        # value on every axis at once -- smallest cap splice s_c, wet-end
        # junction s_ell closest to saturation, largest curvatures M1/M2.
        _add((min(s_c_values), max(s_ell_values), max(m1_values), max(m2_values)))
    return configs


def _solve_condition(
    *,
    p_fin: float,
    p_w: float,
    config: tuple[float, ...],
    args: argparse.Namespace,
    k_yy_scale: float,
    pi_scale: float,
) -> dict[str, object]:
    s_c, s_ell, m1, m2 = config
    params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
    params.scale()
    params.K_yy *= k_yy_scale
    pi = params.pi * pi_scale
    characteristic_flux = pi * params.p_ref * params.l_x * params.l_y

    row: dict[str, object] = {
        "Q_G": np.nan,
        "Q_L": np.nan,
        "s_out": np.nan,
        "saturation_min": np.nan,
        "saturation_max": np.nan,
        "pressure_gap_min": np.nan,
        "gas_weight_min": np.nan,
        "water_weight_min": np.nan,
        "newton_iterations": 0,
        "converged": False,
    }
    def build_solver(refinements: int) -> FlowCell:
        built = FlowCell(
            k=args.k,
            varphi=args.varphi,
            structured=False,
            num_refinements=refinements,
            parameter_update="fixed",
            theta_fixed=1.0,
            mu_fixed=0.0,
            # Shift-free fit path: the mesh-continuation retry below is the
            # only solver-level aid (same Newton path as the mesh study).
            nu_fixed=0.0,
            gas_mobility="capped-raw-vgm",
            raw_vgm_b=MANUSCRIPT_RAW_VGM_B,
            raw_vgm_cap_s_c=s_c,
            vgm_sc=s_ell,
            vgm_m1=m1,
            vgm_m2=m2,
            **params.make_kwargs(),
        )
        built.assemble()
        return built

    used_mesh_continuation = False
    try:
        with _quiet_solver_output():
            solver = build_solver(args.num_refinements)
            try:
                _, _, ug, _, _, ul, theta = solver.solve_iteratively()
            except AssertionError:
                # Cold Newton on the rho-coupled outlet trace row can stall
                # on the fine mesh at some conditions; retry from the
                # converged solution of the same system two refinement
                # levels coarser (mesh-continuation warm start). The
                # converged fine-mesh solution is unchanged.
                used_mesh_continuation = True
                coarse = build_solver(max(args.num_refinements - 2, 0))
                coarse_solution = coarse.solve_iteratively()
                solver = build_solver(args.num_refinements)
                _, _, ug, _, _, ul, theta = solver.solve_iteratively(
                    initial_guess=coarse_solution
                )
        if used_mesh_continuation:
            print(
                f"[sensitivity] mesh-continuation retry used at "
                f"s_c={s_c}, s_ell={s_ell}, M1={m1}, M2={m2}, "
                f"p_w={float(p_w):.6g} psig",
                flush=True,
            )
        solver.compute_dimensionless_outlet_velocities(ug, ul)
        solver.compute_s_out(theta)
        margins = solver.admissibility_diagnostics()
        row["Q_G"] = solver.Ug_out * characteristic_flux
        row["Q_L"] = solver.Ul_out * characteristic_flux
        row["s_out"] = solver.s_out
        row["saturation_min"] = margins["saturation_min"]
        row["saturation_max"] = margins["saturation_max"]
        row["pressure_gap_min"] = margins["pressure_gap_min"]
        row["gas_weight_min"] = margins.get("gas_weight_min_dense", margins["gas_weight_min"])
        row["water_weight_min"] = margins.get("water_weight_min_dense", margins["water_weight_min"])
        row["newton_iterations"] = int(len(solver.iteration_history))
        row["converged"] = True
    except AssertionError:
        print(
            f"[sensitivity] solve FAILED (mesh-continuation retry "
            f"{'exhausted' if used_mesh_continuation else 'not reached'}) at "
            f"s_c={s_c}, s_ell={s_ell}, M1={m1}, M2={m2}, "
            f"p_w={float(p_w):.6g} psig; recording non-converged row",
            flush=True,
        )
    except (ValueError, RuntimeError) as error:
        # A construction failure (e.g. the inverse-spline monotonicity
        # certificate rejecting an inadmissible regularization combination)
        # is itself a finding: record the config as non-convergent.
        row["failure_reason"] = f"{type(error).__name__}: {error}"
        print(
            f"[sensitivity] config rejected at construction: "
            f"s_c={s_c}, s_ell={s_ell}, M1={m1}, M2={m2}: {error}",
            flush=True,
        )
    return row


def _relative_change(value: float, baseline: float) -> float:
    if not np.isfinite(value) or not np.isfinite(baseline) or baseline == 0.0:
        return np.nan
    return (value - baseline) / baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-file", type=Path, default=DEFAULT_FIT_FILE, help="Fit JSON with k_yy_scale and pi_scale.")
    parser.add_argument("--conditions-file", type=Path, default=DEFAULT_CONDITIONS_FILE, help="Experimental conditions CSV.")
    parser.add_argument("--k", type=int, default=3, help="Polynomial degree.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--num-refinements", type=int, default=4, help="Refinement level for the solves.")
    parser.add_argument("--mode", choices=("oat", "corner", "full"), default="oat", help="Sensitivity design.")
    parser.add_argument("--s-c-values", type=str, default="0.10,0.15,0.20", help="Comma-separated cap splice saturations.")
    parser.add_argument("--s-ell-values", type=str, default="0.99,0.995,0.999", help="Comma-separated wet-end junctions.")
    parser.add_argument("--m1-values", type=str, default="2500,5000,10000", help="Comma-separated M1 curvatures.")
    parser.add_argument("--m2-values", type=str, default="5000,10000,20000", help="Comma-separated M2 curvatures.")
    parser.add_argument("--label", type=str, default="capped-vgm-bm0p18-sc0p15-w10", help="Output filename label.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for the CSVs.")
    args = parser.parse_args()

    k_yy_scale, pi_scale = _load_fit_scales(args.fit_file)
    print(f"Fitted scales from {args.fit_file}: k_yy_scale={k_yy_scale:.8f}, pi_scale={pi_scale:.8f}")
    p_fin, p_ws = _load_averaged_conditions(args.conditions_file)
    print(f"Averaged conditions: p_fin={p_fin:g} psig, p_w={', '.join(f'{p:g}' for p in p_ws)} psig")

    configs = _build_configs(
        args.mode,
        _parse_values(args.s_c_values),
        _parse_values(args.s_ell_values),
        _parse_values(args.m1_values),
        _parse_values(args.m2_values),
    )
    print(f"Mode {args.mode}: {len(configs)} configurations x {len(p_ws)} conditions")

    rows: list[dict[str, object]] = []
    for config in configs:
        config_id = _config_id(config)
        for condition_index, p_w in enumerate(p_ws, start=1):
            print(f"Solving config {config_id} at condition {condition_index} (p_w={p_w:g} psig)")
            solved = _solve_condition(
                p_fin=p_fin,
                p_w=p_w,
                config=config,
                args=args,
                k_yy_scale=k_yy_scale,
                pi_scale=pi_scale,
            )
            rows.append(
                {
                    "config_id": config_id,
                    "is_baseline": config == BASELINE_CONFIG,
                    "s_c": config[0],
                    "s_ell": config[1],
                    "M1": config[2],
                    "M2": config[3],
                    "condition_index": condition_index,
                    "p_f_psig": p_fin,
                    "p_w_psig": float(p_w),
                    **solved,
                }
            )

    baseline_flows = {
        row["condition_index"]: (row["Q_G"], row["Q_L"])
        for row in rows
        if row["is_baseline"]
    }
    for row in rows:
        base_q_g, base_q_l = baseline_flows[row["condition_index"]]
        row["rel_dQG"] = _relative_change(float(row["Q_G"]), float(base_q_g))
        row["rel_dQL"] = _relative_change(float(row["Q_L"]), float(base_q_l))

    detail_columns = [
        "config_id", "is_baseline", "s_c", "s_ell", "M1", "M2",
        "condition_index", "p_f_psig", "p_w_psig", "Q_G", "Q_L", "s_out",
        "rel_dQG", "rel_dQL", "saturation_min", "saturation_max",
        "pressure_gap_min", "gas_weight_min", "water_weight_min",
        "newton_iterations", "converged",
    ]
    output_dir = ensure_dir(args.output_dir)
    detail_file = output_dir / f"regularization-sensitivity-{args.label}.csv"
    pd.DataFrame(rows)[detail_columns].to_csv(detail_file, index=False)
    print(f"Wrote {detail_file}")

    summary_rows = []
    for config in configs:
        config_id = _config_id(config)
        config_rows = [row for row in rows if row["config_id"] == config_id]
        rel_gas = np.asarray([row["rel_dQG"] for row in config_rows], dtype=float)
        rel_water = np.asarray([row["rel_dQL"] for row in config_rows], dtype=float)
        combined = np.fmax(np.abs(rel_gas), np.abs(rel_water))
        worst = int(config_rows[int(np.nanargmax(combined))]["condition_index"]) if np.any(
            np.isfinite(combined)
        ) else -1
        summary_rows.append(
            {
                "config_id": config_id,
                "s_c": config[0],
                "s_ell": config[1],
                "M1": config[2],
                "M2": config[3],
                "max_abs_rel_dQG": float(np.nanmax(np.abs(rel_gas))) if np.any(np.isfinite(rel_gas)) else np.nan,
                "max_abs_rel_dQL": float(np.nanmax(np.abs(rel_water))) if np.any(np.isfinite(rel_water)) else np.nan,
                "worst_condition_index": worst,
                "all_converged": all(bool(row["converged"]) for row in config_rows),
            }
        )
    summary_file = output_dir / f"regularization-sensitivity-summary-{args.label}.csv"
    pd.DataFrame(summary_rows).to_csv(summary_file, index=False)
    print(f"Wrote {summary_file}")

    print("\nRegularization sensitivity summary (relative to baseline flows):")
    for entry in summary_rows:
        print(
            f"  {entry['config_id']:<40s} "
            f"max|dQ_G|/Q_G={entry['max_abs_rel_dQG']:.3e}  "
            f"max|dQ_L|/Q_L={entry['max_abs_rel_dQL']:.3e}  "
            f"worst condition={entry['worst_condition_index']}  "
            f"all converged={entry['all_converged']}"
        )


if __name__ == "__main__":
    main()
