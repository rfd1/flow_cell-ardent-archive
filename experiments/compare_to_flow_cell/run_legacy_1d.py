"""Drive the active 1D compare-to-measurement sweep."""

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
PROJECT_ROOT = BASE_DIR.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_GAS_MOBILITY,
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
    CONVERGENCE_DEFAULT_RAW_VGM_B,
    CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C,
    CONVERGENCE_GAS_MOBILITIES,
    fit_filename,
    normalize_gas_mobility,
    results_filename,
)
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")
DEFAULT_K_YY_SCALE = 0.76262665
DEFAULT_PI_SCALE = 0.76627054


@contextmanager
def _quiet_solver_output():
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink), redirect_stderr(sink):
            yield


def characteristic_flux_scale(params: Parameters, pi: float) -> float:
    pressure_reference = getattr(params, "p_ref", params.p_f)
    return pi * pressure_reference * params.l_x * params.l_y


def _load_fit_parameters(
    *,
    fit_file: Path,
    use_default_scales: bool,
) -> tuple[float, float, float | None, float | None, float | None, bool]:
    if fit_file.exists():
        payload = json.loads(fit_file.read_text())
        lambda_g_b = payload.get("lambda_g_b")
        raw_vgm_b = payload.get("raw_vgm_b")
        raw_vgm_cap_s_c = payload.get("raw_vgm_cap_s_c")
        return (
            float(payload["k_yy_scale"]),
            float(payload["pi_scale"]),
            None if lambda_g_b is None else float(lambda_g_b),
            None if raw_vgm_b is None else float(raw_vgm_b),
            None if raw_vgm_cap_s_c is None else float(raw_vgm_cap_s_c),
            False,
        )
    if use_default_scales:
        return DEFAULT_K_YY_SCALE, DEFAULT_PI_SCALE, None, None, None, True
    raise FileNotFoundError(
        f"Missing fit file {fit_file}. Run fit_legacy_1d_results.py first, "
        "or pass --use-default-scales to use the preserved historical fallback scales."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DATA_DIR / "sept3_conditions.csv", help="Experimental conditions CSV.")
    parser.add_argument("--num-points", type=int, default=10, help="Number of simulated pressure-drop samples.")
    parser.add_argument("--k", type=int, default=3, help="Polynomial degree.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument("--num-refinements", type=int, default=4, help="Refinement level for the legacy solver.")
    parser.add_argument(
        "--use-default-scales",
        action="store_true",
        help="Use the preserved historical fallback scales when no matching fit JSON is present.",
    )
    parser.add_argument(
        "--gas-mobility",
        choices=CONVERGENCE_GAS_MOBILITIES,
        default=CONVERGENCE_DEFAULT_GAS_MOBILITY,
        help="Gas-mobility model used for the simulated outlet flow rates.",
    )
    parser.add_argument(
        "--lambda-g-b",
        type=float,
        default=None,
        help="Override the rational gas-mobility curvature parameter from the fit JSON.",
    )
    parser.add_argument(
        "--raw-vgm-b",
        type=float,
        default=None,
        help="Override the raw VGM nonwetting exponent from the fit JSON.",
    )
    parser.add_argument(
        "--raw-vgm-cap-s-c",
        type=float,
        default=None,
        help="Override the dry-end capped VGM splice saturation from the fit JSON.",
    )
    parser.add_argument(
        "--fit-file",
        type=Path,
        default=None,
        help="Optional override for the fit JSON containing k_yy_scale and pi_scale.",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="Optional override for the simulation results CSV path.",
    )
    args = parser.parse_args()
    gas_mobility = normalize_gas_mobility(args.gas_mobility)

    base_fit_name = fit_filename(
        k=args.k,
        varphi=args.varphi,
        num_refinements=args.num_refinements,
    )
    if gas_mobility == "vgm":
        stem, ext = base_fit_name.rsplit(".", 1)
        base_fit_name = f"{stem}-vgm.{ext}"
    elif gas_mobility == "vgm-tail":
        stem, ext = base_fit_name.rsplit(".", 1)
        base_fit_name = f"{stem}-vgm-tail.{ext}"
    fit_file = args.fit_file if args.fit_file is not None else OUTPUT_DIR / base_fit_name
    print(f"Reading input parameters from {fit_file}")
    (
        k_yy_scale,
        pi_scale,
        fit_lambda_g_b,
        fit_raw_vgm_b,
        fit_raw_vgm_cap_s_c,
        used_default_scales,
    ) = _load_fit_parameters(
        fit_file=fit_file,
        use_default_scales=args.use_default_scales,
    )
    lambda_g_b = (
        float(args.lambda_g_b)
        if args.lambda_g_b is not None
        else (
            CONVERGENCE_DEFAULT_LAMBDA_G_B
            if fit_lambda_g_b is None
            else float(fit_lambda_g_b)
        )
    )
    raw_vgm_b = (
        float(args.raw_vgm_b)
        if args.raw_vgm_b is not None
        else (
            CONVERGENCE_DEFAULT_RAW_VGM_B
            if fit_raw_vgm_b is None
            else float(fit_raw_vgm_b)
        )
    )
    raw_vgm_cap_s_c = (
        float(args.raw_vgm_cap_s_c)
        if args.raw_vgm_cap_s_c is not None
        else (
            CONVERGENCE_DEFAULT_RAW_VGM_CAP_S_C
            if fit_raw_vgm_cap_s_c is None
            else float(fit_raw_vgm_cap_s_c)
        )
    )
    if args.results_file is not None:
        results_file = args.results_file
    else:
        base_results_name = results_filename(
            k=args.k,
            varphi=args.varphi,
            num_refinements=args.num_refinements,
            num_points=args.num_points,
            conditions_file=args.file,
            used_default_scales=used_default_scales,
        )
        if gas_mobility == "vgm":
            stem, ext = base_results_name.rsplit(".", 1)
            base_results_name = f"{stem}-vgm.{ext}"
        elif gas_mobility == "vgm-tail":
            stem, ext = base_results_name.rsplit(".", 1)
            base_results_name = f"{stem}-vgm-tail.{ext}"
        elif gas_mobility == "capped-raw-vgm":
            stem, ext = base_results_name.rsplit(".", 1)
            b_token = f"{raw_vgm_b:g}".replace(".", "p").replace("-", "m")
            sc_token = f"{raw_vgm_cap_s_c:g}".replace(".", "p").replace("-", "m")
            token = f"capped-vgm-b{b_token}-sc{sc_token}"
            base_results_name = f"{stem}-{token}.{ext}"
        elif not np.isclose(lambda_g_b, CONVERGENCE_DEFAULT_LAMBDA_G_B):
            stem, ext = base_results_name.rsplit(".", 1)
            base_results_name = f"{stem}-lambda-g-b={lambda_g_b:g}.{ext}"
        results_file = OUTPUT_DIR / base_results_name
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
        "s min": np.full((len(p_ws),), np.nan),
        "s max": np.full((len(p_ws),), np.nan),
        "pressure gap min": np.full((len(p_ws),), np.nan),
        "gas weight min": np.full((len(p_ws),), np.nan),
        "water weight min": np.full((len(p_ws),), np.nan),
        "dry N balance defect rel": np.full((len(p_ws),), np.nan),
    }

    for index, p_w in enumerate(p_ws):
        params = Parameters(p_f__psig=p_fin, p_w__psig=float(p_w))
        params.scale()
        params.K_yy *= k_yy_scale
        pi = params.pi * pi_scale
        characteristic_flux = characteristic_flux_scale(params, pi)

        def build_solver(refinements):
            built = FlowCell(
                k=args.k,
                varphi=args.varphi,
                structured=False,
                num_refinements=refinements,
                parameter_update="fixed",
                theta_fixed=1.0,
                mu_fixed=0.0,
                # Shift-free fit path: the mesh-continuation retry below is
                # the only solver-level aid (same Newton path as the mesh
                # study).
                nu_fixed=0.0,
                gas_mobility=gas_mobility,
                lambda_g_b=lambda_g_b,
                raw_vgm_b=raw_vgm_b,
                raw_vgm_cap_s_c=raw_vgm_cap_s_c,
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
                    # Cold Newton on the rho-coupled outlet trace row can
                    # stall on the fine mesh at some conditions; retry from
                    # the converged solution of the same system two
                    # refinement levels coarser (mesh-continuation warm
                    # start). The converged fine-mesh solution is unchanged.
                    used_mesh_continuation = True
                    coarse = build_solver(max(args.num_refinements - 2, 0))
                    coarse_solution = coarse.solve_iteratively()
                    solver = build_solver(args.num_refinements)
                    _, _, ug, _, _, ul, theta = solver.solve_iteratively(
                        initial_guess=coarse_solution
                    )
            if used_mesh_continuation:
                print(
                    "[legacy-1d] mesh-continuation retry used at "
                    f"p_w={float(p_w):.6g} psig",
                    flush=True,
                )
            solver.compute_dimensionless_outlet_velocities(ug, ul)
            solver.compute_s_out(theta)

            data["Vg out"][index] = np.nan
            data["Vl out"][index] = np.nan
            data["s out"][index] = solver.s_out
            data["Vg bot"][index] = np.nan
            data["Vl bot"][index] = np.nan
            data["Vg out mixed"][index] = solver.Ug_out * characteristic_flux
            data["Vl out mixed"][index] = solver.Ul_out * characteristic_flux
            margins = solver.admissibility_diagnostics()
            data["s min"][index] = margins["saturation_min"]
            data["s max"][index] = margins["saturation_max"]
            data["pressure gap min"][index] = margins["pressure_gap_min"]
            data["gas weight min"][index] = margins.get(
                "gas_weight_min_dense", margins["gas_weight_min"]
            )
            data["water weight min"][index] = margins.get(
                "water_weight_min_dense", margins["water_weight_min"]
            )
            data["dry N balance defect rel"][index] = margins.get(
                "dry_nitrogen_balance_defect_relative", np.nan
            )
        except AssertionError:
            print(
                "[legacy-1d] solve FAILED (mesh-continuation retry "
                f"{'exhausted' if used_mesh_continuation else 'not reached'}) "
                f"at p_w={float(p_w):.6g} psig; recording NaN row",
                flush=True,
            )
            data["Vg out"][index] = np.nan
            data["Vl out"][index] = np.nan
            data["s out"][index] = np.nan
            data["Vg out mixed"][index] = np.nan
            data["Vl out mixed"][index] = np.nan

    pd.DataFrame(data).to_csv(results_file, index=False)
    print(f"Wrote {results_file}")


if __name__ == "__main__":
    main()
