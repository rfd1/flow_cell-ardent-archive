"""Run the focused rational gas-mobility b-sweep for the 1D manuscript reset."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    CONVERGENCE_DEFAULT_FORMULATION,
    CONVERGENCE_DEFAULT_GAS_MOBILITY,
)


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
FIELDS = ("P", "Pi", "Vp", "Vpi", "Ug", "dUg", "Ul", "dUl", "E_Ugbot")
KEY_FIELDS = ("P", "Pi", "Ug", "Ul", "E_Ugbot")


def _load_convergence_module():
    path = BASE_DIR / "run_flow_cell_1d_convergence.py"
    spec = importlib.util.spec_from_file_location("rational_b_sweep_convergence", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parse_float_list(text: str) -> tuple[float, ...]:
    values = tuple(float(value.strip()) for value in text.split(",") if value.strip())
    if not values:
        raise ValueError("expected at least one float")
    return values


def _rate(refinement: np.ndarray, values: np.ndarray) -> float:
    positive = np.isfinite(values) & (np.abs(values) > 0.0)
    if np.count_nonzero(positive) < 2:
        return np.nan
    slope, _intercept = np.polyfit(refinement[positive], np.log2(np.abs(values[positive])), 1)
    return float(-slope)


def _rational_mobility(lambda_g_b: float, saturation: np.ndarray) -> np.ndarray:
    one_minus_s = 1.0 - saturation
    return (1.0 + lambda_g_b) * one_minus_s / (1.0 + lambda_g_b * one_minus_s)


def _mobility_shape(lambda_g_b: float) -> dict[str, bool | float]:
    saturation = np.linspace(0.0, 1.0, 2001)
    mobility = _rational_mobility(lambda_g_b, saturation)
    return {
        "mobility_min": float(np.min(mobility)),
        "mobility_max": float(np.max(mobility)),
        "mobility_nonnegative": bool(np.min(mobility) >= -1.0e-14),
        "mobility_monotone": bool(np.all(np.diff(mobility) <= 1.0e-14)),
    }


def _summarize(lambda_g_b: float, csv_path: Path) -> dict[str, float | bool | str]:
    df = pd.read_csv(csv_path)
    refinement = df["refinement"].to_numpy(dtype=float)
    summary: dict[str, float | bool | str] = {"lambda_g_b": float(lambda_g_b), "csv": str(csv_path)}
    summary.update(_mobility_shape(lambda_g_b))
    key_rates = []
    for field in FIELDS:
        rate = _rate(refinement, df[field].to_numpy(dtype=float))
        summary[f"rate_{field}"] = rate
        if field in KEY_FIELDS and np.isfinite(rate):
            key_rates.append(rate)
    summary["key_rate_min"] = float(np.min(key_rates)) if key_rates else np.nan
    summary["ug_out_min"] = float(df["ug_out"].min())
    summary["ug_out_max"] = float(df["ug_out"].max())
    summary["ul_out_min"] = float(df["ul_out"].min())
    summary["ul_out_max"] = float(df["ul_out"].max())
    summary["s_out_min"] = float(df["s_out"].min())
    summary["s_out_max"] = float(df["s_out"].max())
    summary["s_min"] = float(df["s_min"].min())
    summary["s_max"] = float(df["s_max"].max())
    summary["s_trace_min"] = float(df["s_trace"].min())
    summary["s_trace_max"] = float(df["s_trace"].max())
    saturation_ok = summary["s_min"] >= -1.0e-10 and summary["s_max"] <= 1.0 + 1.0e-10
    outlet_ok = summary["ug_out_min"]*summary["ug_out_max"] > 0.0 and summary["ul_out_min"]*summary["ul_out_max"] > 0.0
    summary["gate_pass"] = bool(
        summary["mobility_nonnegative"]
        and summary["mobility_monotone"]
        and summary["key_rate_min"] >= 0.9
        and saturation_ok
        and outlet_ok
    )
    return summary


def run_sweep(
    *,
    lambda_g_bs: tuple[float, ...],
    N: int,
    k: int,
    varphi: float,
    refinement_min: int,
    refinement_max: int,
    sigma_min_diagnostics: bool,
    sigma_run_label: str,
) -> Path:
    convergence = _load_convergence_module()
    summaries = []
    for lambda_g_b in lambda_g_bs:
        if lambda_g_b <= -1.0:
            raise ValueError("lambda_g_b values must be greater than -1")
        csv_path, _sigma_rows = convergence.write_convergence_csv(
            N=N,
            k=k,
            varphi=varphi,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            sigma_min_diagnostics=sigma_min_diagnostics,
            sigma_run_label=f"{sigma_run_label}-lambda-g-b={lambda_g_b:g}",
            formulation=CONVERGENCE_DEFAULT_FORMULATION,
            gas_mobility=CONVERGENCE_DEFAULT_GAS_MOBILITY,
            lambda_g_b=lambda_g_b,
            cgw_gradient_model=CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
        )
        summary = _summarize(lambda_g_b, csv_path)
        summaries.append(summary)
        print(
            "[rational-b-sweep] "
            f"lambda_g_b={lambda_g_b:g} "
            f"key_rate_min={summary['key_rate_min']:.3g} "
            f"P={summary['rate_P']:.3g} Pi={summary['rate_Pi']:.3g} "
            f"Ug={summary['rate_Ug']:.3g} Ul={summary['rate_Ul']:.3g} "
            f"E_Ugbot={summary['rate_E_Ugbot']:.3g} "
            f"s=[{summary['s_min']:.3g},{summary['s_max']:.3g}] "
            f"gate_pass={summary['gate_pass']}",
            flush=True,
        )

    output = OUTPUT_DIR / (
        f"rational-b-sweep-phi={varphi:0.2f}-k={k}-N={N}-"
        f"rmin={refinement_min}-rmax={refinement_max}.csv"
    )
    pd.DataFrame(summaries).to_csv(output, index=False)
    print(f"[rational-b-sweep] wrote {output}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-g-bs", default="-0.5,-0.25,-0.1,0,0.25")
    parser.add_argument("--N", type=int, default=8)
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--varphi", type=float, default=0.10)
    parser.add_argument("--refinement-min", type=int, default=3)
    parser.add_argument("--refinement-max", type=int, default=6)
    parser.add_argument("--sigma-min-diagnostics", action="store_true")
    parser.add_argument("--sigma-run-label", default="rational-b-sweep")
    args = parser.parse_args()

    run_sweep(
        lambda_g_bs=_parse_float_list(args.lambda_g_bs),
        N=args.N,
        k=args.k,
        varphi=args.varphi,
        refinement_min=args.refinement_min,
        refinement_max=args.refinement_max,
        sigma_min_diagnostics=args.sigma_min_diagnostics,
        sigma_run_label=args.sigma_run_label,
    )


if __name__ == "__main__":
    main()
