"""Build the active 1D convergence figures for the Supplementary Information."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.kirchhoff_transform import (
    MANUSCRIPT_GAS_MOBILITY,
    MANUSCRIPT_RAW_VGM_B,
    MANUSCRIPT_RAW_VGM_CAP_S_C,
)
from flowcell_1d.legacy_1d_artifacts import (
    CONVERGENCE_CGW_GRADIENT_MODELS,
    CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
    CONVERGENCE_DEFAULT_ERROR_MODE,
    CONVERGENCE_DEFAULT_FORMULATION,
    CONVERGENCE_DEFAULT_LAMBDA_G_B,
    CONVERGENCE_ERROR_MODES,
    CONVERGENCE_FORMULATIONS,
    CONVERGENCE_GAS_MOBILITIES,
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
    convergence_water_derivative_norm_name,
    expected_convergence_refinements,
)
from flowcell_1d.plot_convergence import calculate_slope_error


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
PRECISION_ABSOLUTE_FLOOR = 1.0e-14
PRECISION_PLATEAU_WINDOW = 4
PRECISION_PLATEAU_SPAN_BITS = 1.0
MIN_FIT_POINTS = 4
MIN_FIT_R_SQUARED = 0.97
MAX_RATE_CI_HALF_WIDTH = 0.75
MAX_LOCAL_RATE_SPREAD = 1.0
TERMINAL_RATE_OUTLIER_MIN_DIFF = 1.0
TERMINAL_RATE_OUTLIER_MAD_FACTOR = 5.0
MIN_POINTS_FOR_SLOPE = 2


@dataclass(frozen=True)
class _FitDecision:
    fit_displayed: bool
    precision_limited: bool
    precision_limit_reason: str
    fit_status: str
    num_points_fit: int
    display_rate: float | None
    slope_error: float | None
    r_squared: float | None
    rate_ci_low: float | None
    rate_ci_high: float | None
    fit_refinement_min: float | None
    fit_refinement_max: float | None
    local_rate_min: float | None
    local_rate_max: float | None
    local_rate_median: float | None
    full_window_fit_status: str
    full_window_num_points_fit: int
    full_window_display_rate: float | None
    full_window_slope_error: float | None
    full_window_r_squared: float | None
    full_window_rate_ci_low: float | None
    full_window_rate_ci_high: float | None
    full_window_fit_refinement_min: float | None
    full_window_fit_refinement_max: float | None
    full_window_local_rate_min: float | None
    full_window_local_rate_max: float | None
    full_window_local_rate_median: float | None


def _get_refinement_levels(df: pd.DataFrame) -> np.ndarray:
    return df["refinement"].to_numpy(dtype=float)


def _get_comparison_levels(df: pd.DataFrame) -> np.ndarray:
    return df["comparison_refinement"].to_numpy(dtype=int)


def _comparison_refinement_token(df: pd.DataFrame) -> str:
    levels = []
    for value in _get_comparison_levels(df):
        ivalue = int(value)
        if ivalue not in levels:
            levels.append(ivalue)
    return ",".join(str(value) for value in levels)


def _validate_manuscript_dataset(
    file: Path,
    df: pd.DataFrame,
    *,
    refinement_min: int,
    refinement_max: int,
    error_mode: str,
    allow_incomplete: bool,
) -> None:
    refinements = tuple(int(value) for value in _get_refinement_levels(df))
    expected = expected_convergence_refinements(refinement_min, refinement_max)
    missing_columns = [name for name in ("comparison_refinement", "error_mode") if name not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Expected convergence metadata columns {missing_columns} in {file}. "
            "Re-run scripts/run_flow_cell_1d_convergence.py with the current manuscript workflow."
        )
    modes = tuple(df["error_mode"].dropna().astype(str).unique())
    if modes != (error_mode,):
        raise ValueError(
            f"Expected convergence CSV {file} to use error_mode={error_mode!r}, "
            f"but found {modes!r}."
        )
    comparison = tuple(int(value) for value in _get_comparison_levels(df))
    if error_mode == "adjacent-level":
        expected_comparison = tuple(refinement + 1 for refinement in refinements)
    else:
        expected_comparison = tuple(refinement_max for _ in refinements)
    if comparison != expected_comparison:
        raise ValueError(
            "Expected comparison_refinement values "
            f"{expected_comparison} in {file}, but found {comparison}."
        )
    if allow_incomplete:
        return
    if refinements != expected:
        raise ValueError(
            "Expected manuscript-quality convergence data with refinements "
            f"{expected} in {file}, but found {refinements}. "
            "Re-run scripts/run_flow_cell_1d_convergence.py with matching "
            "mesh/refinement settings before plotting, or pass "
            "--allow-incomplete if you intentionally want a diagnostic plot."
        )


def _annotate_rate(
    ax,
    slope: float,
    error: float,
    color: str,
    xy: tuple[float, float],
    *,
    r_squared: float | None = None,
) -> None:
    if np.isfinite(error):
        slope_text = f"$\\mathrm{{slp}}\\approx {slope:0.2f}\\pm {error:0.2f}$"
    else:
        slope_text = f"$\\mathrm{{slp}}\\approx {slope:0.2f}$"
    if r_squared is not None and np.isfinite(r_squared):
        slope_text = f"{slope_text}\n$R^2={r_squared:0.3f}$"
    ax.annotate(
        slope_text,
        xy=xy,
        xycoords="axes fraction",
        color=color,
        fontsize=9 if r_squared is not None else 10,
    )


def _local_rates(values: np.ndarray) -> np.ndarray:
    if values.size < 2:
        return np.array([], dtype=float)
    return np.log2(values[:-1] / values[1:])


def _format_refinement(refinement: float) -> str:
    if float(refinement).is_integer():
        return str(int(refinement))
    return f"{refinement:0.3g}"


def _append_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _initial_fit_end(
    refinement: np.ndarray,
    values: np.ndarray,
    reasons: list[str],
) -> tuple[int, bool]:
    fit_end = int(values.size)
    precision_limited = False

    floor_hits = np.flatnonzero(values <= PRECISION_ABSOLUTE_FLOOR)
    if floor_hits.size:
        first_index = int(floor_hits[0])
        fit_end = min(fit_end, first_index)
        precision_limited = True
        _append_reason(reasons, f"abs_floor@r={_format_refinement(refinement[first_index])}")

    if values.size >= PRECISION_PLATEAU_WINDOW:
        tail_log_values = np.log2(values[-PRECISION_PLATEAU_WINDOW:])
        if float(np.max(tail_log_values) - np.min(tail_log_values)) < PRECISION_PLATEAU_SPAN_BITS:
            first_index = values.size - PRECISION_PLATEAU_WINDOW
            fit_end = min(fit_end, first_index)
            precision_limited = True
            _append_reason(reasons, f"plateau@r={_format_refinement(refinement[first_index])}")

    return fit_end, precision_limited


def _trim_terminal_rate_outliers(
    refinement: np.ndarray,
    values: np.ndarray,
    fit_end: int,
    reasons: list[str],
) -> int:
    while fit_end > MIN_FIT_POINTS:
        fit_values = values[:fit_end]
        rates = _local_rates(fit_values)
        core_rates = rates[:-1]
        if core_rates.size < 3:
            break
        median_rate = float(np.median(core_rates))
        mad = float(np.median(np.abs(core_rates - median_rate)))
        threshold = max(TERMINAL_RATE_OUTLIER_MIN_DIFF, TERMINAL_RATE_OUTLIER_MAD_FACTOR * mad)
        if abs(float(rates[-1]) - median_rate) <= threshold:
            break
        _append_reason(
            reasons,
            f"terminal_rate_outlier@r={_format_refinement(refinement[fit_end - 2])}",
        )
        fit_end -= 1
    return fit_end


def _empty_fit_decision(
    *,
    fit_displayed: bool,
    precision_limited: bool,
    precision_limit_reason: str,
    fit_status: str,
    num_points_fit: int,
) -> _FitDecision:
    return _FitDecision(
        fit_displayed=fit_displayed,
        precision_limited=precision_limited,
        precision_limit_reason=precision_limit_reason,
        fit_status=fit_status,
        num_points_fit=num_points_fit,
        display_rate=None,
        slope_error=None,
        r_squared=None,
        rate_ci_low=None,
        rate_ci_high=None,
        fit_refinement_min=None,
        fit_refinement_max=None,
        local_rate_min=None,
        local_rate_max=None,
        local_rate_median=None,
        full_window_fit_status=fit_status,
        full_window_num_points_fit=num_points_fit,
        full_window_display_rate=None,
        full_window_slope_error=None,
        full_window_r_squared=None,
        full_window_rate_ci_low=None,
        full_window_rate_ci_high=None,
        full_window_fit_refinement_min=None,
        full_window_fit_refinement_max=None,
        full_window_local_rate_min=None,
        full_window_local_rate_max=None,
        full_window_local_rate_median=None,
    )


def _fit_metrics(
    refinement: np.ndarray,
    values: np.ndarray,
    *,
    precision_limited: bool,
    reasons: list[str],
) -> dict[str, object]:
    if values.size < MIN_POINTS_FOR_SLOPE:
        return {
            "fit_status": "not_reported_too_few_points",
            "num_points_fit": max(0, int(values.size)),
            "display_rate": None,
            "slope_error": None,
            "r_squared": None,
            "rate_ci_low": None,
            "rate_ci_high": None,
            "fit_refinement_min": None,
            "fit_refinement_max": None,
            "local_rate_min": None,
            "local_rate_max": None,
            "local_rate_median": None,
        }

    fit_log_values = np.log2(values)
    fit = linregress(refinement, fit_log_values)
    display_rate = float(-fit.slope)
    slope_error = float(calculate_slope_error(refinement, fit_log_values, fit.slope, fit.intercept))
    r_squared = float(np.clip(fit.rvalue * fit.rvalue, 0.0, 1.0))
    local_rates = _local_rates(values)
    local_rate_min = float(np.min(local_rates)) if local_rates.size else None
    local_rate_max = float(np.max(local_rates)) if local_rates.size else None
    local_rate_median = float(np.median(local_rates)) if local_rates.size else None
    local_rate_spread = (
        float(local_rate_max - local_rate_min)
        if local_rate_min is not None and local_rate_max is not None
        else 0.0
    )

    quality_flags: list[str] = []
    if not np.isfinite(display_rate) or display_rate <= 0.0:
        quality_flags.append("nonpositive_rate")
    if not np.isfinite(slope_error) or slope_error > MAX_RATE_CI_HALF_WIDTH:
        quality_flags.append("wide_ci")
    if r_squared < MIN_FIT_R_SQUARED:
        quality_flags.append("low_r_squared")
    if local_rate_spread > MAX_LOCAL_RATE_SPREAD:
        quality_flags.append("unstable_local_rates")
    if precision_limited:
        quality_flags.append("precision_limited")
    if values.size < MIN_FIT_POINTS:
        quality_flags.append("few_points")
    if reasons:
        quality_flags.append("trimmed")

    fit_status = "reported" if not quality_flags else "reported_" + ";".join(quality_flags)
    return {
        "fit_status": fit_status,
        "num_points_fit": int(values.size),
        "display_rate": display_rate,
        "slope_error": slope_error,
        "r_squared": r_squared,
        "rate_ci_low": float(display_rate - slope_error),
        "rate_ci_high": float(display_rate + slope_error),
        "fit_refinement_min": float(refinement[0]),
        "fit_refinement_max": float(refinement[-1]),
        "local_rate_min": local_rate_min,
        "local_rate_max": local_rate_max,
        "local_rate_median": local_rate_median,
    }


def _fit_refinement_series(
    refinement: np.ndarray,
    values: np.ndarray,
    *,
    display_fit: bool = True,
) -> _FitDecision:
    reasons: list[str] = []
    fit_end, precision_limited = _initial_fit_end(refinement, values, reasons)
    fit_end = _trim_terminal_rate_outliers(refinement, values, fit_end, reasons)

    if fit_end < MIN_POINTS_FOR_SLOPE:
        return _empty_fit_decision(
            fit_displayed=False,
            precision_limited=precision_limited,
            precision_limit_reason=";".join(reasons),
            fit_status="not_reported_too_few_points",
            num_points_fit=max(0, int(fit_end)),
        )

    retained_refinement = refinement[:fit_end]
    retained_values = values[:fit_end]
    selected_start = max(0, retained_values.size - MIN_FIT_POINTS)
    fit_refinement = retained_refinement[selected_start:]
    fit_values = retained_values[selected_start:]
    selected = _fit_metrics(
        fit_refinement,
        fit_values,
        precision_limited=precision_limited,
        reasons=reasons,
    )
    full_window = _fit_metrics(
        retained_refinement,
        retained_values,
        precision_limited=precision_limited,
        reasons=reasons,
    )
    selected_rate = selected["display_rate"]

    return _FitDecision(
        fit_displayed=bool(display_fit and selected_rate is not None and np.isfinite(selected_rate)),
        precision_limited=precision_limited,
        precision_limit_reason=";".join(reasons),
        fit_status=str(selected["fit_status"]),
        num_points_fit=int(selected["num_points_fit"]),
        display_rate=selected["display_rate"],
        slope_error=selected["slope_error"],
        r_squared=selected["r_squared"],
        rate_ci_low=selected["rate_ci_low"],
        rate_ci_high=selected["rate_ci_high"],
        fit_refinement_min=selected["fit_refinement_min"],
        fit_refinement_max=selected["fit_refinement_max"],
        local_rate_min=selected["local_rate_min"],
        local_rate_max=selected["local_rate_max"],
        local_rate_median=selected["local_rate_median"],
        full_window_fit_status=str(full_window["fit_status"]),
        full_window_num_points_fit=int(full_window["num_points_fit"]),
        full_window_display_rate=full_window["display_rate"],
        full_window_slope_error=full_window["slope_error"],
        full_window_r_squared=full_window["r_squared"],
        full_window_rate_ci_low=full_window["rate_ci_low"],
        full_window_rate_ci_high=full_window["rate_ci_high"],
        full_window_fit_refinement_min=full_window["fit_refinement_min"],
        full_window_fit_refinement_max=full_window["fit_refinement_max"],
        full_window_local_rate_min=full_window["local_rate_min"],
        full_window_local_rate_max=full_window["local_rate_max"],
        full_window_local_rate_median=full_window["local_rate_median"],
    )


def _build_series_diagnostic(
    *,
    field: str,
    error_mode: str,
    comparison_refinement: str,
    num_points_total: int,
    decision: _FitDecision,
) -> dict[str, object]:
    return {
        "field": field,
        "error_mode": error_mode,
        "comparison_refinement": comparison_refinement,
        "fit_displayed": decision.fit_displayed,
        "fit_window_policy": f"latest_{MIN_FIT_POINTS}_retained_points",
        "precision_limited": decision.precision_limited,
        "precision_limit_reason": decision.precision_limit_reason,
        "fit_status": decision.fit_status,
        "num_points_total": num_points_total,
        "num_points_fit": decision.num_points_fit,
        "display_rate": decision.display_rate,
        "slope_error": decision.slope_error,
        "r_squared": decision.r_squared,
        "rate_ci_low": decision.rate_ci_low,
        "rate_ci_high": decision.rate_ci_high,
        "fit_refinement_min": decision.fit_refinement_min,
        "fit_refinement_max": decision.fit_refinement_max,
        "local_rate_min": decision.local_rate_min,
        "local_rate_max": decision.local_rate_max,
        "local_rate_median": decision.local_rate_median,
        "full_window_fit_status": decision.full_window_fit_status,
        "full_window_num_points_fit": decision.full_window_num_points_fit,
        "full_window_display_rate": decision.full_window_display_rate,
        "full_window_slope_error": decision.full_window_slope_error,
        "full_window_r_squared": decision.full_window_r_squared,
        "full_window_rate_ci_low": decision.full_window_rate_ci_low,
        "full_window_rate_ci_high": decision.full_window_rate_ci_high,
        "full_window_fit_refinement_min": decision.full_window_fit_refinement_min,
        "full_window_fit_refinement_max": decision.full_window_fit_refinement_max,
        "full_window_local_rate_min": decision.full_window_local_rate_min,
        "full_window_local_rate_max": decision.full_window_local_rate_max,
        "full_window_local_rate_median": decision.full_window_local_rate_median,
    }


def _plot_series(
    *,
    ax,
    refinement: np.ndarray,
    values: np.ndarray,
    field: str,
    label: str,
    color: str,
    marker: str,
    annotation_xy: tuple[float, float],
    error_mode: str,
    comparison_refinement: str,
    show_r_squared: bool = False,
    display_fit: bool = True,
) -> dict[str, object]:
    refinement = np.asarray(refinement, dtype=float)
    values = np.asarray(values, dtype=float)
    plot_mask = np.isfinite(refinement) & np.isfinite(values) & (values > 0.0)
    plot_refinement = refinement[plot_mask]
    plot_values = values[plot_mask]
    if plot_values.size == 0:
        raise ValueError(f"Field {field} does not contain any positive finite values to plot.")

    decision = _fit_refinement_series(plot_refinement, plot_values, display_fit=display_fit)
    ax.plot(plot_refinement, plot_values, marker, mfc="None", color=color, label=label)
    if decision.fit_displayed:
        assert decision.display_rate is not None
        assert decision.slope_error is not None
        assert decision.fit_refinement_min is not None
        assert decision.fit_refinement_max is not None
        fit_mask = (
            (plot_refinement >= decision.fit_refinement_min)
            & (plot_refinement <= decision.fit_refinement_max)
        )
        fit_refinement = plot_refinement[fit_mask]
        fit_values = plot_values[fit_mask]
        fit = linregress(fit_refinement, np.log2(fit_values))
        order = np.argsort(fit_refinement)
        vals = 2 ** (fit.slope * fit_refinement[order] + fit.intercept)
        ax.plot(fit_refinement[order], vals, "-", color=color)
        _annotate_rate(
            ax,
            decision.display_rate,
            decision.slope_error,
            color,
            annotation_xy,
            r_squared=decision.r_squared if show_r_squared else None,
        )

    return _build_series_diagnostic(
        field=field,
        error_mode=error_mode,
        comparison_refinement=comparison_refinement,
        num_points_total=int(plot_values.size),
        decision=decision,
    )


def _plot_pair(
    *,
    ax,
    df: pd.DataFrame,
    columns: tuple[str, ...],
    labels: tuple[str, ...],
    colors: tuple[str, ...],
    annotations: tuple[tuple[float, float], ...],
    error_mode: str,
    show_r_squared_fields: frozenset[str] = frozenset(),
    absolute: bool = False,
) -> list[dict[str, object]]:
    refinement = _get_refinement_levels(df)
    comparison_refinement = _comparison_refinement_token(df)
    diagnostics: list[dict[str, object]] = []
    for column, label, color, marker, xy in zip(
        columns,
        labels,
        colors,
        ("o", "x", "^", "s"),
        annotations,
    ):
        raw_values = df[column].to_numpy(dtype=float)
        values = np.abs(raw_values) if absolute else raw_values
        diagnostics.append(
            _plot_series(
                ax=ax,
                refinement=refinement,
                values=values,
                field=column,
                label=label,
                color=color,
                marker=marker,
                annotation_xy=xy,
                error_mode=error_mode,
                comparison_refinement=comparison_refinement,
                show_r_squared=column in show_r_squared_fields,
            )
        )
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.grid()
    return diagnostics


def _main_error_ylabel(df: pd.DataFrame, error_mode: str) -> str:
    if error_mode == "adjacent-level":
        return "$\\left\\| X_r - X_{r+1}\\right\\|_{L^2}$"
    comparison_levels = tuple(int(value) for value in _get_comparison_levels(df))
    reference_level = comparison_levels[0]
    return f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$"


def plot_bottom_velocity(
    df: pd.DataFrame,
    *,
    k: int,
    error_mode: str,
    output_name: str,
) -> dict[str, object]:
    refinement = _get_refinement_levels(df)
    values = np.abs(df["E_Ugbot"].to_numpy(dtype=float))
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    diagnostic = _plot_series(
        ax=ax,
        refinement=refinement,
        values=values,
        field="E_Ugbot",
        label="$N^\\mathrm{N}(0)$",
        color="C3",
        marker="o",
        annotation_xy=(0.18, 0.18),
        error_mode=error_mode,
        comparison_refinement=_comparison_refinement_token(df),
        show_r_squared=k in {1, 2},
    )
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of standard refinements, $r$")
    ax.set_ylabel("$|N_h^\\mathrm{N}(0)|$")
    ax.grid()
    fig.subplots_adjust(left=0.18, bottom=0.12, top=0.96, right=0.96)
    output = FIGURE_DIR / output_name
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"[plot] wrote {output}", flush=True)
    return diagnostic


def plot_water_derivative_norm(
    df: pd.DataFrame,
    *,
    error_mode: str,
    output_name: str,
) -> dict[str, object]:
    refinement = _get_refinement_levels(df)
    values = df["Ul_norm"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    diagnostic = _plot_series(
        ax=ax,
        refinement=refinement,
        values=values,
        field="Ul_norm",
        label="$\\left\\|\\left(N^\\mathrm{W}\\right)^\\prime\\right\\|_{L^2}$",
        color="C1",
        marker="o",
        annotation_xy=(0.18, 0.18),
        error_mode=error_mode,
        comparison_refinement=_comparison_refinement_token(df),
        show_r_squared=False,
        display_fit=False,
    )
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of standard refinements, $r$")
    ax.set_ylabel("$\\left\\|\\left(N^\\mathrm{W}\\right)^\\prime\\right\\|_{L^2}$")
    ax.grid()
    fig.subplots_adjust(left=0.18, bottom=0.12, top=0.96, right=0.96)
    output = FIGURE_DIR / output_name
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"[plot] wrote {output}", flush=True)
    return diagnostic


def _diagnose_column(
    df: pd.DataFrame,
    *,
    column: str,
    error_mode: str,
    absolute: bool = False,
) -> dict[str, object]:
    refinement = _get_refinement_levels(df)
    raw_values = df[column].to_numpy(dtype=float)
    values = np.abs(raw_values) if absolute else raw_values
    mask = np.isfinite(refinement) & np.isfinite(values) & (values > 0.0)
    if not np.any(mask):
        decision = _empty_fit_decision(
            fit_displayed=False,
            precision_limited=False,
            precision_limit_reason="",
            fit_status="not_reported_no_positive_values",
            num_points_fit=0,
        )
    else:
        decision = _fit_refinement_series(refinement[mask], values[mask])
    return _build_series_diagnostic(
        field=column,
        error_mode=error_mode,
        comparison_refinement=_comparison_refinement_token(df),
        num_points_total=int(np.count_nonzero(mask)),
        decision=decision,
    )


def build_manuscript_plots(
    ks: tuple[int, ...] = (1, 2, 3, 4),
    varphi: float = 0.10,
    N: int = 8,
    refinement_min: int = 3,
    refinement_max: int = 10,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    *,
    allow_incomplete: bool = False,
    formulation: str = "kirchhoff",
    gas_mobility: str = MANUSCRIPT_GAS_MOBILITY,
    lambda_g_b: float = CONVERGENCE_DEFAULT_LAMBDA_G_B,
    raw_vgm_b: float = MANUSCRIPT_RAW_VGM_B,
    raw_vgm_cap_s_c: float = MANUSCRIPT_RAW_VGM_CAP_S_C,
    cgw_gradient_model: str = CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
) -> None:
    for k in ks:
        print(f"[plot] building convergence figures for k={k}", flush=True)
        file = SIMULATION_DIR / convergence_csv_name(
            varphi=varphi,
            k=k,
            N=N,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            error_mode=error_mode,
            formulation=formulation,
            gas_mobility=gas_mobility,
            lambda_g_b=lambda_g_b,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            cgw_gradient_model=cgw_gradient_model,
        )
        df = pd.read_csv(file)
        _validate_manuscript_dataset(
            file,
            df,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            error_mode=error_mode,
            allow_incomplete=allow_incomplete,
        )
        fig, axs = plt.subplots(figsize=(5.5, 5.5), nrows=2, ncols=2, sharex=True)
        diagnostics: list[dict[str, object]] = []
        r_squared_fields = (
            frozenset({"P", "Pi", "Vp", "Vpi", "Ug", "Ul", "dUg"})
            if k in {1, 2}
            else frozenset()
        )

        diagnostics.extend(_plot_pair(
            ax=axs[0, 0],
            df=df,
            columns=("P", "Pi"),
            labels=("$P_r$", "$\\Pi_r$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
            show_r_squared_fields=r_squared_fields,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[0, 1],
            df=df,
            columns=("Vp", "Vpi"),
            labels=("$V_P$", "$V_\\Pi$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
            show_r_squared_fields=r_squared_fields,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[1, 0],
            df=df,
            columns=("Ug", "Ul"),
            labels=("$N^\\mathrm{N}$", "$N^\\mathrm{W}$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
            show_r_squared_fields=r_squared_fields,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[1, 1],
            df=df,
            columns=("dUg",),
            labels=("$\\left(N^\\mathrm{N}\\right)^\\prime$",),
            colors=("C0",),
            annotations=((0.12, 0.18),),
            error_mode=error_mode,
            show_r_squared_fields=r_squared_fields,
        ))
        diagnostics.extend(
            _diagnose_column(
                df,
                column=column,
                error_mode=error_mode,
                absolute=True,
            )
            for column in ("E_NN_out", "E_NW_out")
        )

        axs[1, 0].set_xlabel("Num. std. refinements, $r$")
        axs[1, 1].set_xlabel("Num. std. refinements, $r$")
        ylabel = _main_error_ylabel(df, error_mode)
        axs[0, 0].set_ylabel(ylabel)
        axs[1, 0].set_ylabel(ylabel)
        axs[0, 1].set_ylabel(ylabel)
        axs[1, 1].set_ylabel(ylabel)
        fig.subplots_adjust(wspace=0.28, hspace=0.18, right=0.98, top=0.97, left=0.12)

        xticks = [int(value) for value in _get_refinement_levels(df)]
        for ax in axs.flat:
            ax.set_xticks(xticks)

        output = FIGURE_DIR / convergence_plot_name(
            varphi=varphi,
            k=k,
            N=N,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            error_mode=error_mode,
            formulation=formulation,
            gas_mobility=gas_mobility,
            lambda_g_b=lambda_g_b,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            cgw_gradient_model=cgw_gradient_model,
        )
        fig.savefig(output, dpi=300, transparent=True)
        plt.close(fig)
        print(f"[plot] wrote {output}", flush=True)
        diagnostics.append(plot_bottom_velocity(
            df,
            k=k,
            error_mode=error_mode,
            output_name=convergence_bottom_velocity_name(
                varphi=varphi,
                k=k,
                N=N,
                refinement_min=refinement_min,
                refinement_max=refinement_max,
                error_mode=error_mode,
                formulation=formulation,
                gas_mobility=gas_mobility,
                lambda_g_b=lambda_g_b,
                raw_vgm_b=raw_vgm_b,
                raw_vgm_cap_s_c=raw_vgm_cap_s_c,
                cgw_gradient_model=cgw_gradient_model,
            ),
        ))
        diagnostics.append(plot_water_derivative_norm(
            df,
            error_mode=error_mode,
            output_name=convergence_water_derivative_norm_name(
                varphi=varphi,
                k=k,
                N=N,
                refinement_min=refinement_min,
                refinement_max=refinement_max,
                error_mode=error_mode,
                formulation=formulation,
                gas_mobility=gas_mobility,
                lambda_g_b=lambda_g_b,
                raw_vgm_b=raw_vgm_b,
                raw_vgm_cap_s_c=raw_vgm_cap_s_c,
                cgw_gradient_model=cgw_gradient_model,
            ),
        ))
        diagnostics_path = SIMULATION_DIR / convergence_fit_diagnostics_name(
            varphi=varphi,
            k=k,
            N=N,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            error_mode=error_mode,
            formulation=formulation,
            gas_mobility=gas_mobility,
            lambda_g_b=lambda_g_b,
            raw_vgm_b=raw_vgm_b,
            raw_vgm_cap_s_c=raw_vgm_cap_s_c,
            cgw_gradient_model=cgw_gradient_model,
        )
        pd.DataFrame(diagnostics).to_csv(diagnostics_path, index=False)
        print(f"[plot] wrote {diagnostics_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=8, help="Base unstructured-mesh resolution.")
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated manuscript degrees.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    parser.add_argument(
        "--refinement-min",
        type=int,
        default=3,
        help="Smallest refinement level expected in the convergence CSV.",
    )
    parser.add_argument(
        "--refinement-max",
        type=int,
        default=10,
        help="Finest refinement level solved in the convergence CSV.",
    )
    parser.add_argument(
        "--error-mode",
        default=CONVERGENCE_DEFAULT_ERROR_MODE,
        choices=CONVERGENCE_ERROR_MODES,
        help="Expected convergence CSV contract: adjacent-level for manuscript plots, fixed-reference for diagnostics.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow plotting truncated convergence CSVs for diagnostics instead of requiring the full manuscript refinement ladder.",
    )
    parser.add_argument(
        "--formulation",
        default=CONVERGENCE_DEFAULT_FORMULATION,
        choices=CONVERGENCE_FORMULATIONS,
    )
    parser.add_argument(
        "--gas-mobility",
        default=MANUSCRIPT_GAS_MOBILITY,
        choices=CONVERGENCE_GAS_MOBILITIES,
    )
    parser.add_argument("--lambda-g-b", type=float, default=CONVERGENCE_DEFAULT_LAMBDA_G_B)
    parser.add_argument("--raw-vgm-b", type=float, default=MANUSCRIPT_RAW_VGM_B)
    parser.add_argument(
        "--raw-vgm-cap-s-c",
        type=float,
        default=MANUSCRIPT_RAW_VGM_CAP_S_C,
    )
    parser.add_argument(
        "--cgw-gradient-model",
        default=CONVERGENCE_DEFAULT_CGW_GRADIENT_MODEL,
        choices=CONVERGENCE_CGW_GRADIENT_MODELS,
    )
    args = parser.parse_args()
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    build_manuscript_plots(
        ks=ks,
        varphi=args.varphi,
        N=args.N,
        refinement_min=args.refinement_min,
        refinement_max=args.refinement_max,
        error_mode=args.error_mode,
        allow_incomplete=args.allow_incomplete,
        formulation=args.formulation,
        gas_mobility=args.gas_mobility,
        lambda_g_b=args.lambda_g_b,
        raw_vgm_b=args.raw_vgm_b,
        raw_vgm_cap_s_c=args.raw_vgm_cap_s_c,
        cgw_gradient_model=args.cgw_gradient_model,
    )


if __name__ == "__main__":
    main()
