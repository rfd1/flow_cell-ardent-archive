"""Build the active 1D convergence figures for flow-cell-1D.tex."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.legacy_1d_artifacts import (
    CONVERGENCE_DEFAULT_ERROR_MODE,
    CONVERGENCE_ERROR_MODES,
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_fit_diagnostics_name,
    convergence_plot_name,
    expected_convergence_refinements,
)
from flowcell.plot_convergence import compute_refinement_rate_and_plot


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
PRECISION_ABSOLUTE_FLOOR = 1.0e-14
PRECISION_PLATEAU_WINDOW = 4
PRECISION_PLATEAU_SPAN_BITS = 1.0
MIN_FIT_POINTS = 3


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


def _annotate_rate(ax, slope: float, error: float, color: str, xy: tuple[float, float]) -> None:
    ax.annotate(
        f"$\\mathrm{{slp}}\\approx {slope:0.2f}\\pm {error:0.2f}$",
        xy=xy,
        xycoords="axes fraction",
        color=color,
        fontsize=10,
    )


def _classify_precision_limit(
    refinement: np.ndarray,
    values: np.ndarray,
) -> tuple[bool, str | None, int | None]:
    positive_mask = np.isfinite(refinement) & np.isfinite(values) & (values > 0.0)
    positive_refinement = refinement[positive_mask]
    positive_values = values[positive_mask]
    if positive_values.size == 0:
        return False, None, None

    floor_hits = positive_values <= PRECISION_ABSOLUTE_FLOOR
    if np.any(floor_hits):
        first_index = int(np.flatnonzero(floor_hits)[0])
        return True, "abs_floor", int(positive_refinement[first_index])

    if positive_values.size >= PRECISION_PLATEAU_WINDOW:
        tail_log_values = np.log2(positive_values[-PRECISION_PLATEAU_WINDOW:])
        if float(np.max(tail_log_values) - np.min(tail_log_values)) < PRECISION_PLATEAU_SPAN_BITS:
            return True, "plateau", int(positive_refinement[-PRECISION_PLATEAU_WINDOW])

    return False, None, None


def _build_series_diagnostic(
    *,
    field: str,
    error_mode: str,
    comparison_refinement: str,
    fit_displayed: bool,
    precision_limited: bool,
    precision_limit_reason: str,
    num_points_total: int,
    num_points_fit: int,
    display_rate: float | None,
) -> dict[str, object]:
    return {
        "field": field,
        "error_mode": error_mode,
        "comparison_refinement": comparison_refinement,
        "fit_displayed": fit_displayed,
        "precision_limited": precision_limited,
        "precision_limit_reason": precision_limit_reason,
        "num_points_total": num_points_total,
        "num_points_fit": num_points_fit,
        "display_rate": display_rate,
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
    suppress_slope: bool = False,
) -> dict[str, object]:
    plot_mask = np.isfinite(refinement) & np.isfinite(values) & (values > 0.0)
    plot_refinement = refinement[plot_mask]
    plot_values = values[plot_mask]
    if plot_values.size == 0:
        raise ValueError(f"Field {field} does not contain any positive finite values to plot.")

    if suppress_slope:
        # The continuous solution has (N^W)' = 0 by (27a), so the adjacent-level
        # diagnostic for this field is dominated by floating-point cancellation
        # rather than discretization error. Plot the markers but omit a fit.
        ax.plot(plot_refinement, plot_values, marker, mfc="None", color=color, label=label)
        return _build_series_diagnostic(
            field=field,
            error_mode=error_mode,
            comparison_refinement=comparison_refinement,
            fit_displayed=False,
            precision_limited=False,
            precision_limit_reason="slope_suppressed",
            num_points_total=int(plot_values.size),
            num_points_fit=0,
            display_rate=None,
        )

    precision_limited, precision_limit_reason, first_precision_refinement = _classify_precision_limit(
        plot_refinement,
        plot_values,
    )
    if precision_limited:
        ax.plot(plot_refinement, plot_values, marker, mfc="None", color=color, label=label)
        return _build_series_diagnostic(
            field=field,
            error_mode=error_mode,
            comparison_refinement=comparison_refinement,
            fit_displayed=False,
            precision_limited=True,
            precision_limit_reason=f"{precision_limit_reason}@r={first_precision_refinement}",
            num_points_total=int(plot_values.size),
            num_points_fit=0,
            display_rate=None,
        )

    if plot_values.size < MIN_FIT_POINTS:
        raise ValueError(
            f"Field {field} in error_mode={error_mode!r} has only {plot_values.size} positive fit points, "
            "which is not enough for a manuscript slope annotation."
        )

    slope, error = compute_refinement_rate_and_plot(
        plot_refinement,
        plot_values,
        symbol=marker,
        color=color,
        label=label,
        f_plot=ax.plot,
    )
    _annotate_rate(ax, slope, error, color, annotation_xy)
    return _build_series_diagnostic(
        field=field,
        error_mode=error_mode,
        comparison_refinement=comparison_refinement,
        fit_displayed=True,
        precision_limited=False,
        precision_limit_reason="",
        num_points_total=int(plot_values.size),
        num_points_fit=int(plot_values.size),
        display_rate=float(slope),
    )


SLOPE_SUPPRESSED_FIELDS = frozenset({"dUl"})


def _plot_pair(
    *,
    ax,
    df: pd.DataFrame,
    columns: tuple[str, str],
    labels: tuple[str, str],
    colors: tuple[str, str],
    annotations: tuple[tuple[float, float], tuple[float, float]],
    error_mode: str,
    absolute: bool = False,
) -> list[dict[str, object]]:
    refinement = _get_refinement_levels(df)
    comparison_refinement = _comparison_refinement_token(df)
    diagnostics: list[dict[str, object]] = []
    for column, label, color, marker, xy in zip(
        columns,
        labels,
        colors,
        ("o", "x"),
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
                suppress_slope=column in SLOPE_SUPPRESSED_FIELDS,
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
    error_mode: str,
    output_name: str,
) -> dict[str, object]:
    refinement = _get_refinement_levels(df)
    values = np.abs(df["E_Ugbot"])
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    diagnostic = _plot_series(
        ax=ax,
        refinement=refinement,
        values=values,
        field="E_Ugbot",
        label="$U_g(0)$",
        color="C3",
        marker="o",
        annotation_xy=(0.18, 0.18),
        error_mode=error_mode,
        comparison_refinement=_comparison_refinement_token(df),
    )
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of standard refinements, $r$")
    ax.set_ylabel("$|U_{g,h}(0)|$")
    ax.grid()
    fig.subplots_adjust(left=0.18, bottom=0.12, top=0.96, right=0.96)
    output = FIGURE_DIR / output_name
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"[plot] wrote {output}", flush=True)
    return diagnostic


def build_manuscript_plots(
    ks: tuple[int, ...] = (1, 2, 3, 4),
    varphi: float = 0.10,
    N: int = 8,
    refinement_min: int = 3,
    refinement_max: int = 10,
    error_mode: str = CONVERGENCE_DEFAULT_ERROR_MODE,
    *,
    allow_incomplete: bool = False,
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

        diagnostics.extend(_plot_pair(
            ax=axs[0, 0],
            df=df,
            columns=("P", "Pi"),
            labels=("$P_r$", "$\\Pi_r$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[0, 1],
            df=df,
            columns=("Vp", "Vpi"),
            labels=("$V_P$", "$V_\\Pi$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[1, 0],
            df=df,
            columns=("Ug", "Ul"),
            labels=("$U_g$", "$U_l$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
        ))
        diagnostics.extend(_plot_pair(
            ax=axs[1, 1],
            df=df,
            columns=("dUg", "dUl"),
            labels=("$U_g^\\prime$", "$U_l^\\prime$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            error_mode=error_mode,
        ))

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
        )
        fig.savefig(output, dpi=300, transparent=True)
        plt.close(fig)
        print(f"[plot] wrote {output}", flush=True)
        diagnostics.append(plot_bottom_velocity(
            df,
            error_mode=error_mode,
            output_name=convergence_bottom_velocity_name(
                varphi=varphi,
                k=k,
                N=N,
                refinement_min=refinement_min,
                refinement_max=refinement_max,
                error_mode=error_mode,
            ),
        ))
        diagnostics_path = SIMULATION_DIR / convergence_fit_diagnostics_name(
            varphi=varphi,
            k=k,
            N=N,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            error_mode=error_mode,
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
    )


if __name__ == "__main__":
    main()
