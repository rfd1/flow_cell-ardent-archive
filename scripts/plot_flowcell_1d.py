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
    convergence_bottom_velocity_name,
    convergence_csv_name,
    convergence_plot_name,
    expected_convergence_refinements,
)
from flowcell.plot_convergence import compute_rate_and_plot


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")


def _get_refinement_levels(df: pd.DataFrame) -> np.ndarray:
    return df["refinement"].to_numpy()


def _get_reference_level(df: pd.DataFrame) -> int:
    return int(_get_refinement_levels(df)[-1] + 1)


def _validate_manuscript_dataset(
    file: Path,
    df: pd.DataFrame,
    *,
    refinement_min: int,
    refinement_max: int,
    allow_incomplete: bool,
) -> None:
    refinements = tuple(int(value) for value in _get_refinement_levels(df))
    expected = expected_convergence_refinements(refinement_min, refinement_max)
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


def _plot_pair(
    *,
    ax,
    file: Path,
    columns: tuple[str, str],
    labels: tuple[str, str],
    colors: tuple[str, str],
    annotations: tuple[tuple[float, float], tuple[float, float]],
    absolute: bool = False,
) -> None:
    df = pd.read_csv(file)
    refinement = _get_refinement_levels(df)
    for column, label, color, marker, xy in zip(
        columns,
        labels,
        colors,
        ("o", "x"),
        annotations,
    ):
        values = np.abs(df[column]) if absolute else df[column]
        finite_mask = np.isfinite(refinement) & np.isfinite(values)
        if finite_mask.sum() < 2:
            ax.plot(refinement[finite_mask], values[finite_mask], marker, mfc="None", color=color, label=label)
            continue
        slope, error = compute_rate_and_plot(
            refinement,
            values,
            symbol=marker,
            color=color,
            label=label,
            f_plot=ax.plot,
        )
        _annotate_rate(ax, slope, error, color, xy)
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.grid()


def plot_bottom_velocity(
    file: Path,
    *,
    allow_incomplete: bool,
    refinement_min: int,
    refinement_max: int,
    output_name: str,
) -> None:
    df = pd.read_csv(file)
    _validate_manuscript_dataset(
        file,
        df,
        refinement_min=refinement_min,
        refinement_max=refinement_max,
        allow_incomplete=allow_incomplete,
    )
    refinement = _get_refinement_levels(df)
    values = np.abs(df["E_Ugbot"])
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    finite_mask = np.isfinite(refinement) & np.isfinite(values)
    if finite_mask.sum() < 2:
        ax.plot(refinement[finite_mask], values[finite_mask], "o", mfc="None", color="C3", label="$U_g(0)$")
    else:
        slope, error = compute_rate_and_plot(
            refinement,
            values,
            symbol="o",
            color="C3",
            label="$U_g(0)$",
            f_plot=ax.plot,
        )
        _annotate_rate(ax, slope, error, "C3", (0.18, 0.18))
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of standard refinements, $r$")
    ax.set_ylabel("$U_{g,h}(0)$")
    ax.grid()
    fig.subplots_adjust(left=0.18, bottom=0.12, top=0.96, right=0.96)
    output = FIGURE_DIR / output_name
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)
    print(f"[plot] wrote {output}", flush=True)


def build_manuscript_plots(
    ks: tuple[int, ...] = (1, 2, 3, 4),
    varphi: float = 0.10,
    N: int = 8,
    refinement_min: int = 3,
    refinement_max: int = 10,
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
        )
        df = pd.read_csv(file)
        _validate_manuscript_dataset(
            file,
            df,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            allow_incomplete=allow_incomplete,
        )
        reference_level = _get_reference_level(df)
        fig, axs = plt.subplots(figsize=(5.5, 5.5), nrows=2, ncols=2, sharex=True)

        _plot_pair(
            ax=axs[0, 0],
            file=file,
            columns=("P", "Pi"),
            labels=("$P_r$", "$\\Pi_r$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[0, 1],
            file=file,
            columns=("Vp", "Vpi"),
            labels=("$V_P$", "$V_\\Pi$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[1, 0],
            file=file,
            columns=("Ug", "Ul"),
            labels=("$U_g$", "$U_l$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[1, 1],
            file=file,
            columns=("dUg", "dUl"),
            labels=("$U_g^\\prime$", "$U_l^\\prime$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )

        axs[1, 0].set_xlabel("Num. std. refinements, $r$")
        axs[1, 1].set_xlabel("Num. std. refinements, $r$")
        axs[0, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        axs[1, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        axs[0, 1].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        axs[1, 1].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        fig.subplots_adjust(wspace=0.28, hspace=0.18, right=0.98, top=0.97, left=0.12)

        for ax in axs.flat:
            xlims = ax.get_xlim()
            ax.set_xticks(list(range(int(xlims[0]) + 1, int(xlims[-1]) + 1)))

        output = FIGURE_DIR / convergence_plot_name(
            varphi=varphi,
            k=k,
            N=N,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
        )
        fig.savefig(output, dpi=300, transparent=True)
        plt.close(fig)
        print(f"[plot] wrote {output}", flush=True)
        plot_bottom_velocity(
            file,
            allow_incomplete=allow_incomplete,
            refinement_min=refinement_min,
            refinement_max=refinement_max,
            output_name=convergence_bottom_velocity_name(
                varphi=varphi,
                k=k,
                N=N,
                refinement_min=refinement_min,
                refinement_max=refinement_max,
            ),
        )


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
        help="Reference refinement level used when building the convergence CSV.",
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
        allow_incomplete=args.allow_incomplete,
    )


if __name__ == "__main__":
    main()
