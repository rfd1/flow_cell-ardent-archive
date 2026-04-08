"""Build the legacy 1D convergence figures for flow-cell-1D.tex."""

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
from flowcell.plot_convergence import compute_rate_and_plot


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d")
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")


def _get_refinement_levels(df: pd.DataFrame) -> np.ndarray:
    return df["refinement"].to_numpy()


def _get_reference_level(df: pd.DataFrame) -> int:
    return int(_get_refinement_levels(df)[-1] + 1)


def _get_mesh_scale(df: pd.DataFrame) -> np.ndarray:
    return df["h-min"].to_numpy()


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
    h = _get_mesh_scale(df)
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
            h,
            values,
            x_plot=refinement,
            symbol=marker,
            color=color,
            label=label,
            f_plot=ax.plot,
        )
        _annotate_rate(ax, slope, error, color, xy)
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.grid()


def plot_bottom_velocity(file: Path) -> None:
    df = pd.read_csv(file)
    refinement = _get_refinement_levels(df)
    h = _get_mesh_scale(df)
    values = np.abs(df["E_Ugbot"])
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    finite_mask = np.isfinite(refinement) & np.isfinite(values)
    if finite_mask.sum() < 2:
        ax.plot(refinement[finite_mask], values[finite_mask], "o", mfc="None", color="C3", label="$U_g(0)$")
    else:
        slope, error = compute_rate_and_plot(
            h,
            values,
            x_plot=refinement,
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
    output = FIGURE_DIR / f"{file.stem}-velocity-bottom.png"
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)


def build_manuscript_plots(ks: tuple[int, ...] = (1, 2, 3, 4), varphi: float = 0.10) -> None:
    for k in ks:
        file = SIMULATION_DIR / f"output-flowcell-phi={varphi:0.2f}-k={k}-unstructured.csv"
        df = pd.read_csv(file)
        reference_level = _get_reference_level(df)
        fig, axs = plt.subplots(figsize=(5.5, 5.5), nrows=2, ncols=2, sharex=True)

        _plot_pair(
            ax=axs[0, 0],
            file=file,
            columns=("P", "s"),
            labels=("$P_r$", "$S_r$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[0, 1],
            file=file,
            columns=("Vg", "Vs"),
            labels=("$V_g$", "$V_s$"),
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

        output = FIGURE_DIR / f"convergence-flow-cell-varphi{varphi:0.2f}-k={k}-all.png"
        fig.savefig(output, dpi=300, transparent=True)
        plt.close(fig)
        plot_bottom_velocity(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", default="1,2,3,4", help="Comma-separated manuscript degrees.")
    parser.add_argument("--varphi", type=float, default=0.10, help="Membrane-active fraction.")
    args = parser.parse_args()
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    build_manuscript_plots(ks=ks, varphi=args.varphi)


if __name__ == "__main__":
    main()
