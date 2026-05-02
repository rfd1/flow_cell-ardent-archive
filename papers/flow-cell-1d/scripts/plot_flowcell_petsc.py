"""Build memo-solver convergence plots from the active CSV outputs."""

from __future__ import annotations

import argparse
import os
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

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell_1d.plot_convergence import compute_rate_and_plot


SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)


def get_refinement_levels(df: pd.DataFrame) -> np.ndarray:
    return df["refinement"].to_numpy()


def get_reference_level(df: pd.DataFrame) -> int:
    return int(get_refinement_levels(df)[-1] + 1)


def get_mesh_scale(df: pd.DataFrame) -> np.ndarray:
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
    file: str,
    columns: tuple[str, str],
    labels: tuple[str, str],
    colors: tuple[str, str],
    annotations: tuple[tuple[float, float], tuple[float, float]],
    absolute: bool = False,
) -> None:
    df = pd.read_csv(file)
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    for column, label, color, marker, xy in zip(
        columns,
        labels,
        colors,
        ("o", "x"),
        annotations,
    ):
        values = np.abs(df[column]) if absolute else df[column]
        slope, error = compute_rate_and_plot(
            h,
            values,
            x_plot=x,
            symbol=marker,
            color=color,
            label=label,
            f_plot=ax.plot,
        )
        _annotate_rate(ax, slope, error, color, xy)
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.grid()


def plot_bottom_velocity(file: str) -> None:
    df = pd.read_csv(file)
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    values = np.abs(df["E_Ugbot"])
    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    slope, error = compute_rate_and_plot(h, values, x_plot=x, symbol="o", color="C3", label="$|U_g(0)|$", f_plot=ax.plot)
    _annotate_rate(ax, slope, error, "C3", (0.15, 0.18))
    ax.legend()
    ax.set_yscale("log", base=2)
    ax.set_xlabel("Number of standard refinements, $r$")
    ax.set_ylabel("$|U_{g,h}(0)|$")
    ax.grid()
    fig.subplots_adjust(left=0.18, bottom=0.12, top=0.96, right=0.96)
    output = os.path.join(FIGURE_DIR, os.path.basename(file)[:-4] + "-velocity-bottom.png")
    fig.savefig(output, dpi=300, transparent=True)
    plt.close(fig)


def build_manuscript_plots(
    file_template: str = "output-flowcell-phi=0.10-k={k}-unstructured-policy=auto.csv",
    output_template: str = "convergence-flow-cell-varphi0.10-k={k}-all-policy=auto.png",
    ks: tuple[int, ...] = (1, 2, 3, 4),
    csv_dir: str = str(SIMULATION_DIR),
    output_dir: str = str(FIGURE_DIR),
) -> None:
    for k in ks:
        file = os.path.join(csv_dir, file_template.format(k=k))
        df = pd.read_csv(file)
        reference_level = get_reference_level(df)
        fig, axs = plt.subplots(figsize=(5.5, 5.5), nrows=2, ncols=2, sharex=True)

        _plot_pair(
            ax=axs[0, 0],
            file=file,
            columns=("P", "s"),
            labels=("$P$", "$S$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[0, 1],
            file=file,
            columns=("Vg", "Vs"),
            labels=("$V_G$", "$V_S$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[1, 0],
            file=file,
            columns=("Ug", "Ul"),
            labels=("$U_G$", "$U_L$"),
            colors=("C0", "C1"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
        )
        _plot_pair(
            ax=axs[1, 1],
            file=file,
            columns=("E_MBG", "E_MBL"),
            labels=("$\\mathcal{E}_G$", "$\\mathcal{E}_L$"),
            colors=("C2", "C3"),
            annotations=((0.12, 0.18), (0.12, 0.42)),
            absolute=True,
        )

        axs[1, 0].set_xlabel("Num. std. refinements, $r$")
        axs[1, 1].set_xlabel("Num. std. refinements, $r$")
        axs[0, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|$")
        axs[1, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|$")
        axs[0, 1].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|$")
        axs[1, 1].set_ylabel("Magnitude")
        fig.subplots_adjust(wspace=0.28, hspace=0.18, right=0.98, top=0.97, left=0.12)

        for ax in axs.flat:
            xlims = ax.get_xlim()
            ax.set_xticks(list(range(int(xlims[0]) + 1, int(xlims[-1]) + 1)))

        output = os.path.join(output_dir, output_template.format(k=k))
        fig.savefig(output, dpi=300, transparent=True)
        plt.close(fig)
        plot_bottom_velocity(file)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file-template",
        default="output-flowcell-phi=0.10-k={k}-unstructured-policy=auto.csv",
        help="CSV filename template relative to artifacts/simulations. Must contain '{k}'.",
    )
    parser.add_argument(
        "--output-template",
        default="convergence-flow-cell-varphi0.10-k={k}-all-policy=auto.png",
        help="Output filename template relative to artifacts/figures. Must contain '{k}'.",
    )
    parser.add_argument(
        "--ks",
        default="1,2,3,4",
        help="Comma-separated manuscript k-values to plot.",
    )
    args = parser.parse_args()
    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    build_manuscript_plots(
        file_template=args.file_template,
        output_template=args.output_template,
        ks=ks,
    )


if __name__ == "__main__":
    main()
