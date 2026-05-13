"""Matplotlib-based plotting helpers for mixed flow-cell solution fields."""

from pathlib import Path

import dolfinx
import matplotlib.pyplot as plt

from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, ensure_dir


def main(P, Vg, Ug, s, Vs, Ul, output_dir: str | Path | None = None):
    """
    Note: this only works if k = 1
    """
    output_dir = ensure_dir(FIGURE_ARTIFACTS_DIR if output_dir is None else output_dir)
    for var, name in [(P, 'Pressure'),
                      (Vg, 'Gas Gradient'),
                      (Ug, 'Gas Velocity'),
                      (s, 'Saturation'),
                      (Vs, 'Saturation Gradient'),
                      (Ul, 'Liquid Velocity')]:

        if not isinstance(var, dolfinx.fem.Function):
            raise TypeError(f"{name} must be a dolfinx.fem.Function")

        V = var.function_space
        coords = V.tabulate_dof_coordinates()
        fig, ax = plt.subplots(figsize=(5., 5.))

        ax.plot(coords[:, 1], var.x.array, '-')
        ax.grid()
        fig.suptitle(name)
        fig.savefig(output_dir / f"solution-{name}.png", dpi=300)
        plt.close(fig)

    V = s.function_space
    coords = V.tabulate_dof_coordinates()

    fig, ax = plt.subplots(figsize=(5., 5.))
    ax.plot(coords[:, 1], 1. - s.x.array, 'o--', label='Saturation asymptotics')
    ax.set_xlim(0, 0.1)
    ax.grid()
    fig.suptitle("Saturation asymptotics")
    fig.savefig(output_dir / "solution-saturation-asymptotics.png")
    plt.close(fig)

    oms = 1. - s.x.array
    b = -0.1
    ax.set_xlim(0, 0.1)
    ax.grid()
    lmg = (1. + b)*oms/(1. + b*oms)
    ax.plot(coords[:, 1], lmg, 'o--', label='Liquid Mobility Gas')
    ax.set_xlim(0, 0.1)
    fig.suptitle("Liquid Mobility Gas")
    fig.savefig(output_dir / "solution-liquid-mobility-gas.png")
    plt.close(fig)
