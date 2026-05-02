"""Visualize the saturation-source term for a representative solve."""

from flowcell_1d.flow_cell import (
    DEFAULT_BOUNDARY_STABILIZATION_DELTA,
    FlowCell,
    Parameters,
)
from flowcell_1d._legacy import warn_legacy_script
import flowcell_1d.plot_solution as plot_solution
import matplotlib.pyplot as plt
import numpy as np
from flowcell_1d.paths import FIGURE_ARTIFACTS_DIR, ensure_dir
from petsc4py import PETSc
import os

warn_legacy_script(
    name="scripts/visualize_theta.py",
    replacement="scripts/run_flow_cell_unstructured_convergence.py and scripts/plot_flowcell.py",
    detail="This visualization helper still depends on the legacy flowcell_1d.flow_cell solver.",
)

FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)


if __name__ == '__main__':
    params = Parameters()
    params.scale()
    kwargs = dict(
        k=1,
        varphi=0.1,
        structured=True,
        boundary_stabilization_delta=DEFAULT_BOUNDARY_STABILIZATION_DELTA,
        **params.make_kwargs(),
    )
    kls = FlowCell(num_refinements=3, **kwargs)
    kls.assemble()
    P, Vg, Ug, s, Vs, Ul, Lr = kls.solve_iteratively()
    plot_solution.main(P, Vg, Ug, s, Vs, Ul)

    coords = s.function_space.tabulate_dof_coordinates()
    gs = np.zeros_like(coords[:, 1])
    # def compute_g(self, Y, s_Y, s, Vg, Vs):
    for i, val in enumerate(coords):
        gs[i] = kls.compute_g(val[1], s.x.array[i], s, Vg, Vs)
    
    fig, ax = plt.subplots()
    ax.plot(coords[:, 1], gs, label='g(s)', marker='o', linestyle='None')
    ax.set_xlabel('y-coordinate')
    ax.set_ylabel('g(s)')
    ax.set_title('g(s) vs y-coordinate')
    ax.legend()
    fig.savefig(FIGURE_DIR / "g_vs_y_coordinate.png")
