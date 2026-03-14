"""Run the legacy unstructured convergence study for the full model."""

from flowcell.flow_cell import (
    DEFAULT_BOUNDARY_STABILIZATION_DELTA,
    FlowCell,
    Parameters,
)
import flowcell.plot_solution as plot_solution
import matplotlib.pyplot as plt
import numpy as np
from dolfinx import default_scalar_type
from flowcell.error import (error_L2_refined, error_H1_refined,
                       E_HQQ2_refined, E_flux_refined,
                       E_fluxonly, error_L2nodal_refined_coarse,
                       E_fluxonly_not_mixed_space,
                       error_L2nodal_refined)
from flowcell.plot_convergence import compute_rate_and_plot
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from dolfinx.fem import Function
from petsc4py import PETSc
import os
params = Parameters()
params.scale()

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
BOUNDARY_STABILIZATION_DELTA = float(
    os.environ.get(
        "FLOW_CELL_BOUNDARY_STABILIZATION_DELTA",
        str(DEFAULT_BOUNDARY_STABILIZATION_DELTA),
    )
)


def convergence_refinement_window(k: int) -> tuple[int, int]:
    # Higher-order solutions hit the fine-mesh reference floor much sooner,
    # so use a coarser window where the asymptotic slope is still visible.
    if k >= 3:
        return 1, 5
    return 3, 10


def make_errors_unstructured(
    *,
    num_refinements_min: int,
    num_refinements_max: int,
    **kwargs,
):
    solved_levels = []
    previous_solution = None
    for refinement in range(num_refinements_min, num_refinements_max + 1):
        print(f"Solving refinement {refinement}")
        kls = FlowCell(num_refinements=refinement, **kwargs)
        if refinement == num_refinements_min:
            kls.print_dimensionless_parameters()
        kls.assemble()
        solution = kls.solve_iteratively(initial_guess=previous_solution)
        solved_levels.append((refinement, kls, solution))
        previous_solution = solution

    _, kls_refined, refined_solution = solved_levels[-1]
    P_r, Vg_r, Ug_r, s_r, Vs_r, Ul_r, Lr = refined_solution
    plot_solution.main(P_r, Vg_r, Ug_r, s_r, Vs_r, Ul_r)
    zero_r = Function(kls_refined.V_Ug)
    zero_r.x.array[:] = 0.0

    # kls = FlowCell(N=N_0, num_refinements=0, **kwargs)
    # kls.assemble()
    # s_coarse, Pg_coarse = kls.solve_iteratively()
    E_P = np.zeros(num_refinements_max-num_refinements_min,
                   dtype=default_scalar_type)
    E_Ug = E_P.copy()
    E_Ul = E_P.copy()
    Ul_norm = E_P.copy()
    E_Vg = E_P.copy()
    E_Vs = E_P.copy()
    E_dUg = E_P.copy()
    E_dUl = E_P.copy()
    E_s = E_P.copy()
    E_MBG = E_P.copy()
    E_MBL = E_P.copy()
    E_Ugbot = E_P.copy()
    hs = E_P.copy()
    num_nodes = E_P.copy()
    refinements = np.zeros_like(E_P, dtype=np.int32)
    for index, (refinement, kls, solution) in enumerate(solved_levels[:-1]):
        P, Vg, Ug, s, Vs, Ul, Lr = solution
        result = kls.assess_wp_t2k(s, P, Vs, Vg)
        print("Refinement %i: Well-posedness result: %s" % (refinement, result))
        result = kls.assess_wp_t1k(s, P, Vs, Vg)
        print("Refinement %i: Well-posedness2 result: %s" % (refinement, result))

        # kls.get_mass_balance_error(s, Pg)
        # E_N[i] = kls.E_N
        # E_W[i] = kls.E_W
        # Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.get_mass_balance_error_mixed(Ul, Ug, s, P)
        E_MBG[index] = kls.Eg_mixed
        E_MBL[index] = kls.El_mixed
        E_Ugbot[index] = kls.Eg_mixed_bot
        E_P[index] = error_L2_refined(P, P_r)
        E_Vg[index] = error_L2_refined(Vg, Vg_r)
        E_Ug[index] = error_L2_refined(Ug, Ug_r)
        E_dUg[index] = error_H1_refined(Ug, Ug_r)
        E_s[index] = error_L2_refined(s, s_r)
        E_Vs[index] = error_L2_refined(Vs, Vs_r)
        E_Ul[index] = error_L2_refined(Ul, Ul_r)
        E_dUl[index] = error_H1_refined(Ul, Ul_r)
        hs[index] = kls.h
        imap = Ul.function_space.dofmap.index_map  # Index map
        num_nodes[index] = imap.size_global  # Number of global nodes
        Ul_norm[index] = error_H1_refined(Ul, zero_r)
        refinements[index] = refinement

    return (E_P, E_Vg, E_Ug, E_dUg, E_s, E_Vs, E_Ul, E_dUl, hs, num_nodes,
            E_MBG, E_MBL, E_Ugbot, Ul_norm, refinements)


def test_unstructured(varphi=0.1, k=1):
    params = Parameters()
    params.scale()
    num_refinements_min, num_refinements_max = convergence_refinement_window(k)
    kwargs = dict(
        k=k,
        varphi=varphi,
        structured=False,
        boundary_stabilization_delta=BOUNDARY_STABILIZATION_DELTA,
        **params.make_kwargs(),
    )
    (E_P, E_Vg, E_Ug, E_dUg, E_s, E_Vs, E_Ul, E_dUl, hs, num_nodes,
     E_MBG, E_MBL, E_Ugbot, Ul_norm, refinements) = make_errors_unstructured(
         N=8,
         num_refinements_min=num_refinements_min,
         num_refinements_max=num_refinements_max,
         **kwargs,
     )

    file = SIMULATION_DIR / ("output-flowcell-phi=%3.2f-k=%i-unstructured.csv" % (varphi, k))
    with open(file, "w") as f:
        f.write("refinement,h-min,P,Vg,Ug,dUg,s,Vs,Ul,dUl,Nv,E_MBG,E_MBL,E_Ugbot,Ul_norm\n")
        for i in range(len(hs)):
            f.write(
                "%i,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n" % (
                    int(refinements[i]),
                    hs[i], E_P[i], E_Vg[i], E_Ug[i], E_dUg[i],
                    E_s[i], E_Vs[i], E_Ul[i], E_dUl[i],
                    num_nodes[i], E_MBG[i], E_MBL[i], E_Ugbot[i], Ul_norm[i]
                )
            )

    for (err, name) in [
        (E_P, "P"),
        (E_Vg, "Vg"),
        (E_Ug, "Ug"),
        (E_dUg, "dUg"),
        (E_s, "s"),
        (E_Vs, "Vs"),
        (E_Ul, "Ul"),
        (E_dUl, "dUl"),
    ]:
        fig, ax = plt.subplots()
        slope, error = compute_rate_and_plot(hs, err, x_plot=refinements, ax=ax)
        print(f"Slope of {name} with respect to h is {slope}, error is {error}")

        ax.set_yscale('log', base=2)
        ax.grid()
        ax.set_xlabel("Refinement level, $r$")
        ax.set_ylabel("Error")
        fig.subplots_adjust(left=0.18)
        name = "convergence-flow-cell-varphi%3.2f-%s.png" % (varphi, name)
        file_name = FIGURE_DIR / name
        fig.savefig(file_name, dpi=300, transparent=True)
        plt.close(fig)


if __name__ == '__main__':
    # test_init_gas_pressure()
    print("Testing iterative...............")
    print(f"boundary_stabilization_delta = {BOUNDARY_STABILIZATION_DELTA:.5e}")
    # test_iterative()
    test_unstructured(k=1)
    test_unstructured(k=2)
    test_unstructured(k=3)
    test_unstructured(k=4)
