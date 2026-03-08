from src.flow_cell import (
    DEFAULT_FLUX_REGULARIZATION_EPS,
    FlowCell,
    Parameters,
)
import time
import src.plot_solution as plot_solution
import pytest
import matplotlib.pyplot as plt
import numpy as np
from src.save_to_paraview import save_mixed_expanded
from dolfinx import default_scalar_type
from src.error import (error_L2_refined, error_H1_refined,
                       E_HQQ2_refined, E_flux_refined,
                       E_fluxonly, error_L2nodal_refined_coarse,
                       E_fluxonly_not_mixed_space,
                       error_L2nodal_refined)
from src.plot_convergence import compute_rate_and_plot
from dolfinx.fem import Function
from petsc4py import PETSc
import os
params = Parameters()
params.scale()


# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def make_errors_unstructured(**kwargs):
    num_refinements_min = 3
    num_refinements_max = 10
    kls_refined = FlowCell(
        num_refinements=num_refinements_max, **kwargs)
    kls_refined.print_dimensionless_parameters()
    kls_refined.assemble()
    P_r, Vg_r, Ug_r, s_r, Vs_r, Ul_r, Lr = kls_refined.solve_iteratively()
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
    for i in range(num_refinements_min, num_refinements_max):
        kls = FlowCell(num_refinements=i, **kwargs)
        kls.assemble()
        P, Vg, Ug, s, Vs, Ul, Lr = kls.solve_iteratively()
        result = kls.assess_wp_t2k(s, P, Vs, Vg)
        print("Refinement %i: Well-posedness result: %s" % (i, result))
        time.sleep(2.)
        result = kls.assess_wp_t1k(s, P, Vs, Vg)
        print("Refinement %i: Well-posedness2 result: %s" % (i, result))

        # kls.get_mass_balance_error(s, Pg)
        # E_N[i] = kls.E_N
        # E_W[i] = kls.E_W
        # Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.get_mass_balance_error_mixed(Ul, Ug, s, P)
        E_MBG[i - num_refinements_min] = kls.Eg_mixed
        E_MBL[i - num_refinements_min] = kls.El_mixed
        E_Ugbot[i - num_refinements_min] = kls.Eg_mixed_bot
        E_P[i-num_refinements_min] = error_L2_refined(P, P_r)
        E_Vg[i-num_refinements_min] = error_L2_refined(Vg, Vg_r)
        E_Ug[i-num_refinements_min] = error_L2_refined(Ug, Ug_r)
        E_dUg[i-num_refinements_min] = error_H1_refined(Ug, Ug_r)
        E_s[i-num_refinements_min] = error_L2_refined(s, s_r)
        E_Vs[i-num_refinements_min] = error_L2_refined(Vs, Vs_r)
        E_Ul[i-num_refinements_min] = error_L2_refined(Ul, Ul_r)
        E_dUl[i-num_refinements_min] = error_H1_refined(Ul, Ul_r)
        hs[i-num_refinements_min] = kls.h
        imap = Ul.function_space.dofmap.index_map  # Index map
        num_nodes[i-num_refinements_min] = imap.size_global  # Number of global nodes
        Ul_norm[i - num_refinements_min] = error_H1_refined(Ul, zero_r)

    return (E_P, E_Vg, E_Ug, E_dUg, E_s, E_Vs, E_Ul, E_dUl, hs, num_nodes,
            E_MBG, E_MBL, E_Ugbot, Ul_norm)


def test_unstructured(varphi=0.1, k=1):
    params = Parameters()
    params.scale()
    kwargs = dict(
        k=k,
        varphi=varphi,
        structured=False,
        flux_regularization_eps=DEFAULT_FLUX_REGULARIZATION_EPS,
        **params.make_kwargs(),
    )
    (E_P, E_Vg, E_Ug, E_dUg, E_s, E_Vs, E_Ul, E_dUl, hs, num_nodes,
     E_MBG, E_MBL, E_Ugbot, Ul_norm) = make_errors_unstructured(N=8, **kwargs)

    file = os.path.join(
        PROJECT_ROOT, "out", "output-flowcell-phi=%3.2f-k=%i-unstructured.csv" % (varphi, k)
    )
    with open(file, "w") as f:
        f.write("h-min,P,Vg,Ug,dUg,s,Vs,Ul,dUl,Nv,E_MBG,E_MBL,E_Ugbot,Ul_norm\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n" % (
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
        slope, error = compute_rate_and_plot(num_nodes, err, ax=ax)
        print(f"Slope of {name} is {slope}, error is {error}")

        ax.grid()
        ax.set_xlabel("$h:=1/N$")
        ax.set_ylabel("Error")
        fig.subplots_adjust(left=0.18)
        name = "convergence-flow-cell-varphi%3.2f-%s.png" % (varphi, name)
        file_name = os.path.join(PROJECT_ROOT, "latex", name)
        fig.savefig(file_name, dpi=300, transparent=True)
        plt.close(fig)


if __name__ == '__main__':
    # test_init_gas_pressure()
    print("Testing iterative...............")
    # test_iterative()
    test_unstructured(k=1)
    test_unstructured(k=2)
    test_unstructured(k=3)
    test_unstructured(k=4)
