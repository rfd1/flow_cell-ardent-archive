from src.flow_cell import FlowCell, Parameters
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
import os
params = Parameters()
params.scale()


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def make_errors_unstructured(**kwargs):
    N_0 = 4
    num_refinements_max = 8
    kls_refined = FlowCell(
        N=N_0, num_refinements=num_refinements_max, **kwargs)
    kls_refined.print_dimensionless_parameters()
    kls_refined.assemble()
    s_refined, Pg_refined = kls_refined.solve_iteratively()
    UgN_refined, UgW_refined, Ul_refined = kls_refined.solve_mixed_iteratively(
        s_refined, Pg_refined)

    kls = FlowCell(N=N_0, num_refinements=0, **kwargs)
    kls.assemble()
    s_coarse, Pg_coarse = kls.solve_iteratively()

    E_Pg = np.zeros(num_refinements_max, dtype=default_scalar_type)
    E_Pg_nodal = E_Pg.copy()
    E_Ug = E_Pg.copy()
    E_divUg = E_Pg.copy()
    E_divUl = E_Pg.copy()
    E_s = E_Pg.copy()
    E_s_nodal = E_Pg.copy()
    E_dPg = E_Pg.copy()
    E_ds = E_Pg.copy()
    E_Ul = E_Pg.copy()
    E_UgN = E_Pg.copy()
    E_UgW = E_Pg.copy()
    E_N = E_Pg.copy()
    E_W = E_Pg.copy()
    E_Eg_mixed = E_Pg.copy()
    E_Eg_mixed_bot = E_Pg.copy()
    E_El_mixed = E_Pg.copy()
    hs = E_Pg.copy()
    num_nodes = E_Pg.copy()
    for i in range(num_refinements_max):
        kls = FlowCell(N=N_0, num_refinements=i, **kwargs)
        kls.assemble()
        s, Pg = kls.solve_iteratively()
        kls.get_mass_balance_error(s, Pg)
        E_N[i] = kls.E_N
        E_W[i] = kls.E_W
        UgN, UgW, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.get_mass_balance_error_mixed(Ul, UgN, UgW, s, Pg)
        E_Eg_mixed[i] = kls.Eg_mixed
        E_El_mixed[i] = kls.El_mixed
        E_Eg_mixed_bot[i] = kls.Eg_mixed_bot
        E_Pg[i] = error_L2_refined(Pg, Pg_refined)
        E_s[i] = error_L2_refined(s, s_refined)
        E_dPg[i] = error_H1_refined(Pg, Pg_refined)
        E_ds[i] = error_H1_refined(s, s_refined)
        E_UgN[i] = error_L2_refined(UgN, UgN_refined)
        E_UgW[i] = error_L2_refined(UgW, UgW_refined)
        E_Ul[i] = error_L2_refined(Ul, Ul_refined)
        # E_Ug[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=True)
        # E_Ul[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=True)
        # E_divUg[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=False)
        # E_divUl[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=False)
        if 'k' not in kwargs.keys() or kwargs['k'] == 1:
            E_Pg_nodal[i] = error_L2nodal_refined_coarse(Pg_coarse, Pg, Pg_refined, ord=None)
            E_s_nodal[i] = error_L2nodal_refined_coarse(s_coarse, s, s_refined, ord=None)
        hs[i] = kls.h
        imap = Pg.function_space.dofmap.index_map  # Index map
        num_nodes[i] = imap.size_global  # Number of global nodes

    return (E_Pg, E_s, E_dPg, E_ds, E_UgN, E_Ul, E_divUg, E_divUl, hs,
            E_N, E_W, E_Eg_mixed, E_El_mixed, E_Eg_mixed_bot,
            E_Pg_nodal, E_s_nodal, num_nodes, E_UgW)


def test_unstructured(varphi=1./10., k=1):
    params = Parameters()
    params.scale()
    kwargs = dict(k=k, varphi=varphi, structured=False, **params.make_kwargs())
    (E_Pg, E_s, E_dPg, E_ds,
     E_UgN, E_Ul, E_divUg, E_divUl, hs,
     E_N, E_W, Eg_mixed, El_mixed, Eg_mixed_bot,
     E_Pg_nodal, E_s_nodal, num_nodes,
     E_UgW) = make_errors_unstructured(**kwargs)

    file = os.path.join(
        PROJECT_ROOT, "out", "output-flowcell-phi=%3.2f-k=%i-unstructured.csv" % (varphi, k)
    )
    with open(file, "w") as f:
        f.write("h-min,Pg,s,dPg,ds,UgN,UgW,Ul,divUg,divUl,EW,EN,Elmixed,Egmixed,Egmixed-bot,Pgnodal,snodal,Nv\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n" % (
                    hs[i], E_Pg[i], E_s[i], E_dPg[i], E_ds[i],
                    E_UgN[i], E_UgW[i], E_Ul[i], E_divUg[i], E_divUl[i],
                    E_W[i], E_N[i], El_mixed[i], Eg_mixed[i],
                    Eg_mixed_bot[i], E_Pg_nodal[i], E_s_nodal[i],
                    num_nodes[i]
                )
            )

    for (err, name) in [
        (E_Pg, "Pg"),
        (E_s, "s"),
        (E_dPg, "dPg"),
        (E_ds, "ds"),
        # (E_Ug, "Ug"),
        # (E_Ul, "Ul"),
        # (E_divUg, "divUg"),
        # (E_divUl, "divUl")
    ]:
        fig, ax = plt.subplots()
        slope, error = compute_rate_and_plot(hs, err, ax=ax)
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
    test_unstructured()
