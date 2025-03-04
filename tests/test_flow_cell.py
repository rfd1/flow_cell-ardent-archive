from src.flow_cell import FlowCell, Parameters
import pytest
import matplotlib.pyplot as plt
import numpy as np
from src.save_to_paraview import save_mixed_expanded
from dolfinx import default_scalar_type
from src.error import (error_L2_refined, error_H1_refined,
                       E_HQQ2_refined, E_flux_refined,
                       E_fluxonly,
                       E_fluxonly_not_mixed_space,
                       error_L2nodal_refined)
from src.plot_convergence import compute_rate_and_plot
import os
params = Parameters()
params.scale()


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def test_init_gas_pressure():
    with pytest.raises(AssertionError):
        FlowCell(N=26, varphi=1./4.)

    FlowCell(N=80, varphi=1./4.)
    FlowCell(N=26, varphi=1./2.)


def make_errors_iterative(**kwargs):
    kls_refined = FlowCell(N=320, **kwargs)
    kls_refined.assemble()
    s_refined, Pg_refined = kls_refined.solve_iteratively()
    Ug_refined, Ul_refined = kls_refined.solve_mixed_iteratively(s_refined, Pg_refined)
    del kls_refined

    Ns = [20, 40, 80, 160]
    E_Pg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Pg_nodal = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Ug = np.zeros(len(Ns), dtype=default_scalar_type)
    E_divUg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_s = np.zeros(len(Ns), dtype=default_scalar_type)
    E_s_nodal = np.zeros(len(Ns), dtype=default_scalar_type)
    E_dPg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_ds = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Ul = np.zeros(len(Ns), dtype=default_scalar_type)
    E_divUl = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_El = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg_mixed = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg_mixed_bot = np.zeros(len(Ns), dtype=default_scalar_type)
    E_El_mixed = np.zeros(len(Ns), dtype=default_scalar_type)
    hs = np.zeros(len(Ns), dtype=np.float64)
    for i, N in enumerate(Ns):
        kls = FlowCell(N=N, **kwargs)
        kls.assemble()
        s, Pg = kls.solve_iteratively()
        kls.get_mass_balance_error(s, Pg)
        E_Eg[i] = kls.Eg
        E_El[i] = kls.El
        Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.get_mass_balance_error_mixed(Ul, Ug, s, Pg)
        E_Eg_mixed[i] = kls.Eg_mixed
        E_El_mixed[i] = kls.El_mixed
        E_Eg_mixed_bot[i] = kls.Eg_mixed_bot
        E_Pg[i] = error_L2_refined(Pg, Pg_refined)
        E_s[i] = error_L2_refined(s, s_refined)
        E_dPg[i] = error_H1_refined(Pg, Pg_refined)
        E_ds[i] = error_H1_refined(s, s_refined)
        E_Ug[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=True)
        E_Ul[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=True)
        E_divUg[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=False)
        E_divUl[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=False)
        E_Pg_nodal[i] = error_L2nodal_refined(Pg, Pg_refined, ord=np.inf)
        E_s_nodal[i] = error_L2nodal_refined(s, s_refined, ord=np.inf)
        hs[i] = 1. / Ns[i]

    return (E_Pg, E_s, E_dPg, E_ds, E_Ug, E_Ul, E_divUg, E_divUl, hs,
            E_Eg, E_El, E_Eg_mixed, E_El_mixed, E_Eg_mixed_bot,
            E_Pg_nodal, E_s_nodal)


def test_iterative(varphi=1./10., k=1):
    params = Parameters()
    params.scale()
    kwargs = dict(k=k, varphi=varphi, **params.make_kwargs())
    (E_Pg, E_s, E_dPg, E_ds,
     E_Ug, E_Ul, E_divUg, E_divUl, hs,
     E_Eg, E_El, Eg_mixed, El_mixed, Eg_mixed_bot,
     E_Pg_nodal, E_s_nodal) = make_errors_iterative(**kwargs)

    file = os.path.join(
        PROJECT_ROOT, "out", "output-flowcell-phi=%3.2f-k=%i.csv" % (varphi, k)
    )
    with open(file, "w") as f:
        f.write("h,Pg,s,dPg,ds,Ug,Ul,divUg,divUl,El,Eg,Elmixed,Egmixed,Egmixed-bot,Pgnodal,snodal\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n" % (
                    hs[i], E_Pg[i], E_s[i], E_dPg[i], E_ds[i],
                    E_Ug[i], E_Ul[i], E_divUg[i], E_divUl[i],
                    E_El[i], E_Eg[i], El_mixed[i], Eg_mixed[i],
                    Eg_mixed_bot[i], E_Pg_nodal[i], E_s_nodal[i]
                )
            )

    for (err, name) in [
        (E_Pg, "Pg"),
        (E_s, "s"),
        (E_dPg, "dPg"),
        (E_ds, "ds"),
        (E_Ug, "Ug"),
        (E_Ul, "Ul"),
        (E_divUg, "divUg"),
        (E_divUl, "divUl")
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


def make_errors_unstructured(**kwargs):
    kls_refined = FlowCell(N=32, **kwargs)
    kls_refined.assemble()
    s_refined, Pg_refined = kls_refined.solve_iteratively()
    Ug_refined, Ul_refined = kls_refined.solve_mixed_iteratively(s_refined, Pg_refined)
    del kls_refined

    Ns = [8, 9, 10, 11, 12, 13]
    E_Pg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Pg_nodal = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Ug = np.zeros(len(Ns), dtype=default_scalar_type)
    E_divUg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_s = np.zeros(len(Ns), dtype=default_scalar_type)
    E_s_nodal = np.zeros(len(Ns), dtype=default_scalar_type)
    E_dPg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_ds = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Ul = np.zeros(len(Ns), dtype=default_scalar_type)
    E_divUl = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg = np.zeros(len(Ns), dtype=default_scalar_type)
    E_El = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg_mixed = np.zeros(len(Ns), dtype=default_scalar_type)
    E_Eg_mixed_bot = np.zeros(len(Ns), dtype=default_scalar_type)
    E_El_mixed = np.zeros(len(Ns), dtype=default_scalar_type)
    hs = np.zeros(len(Ns), dtype=np.float64)
    for i, N in enumerate(Ns):
        kls = FlowCell(N=N, **kwargs)
        kls.assemble()
        s, Pg = kls.solve_iteratively()
        kls.get_mass_balance_error(s, Pg)
        E_Eg[i] = kls.Eg
        E_El[i] = kls.El
        Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.get_mass_balance_error_mixed(Ul, Ug, s, Pg)
        E_Eg_mixed[i] = kls.Eg_mixed
        E_El_mixed[i] = kls.El_mixed
        E_Eg_mixed_bot[i] = kls.Eg_mixed_bot
        E_Pg[i] = error_L2_refined(Pg, Pg_refined)
        E_s[i] = error_L2_refined(s, s_refined)
        E_dPg[i] = error_H1_refined(Pg, Pg_refined)
        E_ds[i] = error_H1_refined(s, s_refined)
        E_Ug[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=True)
        E_Ul[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=True)
        E_divUg[i] = E_fluxonly_not_mixed_space(Ug, Ug_refined, L2=False)
        E_divUl[i] = E_fluxonly_not_mixed_space(Ul, Ul_refined, L2=False)
        # E_Pg_nodal[i] = error_L2nodal_refined(Pg, Pg_refined, ord=np.inf)
        # E_s_nodal[i] = error_L2nodal_refined(s, s_refined, ord=np.inf)
        hs[i] = kls.h

    return (E_Pg, E_s, E_dPg, E_ds, E_Ug, E_Ul, E_divUg, E_divUl, hs,
            E_Eg, E_El, E_Eg_mixed, E_El_mixed, E_Eg_mixed_bot,
            E_Pg_nodal, E_s_nodal)


def test_unstructured(varphi=1./10., k=1):
    params = Parameters()
    params.scale()
    kwargs = dict(k=k, varphi=varphi, structured=False, **params.make_kwargs())
    (E_Pg, E_s, E_dPg, E_ds,
     E_Ug, E_Ul, E_divUg, E_divUl, hs,
     E_Eg, E_El, Eg_mixed, El_mixed, Eg_mixed_bot,
     E_Pg_nodal, E_s_nodal) = make_errors_unstructured(**kwargs)

    file = os.path.join(
        PROJECT_ROOT, "out", "output-flowcell-phi=%3.2f-k=%i-unstructured.csv" % (varphi, k)
    )
    with open(file, "w") as f:
        f.write("h,Pg,s,dPg,ds,Ug,Ul,divUg,divUl,El,Eg,Elmixed,Egmixed,Egmixed-bot,Pgnodal,snodal\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e,%e\n" % (
                    hs[i], E_Pg[i], E_s[i], E_dPg[i], E_ds[i],
                    E_Ug[i], E_Ul[i], E_divUg[i], E_divUl[i],
                    E_El[i], E_Eg[i], El_mixed[i], Eg_mixed[i],
                    Eg_mixed_bot[i], E_Pg_nodal[i], E_s_nodal[i]
                )
            )

    for (err, name) in [
        (E_Pg, "Pg"),
        (E_s, "s"),
        (E_dPg, "dPg"),
        (E_ds, "ds"),
        (E_Ug, "Ug"),
        (E_Ul, "Ul"),
        (E_divUg, "divUg"),
        (E_divUl, "divUl")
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
    test_init_gas_pressure()
    print("Testing iterative...............")
    # test_iterative()
    test_unstructured()
