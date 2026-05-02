"""Run the gas-only convergence study and save derived error tables."""

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d._legacy import warn_legacy_script
from dolfinx import fem
import pytest
import matplotlib.pyplot as plt
import numpy as np
from dolfinx import default_scalar_type
from flowcell_1d.flow_cell import Parameters
from flowcell_1d.gas_flow_only import VaporOnly
from flowcell_1d.error import (error_L2_refined,
                       E_HQQ2_refined, E_flux_refined,
                       E_fluxonly,
                       E_fluxonly_not_mixed_space,
                       E_L2squaredonly)
from flowcell_1d.plot_convergence import compute_rate_and_plot
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
import os


warn_legacy_script(
    name="scripts/run_gas_flow_convergence.py",
    replacement=(
        "scripts/run_memo_manufactured_convergence.py or "
        "scripts/run_flow_cell_unstructured_convergence.py"
    ),
    detail="This script still depends on the legacy flowcell_1d.flow_cell solver.",
)


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)


def make_errors(**kwargs):
    kwargs['structured'] = False
    N_0 = 4
    num_refinements_max = 4
    kls_refined = VaporOnly(
        N=N_0, num_refinements=num_refinements_max, **kwargs)
    kls_refined.assemble()
    solution_refined = kls_refined.solve()
    P_ref, V_ref, U_ref = solution_refined.split()

    del kls_refined

    E_Pg = np.zeros(num_refinements_max, dtype=default_scalar_type)
    E_V = E_Pg.copy()
    E_U = E_Pg.copy()
    E_divU = E_Pg.copy()
    hs = E_Pg.copy()
    for i in range(num_refinements_max):
        kls = VaporOnly(N=N_0, num_refinements=i, **kwargs)
        kls.assemble()

        solution = kls.solve()
        P, V, U = solution.split()

        E_Pg[i] = error_L2_refined(P, P_ref)
        E_V[i] = E_L2squaredonly(solution, solution_refined)
        E_U[i] = E_fluxonly(solution, solution_refined, L2=True)
        E_divU[i] = E_fluxonly(solution, solution_refined, L2=False)
        hs[i] = kls.h

    return (E_U, E_divU, E_Pg, E_V, hs)


def test():
    params = Parameters()
    params.scale()
    print(params.K_g)
    (E_U, E_divU, E_Pg, E_V, hs) = make_errors(
        Kg_xx=params.K_g[0, 0],
        Kg_yy=params.K_g[1, 1],
        P_out=params.P_out
    )

    file = SIMULATION_DIR / "vapor-only.csv"
    with open(file, "w") as f:
        f.write("h,Pg,V,U,divU\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e\n" % (
                    hs[i], E_Pg[i], E_V[i], E_U[i], E_divU[i]
                )
            )

    for (err, name) in [
        (E_Pg, "Pg"),
        (E_V, "V"),
        (E_U, "U"),
        (E_divU, "divU"),
    ]:
        fig, ax = plt.subplots()
        slope, error = compute_rate_and_plot(hs, err, ax=ax)
        print(f"Slope of {name} is {slope}, error is {error}")


if __name__ == '__main__':
    test()
