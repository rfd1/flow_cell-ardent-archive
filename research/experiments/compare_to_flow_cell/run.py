"""Drive the main compare-to-flow-cell simulation sweep."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from petsc4py import PETSc


# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.flow_cell import (
    DEFAULT_BOUNDARY_STABILIZATION_DELTA,
    FlowCell,
    Parameters,
)
from flowcell.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.units import psig_to_Pa, R_SI_UNITS


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "compare_to_flow_cell")


# Best-fit scales from compare_to_flow_cell/fit_two_phase_results.py.
FITTED_K_YY_SCALE = 0.76256173
FITTED_PI_SCALE = 0.76635462


def main(file, num_points=10, k=3,
         varphi=0.1, num_refinements=4):
    df = pd.read_csv(file)
    Pfin = df['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df['Pw (psig)'].to_numpy()
    Pws = np.linspace(20., Pws.max(), num_points).tolist()
    Pws = np.array(sorted(Pws))[::-1]

    print(Pws)
    data = {
        "Pfin (psig)": np.full((len(Pws),), fill_value=Pfin),
        "Pw (psig)": Pws.copy(),
        "Vg out": np.zeros((len(Pws),)),
        "Vl out": np.zeros((len(Pws),)),
        "Vg bot": np.zeros((len(Pws),)),
        "Vl bot": np.zeros((len(Pws),)),
        "s out": np.zeros((len(Pws),)),
        "Vg out mixed": np.zeros((len(Pws),)),
        "Vl out mixed": np.zeros((len(Pws),)),
    }
    for i in range(len(Pws)):
        print("Pw = ", Pws[i])
        params = Parameters(p_f__psig=Pfin, p_w__psig=Pws[i])
        params.scale()
        params.K_yy = FITTED_K_YY_SCALE * params.K_yy
        pi = FITTED_PI_SCALE * params.pi
        characteristic_flux_through_membrane = pi * params.p_f * params.l_x * params.l_y

        kwargs = dict(k=k, varphi=varphi, **params.make_kwargs())
        kls = FlowCell(num_refinements=num_refinements,
                       structured=False,
                       boundary_stabilization_delta=DEFAULT_BOUNDARY_STABILIZATION_DELTA,
                       **kwargs)
        kls.assemble()

        try:
            P, Vg, Ug, s, Vs, Ul, L = kls.solve_iteratively()

            kls.compute_dimensionless_outlet_velocities(Ug, Ul)
            Ugas_sim_dimensional = kls.Ug_out*characteristic_flux_through_membrane
            Uwater_sim_dimensional = kls.Ul_out*characteristic_flux_through_membrane
            kls.compute_s_out(L)

            data["Vg out"][i] = np.nan
            data["Vl out"][i] = np.nan
            data["s out"][i] = kls.s_out
            data["Vg bot"][i] = np.nan
            data["Vl bot"][i] = np.nan

            data["Vg out mixed"][i] = Ugas_sim_dimensional
            data["Vl out mixed"][i] = Uwater_sim_dimensional
        except AssertionError:
            data["Vg out"][i] = np.nan
            data["Vl out"][i] = np.nan
            data["s out"][i] = np.nan
            data["Vg out mixed"][i] = np.nan
            data["Vl out mixed"][i] = np.nan

    df2 = pd.DataFrame(data)
    df2.to_csv(OUTPUT_DIR / "results.csv", index=False)


if __name__ == '__main__':
    main(DATA_DIR / "sept3_conditions.csv", num_points=10)
    # params = Parameters(p_f__psig=147., p_w__psig=30.)
    # kwargs = dict(k=1, varphi=1./10., **params.make_kwargs())
    # kls = FlowCell(N=80, **kwargs)
    # kls.assemble()
    # s, Pg = kls.solve_iteratively()
    # kls.smlve_mixed_iteratively(s, Pg)
    # rs = np.linspace(0.3, 0.7, 4)
    # ms = np.linspace(0.5, 0.95, 4)
    # rvals = []
    # mvals = []
    # objectives = []
    # for r in rs:
    #     for m in ms:
    #         try:
    #             objectives.append(evaluate_objective([r, m]))
    #             rvals.append(r)
    #             mvals.append(m)
    #         except AssertionError:
    #             continue

    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots()
    # img = ax.scatter(rvals, mvals, c=objectives)
    # fig.colorbar(img, ax=ax)
    # ax.set_xlabel("a")
    # ax.set_ylabel("b")
    # fig.savefig(os.path.join(BASE_DIR, "results.png"), dpi=300)
