"""Drive the main compare-to-measurement memo-solver sweep."""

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

from flowcell.memo_flow_cell import MemoFlowCell, MemoIterationControls, MemoParameters
from flowcell.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


OUTPUT_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "compare_to_flow_cell")
THEORY_GUIDED_SIGMA_THETA = 0.9
THEORY_GUIDED_RHO = 0.5
THEORY_GUIDED_THETA_INITIAL = 0.0
THEORY_GUIDED_THETA_INCREMENT = 0.2
THEORY_GUIDED_MU_MIN = 0.0
THEORY_GUIDED_NU_MIN = 1.0e-10
THEORY_GUIDED_MIN_ALPHA = 2.0 ** -16


# Best-fit scales from compare_to_flow_cell/fit_two_phase_results.py.
FITTED_K_YY_SCALE = 0.76256173
FITTED_PI_SCALE = 0.76635462


def _controls() -> MemoIterationControls:
    return MemoIterationControls(
        parameter_update="auto",
        sigma_theta=THEORY_GUIDED_SIGMA_THETA,
        rho=THEORY_GUIDED_RHO,
        theta_initial=THEORY_GUIDED_THETA_INITIAL,
        theta_increment=THEORY_GUIDED_THETA_INCREMENT,
        mu_min=THEORY_GUIDED_MU_MIN,
        nu_min=THEORY_GUIDED_NU_MIN,
        min_alpha=THEORY_GUIDED_MIN_ALPHA,
    )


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
        params = MemoParameters(p_f__psig=Pfin, p_w__psig=Pws[i])
        params.scale()
        params.K_G *= FITTED_K_YY_SCALE
        params.K_L *= FITTED_K_YY_SCALE
        pi = FITTED_PI_SCALE * params.pi
        characteristic_flux_through_membrane = pi * params.p_f * params.l_x * params.l_y

        d = max(int(k) - 1, 0)
        controls = _controls()
        kls = MemoFlowCell(
            d=d,
            varphi=varphi,
            num_refinements=num_refinements,
            controls=controls,
            **params.make_kwargs(),
        )
        kls.assemble()

        try:
            solution = kls.solve()
            observables = kls.outlet_observables(solution)
            Ugas_sim_dimensional = observables.ug_out * characteristic_flux_through_membrane
            Uwater_sim_dimensional = observables.ul_out * characteristic_flux_through_membrane

            data["Vg out"][i] = np.nan
            data["Vl out"][i] = np.nan
            data["s out"][i] = observables.s_out
            data["Vg bot"][i] = np.nan
            data["Vl bot"][i] = np.nan

            data["Vg out mixed"][i] = Ugas_sim_dimensional
            data["Vl out mixed"][i] = Uwater_sim_dimensional
        except RuntimeError:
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
