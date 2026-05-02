"""Run the liquid-water-only convergence study and summarize errors."""

from flowcell_1d.flow_cell import FlowCell, Parameters
from flowcell_1d._legacy import warn_legacy_script
from dolfinx import fem
import pytest
import matplotlib.pyplot as plt
import numpy as np
from dolfinx import default_scalar_type
from flowcell_1d.liquid_water_flow import LiquidWater
from flowcell_1d.error import (error_L2_refined,
                       E_HQQ2_refined, E_flux_refined,
                       E_fluxonly,
                       E_fluxonly_not_mixed_space)
from flowcell_1d.plot_convergence import compute_rate_and_plot
from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir
import os


warn_legacy_script(
    name="scripts/run_liquid_water_convergence.py",
    replacement=(
        "scripts/run_memo_manufactured_convergence.py or "
        "scripts/run_flow_cell_unstructured_convergence.py"
    ),
    detail="This single-phase script still depends on the legacy flowcell_1d.flow_cell solver.",
)


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)


def make_errors(**kwargs):
    kls_refined = LiquidWater(128, **kwargs)
    kls_refined.assemble()
    Q_refined = kls_refined.problem.solve()
    U_ref, P_r = Q_refined.split()

    del kls_refined

    Ns = np.array([4, 8, 16, 32, 64])
    hs = 1./Ns
    E_U = np.zeros_like(Ns, dtype=np.float64)
    E_divU = E_U.copy()
    E_P = E_U.copy()
    for i, N in enumerate(Ns):
        kls = LiquidWater(N=N)
        kls.assemble()
        Q = kls.problem.solve()
        U, P = Q.split()
        kls.calculate_exit_flowrate(U)

        E_U[i] = E_fluxonly_not_mixed_space(U, U_ref)
        E_divU[i] = E_fluxonly_not_mixed_space(U, U_ref, L2=False)
        E_P[i] = error_L2_refined(P, P_r)

    return (E_U, E_divU, E_P, hs, Ns)


def test():
    Kl_xx = 0.5
    Kl_yy = 0.1
    (E_U, E_divU, E_P, hs, Ns) = make_errors(flow_along_y_direction=True, Kl_xx=Kl_xx, Kl_yy=Kl_yy)

    file = SIMULATION_DIR / "liquid-only-y.csv"
    with open(file, "w") as f:
        f.write("h,P,U,divU,N\n")
        for i in range(len(hs)):
            f.write(
                "%e,%e,%e,%e,%e\n" % (
                    hs[i], E_P[i], E_U[i], E_divU[i], Ns[i]
                )
            )

    for (err, name) in [
        (E_P, "P"),
        (E_U, "U"),
        (E_divU, "divU"),
    ]:
        fig, ax = plt.subplots()
        slope, error = compute_rate_and_plot(hs, err, ax=ax)
        print(f"Slope of {name} is {slope}, error is {error}")


if __name__ == '__main__':
    test()
