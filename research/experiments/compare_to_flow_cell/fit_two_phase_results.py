from pathlib import Path
import sys

import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
from petsc4py import PETSc

# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.units import R_SI_UNITS
from flowcell.units import psig_to_Pa
from flowcell.flow_cell import (
    DEFAULT_BOUNDARY_STABILIZATION_DELTA,
    FlowCell,
    Parameters,
)


def objective(x, k=3, varphi=0.1, num_refinements=4):
    K_yy_scale = x[0]
    pi_scale = x[1]

    df_exp = pd.read_csv(DATA_DIR / "sept3.csv")
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas  # mol/s
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1. / 18.02  # mol/s
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    Pfin = df_exp['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df_exp['Pw (psig)'].to_numpy()
    # objective = 0.

    max_err_gas = 0.
    max_err_water = 0.
    for i in range(3):
        print('Pws:', Pws[i*3:(i+1)*3])
        Pw = np.mean(Pws[i*3:(i+1)*3])
        u_g = np.mean(u_gas[i*3:(i+1)*3])
        u_w = np.mean(u_water[i*3:(i+1)*3])

        params = Parameters(p_f__psig=Pfin, p_w__psig=Pw)
        params.scale()
        params.K_yy *= K_yy_scale
        kwargs = dict(k=k, varphi=varphi, **params.make_kwargs())
        kls = FlowCell(
            num_refinements=num_refinements,
            structured=False,
            boundary_stabilization_delta=DEFAULT_BOUNDARY_STABILIZATION_DELTA,
            **kwargs,
        )
        kls.assemble()

        P, Vg, Ug, s, Vs, Ul, L = kls.solve_iteratively()

        pi = params.pi * pi_scale
        characteristic_flux_through_membrane = pi * params.p_f * params.l_x * params.l_y
        Uwater_dimensionless = u_w / characteristic_flux_through_membrane
        Ugas_dimensionless = u_g / characteristic_flux_through_membrane
        kls.compute_dimensionless_outlet_velocities(Ug, Ul)
        err_gas = Ugas_dimensionless - kls.Ug_out
        err_water = Uwater_dimensionless - kls.Ul_out
        max_err_gas = max(max_err_gas, np.abs(err_gas))
        max_err_water = max(max_err_water, np.abs(err_water))
        # objective += 10.*np.abs(Ugas_dimensionless - kls.Ug_out)
        # objective += np.abs(Uwater_dimensionless - kls.Ul_out)

    objective = max_err_gas + max_err_water
    print("Objective, x:", objective, x)
    return objective


if __name__ == "__main__":
    from scipy.optimize import minimize
    res = minimize(objective, [0.76159148, 0.76763021], method='Nelder-Mead',
                   bounds=[(0.7, 0.8), (0.75, 0.9)],)

    print(res)
    print("Optimal kappa:", res.x)
    print("Objective function value:", res.fun)
"""Fit selected two-phase model scales against tracked experiment data."""
