import pandas as pd
import os, sys
import numpy as np
from scipy.optimize import minimize_scalar
from petsc4py import PETSc

# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)

sys.path.insert(0, PROJECT_ROOT)

from src.units import R_SI_UNITS
from src.units import psig_to_Pa
from src.flow_cell import Parameters, FlowCell


def objective(x, k=3, varphi=0.1, num_refinements=4):
    kappa = x

    df_exp = pd.read_csv(os.path.join(BASE_DIR, "data", "sept3.csv"))
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas  # mol/s
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1. / 18.02  # mol/s
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    Pfin = df_exp['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df_exp['Pw (psig)'].to_numpy()
    objective = 0.

    for i in range(3):
        print('Pws:', Pws[i*3:(i+1)*3])
        Pw = np.mean(Pws[i*3:(i+1)*3])
        u_g = np.mean(u_gas[i*3:(i+1)*3])
        u_w = np.mean(u_water[i*3:(i+1)*3])

        params = Parameters(p_f__psig=Pfin, p_w__psig=Pw)
        params.k_yy = kappa*params.k_yy
        params.scale()
        kwargs = dict(k=k, varphi=varphi, **params.make_kwargs())
        kls = FlowCell(num_refinements=num_refinements, structured=False, **kwargs)
        kls.assemble()

        P, Vg, Ug, s, Vs, Ul, L = kls.solve_iteratively()

        velocity_scale = params.p_f*params.p_f/(params.mu_g*R_SI_UNITS*params.T)*params.h*params.k_yy
        Uwater_dimensionless = u_g / velocity_scale
        Ugas_dimensionless = u_w / velocity_scale
        kls.compute_dimensionless_outlet_velocities(Ug, Ul)
        Ugas_sim = params.beta/params.K_yy*kls.Ug_out
        Uwater_sim = params.beta/params.K_yy*kls.Ul_out
        objective += np.abs(Ugas_sim - Ugas_dimensionless)
        objective += np.abs(Uwater_sim - Uwater_dimensionless)

    print("Objective, x:", objective, x)
    return objective


if __name__ == "__main__":
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(objective, bounds=(1.1, 1.3), method='bounded')

    print(res)
    print("Optimal kappa:", res.x)
    print("Objective function value:", res.fun)
