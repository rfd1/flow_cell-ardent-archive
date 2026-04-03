from pathlib import Path
import sys

import pandas as pd
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt

DIR_NAME = Path(__file__).resolve().parent
PROJECT_ROOT = DIR_NAME.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.units import SI_to_GPU
from flowcell.units import psig_to_Pa
from flowcell._legacy import warn_legacy_script
from flowcell.flow_cell import Parameters
from flowcell.gas_flow_only import VaporOnly


warn_legacy_script(
    name="research/experiments/compare_to_flow_cell/get_gas_results.py",
    replacement=(
        "research/experiments/compare_to_flow_cell/run.py or "
        "research/experiments/compare_to_flow_cell/fit_two_phase_results.py"
    ),
    detail="This helper still depends on the archived gas-only flowcell.flow_cell workflow.",
)


df = pd.read_csv(DATA_DIR / "sept3-gas-only.csv")

V_g__m3_s = df["Vgas (mL)"] / df["tgas (s)"] * 1e-6
d_g = psig_to_Pa(0.)/8.314/298.  # mol/m^3
V_g = d_g*V_g__m3_s
print(df['Vgas (mL)'])
print(V_g*1000.)
# quit()

# now we simulate


def objective(x):
    i_meas = 2
    params = Parameters(p_out__psig=0., p_f__psig=df['Pfin (psig)'][i_meas],
                        p_w__psig=df['Pw (psig)'][i_meas])
    # modify default values
    params.pi = params.pi*x[0]
    params.k_g = params.k_l
    params.k_g[0, 0] = params.k_l[1, 1]*x[1]
    params.k_g[1, 1] = params.k_l[1, 1]*x[1]
    params.scale()
    kls = VaporOnly(N=4, num_refinements=1, structured=False,
                    P_out=params.P_out, Kg_xx=params.K_g[0, 0],
                    Kg_yy=params.K_g[1, 1], varphi=0.10, k=1)
    kls.assemble()

    results = kls.solve()
    Pg, V, U = results.split()
    V_g_sim = kls.calculate_exit_flowrate(
        U, params.l_x, params.l_y, params.pi, params.p_f)
    V_g.mean()
    P_bottom_sim = kls.calculate_bottom_pressure(Pg)
    return np.abs(P_bottom_sim - params.P_w) \
        + np.abs(V_g_sim - V_g[i_meas])/V_g[i_meas]


from scipy.optimize import minimize
res = minimize(objective, np.array([0.8, 1.0]), bounds=((0.1, 2.), (0.01, 100.)),
               method='Nelder-Mead')


print(res)
# print("Optimal K_g:", res.x*100.)
# kls.K_g.value[0, 0] = res.x*100.
# kls.K_g.value[1, 1] = res.x*100.
# print(kls.Pg_old.x.array.max(), kls.Pg_old.x.array.min())
# results = kls.solve()
# Pg, V, U = results.split()
# V_g_sim = kls.calculate_exit_flowrate(
#     U, params.l_x, params.l_y, params.pi, params.p_f)
# Vg2 = V_g_sim / params.pi
# print("Relative permeance is: ", V_g_sim / V_g.mean())
# print("V_g_sim", V_g_sim, "V_g_exp", V_g.mean(), "V_g_exp_std:", V_g.std(),
#       "V_g_sim - exp:", V_g_sim - V_g.mean())
# print("Pressure drop:", kls.Pg_old.x.array.max(), kls.Pg_old.x.array.min())
# K_yy = kls.K_g.value[0, 0]
# k_yy = K_yy*params.mu_g*params.l_y*params.l_y*params.pi/params.d_f/params.h
# print("kyy", k_yy)


# # n = 20
# # xs = np.linspace(0.01, 2., n)
# # vals = np.zeros_like(xs)
# # for i in range(n):
# #     vals[i] = objective(xs[i])

# # fig, ax = plt.subplots()
# # ax.plot(xs, vals)
# # ax.plot(xs, np.ones_like(xs)*V_g.mean(), 'k--')
# # ax.set_xlabel("K_g")
# # ax.set_ylabel("Objective function")
# # fig.savefig("Kg.png", dpi=300, transparent=True)
"""Estimate gas-flow calibration targets from tracked experiment datasets."""
