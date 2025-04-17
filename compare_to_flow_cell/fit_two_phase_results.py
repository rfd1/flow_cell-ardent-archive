import pandas as pd
import os, sys
import numpy as np
from scipy.optimize import minimize_scalar
from src.units import SI_to_GPU
import matplotlib.pyplot as plt
from src.units import psig_to_Pa
from src.flow_cell import Parameters, FlowCell
from src.gas_flow_only import VaporOnly
from petsc4py import PETSc

# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def objective(x):
    kappa = x[0]
    pi_scale = x[1]

    df_exp = pd.read_csv(os.path.join(BASE_DIR, "data", "sept3.csv"))
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1. / 18.02
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    Pfin = df_exp['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df_exp['Pw (psig)'].to_numpy()
    objective = 0.

    Vgs, Vls = [], []
    for i in range(3):
        print('Pws:', Pws[i*3:(i+1)*3])
        Pw = np.mean(Pws[i*3:(i+1)*3])
        u_g = np.mean(u_gas[i*3:(i+1)*3])
        u_w = np.mean(u_water[i*3:(i+1)*3])

        params = Parameters(p_f__psig=Pfin, p_w__psig=Pw)
        params.pi = pi_scale*params.pi
        params.k_l = kappa*params.k_l
        params.k_g = kappa*params.k_l
        params.scale()
        kwargs = dict(k=1, varphi=1./10., **params.make_kwargs())
        kls = FlowCell(N=4, num_refinements=2, structured=False, **kwargs)
        kls.assemble()

        s, Pg = kls.solve_iteratively()
        Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.compute_stream_info_mixed(Ug, Ul, params.L, params.p_f,
                                      params.l_x, params.pi)

        objective += np.abs(kls.Vg_out - u_g)/u_g
        objective += np.abs(kls.Vl_out - u_w)/u_w
        Vgs.append(kls.Vg_out)
        Vls.append(kls.Vl_out)

    print("Objective, x:", objective, x)
    return objective


from scipy.optimize import minimize
res = minimize(objective, np.array([0.7850858, 0.7432387]),
               bounds=((0.1, 10), (0.5, 3.)),
               method='Nelder-Mead')

print(res)
print("Optimal kappa:", res.x)
# kappas = np.linspace(0.1, 0.3, 5)
# objectives = np.zeros_like(kappas)
# for i in range(len(kappas)):
#     try:
#         objectives[i] = objective(kappas[i])
#     except AssertionError:
#         print("AssertionError for kappa:", kappas[i])
#         objectives[i] = np.inf

# fig, ax = plt.subplots()
# ax.plot(kappas, objectives)
# # ax.plot(kappas, np.ones_like(kappas)*0.1, 'k--')
# ax.set_xlabel("kappa")
# ax.set_ylabel("Objective function")
# fig.savefig("kappa.png", dpi=300, transparent=True)
# # kls.K_g.value[0, 0] = res.x*100.
# # kls.K_g.value[1, 1] = res.x*100.
# # print(kls.Pg_old.x.array.max(), kls.Pg_old.x.array.min())
# # results = kls.solve()
# # Pg, V, U = results.split()
# # V_g_sim = kls.calculate_exit_flowrate(
# #     U, params.l_x, params.l_y, params.pi, params.p_f)
# # Vg2 = V_g_sim / params.pi
# # print("Relative permeance is: ", V_g_sim / V_g.mean())
# # print("V_g_sim", V_g_sim, "V_g_exp", V_g.mean(), "V_g_exp_std:", V_g.std(),
# #       "V_g_sim - exp:", V_g_sim - V_g.mean())
# # print("Pressure drop:", kls.Pg_old.x.array.max(), kls.Pg_old.x.array.min())
# # K_yy = kls.K_g.value[0, 0]
# # k_yy = K_yy*params.mu_g*params.l_y*params.l_y*params.pi/params.d_f/params.h
# # print("kyy", k_yy)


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
