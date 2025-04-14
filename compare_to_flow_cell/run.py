from src.flow_cell import FlowCell, Parameters
from src.units import psig_to_Pa
import numpy as np
import os
import pandas as pd
from petsc4py import PETSc

# better error handling
PETSc.Sys.pushErrorHandler('python')


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def evaluate_objective(x):

    df_exp = pd.read_csv(os.path.join(BASE_DIR, "data", "sept3.csv"))
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df_exp["Vgas (mL)"] / df_exp["tgas (s)"] * d_gas
    u_water = df_exp["Vwater (mL)"] / df_exp["twater (s)"] * 1. / 18.02
    u_gas = u_gas.to_numpy()
    u_water = u_water.to_numpy()

    Pfin = df_exp['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df_exp['Pw (psig)'].to_numpy()
    objective = 0.

    params = Parameters(p_f__psig=Pfin, p_w__psig=Pws[0], r_bar=x[0], b=x[1])
    kwargs = dict(k=1, varphi=1./10., **params.make_kwargs())
    kls = FlowCell(N=4, num_refinements=1, structured=False, **kwargs)
    kls.assemble()

    for i in range(3):
        print('Pws:', Pws[i*3:(i+1)*3])
        Pw = np.mean(Pws[i*3:(i+1)*3])
        u_g = np.mean(u_gas[i*3:(i+1)*3])
        u_w = np.mean(u_water[i*3:(i+1)*3])

        kls.P_w.value = Pw

        s, Pg = kls.solve_iteratively()
        Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
        kls.compute_stream_info_mixed(Ug, Ul, params.L, params.p_f,
                                      params.l_x, params.pi)

        objective += np.abs(kls.Vg_out - u_g)/u_g
        objective += np.abs(kls.Vl_out - u_w)/u_w

    return objective


def main(file, num_points=10):
    df = pd.read_csv(file)
    Pfin = df['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df['Pw (psig)'].to_numpy()
    # Pws = np.linspace(Pws.min(), Pws.max(), num_points).tolist() + list(set(Pws))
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
        params.pi = 0.7432387*params.pi
        params.k_l = 0.7850858*params.k_l
        params.k_g = 0.7850858*params.k_l
        params.scale()
        # params.K_g = params.K_l*0.65854599
        # params.K_l = params.K_l*0.65854599
        kwargs = dict(k=1, varphi=1./10., **params.make_kwargs())
        kls = FlowCell(N=4, num_refinements=0, structured=False, **kwargs)
        kls.assemble()

        try:
            s, Pg = kls.solve_iteratively()
            kls.compute_stream_info(s, Pg, params.k_l, params.k_g, params.L,
                                    params.h, params.p_f, params.l_x,
                                    params.mu_g, params.mu_l)
            data["Vg out"][i] = kls.Vg_out
            data["Vl out"][i] = kls.Vl_out
            data["s out"][i] = kls.s_out
            data["Vg bot"][i] = kls.Vg_bot
            data["Vl bot"][i] = kls.Vl_bot

            Ug, Ul = kls.solve_mixed_iteratively(s, Pg)
            kls.compute_stream_info_mixed(Ug, Ul, params.L, params.p_f,
                                          params.l_x, params.pi)
            data["Vg out mixed"][i] = kls.Vg_out
            data["Vl out mixed"][i] = kls.Vl_out
        except AssertionError:
            data["Vg out"][i] = np.nan
            data["Vl out"][i] = np.nan
            data["s out"][i] = np.nan
            data["Vg out mixed"][i] = np.nan
            data["Vl out mixed"][i] = np.nan

    df2 = pd.DataFrame(data)
    df2.to_csv(os.path.join(BASE_DIR, "results.csv"))


if __name__ == '__main__':
    main(os.path.join(BASE_DIR, "data", "sept3_conditions.csv"),
         num_points=10)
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
