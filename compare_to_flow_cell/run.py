from src.flow_cell import FlowCell, Parameters
import numpy as np
import os
import pandas as pd


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def main(file, num_points=20):
    df = pd.read_csv(file)
    Pfin = df['Pfin (psig)'][0]  # Assume all feed pressure same
    Pws = df['Pw (psig)'].to_numpy()
    Pws = np.linspace(Pws.min(), Pws.max(), num_points)
    print(Pws)
    data = {
        "Pfin (psig)": np.full((num_points,), fill_value=Pfin),
        "Pw (psig)": Pws,
        "Vg out": np.zeros((num_points,)),
        "Vl out": np.zeros((num_points,)),
        "Vg bot": np.zeros((num_points,)),
        "Vl bot": np.zeros((num_points,)),
        "s out": np.zeros((num_points,)),
        "Vg out mixed": np.zeros((num_points,)),
        "Vl out mixed": np.zeros((num_points,)),
    }
    for i in range(num_points):
        print("Pw = ", Pws[i])
        params = Parameters(p_f__psig=Pfin, p_w__psig=Pws[i])
        kwargs = dict(k=1, varphi=1./10., **params.make_kwargs())
        kls = FlowCell(N=4, num_refinements=1, structured=False, **kwargs)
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
    # kls.solve_mixed_iteratively(s, Pg)
