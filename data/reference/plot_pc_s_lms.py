"""Fit and plot capillary-pressure relationships against reference data."""

import pandas as pd
from scipy.optimize import minimize
from scipy import sparse
import numpy as np
import matplotlib.pyplot as plt
import osqp
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[1]
PAPER_FIGURES_DIR = PROJECT_ROOT / "artifacts" / "figures" / "reference"
PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def get_A_l_u():
    A = np.zeros((3, 4))
    l = np.zeros(3)
    u = np.zeros(3)

    # convex at x = 0
    A[0, 1] = 1.
    l[0] = 0.01
    u[0] = np.inf

    # concave at x = 1
    A[1, 0] = 6.
    A[1, 1] = 2.
    l[1] = -np.inf
    u[1] = -4

    # positive at x = 1
    A[2, 0] = 1.
    A[2, 1] = 1.
    A[2, 2] = 1.
    A[2, 3] = 1.
    l[2] = 0.1
    u[2] = np.inf
    return sparse.csc_matrix(A), l, u


def get_P_q(s, Pc):
    zero_block = np.zeros((4, 4))
    A_1 = zero_block[:]
    q_1 = np.zeros((4,))
    for i in range(len(s)):
        x_i = np.array([
            s[i]*s[i]*s[i], s[i]*s[i], s[i], 1
        ])
        A_1 = A_1 + np.outer(x_i, x_i)
        q_1 = q_1 - Pc[i]*x_i

    return sparse.csc_matrix(A_1), q_1


def fit(s, Pc):

    P, q = get_P_q(s, Pc)
    A, l, u = get_A_l_u()
    prob = osqp.OSQP()
    solver_settings = dict(
        eps_abs=1.0e-8, eps_rel=1.0e-8,
        eps_prim_inf=1e-10,
        eps_dual_inf=1e-10, polish=True
    )
    prob.setup(P=P, q=q, A=A, l=l, u=u, **solver_settings)
    res = prob.solve()
    return res.x


def get_s_model(Pc, R, lambda_):
    return (R/Pc)**lambda_


def main(s_is, Pc_is):
    # x = fit(s_is, Pc_is)
    # print("Parameters are (in units of bar):")
    # print(f"\t r_3 = {x[0]}, r_2 = {x[1]}, r_1 = {x[2]}, r_0 = {x[3]}")
    R = 0.0733
    lambda_ = 1.08
    # m = 0.6
    # n = 2.5

    fig2, ax2 = plt.subplots(figsize=(3.0, 3.0))
    Pcs = np.linspace(0., 1., 100)
    s_model = get_s_model(Pcs, R, lambda_)

    ax2.plot(s_is, Pc_is, 'o', mfc='None', label='Exp', clip_on=False)
    ax2.plot(s_model, Pcs, '-', label="Model")
    ax2.grid()

    ax2.set_ylabel("$p_\\mathrm{c}$ (bar, $\\approx 10 P_\\mathrm{c}$)")
    ax2.set_xlabel("$s$")
    ax2.set_xlim([0., 1.])
    fig2.subplots_adjust(bottom=0.15, left=0.18)
    fig2.savefig(PAPER_FIGURES_DIR / "pc-s.png", transparent=True)
    plt.close(fig2)

    S_w = np.linspace(0., 1.)
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.plot(S_w, S_w**(2/lambda_ + 3), label='$\\alpha=$l')
    ax.plot(S_w, (1. - S_w)*(1. - S_w)*(1. - S_w**(2/lambda_ + 1)), label='$\\alpha=$g')
    ax.legend()
    ax.set_xlabel("$s$")
    ax.set_ylabel("$\\lambda_\\alpha$")
    ax.grid()
    fig.subplots_adjust(bottom=0.15, left=0.26, right=0.98, top=0.98)
    fig.savefig(
        os.path.join(
            PAPER_FIGURES_DIR, "permeabilities-vs-wetting.png"),
        transparent=True)
    plt.close(fig)

    R = R / 10.
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.plot(S_w, R/lambda_*S_w**(1/lambda_ + 2))
    ax.set_xlabel("$s$")
    ax.set_ylabel("$-\\lambda_\\mathrm{l}P_\\mathrm{c}^{\\prime}\\left(s\\right)$")
    ax.grid()
    fig.subplots_adjust(bottom=0.15, left=0.26, right=0.98, top=0.98)
    fig.savefig(
        os.path.join(
            PAPER_FIGURES_DIR, "lambda-pcp-s.png"),
        transparent=True)


if __name__ == '__main__':
    file = os.path.join(BASE_DIR, "gostick-2006-fig4a.csv")
    df1 = pd.read_csv(file, header=None,
                      names=["Pc (bar)", "Sg"])
    Pc_is = df1["Pc (bar)"].to_numpy()
    s_is = 1. - df1["Sg"].to_numpy()
    # reverse order so s is increasing
    s_is = s_is[::-1]
    Pc_is = Pc_is[::-1]
    main(s_is, Pc_is)
