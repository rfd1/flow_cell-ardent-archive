import os
import dolfinx
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)


def main(P, Vg, Ug, s, Vs, Ul, V_mixed, k=1):
    """
    Note: this only works if k = 1
    """

    DG0 = dolfinx.fem.functionspace(V_mixed.mesh, ("DG", k-1))
    coords_DG0 = DG0.tabulate_dof_coordinates()
    CG1 = dolfinx.fem.functionspace(V_mixed.mesh, ("CG", k))
    coords_CG1 = CG1.tabulate_dof_coordinates()

    V0, subset_P = V_mixed.sub(0).collapse()
    V1, subset_Vg = V_mixed.sub(1).collapse()
    V2, subset_Ug = V_mixed.sub(2).collapse()
    V3, subset_s = V_mixed.sub(3).collapse()   
    V4, subset_Vs = V_mixed.sub(4).collapse()
    V5, subset_Ul = V_mixed.sub(5).collapse()

    fig, ax = plt.subplots()

    ax.plot(coords_DG0[:, 1], P.x.array[subset_P], label="Pressure")
    ax.plot(coords_DG0[:, 1], s.x.array[subset_s], label="Saturation")
    # ax.plot(coords_DG0[:, 1], Vg.x.array[subset_Vg], label="Minus pressure gradient")
    ax.plot(coords_CG1[:, 1], Ug.x.array[subset_Ug], label="Gas Velocity")
    # ax.plot(coords_DG0[:, 1], Vs.x.array[subset_Vs], label="Minus saturation gradient")
    # ax.plot(coords_CG1[:, 1], Ul.x.array[subset_Ul], label="Liquid Velocity")
    ax.legend()

    fig.savefig(os.path.join(PROJECT_DIR, "out", "solution-P_s_Ug.png"))
    plt.close(fig)

    fig, ax = plt.subplots()

    # ax.plot(coords_DG0[:, 1], Vg.x.array[subset_Vg], label="Minus pressure gradient")
    # ax.plot(coords_DG0[:, 1], Vs.x.array[subset_Vs], label="Minus saturation gradient")
    ax.plot(coords_CG1[:, 1], Ul.x.array[subset_Ul], label="Liquid Velocity")
    ax.legend()

    fig.savefig(os.path.join(PROJECT_DIR, "out", "solution-Ul.png"))

    fig, ax = plt.subplots()

    ax.plot(coords_CG1[:, 1], Vg.x.array[subset_Vg], label="Minus pressure gradient")
    # ax.plot(coords_DG0[:, 1], Vs.x.array[subset_Vs], label="Minus saturation gradient")
    # ax.plot(coords_CG1[:, 1], Ul.x.array[subset_Ul], label="Liquid Velocity")
    ax.legend()

    fig.savefig(os.path.join(PROJECT_DIR, "out", "solution-Vg.png"))

    fig, ax = plt.subplots()

    ax.plot(coords_CG1[:, 1], Vs.x.array[subset_Vs], label="Minus saturation gradient")
    ax.legend()

    fig.savefig(os.path.join(PROJECT_DIR, "out", "solution-Vs.png"))