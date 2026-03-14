"""Plot convergence studies and solver diagnostics for flow-cell runs."""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os
from flowcell.plot_convergence import compute_rate_and_plot
from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
import numpy as np


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR)
FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
num_refinements = np.array(list(range(3, 10)))


def get_refinement_levels(df: pd.DataFrame) -> np.ndarray:
    if "refinement" in df.columns:
        return df["refinement"].to_numpy()
    return num_refinements[:len(df)]


def get_reference_level(df: pd.DataFrame) -> int:
    return int(get_refinement_levels(df)[-1] + 1)


def get_mesh_scale(df: pd.DataFrame) -> np.ndarray:
    if "h-max" in df.columns:
        return df["h-max"].to_numpy()
    if "h-min" in df.columns:
        return df["h-min"].to_numpy()
    raise KeyError("Expected a mesh-scale column such as 'h-min' or 'h-max'.")


def get_anni_string(var: str, slope, slope_error):
    str = "$%s: %3.2f\\pm" % (var, slope)
    if np.isinf(slope_error) or np.isnan(slope_error):
        return str + "$"
    else:
        return str + "%3.2f$" % slope_error


def main_fig1(file: str, k: int, axs=None, fig=None):
    df = pd.read_csv(file)
    reference_level = get_reference_level(df)
    if axs is None:
        fig, axs = plt.subplots(figsize=(5.0, 5.0))
    P, s = df['P'], df['s']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    slp, err = compute_rate_and_plot(
        h, P, x_plot=x, symbol='o', color='C0', label="$P_r$",
        f_plot=axs.plot)
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.32, 0.18), xycoords='axes fraction', rotation=-38,
                     color='C0')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.2, 0.04), xycoords='axes fraction', rotation=-40,
                     color='C0')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.2, 0.08), xycoords='axes fraction', rotation=-40,
                     color='C0')
    slp, err = compute_rate_and_plot(
        h, s, x_plot=x, f_plot=axs.plot, symbol='x', color='C1', label="$S_r$")
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.12, 0.08), xycoords='axes fraction', rotation=-38,
                     color='C1')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.12, 0.5), xycoords='axes fraction', rotation=-40,
                     color='C1')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.22, 0.5), xycoords='axes fraction', rotation=-42,
                     color='C1')
    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)

    if fig is not None:
        axs.set_xlabel("Number of standard refinements, $r$")
        axs.set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_2$")
        axs.annotate("$\\left(P_r, S_r\\right)\\in \\mathcal{V}_{%i}^{\\mathsf{P_w,P_{out}}}\\times \\mathcal{V}_{%i}^1$" % (k, k),
                     xy=(0.4, 0.85), xycoords='axes fraction',
                     color='black', fontsize=12)
        fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
        file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", os.path.basename(file)[:-4] + ".png") 
        fig.savefig(file_saving)


def main_fignodal(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    P, s = df['Pgnodal'], df['snodal']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    slp, err = compute_rate_and_plot(
        h, P, x_plot=x, symbol='o', color='C0', label="$P_r$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        h, s, x_plot=x, f_plot=axs.plot, symbol='x', color='C1', label="$S_r$")
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
                 color='C1')
    # Add reference lines
    axs.annotate("$\\left(P_r, S_r\\right)\\in \\mathcal{V}_{%i}^{\\mathsf{P_w,P_{out}}}\\times \\mathcal{V}_{%i}^1$" % (k, k),
                 xy=(0.4, 0.85), xycoords='axes fraction',
                 color='black', fontsize=12)
    axs.legend()
    axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("Nodal error")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", "nodal-errors-%ik.png" % k)
    fig.savefig(file_saving)


def main_mbe(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    E_G = df['E_MBG']
    E_L = df['E_MBL']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    U_gbot = np.abs(df['E_Ugbot'])
    # slp, err = compute_rate_and_plot(
    #     x, E_G, symbol='o', color='C0', label="$\\mathcal{E}_\\mathrm{g,r}^\\mathrm{N}$ - bottom velocity",
    #     f_plot=axs.plot)
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
    #              color='C0')
    # slp, err = compute_rate_and_plot(
    #     x, E_L, f_plot=axs.plot, symbol='x', color='C1', label="$\\mathcal{E}_\\mathrm{l,r}$")
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
    #              color='C1')
    # Add reference lines
    slp, err = compute_rate_and_plot(
        h, U_gbot, x_plot=x, f_plot=axs.plot, symbol='x', color='C3', label="$|U_g(0)|$")
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.2, 0.2), xycoords='axes fraction',
                 color='C3')
    axs.legend()
    axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("$|U_{g,h}(0)|$")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.92, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", os.path.basename(file)[:-4] + "-velocity-bottom.png") 
    fig.savefig(file_saving)


def main_figgradients(file: str, k: int, axs=None, fig=None):
    df = pd.read_csv(file)
    reference_level = get_reference_level(df)
    if axs is None:
        fig, axs = plt.subplots(figsize=(5.0, 5.0))
    Vg, Vs = df['Vg'], df['Vs']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    slp, err = compute_rate_and_plot(
        h, Vg, x_plot=x, symbol='o', color='C0', label="$V_g$",
        f_plot=axs.plot)
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.12, 0.05), xycoords='axes fraction', rotation=-25,
                     color='C0')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.08, 0.05), xycoords='axes fraction', rotation=-30,
                     color='C0')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.32, 0.17), xycoords='axes fraction', rotation=-40,
                     color='C0')
    else:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                     color='C0')
    slp, err = compute_rate_and_plot(
        h, Vs, x_plot=x, f_plot=axs.plot, symbol='x', color='C1', label="$V_s$")
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.25, 0.25), xycoords='axes fraction', rotation=-38,
                     color='C1')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.15, 0.3), xycoords='axes fraction', rotation=-34,
                     color='C1')
    else:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.28, 0.5), xycoords='axes fraction', rotation=-38,
                     color='C1')

    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)
    if fig is not None:
        axs.set_xlabel("Number of standard refinements, $r$")
        axs.set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_2$")
        fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
        file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", os.path.basename(file)[:-4] + "-gradients.png") 
        fig.savefig(file_saving)


def main_figdvelocities(file: str, k: int, axs=None, fig=None):
    df = pd.read_csv(file)
    reference_level = get_reference_level(df)
    if axs is None:
        fig, axs = plt.subplots(figsize=(5.0, 5.0))
    dUg, dUl = df['dUg'], df['dUl']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    slp, err = compute_rate_and_plot(
        h, dUg, x_plot=x, symbol='o', color='C0', label="$U_g^\\prime$",
        f_plot=axs.plot)

    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.23, 0.36), xycoords='axes fraction', rotation=-32,
                     color='C0')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.25, 0.38), xycoords='axes fraction', rotation=-45,
                     color='C0')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.26, 0.13), xycoords='axes fraction', rotation=-47,
                     color='C0')
    else:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                     color='C0')
    slp, err = compute_rate_and_plot(
        h, dUl, x_plot=x, f_plot=axs.plot, symbol='x', color='C1', label="$U_L^\\prime$")

    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.18, 0.18), xycoords='axes fraction', rotation=-32,
                     color='C1')
    else:
        pass

    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)
    if fig is not None:
        axs.set_xlabel("Number of standard refinements, $r$")
        axs.set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_2$")
        fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
        file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", os.path.basename(file)[:-4] + "-dvelocities.png") 
        fig.savefig(file_saving)


def main_figvelocities(file: str, k: int, axs=None, fig=None):
    df = pd.read_csv(file)
    reference_level = get_reference_level(df)
    if axs is None:
        fig, axs = plt.subplots(figsize=(5.0, 5.0))
    Ug, Ul = df['Ug'], df['Ul']
    x = get_refinement_levels(df)
    h = get_mesh_scale(df)
    slp, err = compute_rate_and_plot(
        h, Ug, x_plot=x, symbol='o', color='C0', label="$U_g$",
        f_plot=axs.plot)
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.13, 0.27), xycoords='axes fraction', rotation=-30,
                     color='C0')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.12, 0.22), xycoords='axes fraction', rotation=-30,
                     color='C0')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.22, 0.17), xycoords='axes fraction', rotation=-30,
                     color='C0')
    else:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                     color='C0')
    slp, err = compute_rate_and_plot(
        h, Ul, x_plot=x, f_plot=axs.plot, symbol='x', color='C1', label="$U_l$")
    if k == 1:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.3, 0.4), xycoords='axes fraction', rotation=-30,
                     color='C1')
    elif k == 2:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.2, 0.4), xycoords='axes fraction', rotation=-30,
                     color='C1')
    elif k == 3:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.35, 0.48), xycoords='axes fraction', rotation=-33,
                     color='C1')
    else:
        axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                     xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
                     color='C1')
    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)
    if fig is not None:
        axs.annotate("$\\left(U_g, U_l\\right)\\in \\mathcal{V}_{%i}^{\\mathsf{P_w,P_{out}}}\\times \\mathcal{V}_{%i}^1$" % (k, k),
                     xy=(0.4, 0.85), xycoords='axes fraction',
                     color='black', fontsize=12)
        axs.set_xlabel("Number of standard refinements, $r$")
        axs.set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_2$")
        fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
        file_saving = os.path.join(PROJECT_ROOT, "artifacts", "figures", os.path.basename(file)[:-4] + "-velocities.png") 
        fig.savefig(file_saving)


def main(file: str):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(3.5, 4.5), sharex=True)
    axs[0].plot(df['Nv'], df['EN'], 'o-', label="$E_\\mathrm{N}$")
    axs[1].plot(df['Nv'], df['EW'], 'x-', label="$E_\\mathrm{W}$")
    axs[1].grid()
    axs[0].grid()
    axs[0].set_ylabel("$\\mathcal{E}_\\mathrm{N}$", rotation=0.)
    axs[1].set_ylabel("$\\mathcal{E}_\\mathrm{W}$", rotation=0.)
    axs[1].set_xlabel("$N_v$")
    fig.subplots_adjust(left=0.28, bottom=0.1, top=0.98, right=0.98)
    fig.savefig(
        os.path.join(PROJECT_ROOT, "artifacts", "figures", "mberrs-reg.png"),
        transparent=True)

    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['Nv'], df['Pgnodal'], ax=axs[0], legend=False)
    axs[0].annotate(get_anni_string("P_\\mathrm{g} \\mathrm{ nodal }", slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['Nv'], df['snodal'], ax=axs[1], legend=False)
    axs[1].annotate(get_anni_string("s \\mathrm{ nodal }", slp, err),
                    xy=(0.02, 0.8), xycoords='axes fraction')
    # axs[0].set_xlim([0.004, 0.08])
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.97, left=0.18)
    fig.savefig(FIGURE_DIR / (os.path.basename(file)[:-4] + "2.png"), transparent=True)


def main_velocities(file: str):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(nrows=2, ncols=2,
                            figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['Nv'], df['Ug'], ax=axs[0, 0], legend=False)
    axs[0, 0].annotate(get_anni_string("\\boldsymbol{U}_\\mathrm{g}", slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['Nv'], df['Ul'], ax=axs[0, 1], legend=False)
    axs[0, 1].annotate(get_anni_string("\\boldsymbol{U}_\\mathrm{l}", slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['Nv'], df['divUg'], ax=axs[1, 0], legend=False)
    axs[1, 0].annotate(get_anni_string("\\nabla \\cdot \\boldsymbol{U}_\\mathrm{g}", slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['Nv'], df['divUl'], ax=axs[1, 1], legend=False)
    axs[1, 1].annotate(get_anni_string("\\nabla \\cdot \\boldsymbol{U}_\\mathrm{l}", slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    axs[0, 0].set_xlim([10., 200.])
    axs[1, 0].set_xlabel("$N_v$")
    axs[1, 1].set_xlabel("$N_v$")
    fig.subplots_adjust(wspace=0.3, right=0.98, top=0.97, left=0.18)
    fig.savefig(FIGURE_DIR / "velocities.png", transparent=True)

    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(3.5, 4.5), sharex=True)
    axs[0].plot(df['Nv'], df['Egmixed'], 'o-', label="$E_g$ (RT0)")
    # axs[0].plot(np.sqrt(df['Nv']), df['Egmixed-bot'], '--', label="$E_g$ (RT0)")
    # axs[0].annotate("$\\frac{\\int_{\\Gamma_\\mathrm{b}}\\boldsymbol{U}_\\mathrm{g}\\cdot\\boldsymbol{n}_\\mathrm{y}}{\\int_\\mathcal{A}P_h\\left(1/(P_h - P_g^w) - 1\\right)}$", color='C1',
    #                 xy=(0.05, 0.15), xycoords='axes fraction', size=20)
    axs[1].plot(df['Nv'], df['Elmixed'], 'x-', label="$E_l$ (RT0)" )
    axs[1].grid()
    axs[0].grid()
    axs[0].set_ylabel("$\\mathcal{E}_g$", rotation=0.)
    axs[1].set_ylabel("$\\mathcal{E}_l$", rotation=0.)
    axs[1].set_xlabel("$N_v$")
    fig.subplots_adjust(left=0.28, bottom=0.1, top=0.98, right=0.98)
    fig.savefig(
        os.path.join(PROJECT_ROOT, "artifacts", "figures", "mberrs-mixed.png"),
        transparent=True)


def build_manuscript_plots(
    file_template: str = "output-flowcell-phi=0.10-k={k}-unstructured.csv",
    output_template: str = "convergence-flow-cell-varphi0.10-k={k}-all.png",
    ks: tuple[int, ...] = (1, 2, 3, 4),
    csv_dir: str = str(SIMULATION_DIR),
    output_dir: str = str(FIGURE_DIR),
):
    for k in ks:
        file = os.path.join(csv_dir, file_template.format(k=k))
        reference_level = get_reference_level(pd.read_csv(file))
        fig, axs = plt.subplots(figsize=(5.0, 5.0), nrows=2, ncols=2, sharex=True)
        main_fig1(file, k, axs=axs[0, 0])
        main_figvelocities(file, k, axs=axs[1, 0])
        main_figgradients(file, k, axs=axs[0, 1])
        main_figdvelocities(file, k, axs=axs[1, 1])

        axs[1, 0].set_xlabel("Num. std. refinements, $r$")
        axs[1, 1].set_xlabel("Num. std. refinements, $r$")
        axs[0, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        axs[1, 0].set_ylabel(f"$\\left\\| X_r - X_{{{reference_level}}}\\right\\|_{{L^2}}$")
        fig.subplots_adjust(wspace=0.3, hspace=0.1, right=0.98, top=0.97, left=0.14)

        for ax in axs.flat:
            y_lim = ax.get_ylim()
            y_ticks = [2**i for i in range(
                int(np.log2(y_lim[0])), int(np.log2(y_lim[1])) + 1, 2)]
            ax.set_yticks(y_ticks)
            ax.grid()
            xlims = ax.get_xlim()
            ax.set_xticks(list(range(int(xlims[0])+1, int(xlims[-1])+1, 2)))

        output_file = os.path.join(output_dir, output_template.format(k=k))
        fig.savefig(output_file, dpi=300, transparent=True)
        plt.close(fig)

        main_mbe(file, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build manuscript convergence plots from flow-cell CSV outputs.")
    parser.add_argument(
        "--file-template",
        default="output-flowcell-phi=0.10-k={k}-unstructured.csv",
        help="CSV filename template relative to artifacts/simulations. Must contain '{k}'.",
    )
    parser.add_argument(
        "--output-template",
        default="convergence-flow-cell-varphi0.10-k={k}-all.png",
        help="Output filename template relative to artifacts/figures. Must contain '{k}'.",
    )
    parser.add_argument(
        "--ks",
        default="1,2,3,4",
        help="Comma-separated polynomial degrees to plot.",
    )
    args = parser.parse_args()

    ks = tuple(int(k.strip()) for k in args.ks.split(",") if k.strip())
    build_manuscript_plots(
        file_template=args.file_template,
        output_template=args.output_template,
        ks=ks,
    )
