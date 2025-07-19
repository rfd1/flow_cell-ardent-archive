import pandas as pd
import matplotlib.pyplot as plt
import os
from src.plot_convergence import compute_rate_and_plot
import numpy as np


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def get_anni_string(var: str, slope, slope_error):
    str = "$%s: %3.2f\\pm" % (var, slope)
    if np.isinf(slope_error) or np.isnan(slope_error):
        return str + "$"
    else:
        return str + "%3.2f$" % slope_error


def main_fig1(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, P, s = df['Nv'], df['P'], df['s']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, P, symbol='o', color='C0', label="$P_r$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        x, s, f_plot=axs.plot, symbol='x', color='C1', label="$S_r$")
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
    axs.set_ylabel("$\\left\\| X_r - X_{8}\\right\\|_2$")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + ".png") 
    fig.savefig(file_saving)


def main_fignodal(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, P, s = df['Nv'], df['Pgnodal'], df['snodal']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, P, symbol='o', color='C0', label="$P_r$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        x, s, f_plot=axs.plot, symbol='x', color='C1', label="$S_r$")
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
    file_saving = os.path.join(PROJECT_ROOT, "latex", "nodal-errors-%ik.png" % k)
    fig.savefig(file_saving)


def main_fig2(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, EN, EW = df['Nv'], -df['EN'], -df['EW']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, EN, symbol='o', color='C0', label="$\\mathcal{E}_\\mathrm{g,r}^\\mathrm{N}$",
        f_plot=axs.plot)
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
    #              color='C0')
    slp, err = compute_rate_and_plot(
        x, EW, f_plot=axs.plot, symbol='x', color='C1', label="$\\mathcal{E}_\\mathrm{l,r}$")
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
    #              color='C1')
    # Add reference lines
    axs.legend()
    # axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("Relative mass in minus out")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + "-MB.png") 
    fig.savefig(file_saving)


def main_fig3(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, EN, EW = df['Nv'], -df['Egmixed'], -df['Elmixed']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, EN, symbol='o', color='C0', label="$\\mathcal{E}_\\mathrm{g,r}^\\mathrm{N}$",
        f_plot=axs.plot)
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
    #              color='C0')
    slp, err = compute_rate_and_plot(
        x, EW, f_plot=axs.plot, symbol='x', color='C1', label="$\\mathcal{E}_\\mathrm{l,r}$")
    # axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
    #              xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
    #              color='C1')
    # Add reference lines
    axs.legend()
    # axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("Relative mass in minus out")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + "-MB-post.png") 
    fig.savefig(file_saving)


def main_figgradients(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, Vg, Vs = df['Nv'], df['Vg'], df['Vs']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, Vg, symbol='o', color='C0', label="$V_g$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        x, Vs, f_plot=axs.plot, symbol='x', color='C1', label="$V_s$")
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
                 color='C1')
    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("$\\left\\| X_r - X_{8}\\right\\|_2$")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + "-gradients.png") 
    fig.savefig(file_saving)


def main_figdvelocities(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, dUg, dUl = df['Nv'], df['dUg'], df['dUl']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, dUg, symbol='o', color='C0', label="$\\frac{dU_g}{d Y}$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        x, dUl, f_plot=axs.plot, symbol='x', color='C1', label="$\\frac{dU_l}{d Y}$")
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
                 color='C1')
    # Add reference lines
    axs.legend()
    axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("$\\left\\| X_r - X_{8}\\right\\|_2$")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + "-dvelocities.png") 
    fig.savefig(file_saving)


def main_figvelocities(file: str, k: int):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(figsize=(5.0, 5.0))
    x, Ug, Ul = df['Nv'], df['Ug'], df['Ul']
    x = np.log((x - 1)/8)/np.log(2)
    slp, err = compute_rate_and_plot(
        x, Ug, symbol='o', color='C0', label="$U_g$",
        f_plot=axs.plot)
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.32, 0.17), xycoords='axes fraction', rotation=-35,
                 color='C0')
    slp, err = compute_rate_and_plot(
        x, Ul, f_plot=axs.plot, symbol='x', color='C1', label="$U_l$")
    axs.annotate("$\\mathrm{slp}\\approx %3.2f\\pm{%3.2f}$" % (slp, err),
                 xy=(0.55, 0.5), xycoords='axes fraction', rotation=-35,
                 color='C1')
    # Add reference lines
    axs.annotate("$\\left(U_g, U_l\\right)\\in \\mathcal{V}_{%i}^{\\mathsf{P_w,P_{out}}}\\times \\mathcal{V}_{%i}^1$" % (k, k),
                 xy=(0.4, 0.85), xycoords='axes fraction',
                 color='black', fontsize=12)
    axs.legend()
    axs.set_yscale('log', base=2)
    axs.set_xlabel("Number of standard refinements, $r$")
    axs.set_ylabel("$\\left\\| X_r - X_{8}\\right\\|_2$")
    fig.subplots_adjust(left=0.15, bottom=0.1, top=0.98, right=0.98)
    file_saving = os.path.join(PROJECT_ROOT, "latex", os.path.basename(file)[:-4] + "-velocities.png") 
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
        os.path.join(PROJECT_ROOT, "latex", "mberrs-reg.png"),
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
    fig.savefig(file[:-4] + "2.png", transparent=True)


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
    fig.savefig(os.path.join(BASE_DIR, "velocities.png"), transparent=True)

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
        os.path.join(PROJECT_ROOT, "latex", "mberrs-mixed.png"),
        transparent=True)


if __name__ == "__main__":
    # file = os.path.join(BASE_DIR, "output-flowcell-phi=0.10-k=1.csv")
    # main(file)
    # main_velocities(file)

    for k in [1,]:
        file = os.path.join(BASE_DIR, f"output-flowcell-phi=0.10-k={k}-unstructured.csv")
        main_fig1(file, k)
        # main_fignodal(file, k)
        # main_fig2(file, k)
        # main_fig3(file, k)
        main_figvelocities(file, k)
        main_figgradients(file, k)
        main_figdvelocities(file, k)
