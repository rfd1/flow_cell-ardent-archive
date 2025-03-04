import pandas as pd
import matplotlib.pyplot as plt
import os
from src.plot_convergence import compute_rate_and_plot


BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(BASE_DIR)


def old(file: str):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(nrows=4, ncols=2, figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['h'], df['Pg'], ax=axs[0, 0], legend=False)
    axs[0, 0].annotate("$P_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['s'], ax=axs[0, 1], legend=False)
    axs[0, 1].annotate("$s: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['Vg'], ax=axs[1, 0], legend=False)
    axs[1, 0].annotate("$\\boldsymbol{V}_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['Vs'], ax=axs[1, 1], legend=False)
    axs[1, 1].annotate("$\\boldsymbol{V}_\\mathrm{s}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['Ug'], ax=axs[2, 0], legend=False)
    axs[2, 0].annotate("$\\boldsymbol{U}_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['Uc'], ax=axs[2, 1], legend=False)
    axs[2, 1].annotate("$\\boldsymbol{U}_\\mathrm{c}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['divUg'], ax=axs[3, 0], legend=False)
    axs[3, 0].annotate("$\\nabla\\cdot\\boldsymbol{U}_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['divUc'], ax=axs[3, 1], legend=False)
    axs[3, 1].annotate("$\\nabla\\cdot\\boldsymbol{U}_\\mathrm{c}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    # axs[3, 1].set_xlim([0.01, 0.14])
    axs[3, 0].set_xlabel("$h$")
    axs[3, 1].set_xlabel("$h$")
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.97, left=0.18)
    fig.savefig(file[:-4] + ".png", transparent=True)


def main(file: str):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(nrows=2, ncols=2,
                            figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['h'], df['Pg'], ax=axs[0, 0], legend=False)
    axs[0, 0].annotate("$P_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['s'], ax=axs[0, 1], legend=False)
    axs[0, 1].annotate("$s: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['dPg'], ax=axs[1, 0], legend=False)
    axs[1, 0].annotate("$\\nabla P_\\mathrm{g}: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['ds'], ax=axs[1, 1], legend=False)
    axs[1, 1].annotate("$\\nabla s: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    # axs[0, 0].set_xlim([0.004, 0.08])
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.97, left=0.18)
    fig.savefig(file[:-4] + ".png", transparent=True)

    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(5.0, 5.0), sharex=True)
    axs[0].plot(df['h'], df['Eg'], 'o-', label="$E_g$")
    axs[1].plot(df['h'], df['El'], 'x-', label="$E_l$")
    axs[1].grid()
    axs[0].grid()
    axs[0].set_ylabel("$\\mathcal{E}_g$", rotation=0.)
    axs[1].set_ylabel("$\\mathcal{E}_l$", rotation=0.)
    axs[1].set_xlabel("$h$")
    fig.subplots_adjust(left=0.18, bottom=0.18, top=0.98)
    fig.savefig(
        os.path.join(PROJECT_ROOT, "latex", "mberrs-reg.png"),
        transparent=True)

    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['h'], df['Pgnodal'], ax=axs[0], legend=False)
    axs[0].annotate("$P_\\mathrm{g} nodal: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['snodal'], ax=axs[1], legend=False)
    axs[1].annotate("$s nodal: \\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    # axs[0].set_xlim([0.004, 0.08])
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.97, left=0.18)
    fig.savefig(file[:-4] + "2.png", transparent=True)


def main_velocities(file: str):
    df = pd.read_csv(file)
    fig, axs = plt.subplots(nrows=2, ncols=2,
                            figsize=(5.0, 5.0), sharex=True)

    slp, err = compute_rate_and_plot(
        df['h'], df['Ug'], ax=axs[0, 0], legend=False)
    axs[0, 0].annotate("$\\boldsymbol{U}_\\mathrm{g}:$\n$\\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['Ul'], ax=axs[0, 1], legend=False)
    axs[0, 1].annotate("$\\boldsymbol{U}_\\mathrm{l}:$\n$\\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['divUg'], ax=axs[1, 0], legend=False)
    axs[1, 0].annotate("$\\nabla \\cdot \\boldsymbol{U}_\\mathrm{g}:$\n$\\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    slp, err = compute_rate_and_plot(
        df['h'], df['divUl'], ax=axs[1, 1], legend=False)
    axs[1, 1].annotate("$\\nabla \\cdot \\boldsymbol{U}_\\mathrm{l}:$\n$\\;%3.2f\\pm%3.2f$" % (slp, err),
                       xy=(0.02, 0.8), xycoords='axes fraction')
    # axs[0, 0].set_xlim([0.004, 0.08])
    fig.subplots_adjust(wspace=0.5, right=0.98, top=0.97, left=0.18)
    fig.savefig(os.path.join(BASE_DIR, "velocities.png"), transparent=True)

    fig, axs = plt.subplots(nrows=2, ncols=1,
                            figsize=(5.0, 5.0), sharex=True)
    axs[0].plot(df['h'], df['Egmixed'], 'o-', label="$E_g$ (RT0)")
    axs[0].plot(df['h'], df['Egmixed-bot'], '--', label="$E_g$ (RT0)")
    axs[0].annotate("$\\frac{\\int_{\\Gamma_\\mathrm{b}}\\boldsymbol{U}_\\mathrm{g}\\cdot\\boldsymbol{n}_\\mathrm{y}}{\\int_\\mathcal{A}P_h\\left(1/(P_h - P_g^w) - 1\\right)}$", color='C1',
                    xy=(0.05, 0.15), xycoords='axes fraction', size=20)
    axs[1].plot(df['h'], df['Elmixed'], 'x-', label="$E_l$ (RT0)" )
    axs[1].grid()
    axs[0].grid()
    axs[0].set_ylabel("$\\mathcal{E}_g$", rotation=0.)
    axs[1].set_ylabel("$\\mathcal{E}_l$", rotation=0.)
    axs[1].set_xlabel("$h$")
    fig.subplots_adjust(left=0.18, bottom=0.18, top=0.98)
    fig.savefig(
        os.path.join(PROJECT_ROOT, "latex", "mberrs-mixed.png"),
        transparent=True)


if __name__ == "__main__":
    file = os.path.join(BASE_DIR, "output-flowcell-phi=0.10-k=1.csv")
    main(file)
    main_velocities(file)

    file = os.path.join(BASE_DIR, "output-flowcell-phi=0.10-k=1-unstructured.csv")
    main(file)
    main_velocities(file)