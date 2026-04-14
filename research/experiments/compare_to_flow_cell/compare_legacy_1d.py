"""Plot the legacy 1D parameter-identification comparison figures."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.legacy_1d_artifacts import compare_figure_name, compare_s_out_figure_name
from flowcell.units import psig_to_Pa


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR / "flow-cell-1d")
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "flow-cell-1d" / "compare_to_flow_cell")


def main(results_file: Path) -> None:
    results_file = results_file.resolve()
    experiment_file = (DATA_DIR / "sept3.csv").resolve()
    comparison_figure_file = (FIGURE_DIR / compare_figure_name(results_file)).resolve()
    saturation_figure_file = (FIGURE_DIR / compare_s_out_figure_name(results_file)).resolve()

    print(f"Reading experiment data from {experiment_file}")
    df = pd.read_csv(experiment_file)
    fig, ax = plt.subplots(nrows=2, figsize=(5.0, 5.0), sharex=True)
    d_gas = psig_to_Pa(0.0) / 8.314 / 298.0 * 1e-6
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * d_gas
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 1.0 / 18.02
    dps = df["Pw (psig)"]
    print(f"Reading simulation data from {results_file}")
    df_sim = pd.read_csv(results_file)

    ax[0].plot(dps, u_gas * 60.0, "o", label="Experiment", mfc="None")
    ax[1].plot(dps, u_water, "o", label="Experiment", mfc="None")
    ax[0].plot(df_sim["Pw (psig)"], df_sim["Vg out mixed"] * 60.0, "--d", label="Simulation", mfc="None")
    ax[1].plot(df_sim["Pw (psig)"], df_sim["Vl out mixed"], "--d", label="Simulation", mfc="None")

    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Outlet flow rate (mol/s)")
    ax[1].set_ylabel("Outlet flow rate (mol/min)")
    ax[0].grid()
    ax[1].grid()
    ax[0].set_ylim([0.006, 0.011])
    ax[0].set_xlim([10.0, 70.0])
    ax[0].legend(facecolor="None")
    ax[1].legend(facecolor="None")
    fig.subplots_adjust(left=0.18, right=0.98, top=0.98, hspace=0.04)
    print(f"Writing comparison figure to {comparison_figure_file}")
    fig.savefig(comparison_figure_file, transparent=True)
    plt.close(fig)

    fig2, ax2 = plt.subplots()
    ax2.plot(df_sim["Pw (psig)"], df_sim["s out"], "--*", label="standard")
    ax2.grid()
    ax2.set_ylabel("Saturation")
    print(f"Writing saturation figure to {saturation_figure_file}")
    fig2.savefig(saturation_figure_file)
    plt.close(fig2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-file",
        type=Path,
        default=SIMULATION_DIR / "results.csv",
        help="Simulation CSV to compare against the tracked experiment data.",
    )
    args = parser.parse_args()
    main(args.results_file)
