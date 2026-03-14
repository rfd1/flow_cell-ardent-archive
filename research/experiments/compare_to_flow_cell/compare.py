import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from flowcell.paths import FIGURE_ARTIFACTS_DIR, SIMULATION_ARTIFACTS_DIR, ensure_dir
from flowcell.units import psig_to_Pa


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)
SIMULATION_DIR = ensure_dir(SIMULATION_ARTIFACTS_DIR / "compare_to_flow_cell")

if __name__ == '__main__':
    df = pd.read_csv(DATA_DIR / "sept3.csv")
    fig, ax = plt.subplots(nrows=2, figsize=(5.0, 5.0), sharex=True)
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * d_gas
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 1. / 18.02
    dPs = df["Pw (psig)"]
    df2 = pd.read_csv(SIMULATION_DIR / "results.csv")
    print(len(dPs))
    ax[0].plot(dPs, u_gas*60., 'o', label='Experiment', mfc='None')
    ax[1].plot(dPs, u_water, 'o', label='Experiment', mfc='None')

    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Outlet flow rate (mol/s)")
    ax[1].set_ylabel("Outlet flow rate (mol/min)")

    print(len(df2))
    ax[0].plot(df2["Pw (psig)"], df2["Vg out mixed"]*60., '--d',
               label='Simulation', mfc='None')
    ax[1].plot(df2["Pw (psig)"], df2["Vl out mixed"], '--d',
               label='Simulation', mfc='None')
    ax[0].grid()
    ax[1].grid()
    # ax[0].set_ylim([0.0, 0.015])
    ax[0].set_ylim([0.006, 0.01])
    ax[0].set_xlim([10., 70.])

    ax[0].legend(facecolor='None')
    ax[1].legend(facecolor='None')
    fig.subplots_adjust(left=0.18, right=0.98, top=0.98, hspace=0.04)
    fig.savefig(FIGURE_DIR / "parameter-identification.png", transparent=True)

    fig2, ax2 = plt.subplots()

    ax2.plot(df2["Pw (psig)"], df2["s out"], '--*', label='stadard')
    ax2.grid()
    ax2.set_ylabel("Saturation")
    fig2.savefig(FIGURE_DIR / "s-out.png")

    mean_relative_error_gas_flow = 0.
    mean_relative_error_water_flow = 0.

    max_error_gas_flow = 0.
    for i in range(3):
        Pw = dPs[i*3:(i+1)*3]
        u_g = u_gas[i*3:(i+1)*3]
        u_w = u_water[i*3:(i+1)*3]

        err_gas_flow = (df2["Vg out mixed"][i] - u_g.mean())*60
        if abs(err_gas_flow) > max_error_gas_flow:
            max_error_gas_flow = abs(err_gas_flow)
        mean_relative_error_gas_flow += (df2["Vg out mixed"][i] - u_g.mean()) / u_g.mean()
        mean_relative_error_water_flow += (df2["Vl out mixed"][i] - u_w.mean()) / u_w.mean()

    print("Max absolute error gas flow:", max_error_gas_flow)
    mean_relative_error_gas_flow /= 3.
    mean_relative_error_water_flow /= 3.
    print("Mean relative error gas flow:", mean_relative_error_gas_flow)
    print("Mean relative error water flow:", mean_relative_error_water_flow)
"""Scratch helpers for comparing experiment and simulation outputs."""
