"""Helpers for the nitrogen-and-water comparison datasets."""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR
PROJECT_ROOT = BASE_DIR.parents[1]
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "figures" / "compare_to_flow_cell"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def plot_sept3():
    df = pd.read_csv(DATA_DIR / "sept3.csv")
    fig, ax = plt.subplots()
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * 60.
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 60.
    dPs = df["Pw (psig)"]
    ax.plot(dPs, u_gas, 'o', label='Gas (+Water)', mfc='None')
    ax.plot(dPs, u_water, 'x', label='Water (+Gas)')
    ax.set_xlabel("Pressure drop along permeate channel (psi)")
    ax.set_ylabel("Flow-rate of phase (mL/min)")

    df2 = pd.read_csv(DATA_DIR / "sept3-gas-only.csv")
    u_gas = df2["Vgas (mL)"] / df2["tgas (s)"] * 60.
    dPs = df2["Pw (psig)"]
    ax.plot(dPs, u_gas, 's', label='Gas', mfc='None')

    ax.legend()
    ax.grid()
    fig.savefig(FIGURE_DIR / "two-phase.png")


def plot_june10():
    df = pd.read_csv(DATA_DIR / "june10.csv")
    fig, ax = plt.subplots(nrows=2, sharex=True)
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * 60.
    rho_water = 0.998  # g/mL
    u_water = df["mwater (g)"]/rho_water / df["twater (s)"] * 60.
    dPs = df["Pw (psig)"]
    ax[0].plot(dPs, u_gas, 'o', label='Gas (+Water)', mfc='None')
    ax[1].plot(dPs, u_water, 'x', label='Water (+Gas)')
    ax[1].set_xlabel("Pressure drop along permeate channel (psi)")
    ax[0].set_ylabel("Flow-rate of gas (mL/min)")
    ax[1].set_ylabel("Flow-rate of liquid(mL/min)")

    # df2 = pd.read_csv(os.path.join(DATA_DIR, "sept10-gas-only.csv"))
    # u_gas = df2["Vgas (mL)"] / df2["tgas (s)"] * 60.
    # dPs = df2["Pw (psig)"]
    # ax.plot(dPs, u_gas, 's', label='Gas', mfc='None')

    ax[0].legend()
    ax[0].grid()
    ax[1].grid()
    fig.savefig(FIGURE_DIR / "two-phase-june10.png")


if __name__ == '__main__':
    plot_june10()
    plot_sept3()
