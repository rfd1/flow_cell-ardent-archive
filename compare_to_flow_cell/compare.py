import os
import matplotlib.pyplot as plt
import pandas as pd
from src.units import psig_to_Pa


BASE_DIR = os.path.dirname(__file__)


if __name__ == '__main__':
    df = pd.read_csv(os.path.join(BASE_DIR, "data", "sept3.csv"))
    fig, ax = plt.subplots(nrows=2, figsize=(5.0, 5.0), sharex=True)
    d_gas = psig_to_Pa(0.)/8.314/298.*1e-6  # mol/mL
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * d_gas
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 1. / 18.02
    dPs = df["Pw (psig)"]
    df2 = pd.read_csv(os.path.join(BASE_DIR, "results.csv"))
    ax[0].plot(dPs, u_gas*60., 'o', label='Experiment', mfc='None')
    ax[1].plot(dPs, u_water, 'o', label='Experiment', mfc='None')

    ax[1].set_xlabel("Water inlet pressure (psig)")
    ax[0].set_ylabel("Outlet flow rate (mol/s)")
    ax[1].set_ylabel("Outlet flow rate (mol/min)")

    ax[0].plot(df2["Pw (psig)"], df2["Vg out mixed"]*60., '--d',
               label='Simulation', mfc='None')
    ax[1].plot(df2["Pw (psig)"], df2["Vl out mixed"], '--d',
               label='Simulation', mfc='None')
    ax[0].grid()
    ax[1].grid()
    ax[0].set_ylim([0.0, 0.015])
    ax[1].set_ylim([0.0, 0.1])
    ax[0].set_xlim([10., 70.])

    ax[0].legend(facecolor='None')
    ax[1].legend(facecolor='None')
    fig.subplots_adjust(left=0.18, right=0.98, top=0.98, hspace=0.04)
    fig.savefig(os.path.join(BASE_DIR, "results.png"), transparent=True)

    fig2, ax2 = plt.subplots()

    ax2.plot(df2["Pw (psig)"], df2["s out"], '--*', label='stadard')
    ax2.grid()
    ax2.set_ylabel("Saturation")
    fig2.savefig(os.path.join(BASE_DIR, "s-out.png"))
