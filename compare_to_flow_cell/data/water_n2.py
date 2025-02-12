import os
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(
    os.path.dirname(BASE_DIR), "data"
)


if __name__ == '__main__':
    df = pd.read_csv(os.path.join(DATA_DIR, "sept3.csv"))
    fig, ax = plt.subplots()
    u_gas = df["Vgas (mL)"] / df["tgas (s)"] * 60.
    u_water = df["Vwater (mL)"] / df["twater (s)"] * 60.
    dPs = df["Pw (psig)"]
    ax.plot(dPs, u_gas, 'o', label='Gas (+Water)', mfc='None')
    ax.plot(dPs, u_water, 'x', label='Water (+Gas)')
    ax.set_xlabel("Pressure drop along permeate channel (psi)")
    ax.set_ylabel("Flow-rate of phase (mL/min)")

    df2 = pd.read_csv(os.path.join(DATA_DIR, "sept3-gas-only.csv"))
    u_gas = df2["Vgas (mL)"] / df2["tgas (s)"] * 60.
    dPs = df2["Pw (psig)"]
    ax.plot(dPs, u_gas, 's', label='Gas', mfc='None')

    ax.legend()
    ax.grid()
    fig.savefig("two-phase.png")
