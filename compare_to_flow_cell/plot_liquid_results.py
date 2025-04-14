import pandas as pd
import os, sys
sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "data"))

import matplotlib.pyplot as plt
from data import water, water_transverse


def june():
    data_lowP = water.get_june_19_lowPfin()
    data_highP = water.get_june_19_highPfin()
    data_lowP.calculate()
    data_highP.calculate()
    fig, ax = plt.subplots()
    data_lowP.plot(ax, label="Feed Pres: 46 psig", color='C0', symbol='o')
    data_highP.plot(ax, label="Feed Pres: 80 psig", color='C1', symbol='x')
    ax.grid()
    ax.legend()
    fig.savefig("water-plots-june.png", dpi=300)


def august():
    data_lowP = water.get_august_29_lowPfin()
    data_highP = water.get_august_29_highPfin()
    data_june = water.get_june_19_highPfin()
    data_junelow = water.get_june_19_lowPfin()
    data_junelow.calculate()
    data_lowP.calculate()
    data_highP.calculate()
    data_june.calculate()
    fig, ax = plt.subplots()
    data_junelow.plot(ax, label="Feed Pres: 46 psig (June)", color='C0', symbol='o')
    data_june.plot(ax, label="Feed Pres: 80 psig (June)", color='C1', symbol='x')
    data_lowP.plot(ax, label="Feed Pres: 86 psig", color='C1', symbol='*', ls='--')
    data_highP.plot(ax, label="Feed Pres: 144 psig", color='C2', symbol='v', ls='--')
    ax.grid()
    ax.legend()
    fig.savefig("water-plots-august.png", dpi=300)


def along_vs_transverse():
    along_channels = water.get_august_29_highPfin()
    transverse_channels = water_transverse.get_dec_19_highPfin()

    fig, ax = plt.subplots()
    along_channels.calculate()
    along_channels.plot(ax, label="144 psig", color='C2', symbol='v', ls='--')
    transverse_channels.calculate()
    transverse_channels.plot(ax, label="146 psig, spacer rotated 90 deg", color='C3', symbol='<', ls='-.')
    ax.grid()
    ax.legend()
    fig.savefig("water-plots-feed-pressure-comparison.png", dpi=300)


if __name__ == "__main__":
    along_vs_transverse()
    # june()
    # august()
    # plt.show()