"""Regenerate liquid-flow comparison figures from tracked experiment data."""

import pandas as pd
import sys
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "research" / "data" / "compare_to_flow_cell"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from flowcell.paths import FIGURE_ARTIFACTS_DIR, ensure_dir
import water
import water_transverse


FIGURE_DIR = ensure_dir(FIGURE_ARTIFACTS_DIR)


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
    fig.savefig(FIGURE_DIR / "water-plots-june.png", dpi=300)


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
    fig.savefig(FIGURE_DIR / "water-plots-august.png", dpi=300)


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
    fig.savefig(FIGURE_DIR / "water-plots-feed-pressure-comparison.png", dpi=300)


if __name__ == "__main__":
    along_vs_transverse()
    # june()
    # august()
    # plt.show()
