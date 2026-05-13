"""Water-flow datasets for transverse and orientation-sensitive experiments."""

import numpy as np
import matplotlib.pyplot as plt
from water import Data
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "artifacts" / "figures" / "compare_to_flow_cell"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def get_dec_19_medPfin():
    return Data(
        indices=np.array([1, 2, 3, 4, 5], dtype=int),
        Pwins=np.array([5.25, 9.8, 16.4, 22.5, 28.3]),
        ts=np.array([59.99, 60.+1.52, 60.+2.56, 34.61, 33.70]),
        mtots=np.array([23.17, 44.64, 72.70, 56.55, 69.94]),
        Pfins=np.array([121., 121., 121., 121., 121.]),
        m_vial=0.,
    )


def get_dec_19_highPfin():
    return Data(
        indices=np.array(list(range(1, 15)), dtype=int),
        Pwins=np.array([28.5, 22.3, 22.6, 18.8, 14.4, 9.6, 5.6, 6.2, 10.2, 15.5, 19.9, 24.2, 25.1, 28.5]),
        ts=np.array([33.10, 47.44, 44.80, 40.37, 43.52, 45.19, 60.+16.32, 60. + 57.37, 60.+55.71, 51.14, 60.83, 63.72, 60.21, 52.59]),
        mtots=np.array([
            68.79, 80.82, 76.69, 58.02, 48.06, 33.8, 32.8, 50.81, 84.49, 55.55, 86.7, 110.76, 109.66, 107.07
      ]),
        Pfins=np.array([146.]*14),
        m_vial=0.,
        notes=['air not displaces'] + [None]*13
    )


def get_dec_19_lowPfin():
    return Data(
        indices=np.array(list(range(1, 6)), dtype=int),
        Pwins=np.array([28.8, 22.4, 18.2, 10.6, 3.8]),
        ts=np.array([59.58, 44.53, 58.34, 60.*3 + 2.89, 60.*3+45.23]),
        mtots=np.array([
            131.47, 77.82, 82.27, 160.77,  61.88
      ]),
        Pfins=np.array([82.5]*5),
        m_vial=0.,
    )


def get_may_8_2025_highPfin():
    return Data(
        indices=np.array(list(range(1, 8)), dtype=int),
        Pwins=np.array([
            29.8, 26.8, 22.4, 18.8, 14.4, 11.4, 8.3]),
        ts=np.array([
           28.98, 30.90, 37.98, 42.32, 47.13, 60.48, 80.80 
        ]),
        mtots=np.array([
            60.4, 57.1, 60.3, 55.5,
            48.3, 48.3, 44.1
      ]),
        Pfins=np.array([153.]*7),
        m_vial=0.,
    )


def get_June_5_2025_highPfin():
    return Data(
        indices=np.array(list(range(1, 9)), dtype=int),
        Pwins=np.array([
            14.4, 19.7, 25.5, 28.9,
            24.8, 22.3, 18.2, 12.0
        ]),
        ts=np.array([
            59.97, 77.88, 49.41, 86.07, 66.85, 86.47, 72.43, 122.56
        ]),
        mtots=np.array([
            34.7, 64.8, 54.9, 107.9, 72.8, 82.0, 54.1, 55.2
      ]),
        Pfins=np.array([
            158., 158., 158., 158., 158., 158., 160., 160.
        ]),
        m_vial=0.,
    )


def get_June_18_2025_highPfin():
    import pandas as pd
    df = pd.read_csv("june18-water-only.csv")
    
    return Data(
        indices=df["indices"].values.astype(int),
        Pwins=df['Pwins'].values,
        ts=df['ts'].values,
        mtots=df['mtots'].values,
        Pfins=df['Pfins'].values,
        m_vial=0.,
    )

def get_June_19_2025_highPfin():
    import pandas as pd
    df = pd.read_csv("june19-water-only.csv")
    
    return Data(
        indices=df["indices"].values.astype(int),
        Pwins=df['Pwins'].values,
        ts=df['ts'].values,
        mtots=df['mtots'].values,
        Pfins=df['Pfins'].values,
        m_vial=0.,
    )

def get_June_19_2025_highPfin2():
    import pandas as pd
    df = pd.read_csv("june19b-water-only.csv")
    
    return Data(
        indices=df["indices"].values.astype(int),
        Pwins=df['Pwins'].values,
        ts=df['ts'].values,
        mtots=df['mtots'].values,
        Pfins=df['Pfins'].values,
        m_vial=0.,
    )

def get_June_19_2025_oldseal():
    import pandas as pd
    df = pd.read_csv("june19d-water-only.csv")
    
    return Data(
        indices=df["indices"].values.astype(int),
        Pwins=df['Pwins'].values,
        ts=df['ts'].values,
        mtots=df['mtots'].values,
        Pfins=df['Pfins'].values,
        m_vial=0.,
    )

def get_June_19_2025_lowPfin():
    import pandas as pd
    df = pd.read_csv("june19c-water-only.csv")
    
    return Data(
        indices=df["indices"].values.astype(int),
        Pwins=df['Pwins'].values,
        ts=df['ts'].values,
        mtots=df['mtots'].values,
        Pfins=df['Pfins'].values,
        m_vial=0.,
    )


def get_June_26_2025_correct_direction_perpendicular_mandrel():
    Pw = np.array([44., 32.5, 24., 15.])
    Pf = np.array([143., 143., 143., 143.])
    t = np.array([60.56, 65.66, 71.43, 74.34])
    m = np.array([109.2, 84.6, 67.4, 41.0])
    
    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July1a_2025_correct_direction_perpendicular_mandrel():
    Pw = np.array([15., 26.25, 36.5, 46.])
    Pf = np.array([146., 146., 146., 146.])
    t = np.array([118.78, 72.63, 54.25, 80.34])
    m = np.array([58.2, 66.3, 70.0, 132.6])
    
    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July1b_2025_correct_direction_perpendicular_mandrel():
    Pw = np.array([46.25, 35.0, 25.0, 15.0])
    Pf = np.array([183.5, 183.5, 183.5, 184.])
    t = np.array([61.47, 86.28, 88.03, 89.19])
    m = np.array([100.3, 105.0, 77.8, 44.2])
    
    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_8_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([16.5, 25., 34., 46., 30., 14.5])
    Pf = 157.5*np.ones_like(Pw)
    t = np.array([49.44, 48.06, 47.84, 31.81, 41.63, 57.57])
    m = np.array([96.5, 138.2, 186.0, 161.1, 143.8, 98.5])
    
    return Data(
        indices=np.array(list(range(1, 7)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_8b_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([16.5, 30., 45.5])
    Pf = 117.*np.ones_like(Pw)
    t = np.array([66.53, 44.16, 38.09])
    m = np.array([127.8, 156.7, 195.1])
    
    return Data(
        indices=np.array(list(range(1, 4)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_14_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([9.5, 23.0, 41.])
    Pf = 156.*np.ones_like(Pw)
    t = np.array([60. + 51.78, 60. + 17.44, 51.32])
    m = np.array([96.1, 171.0, 195.1])
    
    return Data(
        indices=np.array(list(range(1, 4)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_17_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([38.5, 30.5, 20.0, 10.0])
    Pf = 157.5*np.ones_like(Pw)
    t = np.array([45.44, 52.47, 87.35, 99.84])
    m = np.array([153.4, 140.0, 153.9, 85.0])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_17b_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([10.5, 21., 30.75, 39.5])
    Pf = 157.5*np.ones_like(Pw)
    Pf[1:] = 157.
    t = np.array([91.0, 56.56, 59.94, 54.69])
    m = np.array([73.5, 97.5, 142.7, 159.1])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_17c_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([39.1, 23., 11.])
    Pf = 188*np.ones_like(Pw)
    t = np.array([58.96, 56.56, 77.4])
    m = np.array([165.5, 98.1, 63.2])

    return Data(
        indices=np.array(list(range(1, 4)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_18a_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([11., 20.5, 30.5, 40.5])
    Pf = 114.*np.ones_like(Pw)
    t = np.array([148.75, 71.28, 73.44, 81.63])
    m = np.array([109.5, 109.1, 164.3, 241.3])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_July_18b_2025():
    # Correct direction, water channels perpendicular to mandrel
    # New spacer
    Pw = np.array([45., 30., 20.75, 10.0])
    Pf = 161.5*np.ones_like(Pw)
    t = np.array([70.28, 80.34, 99.91, 241.72])
    m = np.array([213.5, 168.8, 148.2, 162.9])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_August_7_2025():
    # same spacer as july
    Pw = np.array([9.5, 19.5, 29.5, 40.])
    Pf = 139.*np.ones_like(Pw)
    t = np.array([129.47, 73.69, 71.50, 52.13])
    m = np.array([63.8, 81.5, 121.7, 117.0])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_August_Mench_data(num=1):
    """

    Numbers
    ======
    1: 8/15/2025
    2: 8/25/2025
    3: 8/29/2025
    4: 9/5/2025
    5: 9/12/2025
    6: 9/19/2025

    """
    import pandas as pd
    df = pd.read_csv("flow-cell-data-and-analysis.csv")
    number_to_date = {
        1: '8/15/2025',
        2: '8/25/2025',
        3: '8/29/2025',
        4: '9/5/2025',
        5: '9/12/2025',
        6: '9/19/2025',
    }
    df = df[df['Date '] == number_to_date[num]]
    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=df['Pw'],
        ts=df['t'],
        mtots=df['m'],
        Pfins=df['Pf'],
        m_vial=0.,
    )


def get_August_MenchOct9_transverse_a():
    """

    against water channels

    """
    Pw = np.array([10., 20., 30., 40.])
    Pf = 160.*np.ones_like(Pw)
    t = np.array([60.28, 60.25, 60.41, 60.31])
    m = np.array([29., 61.1, 90.1, 119.9])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def get_August_MenchOct9_transverse_b():
    """

    against water channels

    """
    Pw = np.array([10., 20., 30., 40.])
    Pf = 120.*np.ones_like(Pw)
    t = np.array([60.47, 60.28, 60.34, 60.16])
    m = np.array([37.8, 69.5, 100.1, 126.2])

    return Data(
        indices=np.array(list(range(1, 5)), dtype=int),
        Pwins=Pw,
        ts=t,
        mtots=m,
        Pfins=Pf,
        m_vial=0.,
    )


def plot_december():
    fig, ax = plt.subplots(figsize=(5., 5.), dpi=300)

    data = get_dec_19_medPfin()
    data.calculate()
    data.plot(ax, label="Pf=121psig, Dec")

    data = get_dec_19_highPfin()
    data.calculate()
    data.plot(ax, label="Pf=146psig, Dec", color='C1', symbol='x')

    data = get_dec_19_lowPfin()
    data.calculate()
    data.plot(ax, label="Pf=83psig, Dec", color='C2', symbol='s')

    ax.legend(ncol=2)
    ax.grid()
    fig.savefig(FIGURE_DIR / "water-transverse.png")


def plot_aging_assessment():
    fig, ax = plt.subplots(figsize=(5., 5.), dpi=300)

    # data = get_dec_19_highPfin()
    # data.calculate()
    # data.plot(ax, label="Pf=146psig, Dec '24,\npaint sealant", color='C0', symbol='o')

    # data = get_may_8_2025_highPfin()
    # data.calculate()
    # data.plot(ax, label="Pf=153psig, May '25,\npaint sealant", color='C1', symbol='x')

    # data = get_June_5_2025_highPfin()
    # data.calculate()
    # data.plot(ax, label="158", color='C0', symbol='*')

    # data = get_June_18_2025_highPfin()
    # data.calculate()
    # data.plot(ax, label="158", color='C0', symbol='o')

    # data = get_June_19_2025_highPfin()
    # data.calculate()
    # data.plot(ax, label="152", color='C0', symbol='s')

    # data = get_June_19_2025_highPfin2()
    # data.calculate()
    # data.plot(ax, label="177", color='C0', symbol='d')

    # data = get_June_19_2025_lowPfin()
    # data.calculate()
    # data.plot(ax, label="139", color='C0', symbol='^')

    # data = get_June_19_2025_oldseal()
    # data.calculate()
    # data.plot(ax, label="141", color='C0', symbol='v')

    data = get_June_26_2025_correct_direction_perpendicular_mandrel()
    data.calculate()
    data.plot(ax, label="Fuji 100-5 old, 143", color='C1', symbol='x')

    data = get_July1a_2025_correct_direction_perpendicular_mandrel()
    data.calculate()
    data.plot(ax, label="Fuji 100-5 old, 146", color='C1', symbol='o')

    # data = get_July1b_2025_correct_direction_perpendicular_mandrel()
    # data.calculate()
    # data.plot(ax, label="Fuji 100-5 old, 189", color='C1', symbol='*')

    # data = get_July_8_2025()
    # data.calculate()
    # data.plot(ax, label="158, new", color='C2', symbol='*')

    # data = get_July_8b_2025()
    # data.calculate()
    # data.plot(ax, label="117, new", color='C2', symbol='v')

    # data = get_July_14_2025()
    # data.calculate()
    # data.plot(ax, label="156, 1 wk aged", color='C2', symbol='s', ls='--')

    # data = get_July_17_2025()
    # data.calculate()
    # data.plot(ax, label="157.4, 2 startups", color='C2', symbol='x', ls='-.')

    data = get_July_17b_2025()
    data.calculate()
    data.plot(ax, label="157.5, Fuji new", color='red', symbol='o', ls='-')

    data = get_July_17c_2025()
    data.calculate()
    data.plot(ax, label="188, Fuji new", color='red', symbol='s', ls='-')

    data = get_July_18a_2025()
    data.calculate()
    data.plot(ax, label="114, Fuji new, 1s/u", color='magenta', symbol='^', ls='--')

    data = get_July_18b_2025()
    data.calculate()
    data.plot(ax, label="162, Fuji new, 2s/u", color='red', symbol='>', ls='.-')

    data = get_August_7_2025()
    data.calculate()
    data.plot(ax, label="139, Fuji new, 3s/u", color='red', symbol='d', ls='--')

    ax.legend(ncol=1)
    ax.grid()
    fig.savefig(FIGURE_DIR / "water-aging.png", dpi=600)


def plot_aging_assessment_along_channels_final():
    fig, ax = plt.subplots(figsize=(5., 5.), dpi=300)

    data = get_June_26_2025_correct_direction_perpendicular_mandrel()
    data.calculate()
    data.plot(ax, label="Fuji 100-5 old, 143", color='C1', symbol='x')

    data = get_July1a_2025_correct_direction_perpendicular_mandrel()
    data.calculate()
    data.plot(ax, label="Fuji 100-5 old, 146", color='C1', symbol='o')

    def color_function(k: int):
        return plt.cm.viridis(k / 9)

    data = get_July_17b_2025()
    data.calculate()
    data.plot(ax, label="157.5, 0 sd", color=color_function(0), symbol='o', ls='-')

    data = get_July_17c_2025()
    data.calculate()
    data.plot(ax, label="188, 0 sd", color=color_function(0), symbol='s', ls='-')

    data = get_July_18a_2025()
    data.calculate()
    data.plot(ax, label="114, 1 sd", color=color_function(1), symbol='^', ls='--')

    data = get_July_18b_2025()
    data.calculate()
    data.plot(ax, label="162, 2 sd", color=color_function(2), symbol='>', ls='.-')

    data = get_August_7_2025()
    data.calculate()
    data.plot(ax, label="139, 3 sd", color=color_function(3), symbol='d', ls='--')
    for i in range(1, 7):
        data = get_August_Mench_data(i)
        data.calculate()
        data.plot(ax, label=f"140, {i + 3} sd", color=color_function(i + 3), symbol='.', ls='-')

    ax.legend(ncol=1, fontsize=9)
    ax.grid()
    fig.subplots_adjust(right=0.99, top=0.99, left=0.15)
    fig.savefig(FIGURE_DIR / "water-aging-along-straight-channels.png", dpi=600)


def plot_straight_vs_transverse():
    fig, ax = plt.subplots(figsize=(5., 5.), dpi=300)

    data = get_July_17b_2025()
    data.calculate()
    data.plot(ax, label="157.5, along", color='C0', symbol='o', ls='-')

    data = get_July_17c_2025()
    data.calculate()
    data.plot(ax, label="188, along", color='C0', symbol='s', ls='-')

    data = get_August_MenchOct9_transverse_a()
    data.calculate()
    data.plot(ax, label="160, trans", color='C1', symbol='o', ls='-')

    data = get_August_MenchOct9_transverse_b()
    data.calculate()
    data.plot(ax, label="120, trans", color='C1', symbol='s', ls='-')

    ax.legend(ncol=1, fontsize=9)
    ax.grid()
    fig.subplots_adjust(right=0.99, top=0.99, left=0.15)
    fig.savefig(FIGURE_DIR / "water-straight-vs-transverse.png", dpi=600)


if __name__ == '__main__':
    # plot_december()
    # plot_aging_assessment_along_channels_final()
    plot_straight_vs_transverse()
