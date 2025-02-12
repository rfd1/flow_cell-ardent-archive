import numpy as np
import matplotlib.pyplot as plt


class Data:
    """

    Attributes
    ----------
    indices : np.array
        integers corresponding to experiment numbers
    Pwins : np.array
         inlet pressure of water in psig
    ts : np.array
        collection times in seconds
    ms : np.array
        mass of water collected in gs
    Pfins : np.array
        feed pressures measured
    notes : list, optional
        notes for each experiment, defaults to None
    Q_mL_min : np.array
        flow arate of water in mL/min

    """
    def __init__(self, indices: np.array, Pwins: np.array,
                 ts: np.array, mtots: np.array, Pfins: np.array, notes=None,
                 m_vial=13.5):
        assert indices.shape[0] == Pwins.shape[0], "Inconsistent lens"
        assert indices.shape[0] == ts.shape[0], "Inconsistent lens"
        assert indices.shape[0] == mtots.shape[0], "Inconsistent lens"
        assert indices.shape[0] == Pfins.shape[0], "Inconsistent lens"
        if notes is not None:
            assert indices.shape[0] == len(notes), "notes"
        else:
            notes = [None]*indices.shape[0]
        self.indices = indices
        self.Pwins = Pwins
        self.ts = ts
        self.ms = mtots - m_vial
        self.Pfins = Pfins
        self.notes = notes

    def calculate(self, d=0.997):
        # d is the density of water in g/mL
        self.Q_mL_min = self.ms/d/(self.ts/60.)
        self.slope_mL_min_psi = np.inner(
            self.Pwins, self.Q_mL_min
        ) / np.inner(self.Q_mL_min, self.Q_mL_min)

    def plot(self, ax, label_axis=True, label=None,
             ls='-', symbol='o', color="C0"):

        ax.plot(self.Q_mL_min, self.Pwins, symbol,
                label=label, mfc='None', color=color)
        Qs = np.linspace(0., self.Q_mL_min.max())
        ax.plot(Qs, Qs*self.slope_mL_min_psi, ls, color=color,
                label="slp=$%3.2f$" % self.slope_mL_min_psi)
        if label_axis:
            ax.set_xlabel("Flow rate (mL/min)")
            ax.set_ylabel("Pressure drop (psi)")


def get_june_19_lowPfin():
    return Data(
        indices=np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=int),
        Pwins=np.array([2.3, 4.8, 8.2, 12.3, 16.4, 21.8, 26.2, 16.0, 6.6]),
        ts=np.array([2.*60+1.44, 60.+7.12, 35.47, 20.44, 20.13, 13.22,
                     9.94, 12.28, 38.32]),
        mtots=np.array([20.5, 27.8, 27.4, 25.9, 29.9, 28.8, 27.7, 24.8, 27.2]),
        Pfins=np.array([44.7, 45.5, 45.7, 45.7, 45.7, 45.7, 45.7, 45.7, 45.7]),
        m_vial=13.5,
        notes=["Air exiting perm channel b/c hose not aligned"] + [None]*8
    )


def get_june_19_highPfin():
    return Data(
        indices=np.array([10, 11, 12, 13, 14, 15, 16, 17], dtype=int),
        Pwins=np.array([6.6, 10.2, 15.4, 19.2, 26.2, 18.8, 11.23, 5.2]),
        ts=np.array([39.31, 39.50, 30.69, 23.37, 17.12, 19.84,
                     33.03, 60. + 45.85]),
        mtots=np.array([23.1, 27.9, 30.6, 29.7, 29.8, 27.4, 26.5, 26.2]),
        Pfins=np.array([80., 80., 79.5, 79.2, 79.2, 79.3, 79.3, 79.3]),
        m_vial=13.6
    )


def get_august_29_lowPfin():
    return Data(
        indices=np.array([18, 19, 20, 21, 22], dtype=int),
        Pwins=np.array([14, 18.6, 22.6, 18.6, 8.25]) - 0.2,
        ts=np.array([21.95, 18.84, 17.44, 15.21, 33.65]),
        mtots=np.array([17, 19.8, 22.3, 15.2, 17.1]),
        Pfins=np.array([86, 86, 86, 86, 86]),
        m_vial=0
    )


def get_august_29_medPfin():
    return Data(
        indices=np.array([23, 24, 25, 26], dtype=int),
        Pwins=np.array([8.8, 15.9, 24.2, 7.05])-0.2,
        ts=np.array([37.70, 23.53, 17.31, 45.46]),
        mtots=np.array([17.9, 20.4, 22.1, 17.0]),
        Pfins=np.array([110, 110, 110, 110]),
        m_vial=0
    )


def get_august_29_highPfin():
    return Data(
        indices=np.array([27, 28, 29, 30, 31, 32, 33, 34], dtype=int),
        Pwins=np.array([5.3, 8.8, 14.55, 18.6, 24.8, 35.2, 40.2, 5.3])-0.2,
        ts=np.array([60.83, 34.29, 38.82, 22.17, 24.30, 19.07, 12.69, 67.98]),
        mtots=np.array([13.2, 14.1, 25.5, 18.1, 26.8, 28.3, 22.2, 15.5]),
        Pfins=np.array([144.1, 144.1, 144.1, 144.1, 144.1, 144.1, 144.1, 144.1]),
        m_vial=0
    )


if __name__ == '__main__':
    fig, ax = plt.subplots(figsize=(5., 5.), dpi=300)

    data = get_june_19_lowPfin()
    data.calculate()
    data.plot(ax, label="Pf=45psig, Jun")

    data = get_june_19_highPfin()
    data.calculate()
    data.plot(ax, label="Pf=80psig, Jun", color='C1', symbol='x')

    data = get_august_29_lowPfin()
    data.calculate()
    data.plot(ax, label="Pf=%3.fpsig, Aug" % data.Pfins.mean(),
              color='C2', symbol='x')

    data = get_august_29_medPfin()
    data.calculate()
    data.plot(ax, label="Pf=%3.fpsig, Aug" % data.Pfins.mean(),
              color='C3', symbol='s')

    data = get_august_29_highPfin()
    data.calculate()
    data.plot(ax, label="Pf=%3.fpsig, Aug" % data.Pfins.mean(),
              color='C4', symbol='^')

    ax.legend(ncol=2)
    fig.savefig("water.png")
