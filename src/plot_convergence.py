import numpy as np
from scipy.stats import t, linregress


def calculate_slope_error(x, y, slope, intercept, conf=0.95):
    e = y - (intercept + slope * x)
    ssr = (e * e).sum()

    mean_squared_error = ssr / (len(e) - 2)

    xr = x - x.mean()
    m = t.ppf((1 + conf) / 2., len(e) - 1)

    return m * np.sqrt(mean_squared_error / (xr * xr).sum())


def compute_rate_and_plot(hs: np.array, Es: np.array, ax=None, label=None,
                          legend=True, log2=False, n_ignore=0, **kwargs):
    if label is None:
        label = ''
    log = np.log
    if log2:
        log = np.log2
    slope, intercept, *_ = linregress(log(hs[n_ignore:]), log(Es[n_ignore:]))
    d_line = np.linspace(hs.min(), hs.max())

    slope_error = calculate_slope_error(
        log(hs), log(Es), slope, intercept
    )
    if ax is not None:
        ax.loglog(hs, Es, 'o', mfc='None', label='Sim' + ' ' + label, **kwargs)
        label = "slope $\\approx %3.2f_{%3.2f}$" % (slope, slope_error)
        vals = d_line**slope*np.exp(intercept)
        if log2:
            vals = d_line**slope*2**(intercept)
        ax.loglog(d_line, vals, '-', label=label, **kwargs)
        if legend:
            ax.legend()
        if log2:
            ax.set_xscale('log', base=2)
            ax.set_yscale('log', base=2)

    return slope, slope_error
