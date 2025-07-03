import numpy as np
from scipy.stats import t, linregress


def calculate_slope_error(x, y, slope, intercept, conf=0.95):
    e = y - (intercept + slope * x)
    ssr = (e * e).sum()

    mean_squared_error = ssr / (len(e) - 2)

    xr = x - x.mean()
    m = t.ppf((1 + conf) / 2., len(e) - 1)

    return m * np.sqrt(mean_squared_error / (xr * xr).sum())


def compute_rate_and_plot(hs: np.array, Es: np.array, f_plot=None,
                          symbol='o', n_ignore=0, **kwargs):
    slope, intercept, *_ = linregress(hs[n_ignore:], np.log(Es[n_ignore:]))
    d_line = np.linspace(hs.min(), hs.max())

    slope_error = calculate_slope_error(
        hs, np.log(Es), slope, intercept
    )
    if f_plot is not None:
        f_plot(hs, Es, symbol, mfc='None', **kwargs)
        # kwargs['label'] = "$\\mathrm{slp}\\approx%3.2f\\pm{%3.2f}$" % (slope, slope_error)
        if 'label' in kwargs:
            kwargs.pop('label')
        vals = np.exp(d_line*slope + intercept)
        f_plot(d_line, vals, '-', **kwargs)

    return slope, slope_error
