"""Utilities for fitting and plotting convergence-rate data."""

import numpy as np
from scipy.stats import t, linregress


def calculate_slope_error(x, y, slope, intercept, conf=0.95):
    if len(x) < 3:
        return np.inf
    e = y - (intercept + slope * x)
    ssr = (e * e).sum()

    mean_squared_error = ssr / (len(e) - 2)

    xr = x - x.mean()
    if np.allclose(xr, 0.0):
        return np.inf
    m = t.ppf((1 + conf) / 2., len(e) - 1)

    return m * np.sqrt(mean_squared_error / (xr * xr).sum())


def compute_rate_and_plot(rate_x: np.array, Es: np.array, f_plot=None,
                          symbol='o', n_ignore=0, x_plot=None, ax=None,
                          **kwargs):
    rate_x = np.asarray(rate_x, dtype=float)
    Es = np.asarray(Es, dtype=float)
    if x_plot is None:
        x_plot = rate_x
    x_plot = np.asarray(x_plot, dtype=float)

    mask = np.isfinite(rate_x) & np.isfinite(Es) & np.isfinite(x_plot)
    mask &= (rate_x > 0.0) & (Es > 0.0)
    rate_x = rate_x[mask]
    Es = Es[mask]
    x_plot = x_plot[mask]

    if n_ignore:
        rate_x = rate_x[n_ignore:]
        Es = Es[n_ignore:]
        x_plot = x_plot[n_ignore:]

    if len(rate_x) < 2:
        return np.nan, np.inf

    log_rate_x = np.log2(rate_x)
    log_Es = np.log2(Es)
    slope, intercept, *_ = linregress(log_rate_x, log_Es)

    slope_error = calculate_slope_error(
        log_rate_x, log_Es, slope, intercept
    )
    if f_plot is None and ax is not None:
        f_plot = ax.plot
    if f_plot is not None:
        order = np.argsort(x_plot)
        f_plot(x_plot[order], Es[order], symbol, mfc='None', **kwargs)
        if 'label' in kwargs:
            kwargs.pop('label')
        vals = 2 ** (log_rate_x[order] * slope + intercept)
        f_plot(x_plot[order], vals, '-', **kwargs)

    return slope, slope_error


def compute_refinement_rate_and_plot(refinement: np.array, Es: np.array, f_plot=None,
                                     symbol='o', n_ignore=0, x_plot=None, ax=None,
                                     **kwargs):
    refinement = np.asarray(refinement, dtype=float)
    Es = np.asarray(Es, dtype=float)
    if x_plot is None:
        x_plot = refinement
    x_plot = np.asarray(x_plot, dtype=float)

    mask = np.isfinite(refinement) & np.isfinite(Es) & np.isfinite(x_plot)
    mask &= (Es > 0.0)
    refinement = refinement[mask]
    Es = Es[mask]
    x_plot = x_plot[mask]

    if n_ignore:
        refinement = refinement[n_ignore:]
        Es = Es[n_ignore:]
        x_plot = x_plot[n_ignore:]

    if len(refinement) < 2:
        return np.nan, np.inf

    log_Es = np.log2(Es)
    log_slope, intercept, *_ = linregress(refinement, log_Es)
    displayed_rate = -log_slope
    slope_error = calculate_slope_error(refinement, log_Es, log_slope, intercept)

    if f_plot is None and ax is not None:
        f_plot = ax.plot
    if f_plot is not None:
        order = np.argsort(x_plot)
        f_plot(x_plot[order], Es[order], symbol, mfc='None', **kwargs)
        if 'label' in kwargs:
            kwargs.pop('label')
        vals = 2 ** (log_slope * x_plot[order] + intercept)
        f_plot(x_plot[order], vals, '-', **kwargs)

    return displayed_rate, slope_error
