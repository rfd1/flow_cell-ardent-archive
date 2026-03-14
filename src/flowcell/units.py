"""Unit-conversion helpers and shared physical constants."""

R_SI_UNITS = 8.314


def bar_to_Pa(P):
    """Convert pressure in bar to pa

    Parameters
    ----------
    P : float
        pressure in bar

    Returns
    -------
    float
        pressure in Pa
    """
    return P*100000.


def psig_to_Pa(P):
    """Convert pressure in psig to pa

    Parameters
    ----------
    P : float
        pressure in psig

    Returns
    -------
    float
        pressure in Pa
    """
    return (P + 14.695979)*1e5/14.5038


def celcius_to_kelvin(T):
    """Convert temperature in celcius to kelvin

    >>> celcius_to_kelvin(0.)
    273.15
    >>> celcius_to_kelvin(100.)
    373.15

    Parameters
    ----------
    T : float
        temperature in deg C

    Returns
    -------
    float
        temperature in K
    """
    return T + 273.15


def inches_to_meters(L):
    """Convert inches to meters

    >>> inches_to_meters(1.)
    0.0254

    Parameters
    ----------
    L : float
        length in inches

    Returns
    -------
    float
        length in meters
    """
    return L*2.54/100.


def mil_to_meters(L):
    """Convert milli(inches) to meters

    >>> mil_to_meters(1000.)
    0.0254

    Parameters
    ----------
    L : float
        length in mils (milliinches)

    Returns
    -------
    float
        length in meters
    """
    return inches_to_meters(L/1000.)


def GPU_to_SI(x):
    """Convert permeance in GPU unit to SI units

    Note
    ----
    SI units are mol/Pa/m2/s

    Parameters
    ----------
    x : float
        permeance in GPU units
    """
    return x*3.35e-10


def SI_to_GPU(x):
    """Convert permeance in GPU unit to SI units

    Note
    ----
    SI units are mol/Pa/m2/s

    Parameters
    ----------
    x : float
        permeance in GPU units
    """
    return x/3.35e-10
