"""Unit tests for the conversion helpers in :mod:`flowcell_1d.units`."""

import doctest
from flowcell_1d import units
# from flowcell_1d.units import (psig_to_Pa,
#                        celcius_to_kelvin,
#                        inches_to_meters)
import numpy as np


def test_psig_to_pa():
    Pa = units.psig_to_Pa(0.)
    assert np.isclose(Pa, 101325.)

    Pa = units.psig_to_Pa(10. - 14.6959488)
    assert np.isclose(Pa, 68947.6)


def test_celcius_to_kelvin():
    assert np.isclose(273.15, units.celcius_to_kelvin(0.))
    assert np.isclose(373.15, units.celcius_to_kelvin(100.))


def test_inches_to_meters():
    assert np.isclose(0.0254, units.inches_to_meters(1.))
    assert np.isclose(1., units.inches_to_meters(39.3701))


def test_bar_to_Pa():
    Pa = units.bar_to_Pa(0.)
    assert np.isclose(Pa, 0.)

    Pa = units.bar_to_Pa(1.)
    assert np.isclose(Pa, 100000., rtol=1e-8)


def test_docstring():
    doctest_results = doctest.testmod(m=units)
    assert doctest_results.failed == 0


if __name__ == '__main__':
    # test_psig_to_pa()
    # test_celcius_to_kelvin()
    # test_inches_to_meters()
    test_docstring()
