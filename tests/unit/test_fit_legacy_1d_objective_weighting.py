"""Unit tests for the gas-residual weighting in ``fit_legacy_1d_results.py``.

These exercise ``compose_objective`` (the pure aggregation/weighting helper
extracted from the Nelder-Mead objective) against the per-experiment
residuals recorded in the previous probe's three-norm artifact, and check
that:

* ``--gas-residual-weight 1`` reproduces the published objective values in
  ``fit-legacy-1d.json``, ``fit-legacy-1d-vgm.json``, and
  ``fit-legacy-1d-vgm-widebounds.json`` to floating-point precision.
* ``--gas-residual-weight 10`` reproduces the manuscript-eq.-60 objective
  values recorded in ``compare-three-norms.json``.

The FlowCell solver is *not* invoked; we feed canned residuals directly
into ``compose_objective``. The published artifacts above were produced
by the same code path, so floating-point parity is the right correctness
bar.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPT = (
    PROJECT_ROOT
    / "research"
    / "experiments"
    / "compare_to_flow_cell"
    / "fit_legacy_1d_results.py"
)


@pytest.fixture(scope="module")
def fit_module():
    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))
    spec = importlib.util.spec_from_file_location("fit_legacy_1d_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Per-experiment residuals lifted from the previous probe's
# `compare-three-norms.json` (see also `compare-corey-vs-vgm-experiments.csv`
# and the wide-bounds equivalent). They match the residuals computed by
# the FlowCell solver at each fit's (k_yy_scale, pi_scale).
COREY_ERR_GAS = [5.393227788955818e-05, 0.00873864106813544, 0.004481080431775836]
COREY_ERR_WATER = [0.7937901344533174, 0.7951132844438575, 0.7950746072041817]

VGM_NARROW_ERR_GAS = [
    0.00023310926790238995,
    0.008438606794764783,
    0.006929221520159526,
]
VGM_NARROW_ERR_WATER = [
    1.4171427840347448,
    1.4170953704392275,
    0.12883707101473263,
]

VGM_WIDE_ERR_GAS = [
    0.022907273258961178,
    0.03347686571141959,
    0.03450295455878867,
]
VGM_WIDE_ERR_WATER = [
    0.5497658065789714,
    0.5498090657463823,
    0.5498089950988332,
]


@pytest.mark.parametrize(
    "label,err_gas,err_water,expected_w1,expected_w10",
    [
        # weight 1 values are the `objective` field of each fit JSON.
        # weight 10 values are the `by_norm.max.objective` field of
        # `compare-three-norms.json`.
        ("corey", COREY_ERR_GAS, COREY_ERR_WATER, 0.803851925511993, 0.882499695125212),
        (
            "vgm-narrow",
            VGM_NARROW_ERR_GAS,
            VGM_NARROW_ERR_WATER,
            1.4255813908295096,
            1.5015288519823926,
        ),
        (
            "vgm-wide",
            VGM_WIDE_ERR_GAS,
            VGM_WIDE_ERR_WATER,
            0.584312020305171,
            0.894838611334269,
        ),
    ],
)
def test_compose_objective_max_norm(
    fit_module, label, err_gas, err_water, expected_w1, expected_w10
):
    obj_w1 = fit_module.compose_objective(
        err_gas, err_water, norm="max", gas_residual_weight=1.0
    )
    obj_w10 = fit_module.compose_objective(
        err_gas, err_water, norm="max", gas_residual_weight=10.0
    )
    assert obj_w1 == pytest.approx(expected_w1, rel=1e-12, abs=1e-12), label
    assert obj_w10 == pytest.approx(expected_w10, rel=1e-12, abs=1e-12), label


def test_weight_difference_isolates_gas_term(fit_module):
    """objective(w=10) - objective(w=1) must equal 9 * max(|err_gas|)."""
    diff = fit_module.compose_objective(
        COREY_ERR_GAS, COREY_ERR_WATER, norm="max", gas_residual_weight=10.0
    ) - fit_module.compose_objective(
        COREY_ERR_GAS, COREY_ERR_WATER, norm="max", gas_residual_weight=1.0
    )
    assert diff == pytest.approx(9.0 * max(COREY_ERR_GAS), rel=1e-12, abs=1e-12)


def test_aggregate_norm_max(fit_module):
    assert fit_module._aggregate_norm([0.1, -0.3, 0.2], "max") == pytest.approx(0.3)


def test_aggregate_norm_sum(fit_module):
    assert fit_module._aggregate_norm([0.1, -0.3, 0.2], "sum") == pytest.approx(0.6)


def test_aggregate_norm_rms(fit_module):
    # rms([0.1, -0.3, 0.2]) = sqrt((0.01 + 0.09 + 0.04)/3) = sqrt(0.0466...)
    expected = (0.01 + 0.09 + 0.04) / 3.0
    assert fit_module._aggregate_norm([0.1, -0.3, 0.2], "rms") == pytest.approx(
        expected**0.5
    )


def test_aggregate_norm_unknown_raises(fit_module):
    with pytest.raises(ValueError, match="Unknown norm"):
        fit_module._aggregate_norm([0.1], "linf")


def test_aggregate_norm_empty(fit_module):
    assert fit_module._aggregate_norm([], "max") == 0.0
