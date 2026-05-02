"""Regression tests for the relative flow-rate objective wiring.

These stay solver-free. The eq. 60 checks use the same canned residuals as
the existing weighting tests; the relative-objective check uses the
dimensional Corey-w10 flow-rate table recorded in
``tasks/gas-weight-10-refit.md`` section 2.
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


COREY_W1_EQ60_ERR_GAS = [
    5.393227788955818e-05,
    0.00873864106813544,
    0.004481080431775836,
]
COREY_W1_EQ60_ERR_WATER = [
    0.7937901344533174,
    0.7951132844438575,
    0.7950746072041817,
]

VGM_WIDE_W1_EQ60_ERR_GAS = [
    0.022907273258961178,
    0.03347686571141959,
    0.03450295455878867,
]
VGM_WIDE_W1_EQ60_ERR_WATER = [
    0.5497658065789714,
    0.5498090657463823,
    0.5498089950988332,
]

# (Q_g_exp, Q_g_Corey-w10, Q_L_exp, Q_L_Corey-w10) from the dimensional
# table in tasks/gas-weight-10-refit.md section 2 / compare-w10-experiments.csv.
COREY_W10_DIMENSIONAL_FLOWS = [
    (
        0.00012181479693494136,
        0.00012190745829526443,
        0.07427809914573194,
        0.07254422689193461,
    ),
    (
        0.0001318719755957847,
        0.00015090195349598477,
        0.03964113192552614,
        0.04137467758955161,
    ),
    (
        0.0001583186907649877,
        0.00016806030932317353,
        0.01683591529387334,
        0.015101911076086858,
    ),
]


@pytest.mark.parametrize(
    "label,err_gas,err_water,expected",
    [
        (
            "corey-w1",
            COREY_W1_EQ60_ERR_GAS,
            COREY_W1_EQ60_ERR_WATER,
            0.803851925511993,
        ),
        (
            "vgm-wide-w1",
            VGM_WIDE_W1_EQ60_ERR_GAS,
            VGM_WIDE_W1_EQ60_ERR_WATER,
            0.584312020305171,
        ),
    ],
)
def test_eq60_objective_flag_reproduces_existing_w1_optima_byte_identically(
    fit_module, label, err_gas, err_water, expected
):
    objective = fit_module.compose_objective(
        err_gas,
        err_water,
        norm="max",
        gas_residual_weight=1.0,
        objective="eq60",
    )
    assert objective.hex() == expected.hex(), label


def test_relative_w10_at_corey_w10_optimum_matches_dimensional_hand_value(fit_module):
    rel_gas = [
        fit_module.relative_residual(g_exp, g_model)
        for g_exp, g_model, _water_exp, _water_model in COREY_W10_DIMENSIONAL_FLOWS
    ]
    rel_water = [
        fit_module.relative_residual(water_exp, water_model)
        for _g_exp, _g_model, water_exp, water_model in COREY_W10_DIMENSIONAL_FLOWS
    ]

    assert max(rel_gas) == pytest.approx(0.14430645945982454)
    assert max(rel_water) == pytest.approx(0.10299435388686543)
    objective = fit_module.compose_objective(
        rel_gas,
        rel_water,
        norm="max",
        gas_residual_weight=10.0,
        objective="relative",
    )
    assert objective == pytest.approx(1.5460589484851108, rel=1e-15, abs=1e-15)
