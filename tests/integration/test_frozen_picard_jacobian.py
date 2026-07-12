"""Integration tests for the frozen-Picard Banach certificate diagnostics."""

import os

import numpy as np
import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("multiphenicsx")

from flowcell_1d.flow_cell import FlowCell, Parameters  # noqa: E402


os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _make_flow_cell() -> FlowCell:
    params = Parameters()
    params.scale()
    return FlowCell(
        N=2,
        k=1,
        num_refinements=1,
        varphi=0.10,
        structured=False,
        sigma_min_diagnostics=True,
        banach_certificate_diagnostics=True,
        **params.make_kwargs(),
    )


@pytest.mark.slow
def test_frozen_picard_residual_and_banach_certificate():
    flow_cell = _make_flow_cell()
    flow_cell.assemble()

    # The frozen residual F0 matches the full residual F at the initial guess
    # by construction; only assembly roundoff on O(1e3) entries survives.
    flow_cell._initialize_solution_guess(flow_cell.problem.u)
    flow_cell._update_inverse_linearization(flow_cell.problem.u)
    assert flow_cell.assemble_frozen_picard_residual_norm() < 1.0e-6

    solution = flow_cell.solve_iteratively()
    assert flow_cell.problem._snes.getConvergedReason() > 0

    assert len(flow_cell.linearized_sigma_min_results) > 0
    for entry in flow_cell.linearized_sigma_min_results:
        sigma_min_a0 = entry["sigma_min_A0"]
        perturbation_norm = entry["perturbation_norm"]
        banach_lower_bound = entry["banach_lower_bound"]
        assert sigma_min_a0 > 0.0
        assert np.isfinite(perturbation_norm)
        assert banach_lower_bound == pytest.approx(
            sigma_min_a0 - perturbation_norm, rel=1.0e-12
        )
        # Weyl inequality: sigma_min(A0 + E) >= sigma_min(A0) - ||E||_2.
        assert entry["linearized_sigma_min"] >= banach_lower_bound - 1.0e-10

    # Freezing is consistent at the converged state too.
    assert flow_cell.assemble_frozen_picard_residual_norm() < 1.0e-6

    diagnostics = flow_cell.admissibility_diagnostics()
    for key in (
        "saturation_min",
        "saturation_max",
        "trace_saturation_min",
        "trace_saturation_max",
        "pressure_gap_min",
        "gas_weight_min",
        "water_weight_min",
        "humid_balance_defect",
        "humid_balance_defect_relative",
        "dry_nitrogen_balance_defect",
        "dry_nitrogen_balance_defect_relative",
    ):
        assert key in diagnostics
    assert 0.0 < diagnostics["saturation_min"] < 1.0
    assert diagnostics["gas_weight_min"] > 0.0
    assert diagnostics["water_weight_min"] > 0.0
    # The dry-nitrogen budget is the identity the assembled system satisfies
    # by construction (constants lie in the P test space); the derived
    # humid-gas budget differs by the composition reweighting, O(c_gw).
    assert diagnostics["dry_nitrogen_balance_defect"] == pytest.approx(
        0.0, abs=1.0e-10
    )
    assert 1.0e-4 < abs(diagnostics["humid_balance_defect_relative"]) < 0.1

    observables = flow_cell.outlet_observables(solution=solution)
    p_gw = flow_cell.P_gw.value
    p_atm = flow_cell.P_atm.value
    # Ug_out is the total humid-gas outlet flow: the dry nitrogen flux
    # NN_out carries the outlet composition prefactor P_atm/(P_atm - P_gw).
    expected_ug_out = observables.nn_out*p_atm/(p_atm - p_gw)
    assert observables.ug_out == pytest.approx(expected_ug_out, rel=1.0e-12)
    expected_ul_out = observables.nw_out - (
        p_gw/(p_atm - p_gw)
    )*observables.nn_out
    assert observables.ul_out == pytest.approx(expected_ul_out, rel=1.0e-12)
