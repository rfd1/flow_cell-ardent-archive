"""Staged live memo assembly on the DOLFINx/multiphenicsx backend.

This module intentionally focuses on internal assembly parity work. It does
not enable public live solves yet; instead it provides exact full-Newton
saddle assembly for staged cross-validation against the hand-built reference
backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import fem, mesh

from flowcell.memo_backend.experimental_multiphenicsx import (
    _D0ReferenceAlignment,
    _FLOAT64,
    _RestrictedBlockLayout,
    _TraceSubmeshData,
    _active_indicator,
    _assign_function,
    _block_layouts,
    _build_d0_reference_alignment,
    _build_spaces,
    _build_trace_submesh,
    _float64_mesh,
    _insert_form_block,
    _mixed_reduced_indices,
    _mixed_space,
    _reference_ordered_matrix_d0,
    _reference_to_dolfinx_cell_map,
)
from flowcell.memo_backend.model import IterationParameters


@dataclass(frozen=True)
class _LiveAssemblyContext:
    mesh: mesh.Mesh
    mixed_space: fem.FunctionSpace
    bulk_state: fem.Function
    trace_state: fem.Function
    vg_trace_state: fem.Function
    ul_trace_state: fem.Function
    reduced_indices: np.ndarray
    spaces: dict[str, fem.FunctionSpace]
    layouts: dict[str, _RestrictedBlockLayout]
    trace_data: _TraceSubmeshData
    alignment: _D0ReferenceAlignment
    active_indicator: fem.Function
    inlet_measure: object
    outlet_measure: object
    bulk_residual_form: object
    bulk_jacobian_form: object
    trace_ul_residual_form: object
    trace_t_residual_form: object
    trace_tvg_form: object
    trace_tul_form: object
    trace_ult_form: object
    trace_tt_form: object
    mu_form: object
    nu_form: object


def _polyval_ufl(coeffs_desc: np.ndarray, value) -> object:
    result = 0.0
    for coeff in np.asarray(coeffs_desc, dtype=float):
        result = result * value + float(coeff)
    return result


def _ufl_f_g(solver, pressure) -> object:
    denom = ufl.max_value(pressure - float(solver.P_gw), float(solver.pressure_floor))
    return pressure / denom - pressure


def _ufl_f_l(solver, pressure) -> object:
    denom = ufl.max_value(pressure - float(solver.P_gw), float(solver.pressure_floor))
    return float(solver.P_gw) / denom - float(solver.P_gw)


def _ufl_lambda_g(solver, saturation) -> object:
    one_minus_s = 1.0 - saturation
    denom = 1.0 + float(solver.lambda_g_b) * one_minus_s
    return (1.0 + float(solver.lambda_g_b)) * one_minus_s / denom


def _ufl_lm_l_below_cut(solver, saturation) -> object:
    safe = ufl.max_value(saturation, float(solver.saturation_floor))
    term = 1.0 - safe ** (1.0 / float(solver.m))
    return safe ** float(solver.a) * (1.0 - term ** float(solver.m)) ** 2


def _ufl_p_c_prime_below_cut(solver, saturation) -> object:
    safe = ufl.max_value(saturation, float(solver.saturation_floor))
    s_pow = safe ** (1.0 / float(solver.m))
    return (
        -float(solver.R)
        * (1.0 / float(solver.m) - 1.0)
        / (s_pow * (1.0 - s_pow) ** float(solver.m))
    )


def _ufl_lambda_l_and_s(solver, saturation) -> tuple[object, object]:
    lambda_l_below = _ufl_lm_l_below_cut(solver, saturation)
    lambda_s_below = -lambda_l_below * _ufl_p_c_prime_below_cut(solver, saturation)
    lambda_l_poly = _polyval_ufl(solver.vgm.ps_coeffs_desc, saturation)
    lambda_s_poly = _polyval_ufl(solver.vgm.qs_coeffs_desc, saturation)
    use_below = ufl.le(saturation, float(solver.vgm.sc))
    return (
        ufl.conditional(use_below, lambda_l_below, lambda_l_poly),
        ufl.conditional(use_below, lambda_s_below, lambda_s_poly),
    )


def _layout_vector_indices(layout: _RestrictedBlockLayout) -> np.ndarray:
    indices: list[int] = []
    for dof in layout.active_dofs:
        base = int(dof) * layout.block_size
        indices.extend(range(base, base + layout.block_size))
    return np.asarray(indices, dtype=np.int32)


def _insert_form_vector(target: np.ndarray, form, layout: _RestrictedBlockLayout) -> None:
    assembled = np.asarray(fem.assemble_vector(form).array, dtype=_FLOAT64)
    indices = _layout_vector_indices(layout)
    target[layout.solution_slice()] += assembled[indices]


def _reference_permutation_and_signs(
    alignment: _D0ReferenceAlignment,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
) -> tuple[np.ndarray, np.ndarray]:
    indices: list[int] = []
    signs: list[float] = []

    for cell in alignment.reference_to_dolfinx_cells:
        indices.append(layouts["P"].offset + int(cell))
        signs.append(1.0)
    for cell in alignment.reference_to_dolfinx_cells:
        indices.append(layouts["S"].offset + int(cell))
        signs.append(1.0)
    for dof, sign in zip(alignment.reference_to_dolfinx_rt_dofs, alignment.reference_to_dolfinx_rt_signs, strict=True):
        indices.append(layouts["V_G"].offset + int(dof))
        signs.append(float(sign))
    for cell in alignment.reference_to_dolfinx_cells:
        base = layouts["V_S"].offset + 2 * int(cell)
        indices.extend([base, base + 1])
        signs.extend([1.0, 1.0])
    for subcell in alignment.reference_to_dolfinx_trace_subcells:
        indices.append(trace_data.layout.offset + int(subcell))
        signs.append(1.0)
    for reduced, sign in zip(
        alignment.reference_wall_to_dolfinx_reduced_dofs,
        alignment.reference_wall_to_dolfinx_signs,
        strict=True,
    ):
        indices.append(layouts["U_G"].offset + int(reduced))
        signs.append(float(sign))
    for reduced, sign in zip(
        alignment.reference_wall_to_dolfinx_reduced_dofs,
        alignment.reference_wall_to_dolfinx_signs,
        strict=True,
    ):
        indices.append(layouts["U_L"].offset + int(reduced))
        signs.append(float(sign))

    return np.asarray(indices, dtype=np.int32), np.asarray(signs, dtype=_FLOAT64)


def _reference_ordered_vector_d0(
    vector: np.ndarray,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    alignment: _D0ReferenceAlignment,
) -> np.ndarray:
    permutation, signs = _reference_permutation_and_signs(alignment, layouts, trace_data)
    ordered = np.asarray(vector[permutation], dtype=_FLOAT64).copy()
    ordered *= signs
    return ordered


def _assign_reference_q_d0(
    reference_solver,
    q: np.ndarray,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    alignment: _D0ReferenceAlignment,
) -> dict[str, fem.Function]:
    if int(reference_solver.d) != 0:
        raise NotImplementedError("The staged live multiphenics assembly is currently wired only for d=0.")

    p_values = np.zeros(layouts["P"].size, dtype=_FLOAT64)
    s_values = np.zeros(layouts["S"].size, dtype=_FLOAT64)
    vg_values = np.zeros(layouts["V_G"].size, dtype=_FLOAT64)
    vs_values = np.zeros(layouts["V_S"].size, dtype=_FLOAT64)
    ug_values = np.zeros(layouts["U_G"].size, dtype=_FLOAT64)
    ul_values = np.zeros(layouts["U_L"].size, dtype=_FLOAT64)
    t_values = np.zeros(trace_data.layout.size, dtype=_FLOAT64)

    p_ref = np.asarray(q[reference_solver.q_layout.P], dtype=_FLOAT64)
    s_ref = np.asarray(q[reference_solver.q_layout.S], dtype=_FLOAT64)
    vg_ref = np.asarray(q[reference_solver.q_layout.V_G], dtype=_FLOAT64)
    vs_ref = np.asarray(q[reference_solver.q_layout.V_S], dtype=_FLOAT64)
    t_ref = np.asarray(q[reference_solver.q_layout.T], dtype=_FLOAT64)

    for ref_cell, dolfinx_cell in enumerate(alignment.reference_to_dolfinx_cells):
        cell = int(dolfinx_cell)
        p_values[cell] = p_ref[ref_cell]
        s_values[cell] = s_ref[ref_cell]
        vs_base_ref = 2 * ref_cell
        vs_base_dolfinx = 2 * cell
        vs_values[vs_base_dolfinx] = vs_ref[vs_base_ref]
        vs_values[vs_base_dolfinx + 1] = vs_ref[vs_base_ref + 1]

    for ref_edge, (dolfinx_dof, sign) in enumerate(
        zip(alignment.reference_to_dolfinx_rt_dofs, alignment.reference_to_dolfinx_rt_signs, strict=True)
    ):
        vg_values[int(dolfinx_dof)] = float(sign) * vg_ref[ref_edge]

    for ref_edge, subcell in enumerate(alignment.reference_to_dolfinx_trace_subcells):
        t_values[int(subcell)] = t_ref[ref_edge]

    return {
        "P": _assign_function(layouts["P"], p_values),
        "S": _assign_function(layouts["S"], s_values),
        "V_G": _assign_function(layouts["V_G"], vg_values),
        "V_S": _assign_function(layouts["V_S"], vs_values),
        "U_G": _assign_function(layouts["U_G"], ug_values),
        "U_L": _assign_function(layouts["U_L"], ul_values),
        "T": _assign_function(trace_data.layout, t_values),
    }


def _boundary_measures(msh: mesh.Mesh) -> tuple[object, object]:
    inlet_facets = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: np.isclose(x[1], 0.0),
    ).astype(np.int32)
    outlet_facets = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: np.isclose(x[1], 1.0),
    ).astype(np.int32)
    facet_entities = np.concatenate([inlet_facets, outlet_facets]).astype(np.int32)
    facet_values = np.concatenate(
        [
            np.ones(inlet_facets.size, dtype=np.int32),
            2 * np.ones(outlet_facets.size, dtype=np.int32),
        ]
    )
    order = np.argsort(facet_entities, kind="stable")
    boundary_tags = mesh.meshtags(msh, 1, facet_entities[order], facet_values[order])
    measure = ufl.Measure("ds", domain=msh, subdomain_data=boundary_tags)
    return measure(1), measure(2)


def _build_live_context(reference_solver) -> _LiveAssemblyContext:
    msh = _float64_mesh(reference_solver)
    reference_to_dolfinx_cells = _reference_to_dolfinx_cell_map(reference_solver, msh)
    active_indicator = _active_indicator(reference_solver, msh, reference_to_dolfinx_cells)
    spaces, kept_dofs, restrictions = _build_spaces(reference_solver, msh)
    layouts, t_offset = _block_layouts(spaces, kept_dofs, restrictions)
    trace_data = _build_trace_submesh(reference_solver, msh, t_offset)
    mixed_space = _mixed_space(reference_solver, msh)
    alignment = _build_d0_reference_alignment(
        reference_solver,
        msh,
        spaces,
        layouts,
        trace_data,
        reference_to_dolfinx_cells,
    )
    inlet_measure, outlet_measure = _boundary_measures(msh)

    zero_state = _assign_reference_q_d0(
        reference_solver,
        np.zeros(reference_solver.num_q_dofs, dtype=_FLOAT64),
        layouts,
        trace_data,
        alignment,
    )

    bulk_state = fem.Function(mixed_space, dtype=_FLOAT64)
    for subspace, name in enumerate(("P", "S", "V_G", "V_S", "U_G", "U_L")):
        _, submap = mixed_space.sub(subspace).collapse()
        bulk_state.x.array[np.asarray(submap, dtype=np.int32)] = zero_state[name].x.array
    bulk_state.x.scatter_forward()

    trace_state = fem.Function(trace_data.space, dtype=_FLOAT64)
    trace_state.x.array[:] = zero_state["T"].x.array
    trace_state.x.scatter_forward()

    vg_trace_state = fem.Function(spaces["V_G"], dtype=_FLOAT64)
    vg_trace_state.x.array[:] = zero_state["V_G"].x.array
    vg_trace_state.x.scatter_forward()

    ul_trace_state = fem.Function(spaces["U_L"], dtype=_FLOAT64)
    ul_trace_state.x.array[:] = zero_state["U_L"].x.array
    ul_trace_state.x.scatter_forward()

    normal = ufl.FacetNormal(msh)
    p_state, s_state, vg_state, vs_state, ug_state, ul_state = ufl.split(bulk_state)
    p_test, s_test, vg_test, vs_test, ug_test, ul_test = ufl.TestFunctions(mixed_space)
    bulk_trial = ufl.TrialFunction(mixed_space)
    trace_test = ufl.TestFunction(trace_data.space)
    trace_trial = ufl.TrialFunction(trace_data.space)
    vg_trace_test = ufl.TestFunction(spaces["V_G"])
    vg_trace_trial = ufl.TrialFunction(spaces["V_G"])
    ul_trace_test = ufl.TestFunction(spaces["U_L"])
    ul_trace_trial = ufl.TrialFunction(spaces["U_L"])

    lambda_g = _ufl_lambda_g(reference_solver, s_state)
    lambda_l_s, lambda_s_s = _ufl_lambda_l_and_s(reference_solver, s_state)
    lambda_l_t, _ = _ufl_lambda_l_and_s(reference_solver, trace_state)

    k_g = ufl.as_matrix(np.asarray(reference_solver.K_G, dtype=_FLOAT64).tolist())
    k_l = ufl.as_matrix(np.asarray(reference_solver.K_L, dtype=_FLOAT64).tolist())
    dx = ufl.dx(domain=msh)

    bulk_residual_expr = (
        (-active_indicator * _ufl_f_g(reference_solver, p_state) + ufl.div(ug_state)) * p_test
        + (active_indicator * _ufl_f_l(reference_solver, p_state) + ufl.div(ul_state)) * s_test
        + (ufl.inner(ufl.dot(k_g, p_state * lambda_g * vg_state), vg_test) - ufl.inner(ug_state, vg_test))
        + (
            ufl.inner(ufl.dot(k_l, lambda_l_s * vg_state + lambda_s_s * vs_state), vs_test)
            - ufl.inner(ul_state, vs_test)
        )
        + (p_state * ufl.div(ug_test) - ufl.inner(vg_state, ug_test))
        + (s_state * ufl.div(ul_test) - ufl.inner(vs_state, ul_test))
    ) * dx - float(reference_solver.P_in) * ufl.dot(ug_test, normal) * inlet_measure - float(
        1.0 - reference_solver.delta_s
    ) * ufl.dot(ul_test, normal) * inlet_measure

    bulk_residual_form = fem.form(bulk_residual_expr, dtype=_FLOAT64)
    bulk_jacobian_form = fem.form(ufl.derivative(bulk_residual_expr, bulk_state, bulk_trial), dtype=_FLOAT64)

    trace_form_kwargs = {"dtype": _FLOAT64, "entity_maps": [trace_data.entity_map]}
    trace_ul_residual_form = fem.form(
        -trace_state * ufl.dot(ul_trace_test, normal) * outlet_measure,
        **trace_form_kwargs,
    )
    trace_t_residual_form = fem.form(
        (
            float(reference_solver.K_L[1, 1]) * lambda_l_t * ufl.dot(vg_trace_state, normal) * trace_test
            - trace_test * ufl.dot(ul_trace_state, normal)
        )
        * outlet_measure,
        **trace_form_kwargs,
    )
    trace_tvg_form = fem.form(
        float(reference_solver.K_L[1, 1]) * lambda_l_t * trace_test * ufl.dot(vg_trace_trial, normal) * outlet_measure,
        **trace_form_kwargs,
    )
    trace_tul_form = fem.form(
        -trace_test * ufl.dot(ul_trace_trial, normal) * outlet_measure,
        **trace_form_kwargs,
    )
    trace_ult_form = fem.form(
        -ufl.dot(ul_trace_test, normal) * trace_trial * outlet_measure,
        **trace_form_kwargs,
    )
    trace_tt_form = fem.form(
        ufl.derivative(
            float(reference_solver.K_L[1, 1])
            * lambda_l_t
            * ufl.dot(vg_trace_state, normal)
            * trace_test
            * outlet_measure,
            trace_state,
            trace_trial,
        ),
        **trace_form_kwargs,
    )
    mu_form = fem.form(trace_trial * trace_test * outlet_measure, **trace_form_kwargs)
    nu_form = fem.form(
        ufl.dot(vg_trace_trial, normal) * ufl.dot(vg_trace_test, normal) * outlet_measure,
        **trace_form_kwargs,
    )

    return _LiveAssemblyContext(
        mesh=msh,
        mixed_space=mixed_space,
        bulk_state=bulk_state,
        trace_state=trace_state,
        vg_trace_state=vg_trace_state,
        ul_trace_state=ul_trace_state,
        reduced_indices=_mixed_reduced_indices(mixed_space, layouts),
        spaces=spaces,
        layouts=layouts,
        trace_data=trace_data,
        alignment=alignment,
        active_indicator=active_indicator,
        inlet_measure=inlet_measure,
        outlet_measure=outlet_measure,
        bulk_residual_form=bulk_residual_form,
        bulk_jacobian_form=bulk_jacobian_form,
        trace_ul_residual_form=trace_ul_residual_form,
        trace_t_residual_form=trace_t_residual_form,
        trace_tvg_form=trace_tvg_form,
        trace_tul_form=trace_tul_form,
        trace_ult_form=trace_ult_form,
        trace_tt_form=trace_tt_form,
        mu_form=mu_form,
        nu_form=nu_form,
    )


def _context(reference_solver) -> _LiveAssemblyContext:
    cached = getattr(reference_solver, "_memo_multiphenicsx_live_context_d0", None)
    if cached is not None:
        return cached
    context = _build_live_context(reference_solver)
    reference_solver._memo_multiphenicsx_live_context_d0 = context
    return context


def _update_state_from_reference_q(reference_solver, q: np.ndarray, context: _LiveAssemblyContext) -> None:
    assigned = _assign_reference_q_d0(
        reference_solver,
        q,
        context.layouts,
        context.trace_data,
        context.alignment,
    )
    for subspace, name in enumerate(("P", "S", "V_G", "V_S", "U_G", "U_L")):
        _, submap = context.mixed_space.sub(subspace).collapse()
        context.bulk_state.x.array[np.asarray(submap, dtype=np.int32)] = assigned[name].x.array
    context.bulk_state.x.scatter_forward()
    context.trace_state.x.array[:] = assigned["T"].x.array
    context.trace_state.x.scatter_forward()
    context.vg_trace_state.x.array[:] = assigned["V_G"].x.array
    context.vg_trace_state.x.scatter_forward()
    context.ul_trace_state.x.array[:] = assigned["U_L"].x.array
    context.ul_trace_state.x.scatter_forward()


def assemble_exact_full_newton_saddle_system_multiphenicsx_d0(
    reference_solver,
    q: np.ndarray,
    params: IterationParameters,
) -> tuple[np.ndarray, np.ndarray]:
    if int(reference_solver.d) != 0:
        raise NotImplementedError("The staged live multiphenics assembly parity helper currently supports only d=0.")

    context = _context(reference_solver)
    _update_state_from_reference_q(reference_solver, np.asarray(q, dtype=_FLOAT64), context)

    total_size = context.trace_data.layout.offset + context.trace_data.layout.size
    bulk_size = int(context.reduced_indices.size)
    matrix = np.zeros((total_size, total_size), dtype=_FLOAT64)
    residual = np.zeros(total_size, dtype=_FLOAT64)

    bulk_residual = np.asarray(fem.assemble_vector(context.bulk_residual_form).array, dtype=_FLOAT64)
    bulk_matrix = fem.assemble_matrix(context.bulk_jacobian_form).to_scipy().toarray().astype(_FLOAT64, copy=False)
    matrix[:bulk_size, :bulk_size] = bulk_matrix[np.ix_(context.reduced_indices, context.reduced_indices)]
    residual[:bulk_size] = bulk_residual[context.reduced_indices]

    _insert_form_vector(residual, context.trace_ul_residual_form, context.layouts["U_L"])
    _insert_form_vector(residual, context.trace_t_residual_form, context.trace_data.layout)
    _insert_form_block(matrix, context.trace_tvg_form, context.trace_data.layout, context.layouts["V_G"])
    _insert_form_block(matrix, context.trace_tul_form, context.trace_data.layout, context.layouts["U_L"])
    _insert_form_block(matrix, context.trace_ult_form, context.layouts["U_L"], context.trace_data.layout)
    _insert_form_block(matrix, context.trace_tt_form, context.trace_data.layout, context.trace_data.layout)

    if float(params.mu) != 0.0:
        trace_block = np.zeros_like(matrix)
        _insert_form_block(trace_block, context.mu_form, context.trace_data.layout, context.trace_data.layout)
        matrix += float(params.mu) * trace_block

    if float(params.nu) != 0.0:
        nu_block = np.zeros_like(matrix)
        _insert_form_block(nu_block, context.nu_form, context.layouts["V_G"], context.layouts["V_G"])
        matrix += float(params.nu) * nu_block

    matrix_ref = _reference_ordered_matrix_d0(
        matrix,
        reference_solver,
        context.layouts,
        context.trace_data,
        context.alignment,
    )
    residual_ref = _reference_ordered_vector_d0(
        residual,
        context.layouts,
        context.trace_data,
        context.alignment,
    )
    rhs_ref = -residual_ref
    return matrix_ref, rhs_ref


__all__ = ["assemble_exact_full_newton_saddle_system_multiphenicsx_d0"]
