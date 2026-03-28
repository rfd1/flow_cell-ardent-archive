"""Staged live memo assembly on the DOLFINx/multiphenicsx backend.

This module intentionally focuses on internal assembly parity work. It does
not enable public live solves yet; instead it provides staged saddle assembly
for cross-validation against the hand-built reference backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, mesh
from petsc4py import PETSc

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
    _project_back_to_reference,
    _reference_ordered_matrix_d0,
    _reference_to_dolfinx_cell_map,
)
from flowcell.memo_backend.model import IterationParameters

_TRANSFORM_TOL = 1.0e-12
_DEFAULT_UFL_CONSTITUTIVE_FAMILY = "memo_default"
_NONLINEAR_MANUFACTURED_UFL_FAMILY = "reduced_nonlinear_manufactured"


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
    alignment: _D0ReferenceAlignment | None
    q_reduced_indices: np.ndarray
    q_reduced_slices: dict[str, slice]
    q_ref_to_reduced: sp.csr_matrix
    saddle_ref_to_reduced: sp.csr_matrix
    saddle_reduced_to_ref: sp.csr_matrix
    active_indicator: fem.Function
    inlet_measure: object
    outlet_measure: object
    bulk_residual_form: object
    bulk_jacobian_form: object
    bulk_a_n_form: object
    trace_ul_residual_form: object
    trace_t_residual_form: object
    trace_tvg_form: object
    trace_tul_form: object
    trace_ult_form: object
    trace_tt_form: object
    mu_form: object
    nu_form: object


@dataclass(frozen=True)
class _NativeReducedLinearSolveMetadata:
    reduced_to_reference: sp.csr_matrix
    reference_rhs: np.ndarray
    q_indices: np.ndarray
    w_indices: np.ndarray


def _polyval_ufl(coeffs_desc: np.ndarray, value) -> object:
    result = 0.0
    for coeff in np.asarray(coeffs_desc, dtype=float):
        result = result * value + float(coeff)
    return result


def _ufl_constitutive_family(solver) -> str:
    family = getattr(solver, "memo_ufl_constitutive_family", None)
    if family is None:
        return _DEFAULT_UFL_CONSTITUTIVE_FAMILY
    return str(family)


def _ufl_f_g(solver, pressure) -> object:
    family = _ufl_constitutive_family(solver)
    if family == _NONLINEAR_MANUFACTURED_UFL_FAMILY:
        return 1.0 + ufl.exp(-pressure)
    denom = ufl.max_value(pressure - float(solver.P_gw), float(solver.pressure_floor))
    return pressure / denom - pressure


def _ufl_f_l(solver, pressure) -> object:
    family = _ufl_constitutive_family(solver)
    if family == _NONLINEAR_MANUFACTURED_UFL_FAMILY:
        return 0.5 + 0.5 * ufl.exp(-pressure)
    denom = ufl.max_value(pressure - float(solver.P_gw), float(solver.pressure_floor))
    return float(solver.P_gw) / denom - float(solver.P_gw)


def _ufl_lambda_g(solver, saturation) -> object:
    family = _ufl_constitutive_family(solver)
    if family == _NONLINEAR_MANUFACTURED_UFL_FAMILY:
        return (1.0 - saturation) * (1.0 + 0.5 * saturation)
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
    family = _ufl_constitutive_family(solver)
    if family == _NONLINEAR_MANUFACTURED_UFL_FAMILY:
        return (
            saturation + 0.25 * saturation * (1.0 - saturation),
            1.25 - 0.25 * saturation - 0.25 * saturation * saturation,
        )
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


def _full_reduced_size(
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
) -> int:
    return int(trace_data.layout.offset + trace_data.layout.size)


def _q_reduced_indices_and_slices(
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
) -> tuple[np.ndarray, dict[str, slice]]:
    indices: list[np.ndarray] = []
    slices: dict[str, slice] = {}
    offset = 0
    for name in ("P", "S", "V_G", "V_S"):
        layout = layouts[name]
        block = np.arange(layout.offset, layout.offset + layout.size, dtype=np.int32)
        indices.append(block)
        slices[name] = slice(offset, offset + layout.size)
        offset += layout.size
    trace_block = np.arange(trace_data.layout.offset, trace_data.layout.offset + trace_data.layout.size, dtype=np.int32)
    indices.append(trace_block)
    slices["T"] = slice(offset, offset + trace_data.layout.size)
    return np.concatenate(indices, dtype=np.int32), slices


def _sparsify_dense_matrix(matrix: np.ndarray, *, tol: float = _TRANSFORM_TOL) -> sp.csr_matrix:
    dense = np.asarray(matrix, dtype=_FLOAT64).copy()
    dense[np.abs(dense) < tol] = 0.0
    return sp.csr_matrix(dense)


def _project_reduced_vector_to_reference(
    reference_solver,
    msh: mesh.Mesh,
    reference_to_dolfinx_cells: np.ndarray,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    reduced_vector: np.ndarray,
) -> np.ndarray:
    reduced_vector = np.asarray(reduced_vector, dtype=_FLOAT64)
    reduced_solution = reduced_vector[: trace_data.layout.offset].copy()
    delta_t = reduced_vector[trace_data.layout.offset :].copy()
    delta_q, w = _project_back_to_reference(
        reference_solver,
        msh,
        reference_to_dolfinx_cells,
        layouts,
        trace_data,
        reduced_solution,
        delta_t,
    )
    return np.concatenate([delta_q, w]).astype(_FLOAT64, copy=False)


def _build_reference_transforms(
    reference_solver,
    msh: mesh.Mesh,
    reference_to_dolfinx_cells: np.ndarray,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
) -> tuple[np.ndarray, dict[str, slice], sp.csr_matrix, sp.csr_matrix, sp.csr_matrix]:
    total_size = _full_reduced_size(layouts, trace_data)
    projection_full = np.zeros((reference_solver.num_dofs, total_size), dtype=_FLOAT64)
    for column in range(total_size):
        reduced_basis = np.zeros(total_size, dtype=_FLOAT64)
        reduced_basis[column] = 1.0
        projection_full[:, column] = _project_reduced_vector_to_reference(
            reference_solver,
            msh,
            reference_to_dolfinx_cells,
            layouts,
            trace_data,
            reduced_basis,
        )

    q_reduced_indices, q_reduced_slices = _q_reduced_indices_and_slices(layouts, trace_data)
    projection_q = np.asarray(projection_full[: reference_solver.num_q_dofs, q_reduced_indices], dtype=_FLOAT64)
    q_ref_to_reduced_dense = np.linalg.solve(
        projection_q,
        np.eye(reference_solver.num_q_dofs, dtype=_FLOAT64),
    )
    saddle_ref_to_reduced_dense = np.linalg.solve(
        projection_full,
        np.eye(reference_solver.num_dofs, dtype=_FLOAT64),
    )
    return (
        q_reduced_indices,
        q_reduced_slices,
        _sparsify_dense_matrix(q_ref_to_reduced_dense),
        _sparsify_dense_matrix(saddle_ref_to_reduced_dense),
        _sparsify_dense_matrix(projection_full),
    )


def _petsc_aij_from_csr(matrix: sp.csr_matrix) -> PETSc.Mat:
    csr = matrix.tocsr(copy=False)
    csr.sum_duplicates()
    petsc_matrix = PETSc.Mat().createAIJ(
        size=csr.shape,
        csr=(
            np.asarray(csr.indptr, dtype=PETSc.IntType),
            np.asarray(csr.indices, dtype=PETSc.IntType),
            np.asarray(csr.data, dtype=PETSc.ScalarType),
        ),
        comm=PETSc.COMM_SELF,
    )
    petsc_matrix.assemble()
    return petsc_matrix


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


def _boundary_measures(reference_solver, msh: mesh.Mesh) -> tuple[object, object]:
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
    measure = ufl.Measure(
        "ds",
        domain=msh,
        subdomain_data=boundary_tags,
        metadata={"quadrature_degree": int(reference_solver.trace_quadrature_degree)},
    )
    return measure(1), measure(2)


def _build_live_context(reference_solver) -> _LiveAssemblyContext:
    msh = _float64_mesh(reference_solver)
    reference_to_dolfinx_cells = _reference_to_dolfinx_cell_map(reference_solver, msh)
    active_indicator = _active_indicator(reference_solver, msh, reference_to_dolfinx_cells)
    spaces, kept_dofs, restrictions = _build_spaces(reference_solver, msh)
    layouts, t_offset = _block_layouts(spaces, kept_dofs, restrictions)
    trace_data = _build_trace_submesh(reference_solver, msh, t_offset)
    mixed_space = _mixed_space(reference_solver, msh)
    alignment = (
        _build_d0_reference_alignment(
            reference_solver,
            msh,
            spaces,
            layouts,
            trace_data,
            reference_to_dolfinx_cells,
        )
        if int(reference_solver.d) == 0
        else None
    )
    q_reduced_indices, q_reduced_slices, q_ref_to_reduced, saddle_ref_to_reduced, saddle_reduced_to_ref = (
        _build_reference_transforms(
            reference_solver,
            msh,
            reference_to_dolfinx_cells,
            layouts,
            trace_data,
        )
    )
    inlet_measure, outlet_measure = _boundary_measures(reference_solver, msh)

    bulk_state = fem.Function(mixed_space, dtype=_FLOAT64)
    bulk_state.x.array[:] = 0.0
    bulk_state.x.scatter_forward()

    trace_state = fem.Function(trace_data.space, dtype=_FLOAT64)
    trace_state.x.array[:] = 0.0
    trace_state.x.scatter_forward()

    vg_trace_state = fem.Function(spaces["V_G"], dtype=_FLOAT64)
    vg_trace_state.x.array[:] = 0.0
    vg_trace_state.x.scatter_forward()

    ul_trace_state = fem.Function(spaces["U_L"], dtype=_FLOAT64)
    ul_trace_state.x.array[:] = 0.0
    ul_trace_state.x.scatter_forward()

    normal = ufl.FacetNormal(msh)
    p_state, s_state, vg_state, vs_state, ug_state, ul_state = ufl.split(bulk_state)
    p_test, s_test, vg_test, vs_test, ug_test, ul_test = ufl.TestFunctions(mixed_space)
    bulk_trial = ufl.TrialFunction(mixed_space)
    p_trial, s_trial, vg_trial, _, _, _ = ufl.TrialFunctions(mixed_space)
    trace_test = ufl.TestFunction(trace_data.space)
    trace_trial = ufl.TrialFunction(trace_data.space)
    vg_trace_test = ufl.TestFunction(spaces["V_G"])
    vg_trace_trial = ufl.TrialFunction(spaces["V_G"])
    ul_trace_test = ufl.TestFunction(spaces["U_L"])
    ul_trace_trial = ufl.TrialFunction(spaces["U_L"])

    lambda_g = _ufl_lambda_g(reference_solver, s_state)
    lambda_l_s, lambda_s_s = _ufl_lambda_l_and_s(reference_solver, s_state)
    lambda_l_t, _ = _ufl_lambda_l_and_s(reference_solver, trace_state)
    p_var = ufl.variable(p_state)
    f_l_prime = ufl.diff(_ufl_f_l(reference_solver, p_var), p_var)
    s_var = ufl.variable(s_state)
    lambda_g_var = _ufl_lambda_g(reference_solver, s_var)
    lambda_g_prime = ufl.diff(lambda_g_var, s_var)
    lambda_l_var, lambda_s_var = _ufl_lambda_l_and_s(reference_solver, s_var)
    lambda_l_prime = ufl.diff(lambda_l_var, s_var)
    lambda_s_prime = ufl.diff(lambda_s_var, s_var)

    k_g = ufl.as_matrix(np.asarray(reference_solver.K_G, dtype=_FLOAT64).tolist())
    k_l = ufl.as_matrix(np.asarray(reference_solver.K_L, dtype=_FLOAT64).tolist())
    dx = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": int(reference_solver.quadrature_degree)})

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
    bulk_a_n_form = fem.form(
        (
            active_indicator * f_l_prime * p_trial * s_test
            + ufl.inner(ufl.dot(k_g, lambda_g * p_trial * vg_state), vg_test)
            + ufl.inner(ufl.dot(k_g, p_state * lambda_g_prime * s_trial * vg_state), vg_test)
            + ufl.inner(
                ufl.dot(
                    k_l,
                    lambda_l_prime * s_trial * vg_state + lambda_s_prime * s_trial * vs_state,
                ),
                vs_test,
            )
            + ufl.inner(ufl.dot(k_l, lambda_l_s * vg_trial), vs_test)
        )
        * dx,
        dtype=_FLOAT64,
    )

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
        q_reduced_indices=q_reduced_indices,
        q_reduced_slices=q_reduced_slices,
        q_ref_to_reduced=q_ref_to_reduced,
        saddle_ref_to_reduced=saddle_ref_to_reduced,
        saddle_reduced_to_ref=saddle_reduced_to_ref,
        active_indicator=active_indicator,
        inlet_measure=inlet_measure,
        outlet_measure=outlet_measure,
        bulk_residual_form=bulk_residual_form,
        bulk_jacobian_form=bulk_jacobian_form,
        bulk_a_n_form=bulk_a_n_form,
        trace_ul_residual_form=trace_ul_residual_form,
        trace_t_residual_form=trace_t_residual_form,
        trace_tvg_form=trace_tvg_form,
        trace_tul_form=trace_tul_form,
        trace_ult_form=trace_ult_form,
        trace_tt_form=trace_tt_form,
        mu_form=mu_form,
        nu_form=nu_form,
    )


def _context_signature(reference_solver) -> tuple[str, bytes]:
    active_cells = np.asarray(reference_solver.mesh.active_cells, dtype=np.uint8).tobytes()
    return (_ufl_constitutive_family(reference_solver), active_cells)


def _context(reference_solver) -> _LiveAssemblyContext:
    cached = getattr(reference_solver, "_memo_multiphenicsx_live_context", None)
    signature = _context_signature(reference_solver)
    cached_signature = getattr(reference_solver, "_memo_multiphenicsx_live_context_signature", None)
    if cached is not None and cached_signature == signature:
        return cached
    context = _build_live_context(reference_solver)
    reference_solver._memo_multiphenicsx_live_context = context
    reference_solver._memo_multiphenicsx_live_context_signature = signature
    return context


def _update_state_from_reference_q(reference_solver, q: np.ndarray, context: _LiveAssemblyContext) -> None:
    reduced_q = np.asarray(
        context.q_ref_to_reduced @ np.asarray(q, dtype=_FLOAT64),
        dtype=_FLOAT64,
    ).reshape(-1)
    assigned = {
        "P": _assign_function(context.layouts["P"], reduced_q[context.q_reduced_slices["P"]]),
        "S": _assign_function(context.layouts["S"], reduced_q[context.q_reduced_slices["S"]]),
        "V_G": _assign_function(context.layouts["V_G"], reduced_q[context.q_reduced_slices["V_G"]]),
        "V_S": _assign_function(context.layouts["V_S"], reduced_q[context.q_reduced_slices["V_S"]]),
        "T": _assign_function(context.trace_data.layout, reduced_q[context.q_reduced_slices["T"]]),
    }
    zero_ug = np.zeros(context.layouts["U_G"].size, dtype=_FLOAT64)
    zero_ul = np.zeros(context.layouts["U_L"].size, dtype=_FLOAT64)
    zero_wall = {
        "U_G": _assign_function(context.layouts["U_G"], zero_ug),
        "U_L": _assign_function(context.layouts["U_L"], zero_ul),
    }
    for subspace, name in enumerate(("P", "S", "V_G", "V_S", "U_G", "U_L")):
        _, submap = context.mixed_space.sub(subspace).collapse()
        source = assigned.get(name, zero_wall.get(name))
        assert source is not None
        context.bulk_state.x.array[np.asarray(submap, dtype=np.int32)] = source.x.array
    context.bulk_state.x.scatter_forward()
    context.trace_state.x.array[:] = assigned["T"].x.array
    context.trace_state.x.scatter_forward()
    context.vg_trace_state.x.array[:] = assigned["V_G"].x.array
    context.vg_trace_state.x.scatter_forward()
    context.ul_trace_state.x.array[:] = zero_wall["U_L"].x.array
    context.ul_trace_state.x.scatter_forward()


def _form_block_sparse(
    total_size: int,
    form,
    row_layout: _RestrictedBlockLayout,
    col_layout: _RestrictedBlockLayout,
) -> sp.csr_matrix:
    dense_block = np.zeros((total_size, total_size), dtype=_FLOAT64)
    _insert_form_block(dense_block, form, row_layout, col_layout)
    return sp.csr_matrix(dense_block)


def _assemble_reduced_saddle_system(
    context: _LiveAssemblyContext,
    params: IterationParameters,
) -> tuple[sp.csr_matrix, np.ndarray]:
    total_size = _full_reduced_size(context.layouts, context.trace_data)
    bulk_size = int(context.reduced_indices.size)
    reduced_indices = np.asarray(context.reduced_indices, dtype=np.int32)

    residual = np.zeros(total_size, dtype=_FLOAT64)
    bulk_residual = np.asarray(fem.assemble_vector(context.bulk_residual_form).array, dtype=_FLOAT64)
    residual[:bulk_size] = bulk_residual[reduced_indices]

    bulk_matrix = fem.assemble_matrix(context.bulk_jacobian_form).to_scipy().tocsr().astype(_FLOAT64, copy=False)
    matrix = sp.lil_matrix((total_size, total_size), dtype=_FLOAT64)
    matrix[:bulk_size, :bulk_size] = bulk_matrix[reduced_indices][:, reduced_indices]

    if float(params.theta) != 1.0:
        bulk_a_n = fem.assemble_matrix(context.bulk_a_n_form).to_scipy().tocsr().astype(_FLOAT64, copy=False)
        matrix[:bulk_size, :bulk_size] += (float(params.theta) - 1.0) * bulk_a_n[reduced_indices][:, reduced_indices]

    _insert_form_vector(residual, context.trace_ul_residual_form, context.layouts["U_L"])
    _insert_form_vector(residual, context.trace_t_residual_form, context.trace_data.layout)

    if float(params.theta) != 0.0:
        matrix += float(params.theta) * _form_block_sparse(
            total_size,
            context.trace_tvg_form,
            context.trace_data.layout,
            context.layouts["V_G"],
        )
    matrix += _form_block_sparse(total_size, context.trace_tul_form, context.trace_data.layout, context.layouts["U_L"])
    matrix += _form_block_sparse(total_size, context.trace_ult_form, context.layouts["U_L"], context.trace_data.layout)
    matrix += _form_block_sparse(
        total_size,
        context.trace_tt_form,
        context.trace_data.layout,
        context.trace_data.layout,
    )

    if float(params.mu) != 0.0:
        matrix += float(params.mu) * _form_block_sparse(
            total_size,
            context.mu_form,
            context.trace_data.layout,
            context.trace_data.layout,
        )

    if float(params.nu) != 0.0:
        matrix += float(params.nu) * _form_block_sparse(
            total_size,
            context.nu_form,
            context.layouts["V_G"],
            context.layouts["V_G"],
        )

    return matrix.tocsr(), residual


def _w_reduced_indices(layouts: dict[str, _RestrictedBlockLayout]) -> np.ndarray:
    blocks = [
        np.arange(layouts["U_G"].offset, layouts["U_G"].offset + layouts["U_G"].size, dtype=np.int32),
        np.arange(layouts["U_L"].offset, layouts["U_L"].offset + layouts["U_L"].size, dtype=np.int32),
    ]
    return np.concatenate(blocks, dtype=np.int32)


def _native_rhs_with_source(
    reference_solver,
    context: _LiveAssemblyContext,
    reduced_residual: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rhs = -np.asarray(reduced_residual, dtype=_FLOAT64).copy()
    source_q = getattr(reference_solver, "memo_q_source_vector", None)
    if source_q is not None:
        reduced_source_q = np.asarray(
            context.q_ref_to_reduced @ np.asarray(source_q, dtype=_FLOAT64),
            dtype=_FLOAT64,
        ).reshape(-1)
        rhs[np.asarray(context.q_reduced_indices, dtype=np.int32)] += reduced_source_q

    reference_rhs = np.asarray(
        context.saddle_ref_to_reduced.T @ rhs,
        dtype=_FLOAT64,
    ).reshape(-1)
    return rhs, reference_rhs


def _set_native_linear_solve_metadata(
    reference_solver,
    context: _LiveAssemblyContext,
    *,
    reference_rhs: np.ndarray,
) -> None:
    reference_solver._memo_multiphenicsx_native_linear_solve_metadata = _NativeReducedLinearSolveMetadata(
        reduced_to_reference=context.saddle_reduced_to_ref,
        reference_rhs=np.asarray(reference_rhs, dtype=_FLOAT64).copy(),
        q_indices=np.asarray(context.q_reduced_indices, dtype=np.int32).copy(),
        w_indices=_w_reduced_indices(context.layouts),
    )


def _clear_native_linear_solve_metadata(reference_solver) -> None:
    reference_solver._memo_multiphenicsx_native_linear_solve_metadata = None


def _transform_reduced_system_to_reference(
    context: _LiveAssemblyContext,
    reduced_matrix: sp.csr_matrix,
    reduced_residual: np.ndarray,
    *,
    linear_backend: str,
):
    transform = context.saddle_ref_to_reduced
    residual_ref = np.asarray(transform.T @ np.asarray(reduced_residual, dtype=_FLOAT64), dtype=_FLOAT64).reshape(-1)
    matrix_ref = (transform.T @ reduced_matrix @ transform).tocsr()
    if matrix_ref.nnz:
        mask = np.abs(matrix_ref.data) < _TRANSFORM_TOL
        if np.any(mask):
            matrix_ref.data[mask] = 0.0
            matrix_ref.eliminate_zeros()
    rhs_ref = -residual_ref

    if linear_backend == "dense":
        return matrix_ref.toarray(), rhs_ref
    if linear_backend == "sparse":
        return _petsc_aij_from_csr(matrix_ref), rhs_ref
    raise NotImplementedError(
        "The staged multiphenicsx live operator path currently supports only dense and sparse backends."
    )


def assemble_saddle_system_multiphenicsx(
    reference_solver,
    q: np.ndarray,
    params: IterationParameters,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    if int(reference_solver.d) not in (0, 1):
        raise NotImplementedError(
            "The staged live multiphenics assembly parity helper currently supports only d=0 and d=1."
        )

    context = _context(reference_solver)
    _update_state_from_reference_q(reference_solver, np.asarray(q, dtype=_FLOAT64), context)
    reduced_matrix, reduced_residual = _assemble_reduced_saddle_system(context, params)
    linear_backend = getattr(reference_solver, "memo_linear_solver_backend", "dense")
    if linear_backend in ("sparse", "iterative"):
        rhs, reference_rhs = _native_rhs_with_source(reference_solver, context, reduced_residual)
        _set_native_linear_solve_metadata(reference_solver, context, reference_rhs=reference_rhs)
        return _petsc_aij_from_csr(reduced_matrix), rhs

    _clear_native_linear_solve_metadata(reference_solver)
    saddle, rhs = _transform_reduced_system_to_reference(
        context,
        reduced_matrix,
        reduced_residual,
        linear_backend=linear_backend,
    )
    source_q = getattr(reference_solver, "memo_q_source_vector", None)
    if source_q is not None:
        rhs = np.asarray(rhs, dtype=_FLOAT64).copy()
        rhs[: reference_solver.num_q_dofs] += np.asarray(source_q, dtype=_FLOAT64)
    return saddle, rhs


def assemble_saddle_system_multiphenicsx_d0(
    reference_solver,
    q: np.ndarray,
    params: IterationParameters,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    if int(reference_solver.d) != 0:
        raise NotImplementedError("The staged live multiphenics assembly d0 helper currently supports only d=0.")
    return assemble_saddle_system_multiphenicsx(reference_solver, q, params)


def assemble_exact_full_newton_saddle_system_multiphenicsx(
    reference_solver,
    q: np.ndarray,
    params: IterationParameters,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    full_newton_params = IterationParameters(theta=1.0, mu=float(params.mu), nu=float(params.nu))
    return assemble_saddle_system_multiphenicsx(reference_solver, q, full_newton_params)


def assemble_exact_full_newton_saddle_system_multiphenicsx_d0(
    reference_solver,
    q: np.ndarray,
    params: IterationParameters,
) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    if int(reference_solver.d) != 0:
        raise NotImplementedError("The staged live multiphenics assembly d0 helper currently supports only d=0.")
    return assemble_exact_full_newton_saddle_system_multiphenicsx(reference_solver, q, params)


__all__ = [
    "assemble_exact_full_newton_saddle_system_multiphenicsx",
    "assemble_exact_full_newton_saddle_system_multiphenicsx_d0",
    "assemble_saddle_system_multiphenicsx",
    "assemble_saddle_system_multiphenicsx_d0",
]
