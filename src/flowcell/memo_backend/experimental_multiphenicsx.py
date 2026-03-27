"""Experimental DOLFINx/multiphenicsx manufactured backend spike.

This module intentionally targets only the frozen manufactured linear solve.
It keeps the active memo runtime unchanged and packages results back into the
reference memo ordering so they can be compared directly with the hand-built
backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import basix.ufl
import multiphenicsx.fem
import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem, mesh

from flowcell.memo_backend.assembly import scatter_vector
from flowcell.memo_backend.manufactured import (
    ManufacturedConvergenceStudy,
    ManufacturedLevelResult,
    _algebraic_residual_norm,
    _assemble_manufactured_q_rhs,
    _background_q,
    _build_convergence_study,
    _compute_errors,
    _frozen_exact_solution,
    _high_order_volume_quadrature,
    _make_solver,
)
from flowcell.memo_backend.solve import state_from_q_vector


_FLOAT64 = np.float64


@dataclass(frozen=True)
class _RestrictedBlockLayout:
    name: str
    space: fem.FunctionSpace
    restriction: multiphenicsx.fem.DofMapRestriction
    kept_dofs: np.ndarray
    offset: int

    @property
    def block_size(self) -> int:
        return int(self.space.dofmap.index_map_bs)

    @property
    def active_dofs(self) -> np.ndarray:
        return np.asarray(self.kept_dofs, dtype=np.int32)

    @property
    def num_full_dofs(self) -> int:
        index_map = self.space.dofmap.index_map
        return int(index_map.size_local + index_map.num_ghosts)

    @property
    def full_to_reduced(self) -> np.ndarray:
        mapping = np.full(self.num_full_dofs, -1, dtype=np.int32)
        mapping[self.active_dofs] = np.arange(self.active_dofs.size, dtype=np.int32)
        return mapping

    @property
    def size(self) -> int:
        return int(self.active_dofs.size * self.block_size)

    def solution_slice(self) -> slice:
        return slice(self.offset, self.offset + self.size)

    def matrix_indices(self, full_dofs: np.ndarray) -> np.ndarray:
        full_dofs = np.asarray(full_dofs, dtype=np.int32)
        mapping = self.full_to_reduced
        result = np.full(full_dofs.size * self.block_size, -1, dtype=np.int32)
        for i, dof in enumerate(full_dofs):
            reduced = int(mapping[int(dof)])
            if reduced < 0:
                continue
            base = self.offset + reduced * self.block_size
            for component in range(self.block_size):
                result[i * self.block_size + component] = base + component
        return result

    def expand(self, reduced_values: np.ndarray) -> np.ndarray:
        reduced_values = np.asarray(reduced_values, dtype=_FLOAT64)
        full_values = np.zeros(self.num_full_dofs * self.block_size, dtype=_FLOAT64)
        for reduced, dof in enumerate(self.active_dofs):
            src = slice(reduced * self.block_size, (reduced + 1) * self.block_size)
            dst = slice(int(dof) * self.block_size, (int(dof) + 1) * self.block_size)
            full_values[dst] = reduced_values[src]
        return full_values


def _all_dof_restriction(space: fem.FunctionSpace) -> tuple[multiphenicsx.fem.DofMapRestriction, np.ndarray]:
    dofmap = space.dofmap
    dofs = np.arange(dofmap.index_map.size_local + dofmap.index_map.num_ghosts, dtype=np.int32)
    return multiphenicsx.fem.DofMapRestriction(dofmap, dofs), dofs


def _wall_restricted_rt_space(
    rt_space: fem.FunctionSpace,
    *,
    left_facets: np.ndarray,
    right_facets: np.ndarray,
) -> tuple[multiphenicsx.fem.DofMapRestriction, np.ndarray]:
    dofmap = rt_space.dofmap
    full_dofs = np.arange(dofmap.index_map.size_local + dofmap.index_map.num_ghosts, dtype=np.int32)
    wall_dofs = np.unique(
        np.concatenate(
            [
                fem.locate_dofs_topological(rt_space, 1, left_facets),
                fem.locate_dofs_topological(rt_space, 1, right_facets),
            ]
        )
    )
    keep = np.setdiff1d(full_dofs, wall_dofs, assume_unique=False)
    keep = keep.astype(np.int32)
    return multiphenicsx.fem.DofMapRestriction(dofmap, keep), keep


def _float64_mesh(reference_solver) -> mesh.Mesh:
    coordinate_element = basix.ufl.element(
        "Lagrange",
        "triangle",
        1,
        shape=(2,),
        dtype=_FLOAT64,
    )
    domain = ufl.Mesh(coordinate_element)
    return mesh.create_mesh(
        MPI.COMM_SELF,
        np.asarray(reference_solver.mesh.cells, dtype=np.int64),
        domain,
        np.asarray(reference_solver.mesh.coordinates, dtype=_FLOAT64),
    )


def _boundary_facets(msh: mesh.Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    msh.topology.create_connectivity(1, 0)
    left = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: np.isclose(x[0], 0.0),
    )
    right = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: np.isclose(x[0], 1.0),
    )
    outlet = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: np.isclose(x[1], 1.0),
    )
    return left.astype(np.int32), right.astype(np.int32), outlet.astype(np.int32)


def _active_indicator(reference_solver, msh: mesh.Mesh) -> fem.Function:
    indicator_space = fem.functionspace(msh, ("DG", 0))
    indicator = fem.Function(indicator_space, dtype=_FLOAT64)
    values = indicator.x.array
    values[:] = 0.0
    for cell, active in enumerate(reference_solver.mesh.active_cells):
        dofs = indicator_space.dofmap.cell_dofs(cell)
        values[dofs] = 1.0 if bool(active) else 0.0
    indicator.x.scatter_forward()
    return indicator


def _build_spaces(
    reference_solver,
    msh: mesh.Mesh,
) -> tuple[
    dict[str, fem.FunctionSpace],
    dict[str, np.ndarray],
    list[multiphenicsx.fem.DofMapRestriction],
]:
    left_facets, right_facets, _ = _boundary_facets(msh)
    d = int(reference_solver.d)
    spaces = {
        "P": fem.functionspace(msh, ("DG", d)),
        "S": fem.functionspace(msh, ("DG", d)),
        "V_G": fem.functionspace(msh, ("RT", d + 1)),
        "V_S": fem.functionspace(msh, ("DG", d, (2,))),
        "U_G": fem.functionspace(msh, ("RT", d + 1)),
        "U_L": fem.functionspace(msh, ("RT", d + 1)),
    }
    names = ("P", "S", "V_G", "V_S", "U_G", "U_L")
    restriction_data = [
        _all_dof_restriction(spaces["P"]),
        _all_dof_restriction(spaces["S"]),
        _all_dof_restriction(spaces["V_G"]),
        _all_dof_restriction(spaces["V_S"]),
        _wall_restricted_rt_space(spaces["U_G"], left_facets=left_facets, right_facets=right_facets),
        _wall_restricted_rt_space(spaces["U_L"], left_facets=left_facets, right_facets=right_facets),
    ]
    restrictions = [restriction for restriction, _ in restriction_data]
    kept_dofs = {name: dofs for name, (_, dofs) in zip(names, restriction_data, strict=True)}
    return spaces, kept_dofs, restrictions


def _block_layouts(
    spaces: dict[str, fem.FunctionSpace],
    kept_dofs: dict[str, np.ndarray],
    restrictions: list[multiphenicsx.fem.DofMapRestriction],
) -> tuple[dict[str, _RestrictedBlockLayout], int]:
    names = ("P", "S", "V_G", "V_S", "U_G", "U_L")
    layouts: dict[str, _RestrictedBlockLayout] = {}
    offset = 0
    for name, restriction in zip(names, restrictions):
        layout = _RestrictedBlockLayout(
            name=name,
            space=spaces[name],
            restriction=restriction,
            kept_dofs=np.asarray(kept_dofs[name], dtype=np.int32),
            offset=offset,
        )
        layouts[name] = layout
        offset += layout.size
    return layouts, offset


def _mixed_space(reference_solver, msh: mesh.Mesh) -> fem.FunctionSpace:
    d = int(reference_solver.d)
    return fem.functionspace(
        msh,
        basix.ufl.mixed_element(
            [
                basix.ufl.element("DG", "triangle", d, dtype=_FLOAT64),
                basix.ufl.element("DG", "triangle", d, dtype=_FLOAT64),
                basix.ufl.element("RT", "triangle", d + 1, dtype=_FLOAT64),
                basix.ufl.element("DG", "triangle", d, shape=(2,), dtype=_FLOAT64),
                basix.ufl.element("RT", "triangle", d + 1, dtype=_FLOAT64),
                basix.ufl.element("RT", "triangle", d + 1, dtype=_FLOAT64),
            ]
        ),
    )


def _mixed_linearized_form(reference_solver, mixed_space: fem.FunctionSpace, active_indicator: fem.Function):
    p_trial, s_trial, vg_trial, vs_trial, ug_trial, ul_trial = ufl.TrialFunctions(mixed_space)
    p_test, s_test, vg_test, vs_test, ug_test, ul_test = ufl.TestFunctions(mixed_space)

    exact = _frozen_exact_solution(reference_solver)
    p_bar = float(_background_q(reference_solver)[reference_solver.q_layout.P][0])
    lambda_l_bar = float(exact.lambda_l_bar)
    lambda_s_bar = float(exact.lambda_s_bar)
    lambda_g_bar = float(exact.lambda_g_bar)
    f_g_prime = float(exact.F_g_prime_bar)
    f_l_prime = float(exact.F_l_prime_bar)

    K_G = ufl.as_matrix(np.asarray(reference_solver.K_G, dtype=_FLOAT64).tolist())
    K_L = ufl.as_matrix(np.asarray(reference_solver.K_L, dtype=_FLOAT64).tolist())
    dx = ufl.dx(domain=mixed_space.mesh)

    form = (
        -f_g_prime * active_indicator * p_trial * p_test
        + p_test * ufl.div(ug_trial)
        + f_l_prime * active_indicator * p_trial * s_test
        + s_test * ufl.div(ul_trial)
        + p_bar * lambda_g_bar * ufl.inner(ufl.dot(K_G, vg_trial), vg_test)
        - ufl.inner(ug_trial, vg_test)
        + lambda_l_bar * ufl.inner(ufl.dot(K_L, vg_trial), vs_test)
        + lambda_s_bar * ufl.inner(ufl.dot(K_L, vs_trial), vs_test)
        - ufl.inner(ul_trial, vs_test)
        + p_trial * ufl.div(ug_test)
        - ufl.inner(vg_trial, ug_test)
        + s_trial * ufl.div(ul_test)
        - ufl.inner(vs_trial, ul_test)
    ) * dx

    return fem.form(form, dtype=_FLOAT64), exact


def _scatter_dense_block(
    target,
    rows: np.ndarray,
    cols: np.ndarray,
    block: np.ndarray,
    *,
    row_transform: np.ndarray | None = None,
    col_transform: np.ndarray | None = None,
) -> None:
    contribution = np.asarray(block, dtype=_FLOAT64)
    if col_transform is not None:
        contribution = contribution @ col_transform
    if row_transform is not None:
        contribution = row_transform.T @ contribution
    valid_rows = np.asarray(rows, dtype=np.int32) >= 0
    valid_cols = np.asarray(cols, dtype=np.int32) >= 0
    if not np.any(valid_rows) or not np.any(valid_cols):
        return
    if isinstance(target, np.ndarray):
        target[np.ix_(np.asarray(rows[valid_rows], dtype=np.int32), np.asarray(cols[valid_cols], dtype=np.int32))] += contribution[
            np.ix_(valid_rows, valid_cols)
        ]
        return
    target.setValues(
        np.asarray(rows[valid_rows], dtype=PETSc.IntType),
        np.asarray(cols[valid_cols], dtype=PETSc.IntType),
        np.asarray(contribution[np.ix_(valid_rows, valid_cols)], dtype=PETSc.ScalarType),
        addv=PETSc.InsertMode.INSERT_VALUES,
    )


def _trace_blocks(reference_solver, layouts: dict[str, _RestrictedBlockLayout], t_offset: int, target, *, lambda_l_bar: float) -> None:
    for cell, data in enumerate(reference_solver.cell_data):
        vg_cols = layouts["V_G"].matrix_indices(layouts["V_G"].space.dofmap.cell_dofs(cell))
        ul_rows = layouts["U_L"].matrix_indices(layouts["U_L"].space.dofmap.cell_dofs(cell))
        for global_edge in reference_solver.mesh.cell_edges[cell]:
            if reference_solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            weights = data.trace_weights[int(global_edge)]
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            trace_rows = t_offset + reference_solver.trace_local_dofs(int(global_edge))

            local_tvg = np.zeros((reference_solver.trace_dim, reference_solver.rt_dim), dtype=_FLOAT64)
            local_ult = np.zeros((reference_solver.rt_dim, reference_solver.trace_dim), dtype=_FLOAT64)
            for q_idx, weight in enumerate(weights):
                psi = trace_basis[q_idx]
                rt_n = rt_trace[q_idx]
                local_tvg += weight * reference_solver.K_L[1, 1] * lambda_l_bar * np.outer(psi, rt_n)
                local_ult -= weight * np.outer(rt_n, psi)

            _scatter_dense_block(
                target,
                np.asarray(trace_rows, dtype=np.int32),
                vg_cols,
                local_tvg,
                col_transform=data.rt_transform,
            )
            _scatter_dense_block(
                target,
                np.asarray(trace_rows, dtype=np.int32),
                ul_rows,
                local_ult.T,
                col_transform=data.rt_transform,
            )
            _scatter_dense_block(
                target,
                ul_rows,
                np.asarray(trace_rows, dtype=np.int32),
                local_ult,
                row_transform=data.rt_transform,
            )


def _mixed_reduced_indices(mixed_space: fem.FunctionSpace, layouts: dict[str, _RestrictedBlockLayout]) -> np.ndarray:
    names = ("P", "S", "V_G", "V_S", "U_G", "U_L")
    selected_blocks: list[np.ndarray] = []
    for i, name in enumerate(names):
        _, submap = mixed_space.sub(i).collapse()
        submap = np.asarray(submap, dtype=np.int32)
        layout = layouts[name]
        scalar_indices: list[int] = []
        for dof in layout.active_dofs:
            base = int(dof) * layout.block_size
            scalar_indices.extend(range(base, base + layout.block_size))
        selected_blocks.append(submap[np.asarray(scalar_indices, dtype=np.int32)])
    return np.concatenate(selected_blocks, dtype=np.int32)


def _experimental_matrix(
    reference_solver,
    mixed_space: fem.FunctionSpace,
    compiled_form,
    layouts: dict[str, _RestrictedBlockLayout],
) -> tuple[np.ndarray, int]:
    matrix_full = fem.assemble_matrix(compiled_form).to_scipy().toarray().astype(_FLOAT64, copy=False)
    reduced_indices = _mixed_reduced_indices(mixed_space, layouts)
    t_size = int(reference_solver.q_layout.T.stop - reference_solver.q_layout.T.start)
    block_size = int(reduced_indices.size)
    total_size = block_size + t_size
    matrix = np.zeros((total_size, total_size), dtype=_FLOAT64)
    matrix[:block_size, :block_size] = matrix_full[np.ix_(reduced_indices, reduced_indices)]
    _trace_blocks(
        reference_solver,
        layouts,
        block_size,
        matrix,
        lambda_l_bar=float(_frozen_exact_solution(reference_solver).lambda_l_bar),
    )
    return matrix, block_size


def _pack_reference_scalar_rhs(reference_values: np.ndarray, layout: _RestrictedBlockLayout, cell_dofs: np.ndarray) -> np.ndarray:
    packed = np.zeros(layout.size, dtype=_FLOAT64)
    for cell in range(cell_dofs.shape[0]):
        indices = layout.matrix_indices(layout.space.dofmap.cell_dofs(cell)) - layout.offset
        packed[indices] = reference_values[cell_dofs[cell]]
    return packed


def _solve_direct(matrix: np.ndarray, rhs: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    solution = np.linalg.solve(np.asarray(matrix, dtype=_FLOAT64), np.asarray(rhs, dtype=_FLOAT64))
    diagnostics = {
        "linear_backend_requested": "experimental_multiphenicsx",
        "linear_backend_used": "experimental_multiphenicsx",
        "linear_backend_family": "dolfinx_multiphenicsx",
        "factor_solver_type": "numpy.linalg.solve",
        "ksp_reason": None,
        "ksp_reason_name": None,
        "matrix_storage": "numpy_dense",
        "bulk_assembly": "dolfinx_mixed_csr",
        "trace_assembly": "manual_reference_blocks",
        "float64_forms_used": True,
        "petsc_scalar_type": np.dtype(PETSc.ScalarType).name,
        "dense_fallback_used": False,
    }
    return solution, diagnostics


def _assign_function(layout: _RestrictedBlockLayout, reduced_values: np.ndarray, *, dtype=_FLOAT64) -> fem.Function:
    function = fem.Function(layout.space, dtype=dtype)
    function.x.array[:] = layout.expand(reduced_values)
    function.x.scatter_forward()
    return function


def _project_back_to_reference(
    reference_solver,
    msh: mesh.Mesh,
    layouts: dict[str, _RestrictedBlockLayout],
    reduced_solution: np.ndarray,
    delta_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    volume_points_ref, volume_weights_ref, scalar_values, rt_values_ref = _high_order_volume_quadrature(reference_solver.d)

    P_fun = _assign_function(layouts["P"], reduced_solution[layouts["P"].solution_slice()])
    S_fun = _assign_function(layouts["S"], reduced_solution[layouts["S"].solution_slice()])
    V_G_fun = _assign_function(layouts["V_G"], reduced_solution[layouts["V_G"].solution_slice()])
    V_S_fun = _assign_function(layouts["V_S"], reduced_solution[layouts["V_S"].solution_slice()])
    U_G_fun = _assign_function(layouts["U_G"], reduced_solution[layouts["U_G"].solution_slice()])
    U_L_fun = _assign_function(layouts["U_L"], reduced_solution[layouts["U_L"].solution_slice()])

    cells = np.arange(len(reference_solver.cell_data), dtype=np.int32)
    expr_P = fem.Expression(P_fun, volume_points_ref, dtype=_FLOAT64)
    expr_S = fem.Expression(S_fun, volume_points_ref, dtype=_FLOAT64)
    expr_VG = fem.Expression(V_G_fun, volume_points_ref, dtype=_FLOAT64)
    expr_VS = fem.Expression(V_S_fun, volume_points_ref, dtype=_FLOAT64)
    expr_UG = fem.Expression(U_G_fun, volume_points_ref, dtype=_FLOAT64)
    expr_UL = fem.Expression(U_L_fun, volume_points_ref, dtype=_FLOAT64)

    P_values = np.asarray(expr_P.eval(msh, cells), dtype=_FLOAT64)
    S_values = np.asarray(expr_S.eval(msh, cells), dtype=_FLOAT64)
    V_G_values = np.asarray(expr_VG.eval(msh, cells), dtype=_FLOAT64)
    V_S_values = np.asarray(expr_VS.eval(msh, cells), dtype=_FLOAT64)
    U_G_values = np.asarray(expr_UG.eval(msh, cells), dtype=_FLOAT64)
    U_L_values = np.asarray(expr_UL.eval(msh, cells), dtype=_FLOAT64)

    delta_q = np.zeros(reference_solver.num_q_dofs, dtype=_FLOAT64)
    w = np.zeros(reference_solver.num_w_dofs, dtype=_FLOAT64)
    load_P = np.zeros(reference_solver.space_dimensions["P"], dtype=_FLOAT64)
    load_S = np.zeros(reference_solver.space_dimensions["S"], dtype=_FLOAT64)
    load_VG = np.zeros(reference_solver.space_dimensions["V_G"], dtype=_FLOAT64)
    load_VS = np.zeros(reference_solver.space_dimensions["V_S"], dtype=_FLOAT64)
    load_UG = np.zeros(reference_solver.space_dimensions["U_G"], dtype=_FLOAT64)
    load_UL = np.zeros(reference_solver.space_dimensions["U_L"], dtype=_FLOAT64)

    for cell, data in enumerate(reference_solver.cell_data):
        weights = abs(data.detJ) * volume_weights_ref
        rt_values = np.einsum("ab,qib->qia", reference_solver._cell_rt_pullbacks[cell], rt_values_ref, optimize=True)

        local_P = np.zeros(reference_solver.scalar_dim, dtype=_FLOAT64)
        local_S = np.zeros(reference_solver.scalar_dim, dtype=_FLOAT64)
        local_VG = np.zeros(reference_solver.rt_dim, dtype=_FLOAT64)
        local_VS = np.zeros(reference_solver.vector_dim, dtype=_FLOAT64)
        local_UG = np.zeros(reference_solver.rt_dim, dtype=_FLOAT64)
        local_UL = np.zeros(reference_solver.rt_dim, dtype=_FLOAT64)

        for q_idx, weight in enumerate(weights):
            phi = scalar_values[q_idx]
            local_P += weight * P_values[cell, q_idx] * phi
            local_S += weight * S_values[cell, q_idx] * phi
            local_VG += weight * (V_G_values[cell, q_idx] @ rt_values[q_idx].T)
            local_UG += weight * (U_G_values[cell, q_idx] @ rt_values[q_idx].T)
            local_UL += weight * (U_L_values[cell, q_idx] @ rt_values[q_idx].T)
            local_VS[: reference_solver.scalar_dim] += weight * V_S_values[cell, q_idx, 0] * phi
            local_VS[reference_solver.scalar_dim :] += weight * V_S_values[cell, q_idx, 1] * phi

        load_P[reference_solver.scalar_cell_dofs[cell]] += local_P
        load_S[reference_solver.s_cell_dofs[cell]] += local_S
        load_VS[reference_solver.vector_cell_dofs[cell]] += local_VS
        scatter_vector(load_VG, reference_solver.rt_full_dofs[cell], local_VG, transform=data.rt_transform)
        scatter_vector(load_UG, reference_solver.rt_wall_dofs[cell], local_UG, transform=data.rt_transform)
        scatter_vector(load_UL, reference_solver.rt_wall_dofs[cell], local_UL, transform=data.rt_transform)

    delta_q[reference_solver.q_layout.P] = np.linalg.solve(
        reference_solver.M_q[reference_solver.q_layout.P, reference_solver.q_layout.P],
        load_P,
    )
    delta_q[reference_solver.q_layout.S] = np.linalg.solve(
        reference_solver.M_q[reference_solver.q_layout.S, reference_solver.q_layout.S],
        load_S,
    )
    delta_q[reference_solver.q_layout.V_G] = np.linalg.solve(
        reference_solver.M_q[reference_solver.q_layout.V_G, reference_solver.q_layout.V_G],
        load_VG,
    )
    delta_q[reference_solver.q_layout.V_S] = np.linalg.solve(
        reference_solver.M_q[reference_solver.q_layout.V_S, reference_solver.q_layout.V_S],
        load_VS,
    )
    delta_q[reference_solver.q_layout.T] = np.asarray(delta_t, dtype=_FLOAT64)

    w[reference_solver.w_layout.U_G] = np.linalg.solve(
        reference_solver.M_w[reference_solver.w_layout.U_G, reference_solver.w_layout.U_G],
        load_UG,
    )
    w[reference_solver.w_layout.U_L] = np.linalg.solve(
        reference_solver.M_w[reference_solver.w_layout.U_L, reference_solver.w_layout.U_L],
        load_UL,
    )

    return delta_q, w


def solve_manufactured_level_multiphenicsx(
    *,
    N: int,
    d: int,
    varphi: float,
    refinement: int,
    mesh_output_dir=None,
) -> ManufacturedLevelResult:
    reference_solver = _make_solver(
        N=N,
        d=d,
        varphi=varphi,
        refinement=refinement,
        linear_solver_backend="dense",
        mesh_output_dir=mesh_output_dir,
    )
    msh = _float64_mesh(reference_solver)
    spaces, kept_dofs, restrictions = _build_spaces(reference_solver, msh)
    layouts, t_offset = _block_layouts(spaces, kept_dofs, restrictions)
    active_indicator = _active_indicator(reference_solver, msh)
    mixed_space = _mixed_space(reference_solver, msh)
    compiled_form, exact = _mixed_linearized_form(reference_solver, mixed_space, active_indicator)
    matrix, t_offset = _experimental_matrix(reference_solver, mixed_space, compiled_form, layouts)

    q_bar = _background_q(reference_solver)
    rhs_q_reference = _assemble_manufactured_q_rhs(reference_solver, exact)
    rhs = np.zeros(matrix.shape[0], dtype=_FLOAT64)
    rhs[layouts["P"].solution_slice()] = _pack_reference_scalar_rhs(
        rhs_q_reference[reference_solver.q_layout.P],
        layouts["P"],
        reference_solver.scalar_cell_dofs,
    )
    rhs[layouts["S"].solution_slice()] = _pack_reference_scalar_rhs(
        rhs_q_reference[reference_solver.q_layout.S],
        layouts["S"],
        reference_solver.s_cell_dofs,
    )

    solution, diagnostics = _solve_direct(matrix, rhs)
    residual_norm = _algebraic_residual_norm(matrix, solution, rhs)
    delta_t = solution[t_offset:].copy()
    reduced_solution = solution[:t_offset].copy()
    delta_q, w = _project_back_to_reference(reference_solver, msh, layouts, reduced_solution, delta_t)
    q_total = q_bar + delta_q
    state = state_from_q_vector(
        reference_solver,
        q_total,
        U_G=w[reference_solver.w_layout.U_G],
        U_L=w[reference_solver.w_layout.U_L],
    )
    errors = _compute_errors(reference_solver, q_total, w, exact)

    reference_rhs = np.concatenate([rhs_q_reference, np.zeros(reference_solver.num_w_dofs, dtype=_FLOAT64)])
    reference_solver.latest_linear_solve_diagnostics = dict(diagnostics)

    return ManufacturedLevelResult(
        refinement=refinement,
        h=float(reference_solver.mesh.h),
        solver=reference_solver,
        state=state,
        q=q_total,
        delta_q=delta_q,
        w=w,
        rhs=reference_rhs,
        residual_norm=float(residual_norm),
        linear_solve_diagnostics=dict(diagnostics),
        errors=errors,
    )


def run_manufactured_convergence_study_multiphenicsx(
    *,
    N: int,
    d: int,
    varphi: float,
    refinements: range | tuple[int, ...] | list[int],
    rate_fit_count: int = 3,
    mesh_output_dir=None,
) -> ManufacturedConvergenceStudy:
    levels = tuple(
        solve_manufactured_level_multiphenicsx(
            N=N,
            d=d,
            varphi=varphi,
            refinement=int(refinement),
            mesh_output_dir=mesh_output_dir,
        )
        for refinement in refinements
    )
    return _build_convergence_study(levels, rate_fit_count=rate_fit_count)
