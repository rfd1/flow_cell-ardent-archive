"""Residual and frozen-linearization assembly for the memo solver."""

from __future__ import annotations

import numpy as np
from petsc4py import PETSc

from flowcell_2d.memo_backend.constitutive import F_g, F_l, lambda_g, lambda_g_prime, lambda_l_and_s, lambda_l_and_s_prime


def _petsc_scalar_array(values) -> np.ndarray:
    return np.asarray(values, dtype=PETSc.ScalarType)


def scatter_vector(
    target: np.ndarray,
    dofs: np.ndarray,
    local: np.ndarray,
    *,
    transform: np.ndarray | None = None,
) -> None:
    contribution = np.asarray(local, dtype=float)
    if transform is not None:
        contribution = transform.T @ contribution
    for i_local, i_global in enumerate(dofs):
        if i_global < 0:
            continue
        target[int(i_global)] += contribution[i_local]


def scatter_matrix(
    target,
    rows: np.ndarray,
    cols: np.ndarray,
    local: np.ndarray,
    *,
    row_transform: np.ndarray | None = None,
    col_transform: np.ndarray | None = None,
) -> None:
    contribution = np.asarray(local, dtype=float)
    if col_transform is not None:
        contribution = contribution @ col_transform
    if row_transform is not None:
        contribution = row_transform.T @ contribution
    if isinstance(target, PETSc.Mat):
        row_ids = np.asarray(rows, dtype=PETSc.IntType)
        col_ids = np.asarray(cols, dtype=PETSc.IntType)
        valid_rows = row_ids >= 0
        valid_cols = col_ids >= 0
        if not np.any(valid_rows) or not np.any(valid_cols):
            return
        target.setValues(
            row_ids[valid_rows],
            col_ids[valid_cols],
            _petsc_scalar_array(contribution[np.ix_(valid_rows, valid_cols)]),
            addv=PETSc.InsertMode.ADD_VALUES,
        )
        return
    for i_local, i_global in enumerate(rows):
        if i_global < 0:
            continue
        for j_local, j_global in enumerate(cols):
            if j_global < 0:
                continue
            target[int(i_global), int(j_global)] += contribution[i_local, j_local]


def local_coeffs(solver, vector: np.ndarray, dofs: np.ndarray, transform: np.ndarray | None = None) -> np.ndarray:
    gathered = np.zeros(len(dofs), dtype=float)
    for i, dof in enumerate(dofs):
        if dof >= 0:
            gathered[i] = vector[int(dof)]
    if transform is not None:
        return transform @ gathered
    return gathered


def split_q(solver, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        q[solver.q_layout.P],
        q[solver.q_layout.S],
        q[solver.q_layout.V_G],
        q[solver.q_layout.V_S],
        q[solver.q_layout.T],
    )


def _add_pattern(row_sets: list[set[int]], rows: np.ndarray, cols: np.ndarray) -> None:
    valid_rows = [int(row) for row in np.asarray(rows, dtype=int) if row >= 0]
    valid_cols = [int(col) for col in np.asarray(cols, dtype=int) if col >= 0]
    if not valid_rows or not valid_cols:
        return
    for row in valid_rows:
        row_sets[row].update(valid_cols)


def _ensure_sparse_linear_structure(solver) -> None:
    if solver.linear_mat_nnz is not None:
        return

    row_sets = [{row} for row in range(solver.num_dofs)]
    for cell in range(len(solver.cell_data)):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        S_dofs = solver.q_layout.S.start + solver.s_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]

        _add_pattern(row_sets, P_dofs, P_dofs)
        _add_pattern(row_sets, V_G_dofs, V_G_dofs)
        _add_pattern(row_sets, V_S_dofs, V_S_dofs)
        _add_pattern(row_sets, S_dofs, P_dofs)
        _add_pattern(row_sets, V_G_dofs, P_dofs)
        _add_pattern(row_sets, V_G_dofs, S_dofs)
        _add_pattern(row_sets, V_S_dofs, S_dofs)
        _add_pattern(row_sets, V_S_dofs, V_G_dofs)

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            T_dofs = solver.q_layout.T.start + solver.trace_local_dofs(int(global_edge))
            _add_pattern(row_sets, T_dofs, T_dofs)
            _add_pattern(row_sets, T_dofs, V_G_dofs)

    bottom_left_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    for local_row in range(solver.num_w_dofs):
        q_cols = np.flatnonzero(solver.B[local_row])
        global_row = solver.num_q_dofs + local_row
        if q_cols.size:
            values = _petsc_scalar_array(solver.B[local_row, q_cols])
            cols = np.asarray(q_cols, dtype=PETSc.IntType)
            bottom_left_rows.append((global_row, cols, values))
            row_sets[global_row].update(int(col) for col in q_cols)

    top_right_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    BT = solver.B.T
    for q_row in range(solver.num_q_dofs):
        w_cols = np.flatnonzero(BT[q_row])
        if w_cols.size:
            values = _petsc_scalar_array(BT[q_row, w_cols])
            cols = np.asarray(solver.num_q_dofs + w_cols, dtype=PETSc.IntType)
            top_right_rows.append((q_row, cols, values))
            row_sets[q_row].update(int(col) for col in cols)

    solver.linear_fixed_bottom_left_rows = bottom_left_rows
    solver.linear_fixed_top_right_rows = top_right_rows
    solver.linear_mat_nnz = np.asarray([len(cols) for cols in row_sets], dtype=PETSc.IntType)


def _insert_dense_block_rows(
    target: PETSc.Mat,
    row_offset: int,
    col_offset: int,
    block: np.ndarray,
) -> None:
    for local_row, row_values in enumerate(_petsc_scalar_array(block)):
        cols = np.flatnonzero(row_values)
        if cols.size == 0:
            continue
        target.setValues(
            row_offset + local_row,
            np.asarray(col_offset + cols, dtype=PETSc.IntType),
            _petsc_scalar_array(row_values[cols]),
            addv=PETSc.InsertMode.INSERT_VALUES,
        )


def _insert_fixed_saddle_blocks_sparse(solver, target: PETSc.Mat) -> None:
    assert solver.linear_fixed_bottom_left_rows is not None
    assert solver.linear_fixed_top_right_rows is not None
    for row, cols, values in solver.linear_fixed_bottom_left_rows:
        target.setValues(row, cols, _petsc_scalar_array(values), addv=PETSc.InsertMode.ADD_VALUES)
    for row, cols, values in solver.linear_fixed_top_right_rows:
        target.setValues(row, cols, _petsc_scalar_array(values), addv=PETSc.InsertMode.ADD_VALUES)


def _native_module(solver):
    return getattr(solver, "memo_native_kernels", None)


def _native_constitutive_args(solver) -> tuple[float, ...] | tuple:
    return (
        solver.lambda_g_b,
        solver.saturation_floor,
        solver.pressure_floor,
        solver.P_gw,
        solver.vgm.sc,
        solver.a,
        solver.m,
        solver.R,
        solver.vgm.ps_coeffs_desc,
        solver.vgm.qs_coeffs_desc,
        solver.vgm.ps_prime_coeffs_desc,
        solver.vgm.qs_prime_coeffs_desc,
    )


def _scaled_local(local: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return local
    return scale * local


def _assemble_nonlinear_q_vector_python(solver, q: np.ndarray) -> np.ndarray:
    residual = np.zeros(solver.num_q_dofs, dtype=float)
    P, S, V_G, V_S, T = split_q(solver, q)
    for cell, data in enumerate(solver.cell_data):
        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = V_S[solver.vector_cell_dofs[cell]]

        local_P = np.zeros(solver.scalar_dim, dtype=float)
        local_S = np.zeros(solver.scalar_dim, dtype=float)
        local_VG = np.zeros(solver.rt_dim, dtype=float)
        local_VS = np.zeros(solver.vector_dim, dtype=float)
        for q_idx, weight in enumerate(data.volume_weights):
            phi = data.scalar_values[q_idx]
            rt_basis = data.rt_values[q_idx]
            P_q = float(phi @ P_loc)
            S_q = float(phi @ S_loc)
            V_G_q = rt_basis.T @ V_G_loc
            V_S_q = np.array(
                [
                    float(phi @ V_S_loc[: solver.scalar_dim]),
                    float(phi @ V_S_loc[solver.scalar_dim :]),
                ],
                dtype=float,
            )
            lambda_g_q = float(lambda_g(solver, S_q))
            lambda_l_q, lambda_s_q = lambda_l_and_s(solver, S_q)
            F_g_q, _ = F_g(solver, P_q)
            F_l_q, _ = F_l(solver, P_q)
            local_P -= weight * solver.mesh.active_cells[cell] * F_g_q * phi
            local_S += weight * solver.mesh.active_cells[cell] * F_l_q * phi
            local_VG += weight * (solver.K_G @ (P_q * lambda_g_q * V_G_q)) @ rt_basis.T
            coeff_vs = solver.K_L @ (lambda_l_q * V_G_q + lambda_s_q * V_S_q)
            local_VS[: solver.scalar_dim] += weight * coeff_vs[0] * phi
            local_VS[solver.scalar_dim :] += weight * coeff_vs[1] * phi

        scatter_vector(residual, solver.q_layout.P.start + solver.scalar_cell_dofs[cell], local_P)
        scatter_vector(residual, solver.q_layout.S.start + solver.s_cell_dofs[cell], local_S)
        scatter_vector(
            residual,
            solver.q_layout.V_G.start + solver.rt_full_dofs[cell],
            local_VG,
            transform=data.rt_transform,
        )
        scatter_vector(residual, solver.q_layout.V_S.start + solver.vector_cell_dofs[cell], local_VS)

        for _, global_edge in enumerate(solver.mesh.cell_edges[cell]):
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            weights = data.trace_weights[int(global_edge)]
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            T_dofs = solver.trace_local_dofs(int(global_edge))
            T_loc = T[T_dofs]
            boundary = np.zeros(solver.trace_dim, dtype=float)
            for q_idx, weight in enumerate(weights):
                psi = trace_basis[q_idx]
                T_q = float(psi @ T_loc)
                V_G_q = rt_trace[q_idx] @ V_G_loc
                lambda_l_q = float(lambda_l_and_s(solver, T_q)[0])
                boundary += weight * (solver.K_L[1, 1] * lambda_l_q * V_G_q) * psi
            scatter_vector(residual, solver.q_layout.T.start + T_dofs, boundary)
    return residual


def _assemble_nonlinear_q_vector_native(solver, q: np.ndarray, native) -> np.ndarray:
    residual = np.zeros(solver.num_q_dofs, dtype=float)
    P, S, V_G, V_S, T = split_q(solver, q)
    (
        lambda_g_b,
        saturation_floor,
        pressure_floor,
        P_gw,
        sc,
        a,
        m,
        R,
        ps_coeffs,
        qs_coeffs,
        _ps_prime_coeffs,
        _qs_prime_coeffs,
    ) = _native_constitutive_args(solver)

    for cell, data in enumerate(solver.cell_data):
        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = V_S[solver.vector_cell_dofs[cell]]

        local_P = np.empty(solver.scalar_dim, dtype=float)
        local_S = np.empty(solver.scalar_dim, dtype=float)
        local_VG = np.empty(solver.rt_dim, dtype=float)
        local_VS = np.empty(solver.vector_dim, dtype=float)
        native.assemble_nonlinear_cell(
            float(solver.mesh.active_cells[cell]),
            solver.K_G,
            solver.K_L,
            P_loc,
            S_loc,
            V_G_loc,
            V_S_loc,
            data.volume_weights,
            data.scalar_values,
            data.rt_values,
            lambda_g_b,
            saturation_floor,
            pressure_floor,
            P_gw,
            sc,
            a,
            m,
            R,
            ps_coeffs,
            qs_coeffs,
            local_P,
            local_S,
            local_VG,
            local_VS,
        )

        scatter_vector(residual, solver.q_layout.P.start + solver.scalar_cell_dofs[cell], local_P)
        scatter_vector(residual, solver.q_layout.S.start + solver.s_cell_dofs[cell], local_S)
        scatter_vector(
            residual,
            solver.q_layout.V_G.start + solver.rt_full_dofs[cell],
            local_VG,
            transform=data.rt_transform,
        )
        scatter_vector(residual, solver.q_layout.V_S.start + solver.vector_cell_dofs[cell], local_VS)

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            T_dofs_local = solver.trace_local_dofs(int(global_edge))
            boundary = np.empty(solver.trace_dim, dtype=float)
            native.assemble_nonlinear_outlet_edge(
                float(solver.K_L[1, 1]),
                T[T_dofs_local],
                V_G_loc,
                data.outlet_trace_basis[int(global_edge)],
                data.outlet_rt_traces[int(global_edge)],
                data.trace_weights[int(global_edge)],
                saturation_floor,
                sc,
                a,
                m,
                R,
                ps_coeffs,
                qs_coeffs,
                boundary,
            )
            scatter_vector(residual, solver.q_layout.T.start + T_dofs_local, boundary)
    return residual


def assemble_nonlinear_q_vector(solver, q: np.ndarray) -> np.ndarray:
    native = _native_module(solver)
    if native is None:
        return _assemble_nonlinear_q_vector_python(solver, q)
    return _assemble_nonlinear_q_vector_native(solver, q, native)


def nonlinear_q_source_vector(solver) -> np.ndarray | None:
    source = getattr(solver, "memo_q_source_vector", None)
    if source is None:
        return None
    return np.asarray(source, dtype=float)


def assemble_forced_nonlinear_q_residual(solver, q: np.ndarray) -> np.ndarray:
    residual = assemble_nonlinear_q_vector(solver, q)
    source = nonlinear_q_source_vector(solver)
    if source is None:
        return residual
    return residual - source


def _assemble_a_L_matrix_into_python(solver, q: np.ndarray, target, *, scale: float = 1.0) -> None:
    P, S, V_G, _, T = split_q(solver, q)
    for cell, data in enumerate(solver.cell_data):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]
        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)

        local_PP = np.zeros((solver.scalar_dim, solver.scalar_dim), dtype=float)
        local_VGVG = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
        local_VSVS = np.zeros((solver.vector_dim, solver.vector_dim), dtype=float)
        for q_idx, weight in enumerate(data.volume_weights):
            phi = data.scalar_values[q_idx]
            rt_basis = data.rt_values[q_idx]
            P_q = float(phi @ P_loc)
            S_q = float(phi @ S_loc)
            lambda_g_q = float(lambda_g(solver, S_q))
            _, F_g_p = F_g(solver, P_q)
            _, lambda_s_q = lambda_l_and_s(solver, S_q)
            local_PP -= weight * solver.mesh.active_cells[cell] * F_g_p * np.outer(phi, phi)
            local_VGVG += weight * P_q * lambda_g_q * (rt_basis @ solver.K_G @ rt_basis.T)
            for i in range(solver.scalar_dim):
                for j in range(solver.scalar_dim):
                    block = weight * lambda_s_q * phi[i] * phi[j] * solver.K_L
                    local_VSVS[i, j] += block[0, 0]
                    local_VSVS[i, solver.scalar_dim + j] += block[0, 1]
                    local_VSVS[solver.scalar_dim + i, j] += block[1, 0]
                    local_VSVS[solver.scalar_dim + i, solver.scalar_dim + j] += block[1, 1]
        scatter_matrix(target, P_dofs, P_dofs, _scaled_local(local_PP, scale))
        scatter_matrix(
            target,
            V_G_dofs,
            V_G_dofs,
            _scaled_local(local_VGVG, scale),
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        scatter_matrix(target, V_S_dofs, V_S_dofs, _scaled_local(local_VSVS, scale))

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            weights = data.trace_weights[int(global_edge)]
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            T_dofs_local = solver.trace_local_dofs(int(global_edge))
            T_dofs = solver.q_layout.T.start + T_dofs_local
            T_loc = T[T_dofs_local]
            local_TT = np.zeros((solver.trace_dim, solver.trace_dim), dtype=float)
            for q_idx, weight in enumerate(weights):
                psi = trace_basis[q_idx]
                T_q = float(psi @ T_loc)
                lambda_l_p = float(lambda_l_and_s_prime(solver, T_q)[0])
                V_G_q = rt_trace[q_idx] @ V_G_loc
                coeff = float(solver.K_L[1, 1] * lambda_l_p * V_G_q)
                local_TT += weight * coeff * np.outer(psi, psi)
            scatter_matrix(target, T_dofs, T_dofs, _scaled_local(local_TT, scale))


def _assemble_a_L_matrix_python(solver, q: np.ndarray) -> np.ndarray:
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_a_L_matrix_into_python(solver, q, matrix)
    return matrix


def _assemble_a_L_matrix_into_native(solver, q: np.ndarray, native, target, *, scale: float = 1.0) -> None:
    P, S, V_G, _, T = split_q(solver, q)
    (
        lambda_g_b,
        saturation_floor,
        pressure_floor,
        P_gw,
        sc,
        a,
        m,
        R,
        ps_coeffs,
        qs_coeffs,
        ps_prime_coeffs,
        qs_prime_coeffs,
    ) = _native_constitutive_args(solver)

    for cell, data in enumerate(solver.cell_data):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]
        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)

        local_PP = np.empty((solver.scalar_dim, solver.scalar_dim), dtype=float)
        local_VGVG = np.empty((solver.rt_dim, solver.rt_dim), dtype=float)
        local_VSVS = np.empty((solver.vector_dim, solver.vector_dim), dtype=float)
        native.assemble_a_l_cell(
            float(solver.mesh.active_cells[cell]),
            solver.K_G,
            solver.K_L,
            P_loc,
            S_loc,
            data.volume_weights,
            data.scalar_values,
            data.rt_values,
            lambda_g_b,
            saturation_floor,
            pressure_floor,
            P_gw,
            sc,
            a,
            m,
            R,
            ps_coeffs,
            qs_coeffs,
            local_PP,
            local_VGVG,
            local_VSVS,
        )
        scatter_matrix(target, P_dofs, P_dofs, _scaled_local(local_PP, scale))
        scatter_matrix(
            target,
            V_G_dofs,
            V_G_dofs,
            _scaled_local(local_VGVG, scale),
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        scatter_matrix(target, V_S_dofs, V_S_dofs, _scaled_local(local_VSVS, scale))

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            T_dofs_local = solver.trace_local_dofs(int(global_edge))
            T_dofs = solver.q_layout.T.start + T_dofs_local
            local_TT = np.empty((solver.trace_dim, solver.trace_dim), dtype=float)
            native.assemble_a_l_outlet_edge(
                float(solver.K_L[1, 1]),
                T[T_dofs_local],
                V_G_loc,
                data.outlet_trace_basis[int(global_edge)],
                data.outlet_rt_traces[int(global_edge)],
                data.trace_weights[int(global_edge)],
                saturation_floor,
                sc,
                a,
                m,
                R,
                ps_prime_coeffs,
                qs_prime_coeffs,
                local_TT,
            )
            scatter_matrix(target, T_dofs, T_dofs, _scaled_local(local_TT, scale))


def _assemble_a_L_matrix_native(solver, q: np.ndarray, native) -> np.ndarray:
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_a_L_matrix_into_native(solver, q, native, matrix)
    return matrix


def assemble_a_L_matrix(solver, q: np.ndarray) -> np.ndarray:
    native = _native_module(solver)
    if native is None:
        return _assemble_a_L_matrix_python(solver, q)
    return _assemble_a_L_matrix_native(solver, q, native)


def _assemble_a_N_matrix_into_python(solver, q: np.ndarray, target, *, scale: float = 1.0) -> None:
    P, S, V_G, V_S, T = split_q(solver, q)
    for cell, data in enumerate(solver.cell_data):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        S_dofs = solver.q_layout.S.start + solver.s_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]

        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = V_S[solver.vector_cell_dofs[cell]]

        local_SP = np.zeros((solver.scalar_dim, solver.scalar_dim), dtype=float)
        local_VGP = np.zeros((solver.rt_dim, solver.scalar_dim), dtype=float)
        local_VGS = np.zeros((solver.rt_dim, solver.scalar_dim), dtype=float)
        local_VSS = np.zeros((solver.vector_dim, solver.scalar_dim), dtype=float)
        local_VSVG = np.zeros((solver.vector_dim, solver.rt_dim), dtype=float)

        for q_idx, weight in enumerate(data.volume_weights):
            phi = data.scalar_values[q_idx]
            rt_basis = data.rt_values[q_idx]
            P_q = float(phi @ P_loc)
            S_q = float(phi @ S_loc)
            V_G_q = rt_basis.T @ V_G_loc
            V_S_q = np.array(
                [
                    float(phi @ V_S_loc[: solver.scalar_dim]),
                    float(phi @ V_S_loc[solver.scalar_dim :]),
                ],
                dtype=float,
            )
            lambda_g_q = float(lambda_g(solver, S_q))
            lambda_g_p = float(lambda_g_prime(solver, S_q))
            lambda_l_q, _ = lambda_l_and_s(solver, S_q)
            lambda_l_p, lambda_s_p = lambda_l_and_s_prime(solver, S_q)
            _, F_l_p = F_l(solver, P_q)

            vg_from_p = solver.K_G @ (lambda_g_q * V_G_q)
            vg_from_s = solver.K_G @ (P_q * lambda_g_p * V_G_q)
            vs_from_s = solver.K_L @ (lambda_l_p * V_G_q + lambda_s_p * V_S_q)

            local_SP += weight * solver.mesh.active_cells[cell] * F_l_p * np.outer(phi, phi)
            local_VGP += weight * np.outer(rt_basis @ vg_from_p, phi)
            local_VGS += weight * np.outer(rt_basis @ vg_from_s, phi)

            for i in range(solver.scalar_dim):
                for j in range(solver.scalar_dim):
                    entry_scale = weight * phi[i] * phi[j]
                    local_VSS[i, j] += entry_scale * vs_from_s[0]
                    local_VSS[solver.scalar_dim + i, j] += entry_scale * vs_from_s[1]

            vg_basis = weight * lambda_l_q * (rt_basis @ solver.K_L.T)
            for i in range(solver.scalar_dim):
                row_scale = phi[i]
                local_VSVG[i, :] += row_scale * vg_basis[:, 0]
                local_VSVG[solver.scalar_dim + i, :] += row_scale * vg_basis[:, 1]

        scatter_matrix(target, S_dofs, P_dofs, _scaled_local(local_SP, scale))
        scatter_matrix(
            target,
            V_G_dofs,
            P_dofs,
            _scaled_local(local_VGP, scale),
            row_transform=data.rt_transform,
        )
        scatter_matrix(
            target,
            V_G_dofs,
            S_dofs,
            _scaled_local(local_VGS, scale),
            row_transform=data.rt_transform,
        )
        scatter_matrix(target, V_S_dofs, S_dofs, _scaled_local(local_VSS, scale))
        scatter_matrix(
            target,
            V_S_dofs,
            V_G_dofs,
            _scaled_local(local_VSVG, scale),
            col_transform=data.rt_transform,
        )

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            trace_basis = data.outlet_trace_basis[int(global_edge)]
            weights = data.trace_weights[int(global_edge)]
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            T_dofs_local = solver.trace_local_dofs(int(global_edge))
            T_loc = T[T_dofs_local]
            T_dofs = solver.q_layout.T.start + T_dofs_local
            local_TVG = np.zeros((solver.trace_dim, solver.rt_dim), dtype=float)
            for q_idx, weight in enumerate(weights):
                psi = trace_basis[q_idx]
                T_q = float(psi @ T_loc)
                lambda_l_q = float(lambda_l_and_s(solver, T_q)[0])
                local_TVG += weight * solver.K_L[1, 1] * lambda_l_q * np.outer(psi, rt_trace[q_idx])
            scatter_matrix(
                target,
                T_dofs,
                V_G_dofs,
                _scaled_local(local_TVG, scale),
                col_transform=data.rt_transform,
            )


def _assemble_a_N_matrix_python(solver, q: np.ndarray) -> np.ndarray:
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_a_N_matrix_into_python(solver, q, matrix)
    return matrix


def _assemble_a_N_matrix_into_native(solver, q: np.ndarray, native, target, *, scale: float = 1.0) -> None:
    P, S, V_G, V_S, T = split_q(solver, q)
    (
        lambda_g_b,
        saturation_floor,
        pressure_floor,
        P_gw,
        sc,
        a,
        m,
        R,
        ps_coeffs,
        qs_coeffs,
        ps_prime_coeffs,
        qs_prime_coeffs,
    ) = _native_constitutive_args(solver)

    for cell, data in enumerate(solver.cell_data):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        S_dofs = solver.q_layout.S.start + solver.s_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]

        P_loc = P[solver.scalar_cell_dofs[cell]]
        S_loc = S[solver.s_cell_dofs[cell]]
        V_G_loc = local_coeffs(solver, V_G, solver.rt_full_dofs[cell], transform=data.rt_transform)
        V_S_loc = V_S[solver.vector_cell_dofs[cell]]

        local_SP = np.empty((solver.scalar_dim, solver.scalar_dim), dtype=float)
        local_VGP = np.empty((solver.rt_dim, solver.scalar_dim), dtype=float)
        local_VGS = np.empty((solver.rt_dim, solver.scalar_dim), dtype=float)
        local_VSS = np.empty((solver.vector_dim, solver.scalar_dim), dtype=float)
        local_VSVG = np.empty((solver.vector_dim, solver.rt_dim), dtype=float)
        native.assemble_a_n_cell(
            float(solver.mesh.active_cells[cell]),
            solver.K_G,
            solver.K_L,
            P_loc,
            S_loc,
            V_G_loc,
            V_S_loc,
            data.volume_weights,
            data.scalar_values,
            data.rt_values,
            lambda_g_b,
            saturation_floor,
            pressure_floor,
            P_gw,
            sc,
            a,
            m,
            R,
            ps_coeffs,
            qs_coeffs,
            ps_prime_coeffs,
            qs_prime_coeffs,
            local_SP,
            local_VGP,
            local_VGS,
            local_VSS,
            local_VSVG,
        )

        scatter_matrix(target, S_dofs, P_dofs, _scaled_local(local_SP, scale))
        scatter_matrix(
            target,
            V_G_dofs,
            P_dofs,
            _scaled_local(local_VGP, scale),
            row_transform=data.rt_transform,
        )
        scatter_matrix(
            target,
            V_G_dofs,
            S_dofs,
            _scaled_local(local_VGS, scale),
            row_transform=data.rt_transform,
        )
        scatter_matrix(target, V_S_dofs, S_dofs, _scaled_local(local_VSS, scale))
        scatter_matrix(
            target,
            V_S_dofs,
            V_G_dofs,
            _scaled_local(local_VSVG, scale),
            col_transform=data.rt_transform,
        )

        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            T_dofs_local = solver.trace_local_dofs(int(global_edge))
            T_dofs = solver.q_layout.T.start + T_dofs_local
            local_TVG = np.empty((solver.trace_dim, solver.rt_dim), dtype=float)
            native.assemble_a_n_outlet_edge(
                float(solver.K_L[1, 1]),
                T[T_dofs_local],
                data.outlet_trace_basis[int(global_edge)],
                data.outlet_rt_traces[int(global_edge)],
                data.trace_weights[int(global_edge)],
                saturation_floor,
                sc,
                a,
                m,
                R,
                ps_coeffs,
                qs_coeffs,
                local_TVG,
            )
            scatter_matrix(
                target,
                T_dofs,
                V_G_dofs,
                _scaled_local(local_TVG, scale),
                col_transform=data.rt_transform,
            )


def _assemble_a_N_matrix_native(solver, q: np.ndarray, native) -> np.ndarray:
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_a_N_matrix_into_native(solver, q, native, matrix)
    return matrix


def assemble_a_N_matrix(solver, q: np.ndarray) -> np.ndarray:
    native = _native_module(solver)
    if native is None:
        return _assemble_a_N_matrix_python(solver, q)
    return _assemble_a_N_matrix_native(solver, q, native)


def assemble_gateaux_matrix(solver, q: np.ndarray) -> np.ndarray:
    return assemble_a_L_matrix(solver, q) + assemble_a_N_matrix(solver, q)


def assemble_gateaux_matrix_fd(solver, q: np.ndarray) -> np.ndarray:
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    for j in range(solver.num_q_dofs):
        eps = 1.0e-7 * max(1.0, abs(q[j]))
        direction = np.zeros(solver.num_q_dofs, dtype=float)
        direction[j] = eps
        plus = assemble_nonlinear_q_vector(solver, q + direction)
        minus = assemble_nonlinear_q_vector(solver, q - direction)
        matrix[:, j] = (plus - minus) / (2.0 * eps)
    return matrix


def _assemble_mu_regularization_into(solver, mu: float, target, *, scale: float = 1.0) -> None:
    if mu == 0.0:
        return
    trace_dofs = np.arange(solver.q_layout.T.start, solver.q_layout.T.stop, dtype=np.int32)
    trace_block = mu * solver.M_q[solver.q_layout.T, solver.q_layout.T]
    scatter_matrix(target, trace_dofs, trace_dofs, _scaled_local(trace_block, scale))


def assemble_mu_regularization(solver, mu: float) -> np.ndarray:
    if mu == 0.0:
        return np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    matrix[solver.q_layout.T, solver.q_layout.T] = mu * solver.M_q[solver.q_layout.T, solver.q_layout.T]
    return matrix


def _assemble_trace_regularization_into_python(solver, nu: float, target, *, scale: float = 1.0) -> None:
    if nu == 0.0:
        return
    for cell, data in enumerate(solver.cell_data):
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            rt_trace = data.outlet_rt_traces[int(global_edge)]
            weights = data.trace_weights[int(global_edge)]
            local = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
            for q_idx, weight in enumerate(weights):
                local += weight * nu * np.outer(rt_trace[q_idx], rt_trace[q_idx])
            scatter_matrix(
                target,
                V_G_dofs,
                V_G_dofs,
                _scaled_local(local, scale),
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )


def _assemble_trace_regularization_python(solver, nu: float) -> np.ndarray:
    if nu == 0.0:
        return np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_trace_regularization_into_python(solver, nu, matrix)
    return matrix


def _assemble_trace_regularization_into_native(solver, nu: float, native, target, *, scale: float = 1.0) -> None:
    if nu == 0.0:
        return
    for cell, data in enumerate(solver.cell_data):
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        for global_edge in solver.mesh.cell_edges[cell]:
            if solver.mesh.edge_boundary_labels[int(global_edge)] != "outlet":
                continue
            local = np.empty((solver.rt_dim, solver.rt_dim), dtype=float)
            native.assemble_trace_regularization_edge(
                nu,
                data.outlet_rt_traces[int(global_edge)],
                data.trace_weights[int(global_edge)],
                local,
            )
            scatter_matrix(
                target,
                V_G_dofs,
                V_G_dofs,
                _scaled_local(local, scale),
                row_transform=data.rt_transform,
                col_transform=data.rt_transform,
            )


def _assemble_trace_regularization_native(solver, nu: float, native) -> np.ndarray:
    if nu == 0.0:
        return np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    matrix = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    _assemble_trace_regularization_into_native(solver, nu, native, matrix)
    return matrix


def assemble_trace_regularization(solver, nu: float) -> np.ndarray:
    native = _native_module(solver)
    if native is None:
        return _assemble_trace_regularization_python(solver, nu)
    return _assemble_trace_regularization_native(solver, nu, native)


def _assemble_linearized_q_matrix_sparse_into(solver, q: np.ndarray, params, target: PETSc.Mat) -> None:
    native = _native_module(solver)
    if native is None:
        _assemble_a_L_matrix_into_python(solver, q, target)
        _assemble_a_N_matrix_into_python(solver, q, target, scale=params.theta)
        _assemble_trace_regularization_into_python(solver, params.nu, target)
    else:
        _assemble_a_L_matrix_into_native(solver, q, native, target)
        _assemble_a_N_matrix_into_native(solver, q, native, target, scale=params.theta)
        _assemble_trace_regularization_into_native(solver, params.nu, native, target)
    _assemble_mu_regularization_into(solver, params.mu, target)


def assemble_linearized_q_matrix(solver, q: np.ndarray, params) -> np.ndarray:
    a_L = assemble_a_L_matrix(solver, q)
    a_N = assemble_a_N_matrix(solver, q)
    matrix = a_L + params.theta * a_N + assemble_mu_regularization(solver, params.mu)
    if params.nu != 0.0:
        matrix += assemble_trace_regularization(solver, params.nu)
    return matrix


def _assemble_saddle_system_sparse(solver, q: np.ndarray, params) -> tuple[PETSc.Mat, np.ndarray]:
    solver.assemble()
    assert solver.linear_mat is not None

    rhs_q = -assemble_forced_nonlinear_q_residual(solver, q)
    rhs_w = solver.ell - solver.B @ q

    solver.linear_mat.zeroEntries()
    _assemble_linearized_q_matrix_sparse_into(solver, q, params, solver.linear_mat)
    _insert_fixed_saddle_blocks_sparse(solver, solver.linear_mat)
    solver.linear_mat.assemble()

    rhs = np.concatenate([rhs_q, rhs_w])
    return solver.linear_mat, rhs


def _assemble_saddle_system_multiphenicsx(solver, q: np.ndarray, params) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    from flowcell_2d.memo_backend.live_multiphenicsx import assemble_saddle_system_multiphenicsx

    solver.memo_implementation_backend = "multiphenicsx"
    return assemble_saddle_system_multiphenicsx(solver, q, params)


def assemble_saddle_system_dense(solver, q: np.ndarray, params) -> tuple[np.ndarray, np.ndarray]:
    Aqq = assemble_linearized_q_matrix(solver, q, params)
    rhs_q = -assemble_forced_nonlinear_q_residual(solver, q)
    rhs_w = solver.ell - solver.B @ q
    saddle = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    saddle[: solver.num_q_dofs, : solver.num_q_dofs] = Aqq
    saddle[: solver.num_q_dofs, solver.num_q_dofs :] = solver.B.T
    saddle[solver.num_q_dofs :, : solver.num_q_dofs] = solver.B
    rhs = np.concatenate([rhs_q, rhs_w])
    return saddle, rhs


def _clear_native_linear_solve_metadata(solver) -> None:
    solver._memo_multiphenicsx_native_linear_solve_metadata = None


def assemble_saddle_system(solver, q: np.ndarray, params) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    if getattr(solver, "memo_requested_implementation_backend", "reference") == "multiphenicsx":
        return _assemble_saddle_system_multiphenicsx(solver, q, params)

    _clear_native_linear_solve_metadata(solver)
    backend = getattr(solver, "memo_linear_solver_backend", "dense")
    if backend in ("sparse", "iterative"):
        return _assemble_saddle_system_sparse(solver, q, params)
    return assemble_saddle_system_dense(solver, q, params)


def _ksp_reason_name(reason: int | None) -> str | None:
    if reason is None:
        return None
    for name in dir(PETSc.KSP.ConvergedReason):
        if not name.isupper():
            continue
        if int(getattr(PETSc.KSP.ConvergedReason, name)) == int(reason):
            return name
    return None


def _apply_prefixed_petsc_options(prefix: str, options: dict[str, object]) -> tuple[str, ...]:
    if not options:
        return ()
    petsc_options = PETSc.Options()
    petsc_options.prefixPush(prefix)
    try:
        for key, value in options.items():
            petsc_options[key] = value
    finally:
        petsc_options.prefixPop()
    return tuple(options.keys())


def _clear_prefixed_petsc_options(prefix: str, keys: tuple[str, ...]) -> None:
    if not keys:
        return
    petsc_options = PETSc.Options()
    petsc_options.prefixPush(prefix)
    try:
        for key in keys:
            petsc_options.delValue(key)
    finally:
        petsc_options.prefixPop()


def _destroy_petsc_object(obj) -> None:
    if obj is None:
        return
    try:
        obj.destroy()
    except Exception:
        pass


def _native_linear_solve_metadata(solver):
    return getattr(solver, "_memo_multiphenicsx_native_linear_solve_metadata", None)


def _project_native_solution_to_reference(solver, solution: np.ndarray, native_metadata) -> np.ndarray:
    return np.asarray(
        native_metadata.reduced_to_reference @ np.asarray(solution, dtype=float),
        dtype=float,
    ).reshape(-1)


_ITERATIVE_TRUE_RESIDUAL_ATOL = 1.0e-10
_ITERATIVE_TRUE_RESIDUAL_RTOL = 1.0e-12
_ITERATIVE_REFINEMENT_MAX_STEPS = 2


def _petsc_algebraic_residual(
    matrix: PETSc.Mat,
    solution: np.ndarray,
    rhs: np.ndarray,
) -> tuple[np.ndarray, float]:
    x = matrix.createVecRight()
    y = matrix.createVecLeft()
    try:
        x.getArray(readonly=False)[:] = np.asarray(solution, dtype=PETSc.ScalarType)
        matrix.mult(x, y)
        residual = np.asarray(rhs, dtype=float) - np.asarray(y.getArray(readonly=True), dtype=float)
        return residual.copy(), float(np.linalg.norm(residual))
    finally:
        _destroy_petsc_object(x)
        _destroy_petsc_object(y)


def _refine_iterative_solution(
    matrix: PETSc.Mat,
    rhs: np.ndarray,
    solution: np.ndarray,
    diagnostics: dict[str, float | int | str | bool | None],
    *,
    solve_correction,
) -> tuple[np.ndarray, dict[str, float | int | str | bool | None]]:
    rhs = np.asarray(rhs, dtype=float)
    refined = np.asarray(solution, dtype=float).copy()
    target = max(_ITERATIVE_TRUE_RESIDUAL_ATOL, _ITERATIVE_TRUE_RESIDUAL_RTOL * float(np.linalg.norm(rhs)))
    residual, residual_norm = _petsc_algebraic_residual(matrix, refined, rhs)

    diagnostics = dict(diagnostics)
    diagnostics["linear_algebraic_residual_target"] = target
    diagnostics["linear_algebraic_residual_norm"] = residual_norm

    steps = 0
    while residual_norm > target and steps < _ITERATIVE_REFINEMENT_MAX_STEPS:
        success, correction, failure_reason = solve_correction(residual)
        if not success or not bool(np.isfinite(correction).all()):
            if failure_reason is not None:
                diagnostics["linear_iterative_refinement_failure_reason"] = str(failure_reason)
            break

        candidate = refined + correction
        candidate_residual, candidate_norm = _petsc_algebraic_residual(matrix, candidate, rhs)
        if not np.isfinite(candidate_norm):
            diagnostics["linear_iterative_refinement_failure_reason"] = "nonfinite_residual"
            break
        if candidate_norm >= residual_norm:
            diagnostics["linear_iterative_refinement_failure_reason"] = "no_residual_improvement"
            break

        refined = candidate
        residual = candidate_residual
        residual_norm = candidate_norm
        steps += 1

    diagnostics["linear_iterative_refinement_applied"] = steps > 0
    diagnostics["linear_iterative_refinement_steps"] = steps
    diagnostics["linear_iterative_refinement_success"] = residual_norm <= target
    diagnostics["linear_algebraic_residual_norm"] = residual_norm
    return refined, diagnostics


def _augment_native_linear_solve_diagnostics(
    diagnostics: dict[str, float | int | str | bool | None],
    native_metadata,
) -> dict[str, float | int | str | bool | None]:
    if native_metadata is None:
        return diagnostics
    diagnostics = dict(diagnostics)
    diagnostics["matrix_storage"] = "petsc_aij_native_reduced"
    diagnostics["linear_operator_ordering"] = "multiphenicsx_reduced"
    diagnostics["linear_solution_ordering"] = "reference_projected_from_multiphenicsx_reduced"
    diagnostics["native_split_layout"] = "native_qw_general_is"
    return diagnostics


_ITERATIVE_SHIFTED_PRECONDITIONER_DIAGONAL = 1.0e-6


def _iterative_linear_solve_diagnostics(
    solver,
    *,
    strategy: str,
    reason: int | None,
    iterations: int | None,
    retry_used: bool,
    factor_solver_used: str | None = None,
    fieldsplit_layout: str | None = None,
    preconditioner_diagonal_shift: float | None = None,
    exception: str | None = None,
) -> dict[str, float | int | str | bool | None]:
    diagnostics: dict[str, float | int | str | bool | None] = {
        "implementation_backend": getattr(solver, "memo_implementation_backend", "reference"),
        "linear_backend_used": "iterative",
        "linear_factor_solver_used": factor_solver_used,
        "linear_solve_retry_used": retry_used,
        "linear_ksp_reason": reason,
        "linear_ksp_reason_name": _ksp_reason_name(reason),
        "linear_ksp_iterations": iterations,
        "linear_iterative_strategy": strategy,
        "dense_fallback_used": False,
    }
    if fieldsplit_layout is not None:
        diagnostics["linear_fieldsplit_layout"] = fieldsplit_layout
    if preconditioner_diagonal_shift is not None:
        diagnostics["linear_preconditioner_diagonal_shift"] = float(preconditioner_diagonal_shift)
    if exception is not None:
        diagnostics["linear_ksp_exception"] = exception
    return diagnostics


def _merge_direct_failure_into_dense_diagnostics(
    dense_diagnostics: dict[str, float | int | str | bool | None],
    failed_diagnostics: dict[str, float | int | str | bool | None] | None,
    *,
    requested_backend: str,
) -> dict[str, float | int | str | bool | None]:
    merged = dict(dense_diagnostics)
    merged["dense_fallback_used"] = True
    merged["linear_backend_requested"] = requested_backend
    if failed_diagnostics is None:
        return merged

    field_mapping = {
        "linear_backend_used": "linear_retry_backend_used",
        "linear_factor_solver_used": "linear_retry_factor_solver_used",
        "linear_ksp_reason": "linear_retry_ksp_reason",
        "linear_ksp_reason_name": "linear_retry_ksp_reason_name",
        "linear_ksp_exception": "linear_retry_ksp_exception",
    }
    for source_key, target_key in field_mapping.items():
        value = failed_diagnostics.get(source_key)
        if value is not None:
            merged[target_key] = value
    return merged


def _merge_iterative_attempt_history(
    diagnostics: dict[str, float | int | str | bool | None],
    *,
    first_attempt: dict[str, float | int | str | bool | None],
) -> dict[str, float | int | str | bool | None]:
    merged = dict(diagnostics)
    field_mapping = {
        "linear_iterative_strategy": "linear_first_attempt_strategy",
        "linear_ksp_reason": "linear_first_attempt_ksp_reason",
        "linear_ksp_reason_name": "linear_first_attempt_ksp_reason_name",
        "linear_ksp_iterations": "linear_first_attempt_ksp_iterations",
        "linear_fieldsplit_layout": "linear_first_attempt_fieldsplit_layout",
        "linear_ksp_exception": "linear_first_attempt_ksp_exception",
        "linear_preconditioner_diagonal_shift": "linear_first_attempt_preconditioner_diagonal_shift",
    }
    for source_key, target_key in field_mapping.items():
        value = first_attempt.get(source_key)
        if value is not None:
            merged[target_key] = value
    return merged


def _merge_iterative_failure_into_dense_diagnostics(
    dense_diagnostics: dict[str, float | int | str | bool | None],
    iterative_diagnostics: dict[str, float | int | str | bool | None],
) -> dict[str, float | int | str | bool | None]:
    merged = dict(dense_diagnostics)
    merged["dense_fallback_used"] = True
    merged["linear_backend_requested"] = "iterative"

    retry_mapping = {
        "linear_iterative_strategy": "linear_retry_strategy",
        "linear_ksp_reason": "linear_retry_ksp_reason",
        "linear_ksp_reason_name": "linear_retry_ksp_reason_name",
        "linear_ksp_iterations": "linear_retry_ksp_iterations",
        "linear_ksp_exception": "linear_retry_ksp_exception",
        "linear_preconditioner_diagonal_shift": "linear_retry_preconditioner_diagonal_shift",
        "linear_factor_solver_used": "linear_retry_factor_solver_used",
    }
    for source_key, target_key in retry_mapping.items():
        value = iterative_diagnostics.get(source_key)
        if value is not None:
            merged[target_key] = value

    for source_key in (
        "linear_first_attempt_strategy",
        "linear_first_attempt_ksp_reason",
        "linear_first_attempt_ksp_reason_name",
        "linear_first_attempt_ksp_iterations",
        "linear_first_attempt_fieldsplit_layout",
        "linear_first_attempt_ksp_exception",
        "linear_first_attempt_preconditioner_diagonal_shift",
    ):
        value = iterative_diagnostics.get(source_key)
        if value is not None:
            merged[source_key] = value
    return merged


def _solve_with_petsc_ksp(
    solver,
    matrix,
    rhs: np.ndarray,
    *,
    backend: str,
    factor_solver: str | None,
    retry_used: bool,
    use_solver_storage: bool,
    ignore_user_factor_override: bool,
    attempt_index: int,
) -> tuple[bool, np.ndarray, dict[str, float | int | str | bool | None]]:
    if use_solver_storage:
        assert solver.linear_rhs is not None
        assert solver.linear_sol is not None
        rhs_vec = solver.linear_rhs
        sol_vec = solver.linear_sol
    else:
        rhs_vec = PETSc.Vec().createSeq(solver.num_dofs, comm=PETSc.COMM_SELF)
        sol_vec = PETSc.Vec().createSeq(solver.num_dofs, comm=PETSc.COMM_SELF)

    prefix = f"{solver.options_prefix}linear_attempt_{attempt_index}_"
    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOperators(matrix)
    ksp.setOptionsPrefix(prefix)
    ksp.setType("preonly")
    pc = ksp.getPC()
    if backend == "sparse":
        pc.setType("lu")
        if factor_solver is not None:
            pc.setFactorSolverType(factor_solver)
    else:
        pc.setType("qr")

    user_options = dict(solver.petsc_options)
    if ignore_user_factor_override:
        user_options.pop("pc_factor_mat_solver_type", None)
    option_keys = _apply_prefixed_petsc_options(prefix, user_options)

    rhs_arr = rhs_vec.getArray(readonly=False)
    rhs_arr[:] = rhs
    sol_vec.set(0.0)

    reason: int | None = None
    exception: str | None = None
    try:
        ksp.setFromOptions()
        ksp.solve(rhs_vec, sol_vec)
        reason = int(ksp.getConvergedReason())
        solution = sol_vec.getArray(readonly=True).copy()
    except PETSc.Error as exc:
        reason = int(ksp.getConvergedReason()) if ksp.getConvergedReason() is not None else None
        solution = sol_vec.getArray(readonly=True).copy()
        exception = str(exc)
    finally:
        _clear_prefixed_petsc_options(prefix, option_keys)

    success = reason is not None and reason > 0 and bool(np.isfinite(solution).all())
    diagnostics: dict[str, float | int | str | bool | None] = {
        "implementation_backend": getattr(solver, "memo_implementation_backend", "reference"),
        "linear_backend_used": backend,
        "linear_factor_solver_used": factor_solver,
        "linear_solve_retry_used": retry_used,
        "linear_ksp_reason": reason,
        "linear_ksp_reason_name": _ksp_reason_name(reason),
        "dense_fallback_used": False,
    }
    if exception is not None:
        diagnostics["linear_ksp_exception"] = exception

    _destroy_petsc_object(ksp)
    if not use_solver_storage:
        _destroy_petsc_object(rhs_vec)
        _destroy_petsc_object(sol_vec)
    return success, solution, diagnostics


def _create_saddle_field_ises(solver) -> tuple[PETSc.IS, PETSc.IS, str]:
    """Create PETSc Index Sets for the q-block and w-block of the saddle system.

    The caller is responsible for destroying the returned IS objects.
    """

    native_metadata = _native_linear_solve_metadata(solver)
    if native_metadata is not None:
        q_is = PETSc.IS().createGeneral(
            np.asarray(native_metadata.q_indices, dtype=PETSc.IntType),
            comm=PETSc.COMM_SELF,
        )
        w_is = PETSc.IS().createGeneral(
            np.asarray(native_metadata.w_indices, dtype=PETSc.IntType),
            comm=PETSc.COMM_SELF,
        )
        return q_is, w_is, "native_qw_general_is"

    q_is = PETSc.IS().createStride(solver.num_q_dofs, first=0, step=1, comm=PETSc.COMM_SELF)
    w_is = PETSc.IS().createStride(solver.num_w_dofs, first=solver.num_q_dofs, step=1, comm=PETSc.COMM_SELF)
    return q_is, w_is, "reference_qw_stride"


def _solve_with_iterative_ksp(
    solver,
    matrix: PETSc.Mat,
    rhs: np.ndarray,
) -> tuple[bool, np.ndarray, dict[str, float | int | str | bool | None]]:
    """Solve the saddle-point system using iterative Krylov methods.

    We first try the intended GMRES+fieldsplit Schur configuration. Some of the
    reduced staged live operators, especially on d=1, expose structurally
    missing diagonals in the native reduced matrix. That can make factor-based
    block preconditioners abort during setup even though the exact operator is
    still valid. When that happens, retry on the same exact operator with a
    shifted preconditioner matrix so the native iterative path remains usable
    instead of dropping immediately to the dense path.
    """

    assert solver.linear_rhs is not None
    assert solver.linear_sol is not None
    rhs_vec = solver.linear_rhs
    sol_vec = solver.linear_sol

    rhs_arr = rhs_vec.getArray(readonly=False)
    rhs_arr[:] = rhs
    sol_vec.set(0.0)

    def _run_fieldsplit_solve(
        rhs_override: np.ndarray,
    ) -> tuple[bool, np.ndarray, int | None, int | None, str | None, str]:
        prefix = f"{solver.options_prefix}iterative_"
        q_is, w_is, split_layout = _create_saddle_field_ises(solver)
        ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        ksp.setOperators(matrix)
        ksp.setOptionsPrefix(prefix)
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=1000)

        pc = ksp.getPC()
        pc.setType("fieldsplit")
        pc.setFieldSplitIS(("0", q_is), ("1", w_is))
        pc.setFieldSplitType(PETSc.PC.CompositeType.SCHUR)
        pc.setFieldSplitSchurFactType(PETSc.PC.FieldSplitSchurFactType.FULL)
        pc.setFieldSplitSchurPreType(PETSc.PC.SchurPreType.SELFP, None)

        merged_options = {
            "fieldsplit_0_ksp_type": "preonly",
            "fieldsplit_0_pc_type": "ilu",
            "fieldsplit_1_ksp_type": "preonly",
            "fieldsplit_1_pc_type": "jacobi",
            **solver.petsc_options,
        }
        option_keys = _apply_prefixed_petsc_options(prefix, merged_options)

        rhs_arr[:] = rhs_override
        sol_vec.set(0.0)
        reason: int | None = None
        exception: str | None = None
        iterations: int | None = None
        try:
            ksp.setFromOptions()
            ksp.solve(rhs_vec, sol_vec)
            reason = int(ksp.getConvergedReason())
            iterations = int(ksp.getIterationNumber())
            solution = sol_vec.getArray(readonly=True).copy()
        except PETSc.Error as exc:
            reason = int(ksp.getConvergedReason()) if ksp.getConvergedReason() is not None else None
            iterations = int(ksp.getIterationNumber()) if ksp.getIterationNumber() is not None else None
            solution = sol_vec.getArray(readonly=True).copy()
            exception = str(exc)
        finally:
            _clear_prefixed_petsc_options(prefix, option_keys)
            _destroy_petsc_object(ksp)
            _destroy_petsc_object(q_is)
            _destroy_petsc_object(w_is)

        success = reason is not None and reason > 0 and bool(np.isfinite(solution).all())
        return success, solution, reason, iterations, exception, split_layout

    def _run_fieldsplit_attempt() -> tuple[bool, np.ndarray, dict[str, float | int | str | bool | None]]:
        success, solution, reason, iterations, exception, split_layout = _run_fieldsplit_solve(rhs)
        diagnostics = _iterative_linear_solve_diagnostics(
            solver,
            strategy="gmres_fieldsplit_schur",
            reason=reason,
            iterations=iterations,
            retry_used=False,
            fieldsplit_layout=split_layout,
            exception=exception,
        )

        def _solve_fieldsplit_correction(
            residual: np.ndarray,
        ) -> tuple[bool, np.ndarray, str | None]:
            correction_success, correction_solution, correction_reason, _, correction_exception, _ = (
                _run_fieldsplit_solve(residual)
            )
            return (
                correction_success,
                correction_solution,
                correction_exception or _ksp_reason_name(correction_reason),
            )

        if success:
            solution, diagnostics = _refine_iterative_solution(
                matrix,
                rhs,
                solution,
                diagnostics,
                solve_correction=_solve_fieldsplit_correction,
            )
        return success, solution, diagnostics

    def _run_shifted_factor_solve(
        rhs_override: np.ndarray,
    ) -> tuple[bool, np.ndarray, int | None, int | None, str | None, str]:
        preconditioner_matrix = matrix.duplicate(copy=True)
        preconditioner_matrix.shift(_ITERATIVE_SHIFTED_PRECONDITIONER_DIAGONAL)
        ksp = PETSc.KSP().create(PETSc.COMM_SELF)
        ksp.setOperators(matrix, preconditioner_matrix)
        ksp.setType("gmres")
        ksp.setTolerances(rtol=1e-12, atol=1e-14, divtol=1e12, max_it=10000)
        pc = ksp.getPC()
        pc.setType("lu")

        explicit_factor = solver.petsc_options.get("pc_factor_mat_solver_type")
        if explicit_factor is not None:
            pc.setFactorSolverType(str(explicit_factor))

        rhs_arr[:] = rhs_override
        sol_vec.set(0.0)
        reason: int | None = None
        exception: str | None = None
        iterations: int | None = None
        try:
            ksp.solve(rhs_vec, sol_vec)
            reason = int(ksp.getConvergedReason())
            iterations = int(ksp.getIterationNumber())
            solution = sol_vec.getArray(readonly=True).copy()
        except PETSc.Error as exc:
            reason = int(ksp.getConvergedReason()) if ksp.getConvergedReason() is not None else None
            iterations = int(ksp.getIterationNumber()) if ksp.getIterationNumber() is not None else None
            solution = sol_vec.getArray(readonly=True).copy()
            exception = str(exc)
        finally:
            _destroy_petsc_object(ksp)
            _destroy_petsc_object(preconditioner_matrix)

        success = reason is not None and reason > 0 and bool(np.isfinite(solution).all())
        factor_solver_used = str(explicit_factor) if explicit_factor is not None else "petsc_lu"
        return success, solution, reason, iterations, exception, factor_solver_used

    def _run_shifted_factor_retry() -> tuple[bool, np.ndarray, dict[str, float | int | str | bool | None]]:
        success, solution, reason, iterations, exception, factor_solver_used = _run_shifted_factor_solve(rhs)
        diagnostics = _iterative_linear_solve_diagnostics(
            solver,
            strategy="gmres_lu_shifted_pmat_retry",
            reason=reason,
            iterations=iterations,
            retry_used=True,
            factor_solver_used=factor_solver_used,
            preconditioner_diagonal_shift=_ITERATIVE_SHIFTED_PRECONDITIONER_DIAGONAL,
            exception=exception,
        )

        def _solve_shifted_factor_correction(
            residual: np.ndarray,
        ) -> tuple[bool, np.ndarray, str | None]:
            correction_success, correction_solution, correction_reason, _, correction_exception, _ = (
                _run_shifted_factor_solve(residual)
            )
            return (
                correction_success,
                correction_solution,
                correction_exception or _ksp_reason_name(correction_reason),
            )

        if success:
            solution, diagnostics = _refine_iterative_solution(
                matrix,
                rhs,
                solution,
                diagnostics,
                solve_correction=_solve_shifted_factor_correction,
            )
        return success, solution, diagnostics

    success, solution, diagnostics = _run_fieldsplit_attempt()
    if success:
        return success, solution, diagnostics

    rhs_arr[:] = rhs
    sol_vec.set(0.0)
    retry_success, retry_solution, retry_diagnostics = _run_shifted_factor_retry()
    retry_diagnostics = _merge_iterative_attempt_history(
        retry_diagnostics,
        first_attempt=diagnostics,
    )
    if retry_success:
        return retry_success, retry_solution, retry_diagnostics

    return retry_success, retry_solution, retry_diagnostics


def _sparse_factor_candidates(solver) -> tuple[str, ...]:
    explicit_factor = solver.petsc_options.get("pc_factor_mat_solver_type")
    candidates: list[str] = []
    if explicit_factor is not None:
        candidates.append(str(explicit_factor))
    for factor_solver in getattr(solver, "memo_sparse_factor_solver_candidates", ()):
        if factor_solver not in candidates:
            candidates.append(factor_solver)
    return tuple(candidates)


def _solve_dense_linear_system(
    solver,
    matrix: np.ndarray,
    rhs: np.ndarray,
    *,
    retry_used: bool,
    attempt_index: int,
    use_solver_storage: bool,
) -> tuple[np.ndarray, dict[str, float | int | str | bool | None]]:
    if use_solver_storage:
        assert solver.linear_mat is not None
        dense_mat = solver.linear_mat
        mat_arr = dense_mat.getDenseArray()
        mat_arr[:, :] = matrix
        dense_mat.assemble()
    else:
        dense_mat = PETSc.Mat().createDense([solver.num_dofs, solver.num_dofs], comm=PETSc.COMM_SELF)
        dense_mat.setUp()
        dense_mat.getDenseArray()[:, :] = matrix
        dense_mat.assemble()
    success, solution, diagnostics = _solve_with_petsc_ksp(
        solver,
        dense_mat,
        rhs,
        backend="dense",
        factor_solver=None,
        retry_used=retry_used,
        use_solver_storage=use_solver_storage,
        ignore_user_factor_override=True,
        attempt_index=attempt_index,
    )
    if not success:
        raise RuntimeError(
            "Dense QR linear solve failed with "
            f"{diagnostics.get('linear_ksp_reason_name', diagnostics.get('linear_ksp_reason'))}"
        )
    if not use_solver_storage:
        _destroy_petsc_object(dense_mat)
    return solution, diagnostics


def solve_linear_system(
    solver,
    matrix: np.ndarray | PETSc.Mat,
    rhs: np.ndarray,
    *,
    dense_fallback_factory=None,
) -> np.ndarray:
    solver.assemble()
    solver.latest_linear_solve_diagnostics = None

    if not isinstance(matrix, PETSc.Mat):
        backend = getattr(solver, "memo_linear_solver_backend", "dense")
        use_solver_storage = backend not in ("sparse", "iterative")
        solution, diagnostics = _solve_dense_linear_system(
            solver,
            matrix,
            rhs,
            retry_used=False,
            attempt_index=0,
            use_solver_storage=use_solver_storage,
        )
        solver.latest_linear_solve_diagnostics = diagnostics
        return solution

    native_metadata = _native_linear_solve_metadata(solver)
    if getattr(solver, "memo_linear_solver_backend", "dense") == "iterative":
        success, solution, diagnostics = _solve_with_iterative_ksp(solver, matrix, rhs)
        diagnostics = _augment_native_linear_solve_diagnostics(diagnostics, native_metadata)
        solver.latest_linear_solve_diagnostics = diagnostics
        if success:
            if native_metadata is not None:
                solution = _project_native_solution_to_reference(solver, solution, native_metadata)
            return solution
        if dense_fallback_factory is not None:
            dense_matrix = dense_fallback_factory()
            solution, diagnostics = _solve_dense_linear_system(
                solver,
                dense_matrix,
                native_metadata.reference_rhs if native_metadata is not None else rhs,
                retry_used=True,
                attempt_index=1,
                use_solver_storage=False,
            )
            diagnostics = _merge_iterative_failure_into_dense_diagnostics(
                diagnostics,
                solver.latest_linear_solve_diagnostics,
            )
            solver.latest_linear_solve_diagnostics = diagnostics
            return solution
        raise RuntimeError(
            "Iterative linear solve failed; "
            f"reason was {diagnostics.get('linear_ksp_reason_name')}"
        )

    last_diagnostics: dict[str, float | int | str | bool | None] | None = None
    for attempt_index, factor_solver in enumerate(_sparse_factor_candidates(solver)):
        explicit_factor = solver.petsc_options.get("pc_factor_mat_solver_type")
        ignore_user_factor_override = explicit_factor is not None and str(explicit_factor) != factor_solver
        success, solution, diagnostics = _solve_with_petsc_ksp(
            solver,
            matrix,
            rhs,
            backend="sparse",
            factor_solver=factor_solver,
            retry_used=attempt_index > 0,
            use_solver_storage=True,
            ignore_user_factor_override=ignore_user_factor_override,
            attempt_index=attempt_index,
        )
        diagnostics = _augment_native_linear_solve_diagnostics(diagnostics, native_metadata)
        last_diagnostics = diagnostics
        if success:
            solver.latest_linear_solve_diagnostics = diagnostics
            if native_metadata is not None:
                solution = _project_native_solution_to_reference(solver, solution, native_metadata)
            return solution

    if dense_fallback_factory is not None:
        dense_matrix = dense_fallback_factory()
        solution, diagnostics = _solve_dense_linear_system(
            solver,
            dense_matrix,
            native_metadata.reference_rhs if native_metadata is not None else rhs,
            retry_used=True,
            attempt_index=len(_sparse_factor_candidates(solver)),
            use_solver_storage=False,
        )
        diagnostics = _merge_direct_failure_into_dense_diagnostics(
            diagnostics,
            last_diagnostics,
            requested_backend="sparse",
        )
        solver.latest_linear_solve_diagnostics = diagnostics
        return solution

    solver.latest_linear_solve_diagnostics = last_diagnostics
    raise RuntimeError(
        "Sparse linear solve failed for all factor solvers; "
        f"last reason was {last_diagnostics.get('linear_ksp_reason_name') if last_diagnostics else None}"
    )


def reconstruct_w_from_nonlinear_q(solver, nonlinear_q: np.ndarray) -> np.ndarray:
    if solver.bt_pinv is None:
        solver.bt_pinv = np.linalg.pinv(solver.B.T)
    w = solver.bt_pinv @ (-nonlinear_q)
    full = np.zeros(solver.num_w_dofs, dtype=float)
    full[:] = w
    return full


def reconstruct_w(solver, q: np.ndarray) -> np.ndarray:
    return reconstruct_w_from_nonlinear_q(solver, assemble_forced_nonlinear_q_residual(solver, q))


def initialize_linear_solver(solver) -> None:
    if solver.linear_mat is not None and solver.linear_rhs is not None and solver.linear_sol is not None:
        return

    backend = getattr(solver, "memo_linear_solver_backend", "dense")
    if backend in ("sparse", "iterative"):
        _ensure_sparse_linear_structure(solver)
        solver.linear_mat = PETSc.Mat().createAIJ(
            [solver.num_dofs, solver.num_dofs],
            nnz=solver.linear_mat_nnz,
            comm=PETSc.COMM_SELF,
        )
        solver.linear_mat.setUp()
    else:
        solver.linear_mat = PETSc.Mat().createDense([solver.num_dofs, solver.num_dofs], comm=PETSc.COMM_SELF)
        solver.linear_mat.setUp()

    solver.linear_rhs = PETSc.Vec().createSeq(solver.num_dofs, comm=PETSc.COMM_SELF)
    solver.linear_sol = PETSc.Vec().createSeq(solver.num_dofs, comm=PETSc.COMM_SELF)
    solver.linear_ksp = None
