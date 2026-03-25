"""Residual and frozen-linearization assembly for the memo solver."""

from __future__ import annotations

import numpy as np
from petsc4py import PETSc

from flowcell.memo_backend.constitutive import F_g, F_l, lambda_g, lambda_g_prime, lambda_l_and_s, lambda_l_and_s_prime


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
            contribution[np.ix_(valid_rows, valid_cols)],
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
            values = np.asarray(solver.B[local_row, q_cols], dtype=float)
            cols = np.asarray(q_cols, dtype=PETSc.IntType)
            bottom_left_rows.append((global_row, cols, values))
            row_sets[global_row].update(int(col) for col in q_cols)

    top_right_rows: list[tuple[int, np.ndarray, np.ndarray]] = []
    BT = solver.B.T
    for q_row in range(solver.num_q_dofs):
        w_cols = np.flatnonzero(BT[q_row])
        if w_cols.size:
            values = np.asarray(BT[q_row, w_cols], dtype=float)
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
    for local_row, row_values in enumerate(np.asarray(block, dtype=float)):
        cols = np.flatnonzero(row_values)
        if cols.size == 0:
            continue
        target.setValues(
            row_offset + local_row,
            np.asarray(col_offset + cols, dtype=PETSc.IntType),
            np.asarray(row_values[cols], dtype=float),
            addv=PETSc.InsertMode.INSERT_VALUES,
        )


def _insert_fixed_saddle_blocks_sparse(solver, target: PETSc.Mat) -> None:
    assert solver.linear_fixed_bottom_left_rows is not None
    assert solver.linear_fixed_top_right_rows is not None
    for row, cols, values in solver.linear_fixed_bottom_left_rows:
        target.setValues(row, cols, values, addv=PETSc.InsertMode.ADD_VALUES)
    for row, cols, values in solver.linear_fixed_top_right_rows:
        target.setValues(row, cols, values, addv=PETSc.InsertMode.ADD_VALUES)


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

    rhs_q = -assemble_nonlinear_q_vector(solver, q)
    rhs_w = solver.ell - solver.B @ q

    solver.linear_mat.zeroEntries()
    _assemble_linearized_q_matrix_sparse_into(solver, q, params, solver.linear_mat)
    _insert_fixed_saddle_blocks_sparse(solver, solver.linear_mat)
    solver.linear_mat.assemble()

    rhs = np.concatenate([rhs_q, rhs_w])
    return solver.linear_mat, rhs


def assemble_saddle_system(solver, q: np.ndarray, params) -> tuple[np.ndarray | PETSc.Mat, np.ndarray]:
    if getattr(solver, "memo_linear_solver_backend", "dense") == "sparse":
        return _assemble_saddle_system_sparse(solver, q, params)

    Aqq = assemble_linearized_q_matrix(solver, q, params)
    rhs_q = -assemble_nonlinear_q_vector(solver, q)
    rhs_w = solver.ell - solver.B @ q
    saddle = np.zeros((solver.num_dofs, solver.num_dofs), dtype=float)
    saddle[: solver.num_q_dofs, : solver.num_q_dofs] = Aqq
    saddle[: solver.num_q_dofs, solver.num_q_dofs :] = solver.B.T
    saddle[solver.num_q_dofs :, : solver.num_q_dofs] = solver.B
    rhs = np.concatenate([rhs_q, rhs_w])
    return saddle, rhs


def solve_linear_system(solver, matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    solver.assemble()
    assert solver.linear_mat is not None
    assert solver.linear_rhs is not None
    assert solver.linear_sol is not None
    assert solver.linear_ksp is not None
    if isinstance(matrix, PETSc.Mat):
        if matrix is not solver.linear_mat:
            solver.linear_ksp.setOperators(matrix)
        rhs_arr = solver.linear_rhs.getArray(readonly=False)
        rhs_arr[:] = rhs
        solver.linear_ksp.solve(solver.linear_rhs, solver.linear_sol)
        return solver.linear_sol.getArray(readonly=True).copy()
    mat_arr = solver.linear_mat.getDenseArray()
    mat_arr[:, :] = matrix
    solver.linear_mat.assemble()
    rhs_arr = solver.linear_rhs.getArray(readonly=False)
    rhs_arr[:] = rhs
    solver.linear_ksp.solve(solver.linear_rhs, solver.linear_sol)
    return solver.linear_sol.getArray(readonly=True).copy()


def reconstruct_w_from_nonlinear_q(solver, nonlinear_q: np.ndarray) -> np.ndarray:
    if solver.bt_pinv is None:
        solver.bt_pinv = np.linalg.pinv(solver.B.T)
    w = solver.bt_pinv @ (-nonlinear_q)
    full = np.zeros(solver.num_w_dofs, dtype=float)
    full[:] = w
    return full


def reconstruct_w(solver, q: np.ndarray) -> np.ndarray:
    return reconstruct_w_from_nonlinear_q(solver, assemble_nonlinear_q_vector(solver, q))


def initialize_linear_solver(solver) -> None:
    if solver.linear_ksp is not None:
        return

    if getattr(solver, "memo_linear_solver_backend", "dense") == "sparse":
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
    solver.linear_ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    solver.linear_ksp.setOperators(solver.linear_mat)
    solver.linear_ksp.setOptionsPrefix(solver.options_prefix)
    if getattr(solver, "memo_linear_solver_backend", "dense") == "sparse":
        defaults = {"ksp_type": "preonly", "pc_type": "lu"}
        if getattr(solver, "memo_factor_solver_type", None) is not None:
            defaults["pc_factor_mat_solver_type"] = solver.memo_factor_solver_type
    else:
        defaults = {"ksp_type": "preonly", "pc_type": "qr"}
    opts = PETSc.Options()
    opts.prefixPush(solver.options_prefix)
    for key, value in {**defaults, **solver.petsc_options}.items():
        opts[key] = value
    opts.prefixPop()
    solver.linear_ksp.setFromOptions()
