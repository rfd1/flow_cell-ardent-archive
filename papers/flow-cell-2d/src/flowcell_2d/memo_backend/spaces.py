"""Mesh-dependent layout and constant-operator assembly."""

from __future__ import annotations

import numpy as np

from flowcell_2d.memo_backend.model import CellData, QLayout, WLayout


def _safe_qr_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _safe_qr_solve_many(A: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(A, rhs, rcond=None)[0]


def _offset_masked_dofs(dofs: np.ndarray, offset: int) -> np.ndarray:
    """Shift global dofs without turning masked `-1` entries into live indices."""

    shifted = np.asarray(dofs, dtype=np.int32).copy()
    if offset == 0:
        return shifted
    valid = shifted >= 0
    shifted[valid] += int(offset)
    return shifted


def build_space_layouts(solver) -> None:
    r"""Create the global coefficient layout for
    :math:`q_h=(P_h,S_h,V_{G,h},V_{S,h},T_h)` and
    :math:`w_h=(U_{G,h},U_{L,h})`.
    """

    num_cells = len(solver.mesh.cells)
    n_P = num_cells * solver.scalar_dim
    n_S = n_P
    solver.scalar_cell_dofs = np.arange(n_P, dtype=np.int32).reshape(num_cells, solver.scalar_dim)
    solver.s_cell_dofs = solver.scalar_cell_dofs.copy()
    n_VS = num_cells * solver.vector_dim
    solver.vector_cell_dofs = np.arange(n_VS, dtype=np.int32).reshape(num_cells, solver.vector_dim)

    solver.num_q_dofs_partial = 2 * n_P + n_VS
    solver.num_w_dofs_partial = 0
    solver.q_layout = QLayout(
        P=slice(0, n_P),
        S=slice(n_P, 2 * n_P),
        V_G=slice(0, 0),
        V_S=slice(2 * n_P, 2 * n_P + n_VS),
        T=slice(0, 0),
    )
    solver.w_layout = WLayout(U_G=slice(0, 0), U_L=slice(0, 0))


def build_rt_global_maps(solver) -> None:
    r"""Construct the three RT numberings used by the memo solver."""

    num_edges = len(solver.mesh.edges)
    solver.rt_cell_transforms = []
    solver.rt_full_dofs = np.empty((len(solver.mesh.cells), solver.rt_dim), dtype=np.int32)
    solver.rt_wall_dofs = np.full((len(solver.mesh.cells), solver.rt_dim), -1, dtype=np.int32)
    solver.rt_outletzero_dofs = np.full((len(solver.mesh.cells), solver.rt_dim), -1, dtype=np.int32)

    edge_offsets_full = {edge: edge * solver.rt_edge_dofs for edge in range(num_edges)}
    next_full = num_edges * solver.rt_edge_dofs

    nonwall_edges = [
        edge for edge, label in enumerate(solver.mesh.edge_boundary_labels) if label not in {"left", "right"}
    ]
    edge_offsets_wall = {
        edge: offset * solver.rt_edge_dofs for offset, edge in enumerate(nonwall_edges)
    }
    next_wall = len(nonwall_edges) * solver.rt_edge_dofs

    outletzero_edges = [
        edge
        for edge, label in enumerate(solver.mesh.edge_boundary_labels)
        if label not in {"left", "right", "outlet"}
    ]
    edge_offsets_outletzero = {
        edge: offset * solver.rt_edge_dofs for offset, edge in enumerate(outletzero_edges)
    }
    next_outletzero = len(outletzero_edges) * solver.rt_edge_dofs

    for cell, edges in enumerate(solver.mesh.cell_edges):
        transform = np.eye(solver.rt_dim, dtype=float)
        if solver.rt_edge_transform is not None:
            for local_edge, sign in enumerate(solver.mesh.cell_edge_signs[cell]):
                if sign > 0:
                    continue
                edge_dofs = solver.rt_element.entity_dofs[1][local_edge]
                transform[np.ix_(edge_dofs, edge_dofs)] = solver.rt_edge_transform
        solver.rt_cell_transforms.append(transform)

        for local_edge, global_edge in enumerate(edges):
            edge_dofs = solver.rt_element.entity_dofs[1][local_edge]
            full_offset = edge_offsets_full[int(global_edge)]
            solver.rt_full_dofs[cell, edge_dofs] = full_offset + np.arange(solver.rt_edge_dofs, dtype=np.int32)

            wall_offset = edge_offsets_wall.get(int(global_edge))
            if wall_offset is not None:
                solver.rt_wall_dofs[cell, edge_dofs] = wall_offset + np.arange(solver.rt_edge_dofs, dtype=np.int32)

            outletzero_offset = edge_offsets_outletzero.get(int(global_edge))
            if outletzero_offset is not None:
                solver.rt_outletzero_dofs[cell, edge_dofs] = outletzero_offset + np.arange(
                    solver.rt_edge_dofs, dtype=np.int32
                )

        if solver.rt_interior_dofs:
            interior = np.asarray(solver.rt_element.entity_dofs[2][0], dtype=np.int32)
            full_offset = next_full
            wall_offset = next_wall
            outletzero_offset = next_outletzero
            solver.rt_full_dofs[cell, interior] = full_offset + np.arange(solver.rt_interior_dofs, dtype=np.int32)
            solver.rt_wall_dofs[cell, interior] = wall_offset + np.arange(solver.rt_interior_dofs, dtype=np.int32)
            solver.rt_outletzero_dofs[cell, interior] = outletzero_offset + np.arange(
                solver.rt_interior_dofs, dtype=np.int32
            )
            next_full += solver.rt_interior_dofs
            next_wall += solver.rt_interior_dofs
            next_outletzero += solver.rt_interior_dofs

    n_P = solver.q_layout.P.stop
    n_S = solver.q_layout.S.stop
    n_VG = next_full
    n_VS = solver.q_layout.V_S.stop - solver.q_layout.V_S.start
    solver.q_layout = QLayout(
        P=solver.q_layout.P,
        S=solver.q_layout.S,
        V_G=slice(n_S, n_S + n_VG),
        V_S=slice(n_S + n_VG, n_S + n_VG + n_VS),
        T=slice(0, 0),
    )
    solver.w_layout = WLayout(
        U_G=slice(0, next_wall),
        U_L=slice(next_wall, 2 * next_wall),
    )
    solver.num_rt_full_dofs = next_full
    solver.num_rt_wall_dofs = next_wall
    solver.num_rt_outletzero_dofs = next_outletzero


def build_trace_layout(solver) -> None:
    r"""Append the outlet trace block :math:`T_h \in M_d(\Gamma_\mathrm{out})`."""

    solver.outlet_edge_to_trace_index = {int(edge): i for i, edge in enumerate(solver.mesh.outlet_edges)}
    solver.outlet_edge_to_trace_offset = {
        int(edge): i * solver.trace_dim for i, edge in enumerate(solver.mesh.outlet_edges)
    }
    n_T = len(solver.mesh.outlet_edges) * solver.trace_dim
    start = solver.q_layout.V_S.stop
    solver.q_layout = QLayout(
        P=solver.q_layout.P,
        S=solver.q_layout.S,
        V_G=solver.q_layout.V_G,
        V_S=solver.q_layout.V_S,
        T=slice(start, start + n_T),
    )
    solver.num_q_dofs = solver.q_layout.T.stop
    solver.num_w_dofs = solver.w_layout.U_L.stop
    solver.num_dofs = solver.num_q_dofs + solver.num_w_dofs
    solver.trace_edge_dofs = np.arange(n_T, dtype=np.int32).reshape(len(solver.mesh.outlet_edges), solver.trace_dim)
    solver.space_dimensions = {
        "P": solver.q_layout.P.stop - solver.q_layout.P.start,
        "S": solver.q_layout.S.stop - solver.q_layout.S.start,
        "V_G": solver.q_layout.V_G.stop - solver.q_layout.V_G.start,
        "V_S": solver.q_layout.V_S.stop - solver.q_layout.V_S.start,
        "T": solver.q_layout.T.stop - solver.q_layout.T.start,
        "U_G": solver.w_layout.U_G.stop - solver.w_layout.U_G.start,
        "U_L": solver.w_layout.U_L.stop - solver.w_layout.U_L.start,
    }


def trace_local_dofs(solver, global_edge: int) -> np.ndarray:
    return solver.trace_edge_dofs[solver.outlet_edge_to_trace_index[int(global_edge)]]


def precompute_cell_data(solver) -> None:
    r"""Precompute geometry and reference-to-physical pullbacks."""

    rt_edge_tabs = {
        edge: solver.rt_element.tabulate(0, points)[0]
        for edge, points in solver.local_edge_reference_points.items()
    }
    num_cells = len(solver.mesh.cells)
    num_edges = len(solver.mesh.edges)
    num_vertices = len(solver.mesh.coordinates)
    solver._cell_origins = np.empty((num_cells, 2), dtype=float)
    solver._cell_invJ = np.empty((num_cells, 2, 2), dtype=float)
    solver._cell_rt_pullbacks = np.empty((num_cells, 2, 2), dtype=float)
    edge_to_cells: list[list[int]] = [[] for _ in range(num_edges)]
    vertex_to_cells: list[set[int]] = [set() for _ in range(num_vertices)]
    solver.cell_data = []
    for cell, vertices_idx in enumerate(solver.mesh.cells):
        vertices = solver.mesh.coordinates[vertices_idx]
        J = np.column_stack([vertices[1] - vertices[0], vertices[2] - vertices[0]])
        detJ = float(np.linalg.det(J))
        invJ = np.linalg.inv(J)
        invJT = invJ.T
        rt_pullback = J / detJ
        area = 0.5 * abs(detJ)
        scalar_gradients = np.einsum("ab,qib->qia", invJT, solver.scalar_grads_ref)
        rt_values = np.einsum("ab,qib->qia", rt_pullback, solver.rt_values_ref)
        rt_divergence = solver.rt_div_ref / detJ
        volume_weights = abs(detJ) * solver.volume_weights_ref

        solver._cell_origins[cell] = vertices[0]
        solver._cell_invJ[cell] = invJ
        solver._cell_rt_pullbacks[cell] = rt_pullback
        for global_edge in solver.mesh.cell_edges[cell]:
            edge_to_cells[int(global_edge)].append(cell)
        for vertex in vertices_idx:
            vertex_to_cells[int(vertex)].add(cell)

        outlet_rt_traces: dict[int, np.ndarray] = {}
        inlet_rt_traces: dict[int, np.ndarray] = {}
        outlet_trace_basis: dict[int, np.ndarray] = {}
        trace_weights: dict[int, np.ndarray] = {}
        for local_edge, global_edge in enumerate(solver.mesh.cell_edges[cell]):
            a_local, b_local = solver.local_edge_vertices[local_edge]
            p0 = vertices[a_local]
            p1 = vertices[b_local]
            edge_length = float(np.linalg.norm(p1 - p0))
            if edge_length <= 0.0:
                continue

            rt_values_edge = np.einsum("ab,qib->qia", rt_pullback, rt_edge_tabs[local_edge])
            label = solver.mesh.edge_boundary_labels[int(global_edge)]
            if label == "outlet":
                traces = rt_values_edge[:, :, 1]
                outlet_rt_traces[int(global_edge)] = traces
                t_global = solver.trace_points[:, 0]
                if solver.mesh.cell_edge_signs[cell, local_edge] < 0:
                    t_global = 1.0 - t_global
                outlet_trace_basis[int(global_edge)] = solver.trace_element.tabulate(
                    0, t_global.reshape(-1, 1)
                )[0, :, :, 0]
                trace_weights[int(global_edge)] = edge_length * solver.trace_weights_ref
            elif label == "inlet":
                inlet_rt_traces[int(global_edge)] = -rt_values_edge[:, :, 1]
                trace_weights[int(global_edge)] = edge_length * solver.trace_weights_ref

        solver.cell_data.append(
            CellData(
                vertices=vertices,
                detJ=detJ,
                area=area,
                invJT=invJT,
                rt_transform=solver.rt_cell_transforms[cell],
                scalar_values=solver.scalar_values_ref.copy(),
                scalar_gradients=scalar_gradients,
                rt_values=rt_values,
                rt_divergence=rt_divergence,
                volume_weights=volume_weights,
                outlet_rt_traces=outlet_rt_traces,
                inlet_rt_traces=inlet_rt_traces,
                outlet_trace_basis=outlet_trace_basis,
                trace_weights=trace_weights,
            )
        )
    solver._edge_to_cells = tuple(np.asarray(cells, dtype=np.int32) for cells in edge_to_cells)
    solver._vertex_to_cells = tuple(np.asarray(sorted(cells), dtype=np.int32) for cells in vertex_to_cells)


def assemble_constant_operators(solver) -> None:
    r"""Assemble the constant mixed operator :math:`b` and mass matrices."""

    solver.B = np.zeros((solver.num_w_dofs, solver.num_q_dofs), dtype=float)
    solver.ell = np.zeros(solver.num_w_dofs, dtype=float)
    solver.M_q = np.zeros((solver.num_q_dofs, solver.num_q_dofs), dtype=float)
    solver.M_w = np.zeros((solver.num_w_dofs, solver.num_w_dofs), dtype=float)
    solver.D_g = np.zeros((solver.space_dimensions["P"], solver.space_dimensions["U_G"]), dtype=float)
    solver.D_l = np.zeros((solver.space_dimensions["S"], solver.space_dimensions["U_L"]), dtype=float)
    solver.D_l_zero = np.zeros((solver.space_dimensions["S"], solver.num_rt_outletzero_dofs), dtype=float)
    solver.N_l = np.zeros((solver.space_dimensions["T"], solver.space_dimensions["U_L"]), dtype=float)
    solver.bottom_flux_vector = np.zeros(solver.space_dimensions["U_L"], dtype=float)
    solver.outlet_flux_vector = np.zeros(solver.space_dimensions["U_G"], dtype=float)
    solver.outlet_flux_vector_l = np.zeros(solver.space_dimensions["U_L"], dtype=float)
    solver.outlet_trace_integral = np.zeros(solver.space_dimensions["T"], dtype=float)
    solver.M_rt_wall = np.zeros((solver.space_dimensions["U_G"], solver.space_dimensions["U_G"]), dtype=float)
    solver.M_rt_outletzero = np.zeros((solver.num_rt_outletzero_dofs, solver.num_rt_outletzero_dofs), dtype=float)
    solver.M_vg_outlet_trace = np.zeros((solver.space_dimensions["V_G"], solver.space_dimensions["V_G"]), dtype=float)

    for cell, data in enumerate(solver.cell_data):
        P_dofs = solver.q_layout.P.start + solver.scalar_cell_dofs[cell]
        S_dofs = solver.q_layout.S.start + solver.s_cell_dofs[cell]
        V_G_dofs = solver.q_layout.V_G.start + solver.rt_full_dofs[cell]
        V_S_dofs = solver.q_layout.V_S.start + solver.vector_cell_dofs[cell]
        U_G_dofs = _offset_masked_dofs(solver.rt_wall_dofs[cell], solver.w_layout.U_G.start)
        U_L_dofs = _offset_masked_dofs(solver.rt_wall_dofs[cell], solver.w_layout.U_L.start)

        scalar_mass = np.zeros((solver.scalar_dim, solver.scalar_dim), dtype=float)
        vector_mass = np.zeros((solver.vector_dim, solver.vector_dim), dtype=float)
        rt_mass = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
        p_div = np.zeros((solver.rt_dim, solver.scalar_dim), dtype=float)
        s_div = np.zeros((solver.rt_dim, solver.scalar_dim), dtype=float)
        vs_rt = np.zeros((solver.rt_dim, solver.vector_dim), dtype=float)

        for q_idx, weight in enumerate(data.volume_weights):
            phi = data.scalar_values[q_idx]
            rt_val = data.rt_values[q_idx]
            div_rt = data.rt_divergence[q_idx]
            scalar_mass += weight * np.outer(phi, phi)
            for i in range(solver.scalar_dim):
                for j in range(solver.scalar_dim):
                    vector_mass[i, j] += weight * phi[i] * phi[j]
                    vector_mass[solver.scalar_dim + i, solver.scalar_dim + j] += weight * phi[i] * phi[j]
            rt_mass += weight * (rt_val @ rt_val.T)
            p_div += weight * np.outer(div_rt, phi)
            s_div += weight * np.outer(div_rt, phi)
            vs_rt[:, : solver.scalar_dim] -= weight * rt_val[:, 0:1] @ phi.reshape(1, -1)
            vs_rt[:, solver.scalar_dim :] -= weight * rt_val[:, 1:2] @ phi.reshape(1, -1)

        solver.scatter_matrix(solver.M_q, P_dofs, P_dofs, scalar_mass)
        solver.scatter_matrix(solver.M_q, S_dofs, S_dofs, scalar_mass)
        solver.scatter_matrix(
            solver.M_q,
            V_G_dofs,
            V_G_dofs,
            rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(solver.M_q, V_S_dofs, V_S_dofs, vector_mass)

        solver.scatter_matrix(
            solver.B,
            U_G_dofs,
            P_dofs,
            p_div,
            row_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.B,
            U_G_dofs,
            V_G_dofs,
            -rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.B,
            U_L_dofs,
            S_dofs,
            s_div,
            row_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.B,
            U_L_dofs,
            V_S_dofs,
            vs_rt,
            row_transform=data.rt_transform,
        )

        solver.scatter_matrix(
            solver.M_w,
            U_G_dofs,
            U_G_dofs,
            rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.M_w,
            U_L_dofs,
            U_L_dofs,
            rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.M_rt_wall,
            solver.rt_wall_dofs[cell],
            solver.rt_wall_dofs[cell],
            rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.M_rt_outletzero,
            solver.rt_outletzero_dofs[cell],
            solver.rt_outletzero_dofs[cell],
            rt_mass,
            row_transform=data.rt_transform,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.D_g,
            solver.scalar_cell_dofs[cell],
            solver.rt_wall_dofs[cell],
            p_div.T,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.D_l,
            solver.s_cell_dofs[cell],
            solver.rt_wall_dofs[cell],
            s_div.T,
            col_transform=data.rt_transform,
        )
        solver.scatter_matrix(
            solver.D_l_zero,
            solver.s_cell_dofs[cell],
            solver.rt_outletzero_dofs[cell],
            s_div.T,
            col_transform=data.rt_transform,
        )

        for local_edge, global_edge in enumerate(solver.mesh.cell_edges[cell]):
            label = solver.mesh.edge_boundary_labels[int(global_edge)]
            if label == "outlet":
                rt_trace = data.outlet_rt_traces[int(global_edge)]
                trace_basis = data.outlet_trace_basis[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                trace_dofs = solver.trace_local_dofs(int(global_edge))
                outlet_dofs = solver.q_layout.T.start + trace_dofs
                t_ul = np.zeros((solver.rt_dim, solver.trace_dim), dtype=float)
                trace_mass = np.zeros((solver.trace_dim, solver.trace_dim), dtype=float)
                vg_trace_mass = np.zeros((solver.rt_dim, solver.rt_dim), dtype=float)
                outlet_flux = np.zeros(solver.rt_dim, dtype=float)
                trace_integral = np.zeros(solver.trace_dim, dtype=float)
                for q_idx, weight in enumerate(weights):
                    psi = trace_basis[q_idx]
                    rt_n = rt_trace[q_idx]
                    t_ul -= weight * np.outer(rt_n, psi)
                    trace_mass += weight * np.outer(psi, psi)
                    vg_trace_mass += weight * np.outer(rt_n, rt_n)
                    outlet_flux += weight * rt_n
                    trace_integral += weight * psi
                solver.scatter_matrix(
                    solver.B,
                    U_L_dofs,
                    outlet_dofs,
                    t_ul,
                    row_transform=data.rt_transform,
                )
                solver.scatter_matrix(solver.M_q, outlet_dofs, outlet_dofs, trace_mass)
                solver.scatter_matrix(
                    solver.N_l,
                    trace_dofs,
                    solver.rt_wall_dofs[cell],
                    -t_ul.T,
                    col_transform=data.rt_transform,
                )
                solver.scatter_matrix(
                    solver.M_vg_outlet_trace,
                    solver.rt_full_dofs[cell],
                    solver.rt_full_dofs[cell],
                    vg_trace_mass,
                    row_transform=data.rt_transform,
                    col_transform=data.rt_transform,
                )
                solver.scatter_vector(
                    solver.outlet_flux_vector,
                    solver.rt_wall_dofs[cell],
                    outlet_flux,
                    transform=data.rt_transform,
                )
                solver.scatter_vector(
                    solver.outlet_flux_vector_l,
                    solver.rt_wall_dofs[cell],
                    outlet_flux,
                    transform=data.rt_transform,
                )
                solver.scatter_vector(
                    solver.outlet_trace_integral,
                    trace_dofs,
                    trace_integral,
                )
            elif label == "inlet":
                rt_trace = data.inlet_rt_traces[int(global_edge)]
                weights = data.trace_weights[int(global_edge)]
                gas_bc = np.zeros(solver.rt_dim, dtype=float)
                liquid_bc = np.zeros(solver.rt_dim, dtype=float)
                inlet_flux = np.zeros(solver.rt_dim, dtype=float)
                for q_idx, weight in enumerate(weights):
                    rt_n = rt_trace[q_idx]
                    gas_bc += weight * solver.P_in * rt_n
                    liquid_bc += weight * (1.0 - solver.delta_s) * rt_n
                    inlet_flux += weight * rt_n
                solver.scatter_vector(solver.ell, U_G_dofs, gas_bc, transform=data.rt_transform)
                solver.scatter_vector(solver.ell, U_L_dofs, liquid_bc, transform=data.rt_transform)
                solver.scatter_vector(
                    solver.bottom_flux_vector,
                    solver.rt_wall_dofs[cell],
                    inlet_flux,
                    transform=data.rt_transform,
                )
    solver.bt_pinv = np.linalg.pinv(solver.B.T)
    solver.M_q_gamma = solver.M_q.copy()
    solver.M_q_gamma[solver.q_layout.V_G, solver.q_layout.V_G] += solver.M_vg_outlet_trace


def _estimate_discrete_constants_reference_values(solver) -> tuple[float, float, float, float]:
    rhs_mass_P = solver.M_q[solver.q_layout.P, solver.q_layout.P]
    rhs_mass_S = solver.M_q[solver.q_layout.S, solver.q_layout.S]
    mass_T = solver.M_q[solver.q_layout.T, solver.q_layout.T]
    S_g = solver.D_g @ np.linalg.solve(solver.M_rt_wall, solver.D_g.T)
    S_l = solver.D_l_zero @ np.linalg.solve(solver.M_rt_outletzero, solver.D_l_zero.T)
    c_g_sq = np.real(np.linalg.eigvals(rhs_mass_P @ np.linalg.inv(S_g))).max()
    c_l_sq = np.real(np.linalg.eigvals(rhs_mass_S @ np.linalg.inv(S_l))).max()

    rows = solver.D_l.shape[0] + solver.N_l.shape[0]
    KKT = np.zeros((solver.num_rt_wall_dofs + rows, solver.num_rt_wall_dofs + rows), dtype=float)
    constraints = np.vstack([solver.D_l, solver.N_l])
    KKT[: solver.num_rt_wall_dofs, : solver.num_rt_wall_dofs] = solver.M_rt_wall
    KKT[: solver.num_rt_wall_dofs, solver.num_rt_wall_dofs :] = constraints.T
    KKT[solver.num_rt_wall_dofs :, : solver.num_rt_wall_dofs] = constraints
    operator = np.zeros((solver.space_dimensions["T"], solver.space_dimensions["T"]), dtype=float)
    for i in range(solver.space_dimensions["T"]):
        rhs = np.zeros(solver.num_rt_wall_dofs + rows, dtype=float)
        rhs[solver.num_rt_wall_dofs + solver.D_l.shape[0] :] = mass_T[:, i]
        sol = _safe_qr_solve(KKT, rhs)
        u = sol[: solver.num_rt_wall_dofs]
        for j in range(solver.space_dimensions["T"]):
            rhs_j = np.zeros(solver.num_rt_wall_dofs + rows, dtype=float)
            rhs_j[solver.num_rt_wall_dofs + solver.D_l.shape[0] :] = mass_T[:, j]
            sol_j = _safe_qr_solve(KKT, rhs_j)
            operator[j, i] = sol_j[: solver.num_rt_wall_dofs] @ solver.M_rt_wall @ u
    c_gamma_sq = np.real(np.linalg.eigvals(np.linalg.solve(mass_T, operator))).max()
    C_Gdiv = float(np.sqrt(max(c_g_sq, 0.0)))
    C_Ldiv = float(np.sqrt(max(c_l_sq, 0.0)))
    C_LGamma = float(np.sqrt(max(c_gamma_sq, 0.0)))
    C_Z0 = float(
        max(
            1.0 + C_Gdiv * C_Gdiv,
            1.0 + C_Ldiv * C_Ldiv + C_LGamma * C_LGamma,
        )
    )
    return C_Gdiv, C_Ldiv, C_LGamma, C_Z0


def _estimate_discrete_constants_batched_values(solver) -> tuple[float, float, float, float]:
    rhs_mass_P = solver.M_q[solver.q_layout.P, solver.q_layout.P]
    rhs_mass_S = solver.M_q[solver.q_layout.S, solver.q_layout.S]
    mass_T = solver.M_q[solver.q_layout.T, solver.q_layout.T]
    S_g = solver.D_g @ np.linalg.solve(solver.M_rt_wall, solver.D_g.T)
    S_l = solver.D_l_zero @ np.linalg.solve(solver.M_rt_outletzero, solver.D_l_zero.T)
    c_g_sq = np.real(np.linalg.eigvals(rhs_mass_P @ np.linalg.inv(S_g))).max()
    c_l_sq = np.real(np.linalg.eigvals(rhs_mass_S @ np.linalg.inv(S_l))).max()

    rows = solver.D_l.shape[0] + solver.N_l.shape[0]
    kkt_dim = solver.num_rt_wall_dofs + rows
    KKT = np.zeros((kkt_dim, kkt_dim), dtype=float)
    constraints = np.vstack([solver.D_l, solver.N_l])
    KKT[: solver.num_rt_wall_dofs, : solver.num_rt_wall_dofs] = solver.M_rt_wall
    KKT[: solver.num_rt_wall_dofs, solver.num_rt_wall_dofs :] = constraints.T
    KKT[solver.num_rt_wall_dofs :, : solver.num_rt_wall_dofs] = constraints

    rhs = np.zeros((kkt_dim, solver.space_dimensions["T"]), dtype=float)
    rhs[solver.num_rt_wall_dofs + solver.D_l.shape[0] :, :] = mass_T
    solutions = _safe_qr_solve_many(KKT, rhs)
    velocity_block = solutions[: solver.num_rt_wall_dofs, :]
    operator = velocity_block.T @ solver.M_rt_wall @ velocity_block
    c_gamma_sq = np.real(np.linalg.eigvals(np.linalg.solve(mass_T, operator))).max()

    C_Gdiv = float(np.sqrt(max(c_g_sq, 0.0)))
    C_Ldiv = float(np.sqrt(max(c_l_sq, 0.0)))
    C_LGamma = float(np.sqrt(max(c_gamma_sq, 0.0)))
    C_Z0 = float(
        max(
            1.0 + C_Gdiv * C_Gdiv,
            1.0 + C_Ldiv * C_Ldiv + C_LGamma * C_LGamma,
        )
    )
    return C_Gdiv, C_Ldiv, C_LGamma, C_Z0


def estimate_discrete_constants(solver) -> None:
    solver.C_Gdiv, solver.C_Ldiv, solver.C_LGamma, solver.C_Z0 = _estimate_discrete_constants_batched_values(solver)
