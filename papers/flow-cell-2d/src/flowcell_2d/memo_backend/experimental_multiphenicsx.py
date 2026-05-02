"""Experimental DOLFINx/multiphenicsx manufactured backend spike.

This module intentionally targets only the frozen manufactured linear solve.
It keeps the active memo runtime unchanged and packages results back into the
reference memo ordering so they can be compared directly with the hand-built
backend.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import basix.ufl
import multiphenicsx.fem
import numpy as np
import scipy.sparse as sp
import ufl
from mpi4py import MPI
from petsc4py import PETSc

from dolfinx import fem, mesh

from flowcell_2d.memo_backend.assembly import scatter_vector
from flowcell_2d.memo_backend.manufactured import (
    ManufacturedConvergenceStudy,
    ManufacturedLevelResult,
    _assemble_manufactured_q_rhs,
    _background_q,
    _build_convergence_study,
    _compute_errors,
    _frozen_exact_solution,
    _high_order_volume_quadrature,
    _make_solver,
    _resolve_frozen_iteration_parameters,
)
from flowcell_2d.memo_backend.model import IterationParameters
from flowcell_2d.memo_backend.runtime import available_sparse_factor_solvers
from flowcell_2d.memo_backend.solve import state_from_q_vector
from flowcell_2d.performance import measure_call


_FLOAT64 = np.float64
_SUPPORTED_DIRECT_LINEAR_BACKENDS = {"dense", "sparse"}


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


@dataclass(frozen=True)
class _FrozenBulkVariationalProblem:
    mixed_space: fem.FunctionSpace
    state: fem.Function
    source_form: object
    residual_form: object
    jacobian_form: object
    exact: object


@dataclass(frozen=True)
class _TraceSubmeshData:
    submesh: mesh.Mesh
    space: fem.FunctionSpace
    layout: _RestrictedBlockLayout
    entity_map: mesh.EntityMap
    outlet_measure: object
    reference_edge_to_subcell: np.ndarray
    reference_edge_flip: np.ndarray


@dataclass(frozen=True)
class _D0ReferenceAlignment:
    reference_to_dolfinx_cells: np.ndarray
    reference_to_dolfinx_trace_subcells: np.ndarray
    reference_to_dolfinx_rt_dofs: np.ndarray
    reference_to_dolfinx_rt_signs: np.ndarray
    reference_wall_to_dolfinx_reduced_dofs: np.ndarray
    reference_wall_to_dolfinx_signs: np.ndarray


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


def _segment_key(endpoints: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    pts = np.asarray(endpoints, dtype=_FLOAT64)[:, :2]
    first = tuple(np.round(pts[0], decimals=12))
    second = tuple(np.round(pts[1], decimals=12))
    return tuple(sorted((first, second)))


def _cell_key(vertices: np.ndarray) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    pts = np.asarray(vertices, dtype=_FLOAT64)[:, :2]
    return tuple(sorted(tuple(np.round(point, decimals=12)) for point in pts))


def _reference_to_dolfinx_cell_map(reference_solver, msh: mesh.Mesh) -> np.ndarray:
    msh.topology.create_connectivity(msh.topology.dim, 0)
    connectivity = msh.topology.connectivity(msh.topology.dim, 0)
    num_cells = int(msh.topology.index_map(msh.topology.dim).size_local)

    cell_lookup: dict[tuple[tuple[float, float], tuple[float, float], tuple[float, float]], int] = {}
    for cell in range(num_cells):
        cell_vertices = connectivity.links(cell)
        vertices = np.asarray(msh.geometry.x[cell_vertices, :2], dtype=_FLOAT64)
        cell_lookup[_cell_key(vertices)] = cell

    reference_to_dolfinx = np.full(len(reference_solver.mesh.cells), -1, dtype=np.int32)
    for cell, vertices_idx in enumerate(reference_solver.mesh.cells):
        vertices = np.asarray(reference_solver.mesh.coordinates[vertices_idx], dtype=_FLOAT64)
        key = _cell_key(vertices)
        if key not in cell_lookup:
            raise RuntimeError(f"Could not match reference cell {cell} to a DOLFINx cell.")
        reference_to_dolfinx[cell] = int(cell_lookup[key])
    return reference_to_dolfinx


def _build_trace_submesh(
    reference_solver,
    msh: mesh.Mesh,
    t_offset: int,
) -> _TraceSubmeshData:
    msh.topology.create_connectivity(1, 0)
    _, _, outlet_facets = _boundary_facets(msh)
    submesh, entity_map, _, _ = mesh.create_submesh(msh, 1, outlet_facets)
    trace_space = fem.functionspace(submesh, ("DG", int(reference_solver.d)))
    restriction, kept_dofs = _all_dof_restriction(trace_space)
    layout = _RestrictedBlockLayout(
        name="T",
        space=trace_space,
        restriction=restriction,
        kept_dofs=np.asarray(kept_dofs, dtype=np.int32),
        offset=t_offset,
    )

    facet_entities = np.sort(np.asarray(outlet_facets, dtype=np.int32))
    facet_values = np.ones(facet_entities.size, dtype=np.int32)
    outlet_tags = mesh.meshtags(msh, 1, facet_entities, facet_values)
    outlet_measure = ufl.Measure("ds", domain=msh, subdomain_data=outlet_tags)(1)

    submesh_dofmap = np.asarray(submesh.geometry.dofmap, dtype=np.int32)
    submesh_coords = np.asarray(submesh.geometry.x, dtype=_FLOAT64)
    segment_to_subcell: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    subcell_endpoints: dict[int, np.ndarray] = {}
    for subcell in range(submesh_dofmap.shape[0]):
        endpoints = submesh_coords[submesh_dofmap[subcell], :2]
        segment_to_subcell[_segment_key(endpoints)] = subcell
        subcell_endpoints[subcell] = endpoints

    reference_edge_to_subcell = np.full(len(reference_solver.mesh.outlet_edges), -1, dtype=np.int32)
    reference_edge_flip = np.zeros(len(reference_solver.mesh.outlet_edges), dtype=bool)
    for edge_index, edge in enumerate(reference_solver.mesh.outlet_edges):
        edge_endpoints = np.asarray(reference_solver.mesh.coordinates[reference_solver.mesh.edges[edge]], dtype=_FLOAT64)
        key = _segment_key(edge_endpoints)
        if key not in segment_to_subcell:
            raise RuntimeError(f"Could not match outlet edge {int(edge)} to outlet submesh cell.")
        subcell = int(segment_to_subcell[key])
        sub_endpoints = subcell_endpoints[subcell]
        same_orientation = np.allclose(sub_endpoints[0], edge_endpoints[0]) and np.allclose(
            sub_endpoints[1], edge_endpoints[1]
        )
        reversed_orientation = np.allclose(sub_endpoints[0], edge_endpoints[1]) and np.allclose(
            sub_endpoints[1], edge_endpoints[0]
        )
        if not same_orientation and not reversed_orientation:
            raise RuntimeError(f"Outlet submesh cell {subcell} does not align with reference edge {int(edge)}.")
        reference_edge_to_subcell[edge_index] = subcell
        reference_edge_flip[edge_index] = bool(reversed_orientation)

    return _TraceSubmeshData(
        submesh=submesh,
        space=trace_space,
        layout=layout,
        entity_map=entity_map,
        outlet_measure=outlet_measure,
        reference_edge_to_subcell=reference_edge_to_subcell,
        reference_edge_flip=reference_edge_flip,
    )


def _reference_wall_edge_order(reference_solver) -> np.ndarray:
    wall_ref_to_edge: dict[int, int] = {}
    for cell in range(len(reference_solver.mesh.cells)):
        for local_edge, edge in enumerate(reference_solver.mesh.cell_edges[cell]):
            ref_dof = int(reference_solver.rt_wall_dofs[cell, local_edge])
            if ref_dof < 0:
                continue
            wall_ref_to_edge.setdefault(ref_dof, int(edge))
    return np.asarray([wall_ref_to_edge[i] for i in range(len(wall_ref_to_edge))], dtype=np.int32)


def _build_d0_reference_alignment(
    reference_solver,
    msh: mesh.Mesh,
    spaces: dict[str, fem.FunctionSpace],
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    reference_to_dolfinx_cells: np.ndarray,
) -> _D0ReferenceAlignment:
    """Build a geometry/sign alignment to the hand-built reference ordering.

    This helper is intentionally narrow: it supports the current spike's
    lowest-order RT setting (`d=0`), where there is exactly one RT degree of
    freedom per edge and no cell-interior RT dofs.
    """

    if int(reference_solver.rt_edge_dofs) != 1 or int(reference_solver.rt_interior_dofs) != 0:
        raise NotImplementedError(
            "Reference alignment diagnostics currently support only the d=0 RT setting "
            "used by the experimental manufactured spike tests."
        )

    msh.topology.create_connectivity(1, 0)
    facet_vertices = msh.topology.connectivity(1, 0)
    rt_space = spaces["V_G"]
    segment_to_rt_dof: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
    segment_to_oriented_endpoints: dict[
        tuple[tuple[float, float], tuple[float, float]],
        tuple[tuple[float, float], tuple[float, float]],
    ] = {}
    for facet in range(msh.topology.index_map(1).size_local):
        vertices = facet_vertices.links(facet)
        coords = np.asarray(msh.geometry.x[vertices, :2], dtype=_FLOAT64)
        key = _segment_key(coords)
        dofs = np.asarray(fem.locate_dofs_topological(rt_space, 1, np.asarray([facet], dtype=np.int32)), dtype=np.int32)
        if dofs.size != 1:
            raise RuntimeError(
                "Expected exactly one RT facet dof per edge in the d=0 experimental alignment."
            )
        segment_to_rt_dof[key] = int(dofs[0])
        segment_to_oriented_endpoints[key] = (
            tuple(np.round(coords[0], decimals=12)),
            tuple(np.round(coords[1], decimals=12)),
        )

    reference_to_dolfinx_rt_dofs = np.full(len(reference_solver.mesh.edges), -1, dtype=np.int32)
    reference_to_dolfinx_rt_signs = np.ones(len(reference_solver.mesh.edges), dtype=_FLOAT64)
    for edge, vertices_idx in enumerate(reference_solver.mesh.edges):
        coords = np.asarray(reference_solver.mesh.coordinates[vertices_idx], dtype=_FLOAT64)
        key = _segment_key(coords)
        if key not in segment_to_rt_dof:
            raise RuntimeError(f"Could not align reference RT edge {edge} to a DOLFINx facet dof.")
        reference_to_dolfinx_rt_dofs[edge] = int(segment_to_rt_dof[key])
        oriented = segment_to_oriented_endpoints[key]
        first = tuple(np.round(coords[0], decimals=12))
        second = tuple(np.round(coords[1], decimals=12))
        reference_to_dolfinx_rt_signs[edge] = 1.0 if (first, second) == oriented else -1.0

    wall_edges = _reference_wall_edge_order(reference_solver)
    reference_wall_to_dolfinx_reduced_dofs = np.full(reference_solver.num_rt_wall_dofs, -1, dtype=np.int32)
    reference_wall_to_dolfinx_signs = np.ones(reference_solver.num_rt_wall_dofs, dtype=_FLOAT64)
    full_to_reduced = layouts["U_G"].full_to_reduced
    for ref_dof, edge in enumerate(wall_edges):
        dolfinx_full_dof = int(reference_to_dolfinx_rt_dofs[int(edge)])
        reduced = int(full_to_reduced[dolfinx_full_dof])
        if reduced < 0:
            raise RuntimeError(f"Reference wall RT dof {ref_dof} mapped to a dropped DOLFINx dof.")
        reference_wall_to_dolfinx_reduced_dofs[ref_dof] = reduced
        reference_wall_to_dolfinx_signs[ref_dof] = float(reference_to_dolfinx_rt_signs[int(edge)])

    return _D0ReferenceAlignment(
        reference_to_dolfinx_cells=np.asarray(reference_to_dolfinx_cells, dtype=np.int32),
        reference_to_dolfinx_trace_subcells=np.asarray(trace_data.reference_edge_to_subcell, dtype=np.int32),
        reference_to_dolfinx_rt_dofs=reference_to_dolfinx_rt_dofs,
        reference_to_dolfinx_rt_signs=reference_to_dolfinx_rt_signs,
        reference_wall_to_dolfinx_reduced_dofs=reference_wall_to_dolfinx_reduced_dofs,
        reference_wall_to_dolfinx_signs=reference_wall_to_dolfinx_signs,
    )


def _active_indicator(reference_solver, msh: mesh.Mesh, reference_to_dolfinx_cells: np.ndarray) -> fem.Function:
    indicator_space = fem.functionspace(msh, ("DG", 0))
    indicator = fem.Function(indicator_space, dtype=_FLOAT64)
    values = indicator.x.array
    values[:] = 0.0
    for cell, active in enumerate(reference_solver.mesh.active_cells):
        dofs = indicator_space.dofmap.cell_dofs(int(reference_to_dolfinx_cells[cell]))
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


def _matrix_hessian_contraction_ufl(K, xx, xy, yy):
    return K[0, 0] * xx + (K[0, 1] + K[1, 0]) * xy + K[1, 1] * yy


def _manufactured_polynomial_expressions(msh: mesh.Mesh) -> dict[str, object]:
    x = ufl.SpatialCoordinate(msh)
    x0 = x[0]
    x1 = x[1]
    g = x0 * x0 * (1.0 - x0) * (1.0 - x0)
    g_prime = 2.0 * x0 - 6.0 * x0 * x0 + 4.0 * x0 * x0 * x0
    g_double_prime = 2.0 - 12.0 * x0 + 12.0 * x0 * x0
    h = x1 * (1.0 - x1)
    h_prime = 1.0 - 2.0 * x1
    h_double_prime = -2.0
    sigma = x1 * x1 * (3.0 - 2.0 * x1)
    sigma_prime = 6.0 * x1 * (1.0 - x1)
    sigma_double_prime = 6.0 - 12.0 * x1
    return {
        "P_fluctuation": g * h,
        "S_fluctuation": g * sigma,
        "P_xx": g_double_prime * h,
        "P_xy": g_prime * h_prime,
        "P_yy": g * h_double_prime,
        "S_xx": g_double_prime * sigma,
        "S_xy": g_prime * sigma_prime,
        "S_yy": g * sigma_double_prime,
    }


def _build_frozen_bulk_variational_problem(
    reference_solver,
    mixed_space: fem.FunctionSpace,
    active_indicator: fem.Function,
    *,
    params: IterationParameters,
) -> _FrozenBulkVariationalProblem:
    state = fem.Function(mixed_space, dtype=_FLOAT64)
    p_delta, s_delta, vg_delta, vs_delta, ug_field, ul_field = ufl.split(state)
    p_test, s_test, vg_test, vs_test, ug_test, ul_test = ufl.TestFunctions(mixed_space)
    trial = ufl.TrialFunction(mixed_space)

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
    manufactured = _manufactured_polynomial_expressions(mixed_space.mesh)

    f_g = (
        -float(exact.P_bar * exact.lambda_g_bar)
        * _matrix_hessian_contraction_ufl(
            K_G,
            manufactured["P_xx"],
            manufactured["P_xy"],
            manufactured["P_yy"],
        )
        - active_indicator * (float(exact.F_g_bar) + float(exact.F_g_prime_bar) * manufactured["P_fluctuation"])
    )
    f_l = (
        -(
            float(exact.lambda_l_bar)
            * _matrix_hessian_contraction_ufl(
                K_L,
                manufactured["P_xx"],
                manufactured["P_xy"],
                manufactured["P_yy"],
            )
            + float(exact.lambda_s_bar)
            * _matrix_hessian_contraction_ufl(
                K_L,
                manufactured["S_xx"],
                manufactured["S_xy"],
                manufactured["S_yy"],
            )
        )
        + active_indicator * (float(exact.F_l_bar) + float(exact.F_l_prime_bar) * manufactured["P_fluctuation"])
    )

    source = (f_g * p_test + f_l * s_test) * dx
    residual = (
        -f_g_prime * active_indicator * p_delta * p_test
        + p_test * ufl.div(ug_field)
        + float(params.theta) * f_l_prime * active_indicator * p_delta * s_test
        + s_test * ufl.div(ul_field)
        + p_bar * lambda_g_bar * ufl.inner(ufl.dot(K_G, vg_delta), vg_test)
        - ufl.inner(ug_field, vg_test)
        + float(params.theta) * lambda_l_bar * ufl.inner(ufl.dot(K_L, vg_delta), vs_test)
        + lambda_s_bar * ufl.inner(ufl.dot(K_L, vs_delta), vs_test)
        - ufl.inner(ul_field, vs_test)
        + p_delta * ufl.div(ug_test)
        - ufl.inner(vg_delta, ug_test)
        + s_delta * ufl.div(ul_test)
        - ufl.inner(vs_delta, ul_test)
    ) * dx
    residual = residual - source
    jacobian = ufl.derivative(residual, state, trial)
    return _FrozenBulkVariationalProblem(
        mixed_space=mixed_space,
        state=state,
        source_form=fem.form(source, dtype=_FLOAT64),
        residual_form=fem.form(residual, dtype=_FLOAT64),
        jacobian_form=fem.form(jacobian, dtype=_FLOAT64),
        exact=exact,
    )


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


def _layout_scalar_indices(layout: _RestrictedBlockLayout) -> np.ndarray:
    return layout.matrix_indices(np.arange(layout.num_full_dofs, dtype=np.int32))


def _insert_form_block(
    target,
    form,
    row_layout: _RestrictedBlockLayout,
    col_layout: _RestrictedBlockLayout,
) -> None:
    block = fem.assemble_matrix(form).to_scipy().toarray().astype(_FLOAT64, copy=False)
    _scatter_dense_block(
        target,
        _layout_scalar_indices(row_layout),
        _layout_scalar_indices(col_layout),
        block,
    )


def _trace_blocks(
    reference_solver,
    msh: mesh.Mesh,
    spaces: dict[str, fem.FunctionSpace],
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    target,
    *,
    theta: float,
    lambda_l_bar: float,
    mu: float,
    nu: float,
) -> None:
    trace_test = ufl.TestFunction(trace_data.space)
    trace_trial = ufl.TrialFunction(trace_data.space)
    vg_test = ufl.TestFunction(spaces["V_G"])
    vg_trial = ufl.TrialFunction(spaces["V_G"])
    ul_test = ufl.TestFunction(spaces["U_L"])
    ul_trial = ufl.TrialFunction(spaces["U_L"])
    normal = ufl.FacetNormal(msh)

    tvg_form = fem.form(
        float(theta)
        * float(reference_solver.K_L[1, 1])
        * lambda_l_bar
        * trace_test
        * ufl.dot(vg_trial, normal)
        * trace_data.outlet_measure,
        dtype=_FLOAT64,
        entity_maps=[trace_data.entity_map],
    )
    tul_form = fem.form(
        -trace_test * ufl.dot(ul_trial, normal) * trace_data.outlet_measure,
        dtype=_FLOAT64,
        entity_maps=[trace_data.entity_map],
    )
    ult_form = fem.form(
        -ufl.dot(ul_test, normal) * trace_trial * trace_data.outlet_measure,
        dtype=_FLOAT64,
        entity_maps=[trace_data.entity_map],
    )

    _insert_form_block(target, tvg_form, trace_data.layout, layouts["V_G"])
    _insert_form_block(target, tul_form, trace_data.layout, layouts["U_L"])
    _insert_form_block(target, ult_form, layouts["U_L"], trace_data.layout)
    if mu != 0.0:
        mu_form = fem.form(
            float(mu) * trace_test * trace_trial * trace_data.outlet_measure,
            dtype=_FLOAT64,
            entity_maps=[trace_data.entity_map],
        )
        _insert_form_block(target, mu_form, trace_data.layout, trace_data.layout)
    if nu != 0.0:
        nu_form = fem.form(
            float(nu) * ufl.dot(vg_trial, normal) * ufl.dot(vg_test, normal) * trace_data.outlet_measure,
            dtype=_FLOAT64,
        )
        _insert_form_block(target, nu_form, layouts["V_G"], layouts["V_G"])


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


def _petsc_reason_name(reason: int | None) -> str | None:
    if reason is None:
        return None
    for name in dir(PETSc.KSP.ConvergedReason):
        if not name.isupper():
            continue
        if int(getattr(PETSc.KSP.ConvergedReason, name)) == int(reason):
            return name
    return None


def _reference_ordered_matrix_d0(
    matrix: np.ndarray,
    reference_solver,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    alignment: _D0ReferenceAlignment,
) -> np.ndarray:
    """Reorder an experimental matrix into the reference saddle ordering.

    The returned matrix follows the hand-built reference order
    `(P, S, V_G, V_S, T, U_G, U_L)`.
    """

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

    permutation = np.asarray(indices, dtype=np.int32)
    sign_vector = np.asarray(signs, dtype=_FLOAT64)
    aligned = np.asarray(matrix[np.ix_(permutation, permutation)], dtype=_FLOAT64).copy()
    aligned *= sign_vector[:, None]
    aligned *= sign_vector[None, :]
    return aligned


def _experimental_matrix(
    reference_solver,
    msh: mesh.Mesh,
    spaces: dict[str, fem.FunctionSpace],
    mixed_space: fem.FunctionSpace,
    jacobian_form,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    *,
    params: IterationParameters,
) -> tuple[np.ndarray, int]:
    matrix_full = fem.assemble_matrix(jacobian_form).to_scipy().toarray().astype(_FLOAT64, copy=False)
    reduced_indices = _mixed_reduced_indices(mixed_space, layouts)
    block_size = int(reduced_indices.size)
    total_size = block_size + trace_data.layout.size
    matrix = np.zeros((total_size, total_size), dtype=_FLOAT64)
    matrix[:block_size, :block_size] = matrix_full[np.ix_(reduced_indices, reduced_indices)]
    _trace_blocks(
        reference_solver,
        msh,
        spaces,
        layouts,
        trace_data,
        matrix,
        theta=float(params.theta),
        lambda_l_bar=float(_frozen_exact_solution(reference_solver).lambda_l_bar),
        mu=float(params.mu),
        nu=float(params.nu),
    )
    return matrix, block_size


def _experimental_rhs(problem: _FrozenBulkVariationalProblem, layouts: dict[str, _RestrictedBlockLayout]) -> np.ndarray:
    reduced_indices = _mixed_reduced_indices(problem.mixed_space, layouts)
    rhs_full = np.asarray(fem.assemble_vector(problem.source_form).array, dtype=_FLOAT64)
    rhs = np.zeros(int(reduced_indices.size), dtype=_FLOAT64)
    rhs[:] = rhs_full[reduced_indices]
    return rhs


def _dense_petsc_matrix(matrix: np.ndarray) -> tuple[PETSc.Mat, str, str | None]:
    petsc_matrix_data = np.asarray(matrix, dtype=PETSc.ScalarType, order="F")
    petsc_matrix = PETSc.Mat().createDense(petsc_matrix_data.shape, array=petsc_matrix_data, comm=PETSc.COMM_SELF)
    petsc_matrix.assemble()
    return petsc_matrix, "petsc_dense_from_mixed_csr", None


def _sparse_petsc_matrix(matrix: np.ndarray) -> tuple[PETSc.Mat, str, str]:
    sparse_candidates = available_sparse_factor_solvers()
    if not sparse_candidates:
        raise RuntimeError(
            "Sparse multiphenics manufactured benchmark requested, but no supported PETSc "
            "factor solver is available."
        )

    csr = sp.csr_matrix(np.asarray(matrix, dtype=_FLOAT64))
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
    return petsc_matrix, "petsc_aij_from_dense_spike", str(sparse_candidates[0])


def _solve_direct(
    matrix: np.ndarray,
    rhs: np.ndarray,
    *,
    linear_solver_backend: str,
    allow_dense_fallback: bool,
) -> tuple[np.ndarray, float, dict[str, object]]:
    if linear_solver_backend not in _SUPPORTED_DIRECT_LINEAR_BACKENDS:
        raise NotImplementedError(
            "Experimental multiphenics manufactured solves currently support only "
            f"{sorted(_SUPPORTED_DIRECT_LINEAR_BACKENDS)}, got {linear_solver_backend!r}."
        )

    if linear_solver_backend == "dense":
        petsc_matrix, matrix_storage, factor_solver = _dense_petsc_matrix(matrix)
    else:
        petsc_matrix, matrix_storage, factor_solver = _sparse_petsc_matrix(matrix)

    rhs_vec = petsc_matrix.createVecRight()
    rhs_vec.getArray(readonly=False)[:] = np.asarray(rhs, dtype=PETSc.ScalarType)
    sol_vec = petsc_matrix.createVecRight()

    ksp = PETSc.KSP().create(PETSc.COMM_SELF)
    ksp.setOperators(petsc_matrix)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    if factor_solver is not None:
        pc.setFactorSolverType(factor_solver)
    ksp.setErrorIfNotConverged(True)
    ksp.setUp()
    ksp.solve(rhs_vec, sol_vec)
    reason = int(ksp.getConvergedReason())
    residual_vec = petsc_matrix.createVecLeft()
    petsc_matrix.mult(sol_vec, residual_vec)
    residual_vec.axpy(-1.0, rhs_vec)
    residual_norm = float(residual_vec.norm())
    solution = np.asarray(sol_vec.getArray(readonly=True), dtype=_FLOAT64).copy()
    diagnostics = {
        "implementation_backend": "multiphenicsx",
        "linear_backend_requested": linear_solver_backend,
        "linear_backend_used": linear_solver_backend,
        "linear_backend_family": "dolfinx_multiphenicsx",
        "factor_solver_type": "petsc_lu",
        "linear_factor_solver_used": factor_solver,
        "linear_solve_retry_used": False,
        "ksp_reason": reason,
        "ksp_reason_name": _petsc_reason_name(reason),
        "linear_ksp_reason": reason,
        "linear_ksp_reason_name": _petsc_reason_name(reason),
        "matrix_storage": matrix_storage,
        "bulk_assembly": "dolfinx_mixed_csr",
        "trace_assembly": "dolfinx_submesh_forms",
        "float64_forms_used": True,
        "petsc_scalar_type": np.dtype(PETSc.ScalarType).name,
        "dense_fallback_used": False,
        "dense_fallback_allowed": bool(allow_dense_fallback),
    }

    residual_vec.destroy()
    rhs_vec.destroy()
    sol_vec.destroy()
    ksp.destroy()
    petsc_matrix.destroy()
    return solution, residual_norm, diagnostics


def _assign_function(layout: _RestrictedBlockLayout, reduced_values: np.ndarray, *, dtype=_FLOAT64) -> fem.Function:
    function = fem.Function(layout.space, dtype=dtype)
    function.x.array[:] = layout.expand(reduced_values)
    function.x.scatter_forward()
    return function


def _project_back_to_reference(
    reference_solver,
    msh: mesh.Mesh,
    reference_to_dolfinx_cells: np.ndarray,
    layouts: dict[str, _RestrictedBlockLayout],
    trace_data: _TraceSubmeshData,
    reduced_solution: np.ndarray,
    delta_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    volume_points_ref, volume_weights_ref, scalar_values, rt_values_ref = _high_order_volume_quadrature(reference_solver.d)
    trace_points_ref = np.asarray(reference_solver.trace_points, dtype=_FLOAT64)
    flipped_trace_points = trace_points_ref.copy()
    flipped_trace_points[:, 0] = 1.0 - flipped_trace_points[:, 0]
    trace_weights_ref = np.asarray(reference_solver.trace_weights_ref, dtype=_FLOAT64)
    trace_values = np.asarray(reference_solver.trace_values_ref, dtype=_FLOAT64)

    P_fun = _assign_function(layouts["P"], reduced_solution[layouts["P"].solution_slice()])
    S_fun = _assign_function(layouts["S"], reduced_solution[layouts["S"].solution_slice()])
    V_G_fun = _assign_function(layouts["V_G"], reduced_solution[layouts["V_G"].solution_slice()])
    V_S_fun = _assign_function(layouts["V_S"], reduced_solution[layouts["V_S"].solution_slice()])
    U_G_fun = _assign_function(layouts["U_G"], reduced_solution[layouts["U_G"].solution_slice()])
    U_L_fun = _assign_function(layouts["U_L"], reduced_solution[layouts["U_L"].solution_slice()])
    T_fun = _assign_function(trace_data.layout, delta_t)

    cells = np.asarray(reference_to_dolfinx_cells, dtype=np.int32)
    expr_P = fem.Expression(P_fun, volume_points_ref, dtype=_FLOAT64)
    expr_S = fem.Expression(S_fun, volume_points_ref, dtype=_FLOAT64)
    expr_VG = fem.Expression(V_G_fun, volume_points_ref, dtype=_FLOAT64)
    expr_VS = fem.Expression(V_S_fun, volume_points_ref, dtype=_FLOAT64)
    expr_UG = fem.Expression(U_G_fun, volume_points_ref, dtype=_FLOAT64)
    expr_UL = fem.Expression(U_L_fun, volume_points_ref, dtype=_FLOAT64)
    expr_T = fem.Expression(T_fun, trace_points_ref, dtype=_FLOAT64)
    expr_T_flipped = fem.Expression(T_fun, flipped_trace_points, dtype=_FLOAT64)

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
    load_T = np.zeros(reference_solver.space_dimensions["T"], dtype=_FLOAT64)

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

    for edge_index, edge in enumerate(reference_solver.mesh.outlet_edges):
        subcell = int(trace_data.reference_edge_to_subcell[edge_index])
        cell_index = np.asarray([subcell], dtype=np.int32)
        if bool(trace_data.reference_edge_flip[edge_index]):
            T_values = np.asarray(expr_T_flipped.eval(trace_data.submesh, cell_index), dtype=_FLOAT64).reshape(-1)
        else:
            T_values = np.asarray(expr_T.eval(trace_data.submesh, cell_index), dtype=_FLOAT64).reshape(-1)

        vertices = np.asarray(reference_solver.mesh.coordinates[reference_solver.mesh.edges[edge]], dtype=_FLOAT64)
        edge_length = float(np.linalg.norm(vertices[1] - vertices[0]))
        weights = edge_length * trace_weights_ref
        local_T = np.zeros(reference_solver.trace_dim, dtype=_FLOAT64)
        for q_idx, weight in enumerate(weights):
            local_T += weight * T_values[q_idx] * trace_values[q_idx]
        load_T[reference_solver.trace_edge_dofs[edge_index]] += local_T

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
    delta_q[reference_solver.q_layout.T] = np.linalg.solve(
        reference_solver.M_q[reference_solver.q_layout.T, reference_solver.q_layout.T],
        load_T,
    )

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
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedLevelResult:
    def _solve() -> ManufacturedLevelResult:
        reference_solver = _make_solver(
            N=N,
            d=d,
            varphi=varphi,
            refinement=refinement,
            linear_solver_backend="dense",
            mesh_output_dir=mesh_output_dir,
        )
        reference_solver.memo_requested_implementation_backend = "multiphenicsx"
        reference_solver.memo_implementation_backend = "multiphenicsx"
        reference_solver.memo_linear_solver_backend = linear_solver_backend
        params = _resolve_frozen_iteration_parameters(
            reference_solver,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        msh = _float64_mesh(reference_solver)
        reference_to_dolfinx_cells = _reference_to_dolfinx_cell_map(reference_solver, msh)
        spaces, kept_dofs, restrictions = _build_spaces(reference_solver, msh)
        layouts, t_offset = _block_layouts(spaces, kept_dofs, restrictions)
        trace_data = _build_trace_submesh(reference_solver, msh, t_offset)
        active_indicator = _active_indicator(reference_solver, msh, reference_to_dolfinx_cells)
        mixed_space = _mixed_space(reference_solver, msh)
        problem = _build_frozen_bulk_variational_problem(
            reference_solver,
            mixed_space,
            active_indicator,
            params=params,
        )
        exact = problem.exact
        matrix, t_offset = _experimental_matrix(
            reference_solver,
            msh,
            spaces,
            mixed_space,
            problem.jacobian_form,
            layouts,
            trace_data,
            params=params,
        )

        q_bar = _background_q(reference_solver)
        rhs = np.zeros(matrix.shape[0], dtype=_FLOAT64)
        rhs[:t_offset] = _experimental_rhs(problem, layouts)

        solution, residual_norm, diagnostics = _solve_direct(
            matrix,
            rhs,
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
        )
        delta_t = solution[t_offset:].copy()
        reduced_solution = solution[:t_offset].copy()
        delta_q, w = _project_back_to_reference(
            reference_solver,
            msh,
            reference_to_dolfinx_cells,
            layouts,
            trace_data,
            reduced_solution,
            delta_t,
        )
        q_total = q_bar + delta_q
        state = state_from_q_vector(
            reference_solver,
            q_total,
            U_G=w[reference_solver.w_layout.U_G],
            U_L=w[reference_solver.w_layout.U_L],
        )
        errors = _compute_errors(reference_solver, q_total, w, exact)

        rhs_q_reference = _assemble_manufactured_q_rhs(reference_solver, exact)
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

    level, performance = measure_call(_solve)
    linear_diagnostics = dict(level.linear_solve_diagnostics)
    linear_diagnostics.update(performance.as_dict())
    level.solver.latest_linear_solve_diagnostics = dict(linear_diagnostics)
    return replace(level, linear_solve_diagnostics=linear_diagnostics)


def run_manufactured_convergence_study_multiphenicsx(
    *,
    N: int,
    d: int,
    varphi: float,
    refinements: range | tuple[int, ...] | list[int],
    rate_fit_count: int = 3,
    linear_solver_backend: str = "dense",
    allow_dense_fallback: bool = True,
    mesh_output_dir=None,
    parameter_update: str = "auto",
    theta_fixed: float | None = None,
    mu_fixed: float | None = None,
    nu_fixed: float | None = None,
) -> ManufacturedConvergenceStudy:
    levels = tuple(
        solve_manufactured_level_multiphenicsx(
            N=N,
            d=d,
            varphi=varphi,
            refinement=int(refinement),
            linear_solver_backend=linear_solver_backend,
            allow_dense_fallback=allow_dense_fallback,
            mesh_output_dir=mesh_output_dir,
            parameter_update=parameter_update,
            theta_fixed=theta_fixed,
            mu_fixed=mu_fixed,
            nu_fixed=nu_fixed,
        )
        for refinement in refinements
    )
    return _build_convergence_study(levels, rate_fit_count=rate_fit_count)
