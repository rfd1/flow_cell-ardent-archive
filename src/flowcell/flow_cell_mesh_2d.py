"""Triangle mesh helpers for the memo-exact 2D flow-cell solver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np

from flowcell.paths import MESH_ARTIFACTS_DIR, ensure_dir


_GEOM_TOL = 1.0e-10


@dataclass(frozen=True)
class TriangleFlowCellMesh:
    """Serial triangle mesh data tailored to the hand-assembled 2D solver."""

    coordinates: np.ndarray
    cells: np.ndarray
    edges: np.ndarray
    cell_edges: np.ndarray
    cell_edge_signs: np.ndarray
    edge_boundary_labels: np.ndarray
    active_cells: np.ndarray
    h: float
    varphi: float
    structured: bool
    inlet_edges: np.ndarray
    outlet_edges: np.ndarray
    wall_edges: np.ndarray
    left_edges: np.ndarray
    right_edges: np.ndarray
    interface_edges: np.ndarray


def _mesh_output_path(
    prefix: str,
    structured: bool,
    num_refinements: int,
    output_dir: str | Path | None,
) -> Path:
    target_dir = ensure_dir(MESH_ARTIFACTS_DIR if output_dir is None else output_dir)
    flavor = "structured" if structured else "unstructured"
    return target_dir / f"{prefix}-{flavor}-{num_refinements}.msh"


def _default_counts(N: int, phi: float) -> tuple[int, int, int]:
    if N < 1:
        raise ValueError("N must be at least 1")
    if not (0.0 < phi < 1.0):
        raise ValueError("phi must be in (0, 1)")
    n_x = int(N)
    n_active = max(1, int(round(N * phi)))
    n_inactive = max(1, n_x - n_active)
    return n_active, n_inactive, n_x


def _ordered_edge(vertices: np.ndarray, i: int, j: int) -> tuple[int, int]:
    xi = vertices[i]
    xj = vertices[j]
    if np.isclose(xi[1], xj[1], atol=_GEOM_TOL):
        return (i, j) if xi[0] <= xj[0] else (j, i)
    if np.isclose(xi[0], xj[0], atol=_GEOM_TOL):
        return (i, j) if xi[1] <= xj[1] else (j, i)
    if (xi[0], xi[1]) <= (xj[0], xj[1]):
        return (i, j)
    return (j, i)


def _triangle_area(points: np.ndarray) -> float:
    edge0 = points[1] - points[0]
    edge1 = points[2] - points[0]
    return 0.5 * float(edge0[0] * edge1[1] - edge0[1] * edge1[0])


def _extract_triangle_mesh(*, phi: float, structured: bool) -> TriangleFlowCellMesh:
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(node_coords, dtype=float).reshape(-1, 3)[:, :2]
    order = np.argsort(node_tags)
    node_tags = np.asarray(node_tags, dtype=np.int64)[order]
    coords = coords[order]
    tag_to_index = {int(tag): i for i, tag in enumerate(node_tags)}

    element_types, _, element_nodes = gmsh.model.mesh.getElements(dim=2)
    triangles: list[list[int]] = []
    for element_type, node_block in zip(element_types, element_nodes):
        name, _, _, num_nodes, _, _ = gmsh.model.mesh.getElementProperties(element_type)
        if "Triangle" not in name or num_nodes != 3:
            continue
        block = np.asarray(node_block, dtype=np.int64).reshape(-1, 3)
        for tri_tags in block:
            triangle = [tag_to_index[int(tag)] for tag in tri_tags]
            tri_coords = coords[triangle]
            if _triangle_area(tri_coords) < 0.0:
                triangle[1], triangle[2] = triangle[2], triangle[1]
            triangles.append(triangle)
    if not triangles:
        raise RuntimeError("Failed to extract any triangle cells from the generated mesh")

    cells = np.asarray(triangles, dtype=np.int32)
    edge_dict: dict[tuple[int, int], int] = {}
    edge_cells: list[list[int]] = []
    cell_edges = np.empty((len(cells), 3), dtype=np.int32)
    cell_edge_signs = np.empty((len(cells), 3), dtype=np.int8)
    local_edge_vertices = ((1, 2), (0, 2), (0, 1))
    for cell, vertices in enumerate(cells):
        for local_edge, (a_local, b_local) in enumerate(local_edge_vertices):
            a = int(vertices[a_local])
            b = int(vertices[b_local])
            oriented = (a, b)
            global_oriented = _ordered_edge(coords, a, b)
            edge_id = edge_dict.get(global_oriented)
            if edge_id is None:
                edge_id = len(edge_dict)
                edge_dict[global_oriented] = edge_id
                edge_cells.append([cell])
            else:
                edge_cells[edge_id].append(cell)
            cell_edges[cell, local_edge] = edge_id
            cell_edge_signs[cell, local_edge] = 1 if oriented == global_oriented else -1

    edges = np.asarray(list(edge_dict.keys()), dtype=np.int32)
    labels = np.full(len(edges), "interior", dtype=object)
    inlet: list[int] = []
    outlet: list[int] = []
    wall: list[int] = []
    left: list[int] = []
    right: list[int] = []
    interface: list[int] = []
    h = np.inf

    for edge_id, (i, j) in enumerate(edges):
        p0 = coords[i]
        p1 = coords[j]
        midpoint = 0.5 * (p0 + p1)
        edge_length = float(np.linalg.norm(p1 - p0))
        h = min(h, edge_length)
        boundary = len(edge_cells[edge_id]) == 1
        if boundary:
            if np.isclose(midpoint[1], 0.0, atol=_GEOM_TOL):
                labels[edge_id] = "inlet"
                inlet.append(edge_id)
            elif np.isclose(midpoint[1], 1.0, atol=_GEOM_TOL):
                labels[edge_id] = "outlet"
                outlet.append(edge_id)
            elif np.isclose(midpoint[0], 0.0, atol=_GEOM_TOL):
                labels[edge_id] = "left"
                wall.append(edge_id)
                left.append(edge_id)
            elif np.isclose(midpoint[0], 1.0, atol=_GEOM_TOL):
                labels[edge_id] = "right"
                wall.append(edge_id)
                right.append(edge_id)
        elif np.isclose(midpoint[1], phi, atol=1.0e-8):
            labels[edge_id] = "interface"
            interface.append(edge_id)

    centroids = coords[cells].mean(axis=1)
    active_cells = centroids[:, 1] <= phi + 1.0e-8
    return TriangleFlowCellMesh(
        coordinates=coords,
        cells=cells,
        edges=edges,
        cell_edges=cell_edges,
        cell_edge_signs=cell_edge_signs,
        edge_boundary_labels=labels,
        active_cells=np.asarray(active_cells, dtype=bool),
        h=float(h),
        varphi=float(phi),
        structured=bool(structured),
        inlet_edges=np.asarray(inlet, dtype=np.int32),
        outlet_edges=np.asarray(outlet, dtype=np.int32),
        wall_edges=np.asarray(wall, dtype=np.int32),
        left_edges=np.asarray(left, dtype=np.int32),
        right_edges=np.asarray(right, dtype=np.int32),
        interface_edges=np.asarray(interface, dtype=np.int32),
    )


def _add_split_square_geometry(phi: float) -> dict[str, int]:
    factory = gmsh.model.geo
    p1 = factory.addPoint(0.0, 0.0, 0.0)
    p2 = factory.addPoint(1.0, 0.0, 0.0)
    p3 = factory.addPoint(1.0, phi, 0.0)
    p4 = factory.addPoint(0.0, phi, 0.0)
    p5 = factory.addPoint(0.0, 1.0, 0.0)
    p6 = factory.addPoint(1.0, 1.0, 0.0)

    bottom = factory.addLine(p1, p2)
    right_bottom = factory.addLine(p2, p3)
    interface = factory.addLine(p3, p4)
    left_bottom = factory.addLine(p4, p1)
    left_top = factory.addLine(p5, p4)
    top = factory.addLine(p6, p5)
    right_top = factory.addLine(p3, p6)

    loop_bottom = factory.addCurveLoop([bottom, right_bottom, interface, left_bottom])
    loop_top = factory.addCurveLoop([right_top, top, left_top, -interface])
    bottom_surface = factory.addPlaneSurface([loop_bottom])
    top_surface = factory.addPlaneSurface([loop_top])
    factory.synchronize()
    return {
        "bottom": bottom,
        "top": top,
        "left_bottom": left_bottom,
        "left_top": left_top,
        "right_bottom": right_bottom,
        "right_top": right_top,
        "interface": interface,
        "bottom_surface": bottom_surface,
        "top_surface": top_surface,
    }


def make_structured_tri_mesh(
    N: int = 10,
    phi: float = 0.1,
    num_refinements: int = 0,
    N2: int | None = None,
    output_dir: str | Path | None = None,
) -> TriangleFlowCellMesh:
    """Create a structured triangle mesh on the split unit square."""

    n_active, n_inactive, n_x = _default_counts(N, phi)
    if N2 is not None:
        n_inactive = int(N2)
        n_x = n_active + n_inactive

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("flow-cell-2d-structured")
    geom = _add_split_square_geometry(phi)

    gmsh.model.mesh.setTransfiniteCurve(geom["bottom"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["interface"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["top"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["left_bottom"], n_active + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["right_bottom"], n_active + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["left_top"], n_inactive + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["right_top"], n_inactive + 1)
    gmsh.model.mesh.setTransfiniteSurface(geom["bottom_surface"])
    gmsh.model.mesh.setTransfiniteSurface(geom["top_surface"])
    gmsh.model.mesh.generate(2)

    for _ in range(num_refinements):
        gmsh.model.mesh.refine()

    mesh_path = _mesh_output_path("flow-cell-2d", True, num_refinements, output_dir)
    gmsh.write(str(mesh_path))
    mesh = _extract_triangle_mesh(phi=phi, structured=True)
    gmsh.finalize()
    return mesh


def make_unstructured_tri_mesh(
    N: int = 10,
    phi: float = 0.1,
    num_refinements: int = 0,
    output_dir: str | Path | None = None,
) -> TriangleFlowCellMesh:
    """Create an unstructured triangle mesh on the split unit square."""

    n_active, n_inactive, n_x = _default_counts(N, phi)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("flow-cell-2d-unstructured")
    geom = _add_split_square_geometry(phi)

    # Keep the interface aligned while letting the interior triangulation stay free.
    gmsh.model.mesh.setTransfiniteCurve(geom["bottom"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["interface"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["top"], n_x + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["left_bottom"], n_active + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["right_bottom"], n_active + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["left_top"], n_inactive + 1)
    gmsh.model.mesh.setTransfiniteCurve(geom["right_top"], n_inactive + 1)
    gmsh.model.mesh.generate(2)

    for _ in range(num_refinements):
        gmsh.model.mesh.refine()

    mesh_path = _mesh_output_path("flow-cell-2d", False, num_refinements, output_dir)
    gmsh.write(str(mesh_path))
    mesh = _extract_triangle_mesh(phi=phi, structured=False)
    gmsh.finalize()
    return mesh
