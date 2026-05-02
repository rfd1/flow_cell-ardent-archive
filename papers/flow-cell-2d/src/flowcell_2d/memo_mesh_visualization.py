"""PyVista helpers for inspecting the memo backend 2D triangle mesh."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from flowcell_2d.flow_cell_mesh_2d import (
    TriangleFlowCellMesh,
    make_structured_tri_mesh,
    make_unstructured_tri_mesh,
)


_ACTIVE_COLOR = "#4c78a8"
_INACTIVE_COLOR = "#d9d9d9"
_BOUNDARY_STYLES = (
    ("inlet", "Inlet", "#1f77b4"),
    ("outlet", "Outlet", "#d62728"),
    ("left", "Left wall", "#e3a008"),
    ("right", "Right wall", "#f18f01"),
    ("interface", "Interface", "#111111"),
)


def _pyvista():
    import pyvista

    return pyvista


def build_memo_triangle_mesh(
    *,
    N: int = 4,
    varphi: float = 0.1,
    num_refinements: int = 0,
    structured: bool = False,
    mesh_output_dir: str | Path | None = None,
) -> TriangleFlowCellMesh:
    """Build the same triangle mesh family used by the memo 2D backend."""

    if structured:
        return make_structured_tri_mesh(
            N=N,
            phi=varphi,
            num_refinements=num_refinements,
            output_dir=mesh_output_dir,
        )
    return make_unstructured_tri_mesh(
        N=N,
        phi=varphi,
        num_refinements=num_refinements,
        output_dir=mesh_output_dir,
    )


def _points_3d(coordinates: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [coordinates, np.zeros(coordinates.shape[0], dtype=coordinates.dtype)]
    )


def memo_mesh_surface(mesh: TriangleFlowCellMesh):
    """Convert the memo triangle mesh into a PyVista surface mesh."""

    pyvista = _pyvista()
    faces = np.column_stack(
        [
            np.full(mesh.cells.shape[0], 3, dtype=np.int64),
            mesh.cells.astype(np.int64, copy=False),
        ]
    ).ravel()
    surface = pyvista.PolyData(_points_3d(mesh.coordinates), faces)
    surface.cell_data["active_region"] = mesh.active_cells.astype(np.int8)
    surface.cell_data["cell_index"] = np.arange(mesh.cells.shape[0], dtype=np.int32)
    return surface


def _edge_polydata(mesh: TriangleFlowCellMesh, edge_ids: np.ndarray):
    pyvista = _pyvista()
    poly = pyvista.PolyData(_points_3d(mesh.coordinates))
    if len(edge_ids) == 0:
        return poly
    lines = np.column_stack(
        [
            np.full(len(edge_ids), 2, dtype=np.int64),
            mesh.edges[np.asarray(edge_ids, dtype=np.int64)].astype(np.int64, copy=False),
        ]
    ).ravel()
    poly.lines = lines
    return poly


def boundary_edge_overlays(mesh: TriangleFlowCellMesh) -> dict[str, object]:
    """Return PyVista line overlays for the labeled memo mesh boundaries."""

    return {
        "inlet": _edge_polydata(mesh, mesh.inlet_edges),
        "outlet": _edge_polydata(mesh, mesh.outlet_edges),
        "left": _edge_polydata(mesh, mesh.left_edges),
        "right": _edge_polydata(mesh, mesh.right_edges),
        "interface": _edge_polydata(mesh, mesh.interface_edges),
    }


def default_mesh_title(mesh: TriangleFlowCellMesh) -> str:
    flavor = "structured" if mesh.structured else "unstructured"
    return (
        f"Memo 2D mesh ({flavor}) | "
        f"N={mesh.cells.shape[0]} cells, E={mesh.edges.shape[0]} edges, "
        f"varphi={mesh.varphi:.2f}, h={mesh.h:.4g}"
    )


def plot_memo_triangle_mesh(
    mesh: TriangleFlowCellMesh,
    *,
    title: str | None = None,
    window_size: tuple[int, int] = (1400, 900),
    show_vertices: bool = False,
    show_edges: bool = True,
    line_width: float = 6.0,
    off_screen: bool = False,
    screenshot: str | Path | None = None,
) -> Path | None:
    """Render the memo mesh with PyVista for X11-forwarded inspection."""

    pyvista = _pyvista()
    if off_screen and screenshot is None:
        raise ValueError("off_screen rendering requires a screenshot path")
    if not off_screen and not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "No DISPLAY detected. Use X11 forwarding for an interactive window, "
            "or pass --off-screen with --screenshot."
        )

    screenshot_path = None if screenshot is None else Path(screenshot)
    if screenshot_path is not None:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    plotter = pyvista.Plotter(off_screen=off_screen, window_size=list(window_size))
    surface = memo_mesh_surface(mesh)

    inactive_cells = np.flatnonzero(~mesh.active_cells)
    active_cells = np.flatnonzero(mesh.active_cells)
    if inactive_cells.size:
        plotter.add_mesh(
            surface.extract_cells(inactive_cells),
            color=_INACTIVE_COLOR,
            opacity=0.55,
            show_edges=show_edges,
            edge_color="#6b6b6b",
            line_width=1.0,
        )
    if active_cells.size:
        plotter.add_mesh(
            surface.extract_cells(active_cells),
            color=_ACTIVE_COLOR,
            opacity=0.82,
            show_edges=show_edges,
            edge_color="#1f1f1f",
            line_width=1.0,
        )

    legend_entries = [
        ["Active region", _ACTIVE_COLOR],
        ["Inactive region", _INACTIVE_COLOR],
    ]
    overlays = boundary_edge_overlays(mesh)
    for name, label, color in _BOUNDARY_STYLES:
        overlay = overlays[name]
        if overlay.n_cells == 0:
            continue
        plotter.add_mesh(
            overlay,
            color=color,
            line_width=line_width,
            render_lines_as_tubes=True,
        )
        legend_entries.append([label, color])

    if show_vertices:
        plotter.add_points(
            _points_3d(mesh.coordinates),
            color="#101010",
            point_size=8.0,
            render_points_as_spheres=False,
        )

    plotter.add_text(title or default_mesh_title(mesh), position="upper_left", font_size=10)
    plotter.show_bounds(
        grid="back",
        location="outer",
        xtitle="x",
        ytitle="y",
        show_zaxis=False,
        show_zlabels=False,
    )
    plotter.add_axes()
    plotter.enable_parallel_projection()
    plotter.view_xy()
    plotter.camera.zoom(1.15)
    plotter.add_legend(legend_entries, bcolor="white")
    plotter.show(screenshot=None if screenshot_path is None else str(screenshot_path))
    plotter.close()
    return screenshot_path
