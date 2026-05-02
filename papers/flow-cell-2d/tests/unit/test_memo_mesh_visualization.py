"""Unit tests for memo mesh PyVista conversion helpers."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gmsh")
pytest.importorskip("pyvista")

from flowcell_2d.memo_mesh_visualization import (
    boundary_edge_overlays,
    build_memo_triangle_mesh,
    default_mesh_title,
    memo_mesh_surface,
)


def test_pyvista_helpers_preserve_memo_mesh_metadata(tmp_path) -> None:
    mesh = build_memo_triangle_mesh(N=3, varphi=0.25, mesh_output_dir=tmp_path)
    surface = memo_mesh_surface(mesh)
    overlays = boundary_edge_overlays(mesh)

    assert surface.n_points == mesh.coordinates.shape[0]
    assert surface.n_cells == mesh.cells.shape[0]
    np.testing.assert_array_equal(surface.cell_data["active_region"], mesh.active_cells.astype(np.int8))
    np.testing.assert_array_equal(surface.cell_data["cell_index"], np.arange(mesh.cells.shape[0], dtype=np.int32))

    assert overlays["inlet"].lines.size == 3 * len(mesh.inlet_edges)
    assert overlays["outlet"].lines.size == 3 * len(mesh.outlet_edges)
    assert overlays["left"].lines.size == 3 * len(mesh.left_edges)
    assert overlays["right"].lines.size == 3 * len(mesh.right_edges)
    assert overlays["interface"].lines.size == 3 * len(mesh.interface_edges)

    title = default_mesh_title(mesh)
    assert "Memo 2D mesh" in title
    assert "unstructured" in title
    assert f"varphi={mesh.varphi:.2f}" in title
