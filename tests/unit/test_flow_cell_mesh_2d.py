"""Unit tests for the triangle mesh helper used by the 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("gmsh")

from flowcell.flow_cell_mesh_2d import make_structured_tri_mesh, make_unstructured_tri_mesh


def test_structured_triangle_mesh_marks_geometry(tmp_path):
    mesh = make_structured_tri_mesh(N=4, phi=0.25, output_dir=tmp_path)

    assert mesh.structured is True
    assert mesh.coordinates.shape[1] == 2
    assert mesh.cells.shape[1] == 3
    assert np.all(mesh.coordinates >= -1.0e-12)
    assert np.all(mesh.coordinates <= 1.0 + 1.0e-12)
    assert len(mesh.inlet_edges) > 0
    assert len(mesh.outlet_edges) > 0
    assert len(mesh.left_edges) > 0
    assert len(mesh.right_edges) > 0
    assert len(mesh.wall_edges) == len(mesh.left_edges) + len(mesh.right_edges)

    inlet_midpoints = mesh.coordinates[mesh.edges[mesh.inlet_edges]].mean(axis=1)
    outlet_midpoints = mesh.coordinates[mesh.edges[mesh.outlet_edges]].mean(axis=1)
    left_midpoints = mesh.coordinates[mesh.edges[mesh.left_edges]].mean(axis=1)
    right_midpoints = mesh.coordinates[mesh.edges[mesh.right_edges]].mean(axis=1)
    centroids = mesh.coordinates[mesh.cells].mean(axis=1)

    assert np.allclose(inlet_midpoints[:, 1], 0.0)
    assert np.allclose(outlet_midpoints[:, 1], 1.0)
    assert np.allclose(left_midpoints[:, 0], 0.0)
    assert np.allclose(right_midpoints[:, 0], 1.0)
    assert np.array_equal(mesh.active_cells, centroids[:, 1] <= mesh.varphi + 1.0e-8)
    assert (tmp_path / "flow-cell-2d-structured-0.msh").exists()


def test_unrefined_and_refined_unstructured_meshes_scale_as_expected(tmp_path):
    coarse = make_unstructured_tri_mesh(N=4, phi=0.2, output_dir=tmp_path)
    refined = make_unstructured_tri_mesh(N=4, phi=0.2, num_refinements=1, output_dir=tmp_path)

    assert refined.structured is False
    assert refined.cells.shape[0] > coarse.cells.shape[0]
    assert refined.edges.shape[0] > coarse.edges.shape[0]
    assert refined.h < coarse.h
    assert (tmp_path / "flow-cell-2d-unstructured-1.msh").exists()
