"""Unit tests for the triangle mesh helper used by the 2D PETSc solver."""

import numpy as np
import pytest

pytest.importorskip("gmsh")

from flowcell_2d.flow_cell_mesh_2d import make_structured_tri_mesh, make_unstructured_tri_mesh
from flowcell_2d.mesh_vertices import make_structured_vertices, make_unstructured_vertices


def _column_y_slices(mesh) -> tuple[np.ndarray, list[np.ndarray]]:
    rounded_x = np.round(mesh.coordinates[:, 0], decimals=12)
    rounded_y = np.round(mesh.coordinates[:, 1], decimals=12)
    unique_x = np.unique(rounded_x)
    columns = [np.unique(rounded_y[np.isclose(rounded_x, x, atol=1.0e-12)]) for x in unique_x]
    return unique_x, columns


def _assert_shared_y_columns(mesh, expected_y: np.ndarray) -> None:
    unique_x, columns = _column_y_slices(mesh)
    np.testing.assert_allclose(unique_x, np.linspace(0.0, 1.0, expected_y.size))
    for column in columns:
        np.testing.assert_allclose(column, expected_y)


def test_structured_triangle_mesh_marks_geometry(tmp_path):
    mesh = make_structured_tri_mesh(N=4, phi=0.25, output_dir=tmp_path)
    expected_y = make_structured_vertices(N=4, phi=0.25)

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
    _assert_shared_y_columns(mesh, expected_y)
    assert (tmp_path / "flow-cell-2d-structured-0.msh").exists()


def test_unstructured_triangle_mesh_columns_match_shared_y_vertices(tmp_path):
    mesh = make_unstructured_tri_mesh(N=4, phi=0.2, output_dir=tmp_path)
    expected_y = make_unstructured_vertices(N=4, phi=0.2)

    assert mesh.structured is False
    _assert_shared_y_columns(mesh, expected_y)
    interface_midpoints = mesh.coordinates[mesh.edges[mesh.interface_edges]].mean(axis=1)
    assert np.allclose(interface_midpoints[:, 1], mesh.varphi)


def test_structured_triangle_mesh_columns_match_shared_y_vertices_with_explicit_n2(tmp_path):
    mesh = make_structured_tri_mesh(N=2, phi=0.25, N2=5, output_dir=tmp_path)
    expected_y = make_structured_vertices(N=2, phi=0.25, N2=5)

    assert mesh.structured is True
    _assert_shared_y_columns(mesh, expected_y)
    interface_midpoints = mesh.coordinates[mesh.edges[mesh.interface_edges]].mean(axis=1)
    assert np.allclose(interface_midpoints[:, 1], mesh.varphi)


@pytest.mark.parametrize(
    ("builder", "vertex_builder", "kwargs"),
    [
        (make_unstructured_tri_mesh, make_unstructured_vertices, {"N": 3, "phi": 0.2}),
        (make_structured_tri_mesh, make_structured_vertices, {"N": 2, "phi": 0.25, "N2": 5}),
    ],
)
def test_refined_triangle_meshes_preserve_shared_y_vertices(builder, vertex_builder, kwargs, tmp_path):
    expected_y = vertex_builder(num_refinements=1, **kwargs)
    mesh = builder(num_refinements=1, output_dir=tmp_path, **kwargs)

    _assert_shared_y_columns(mesh, expected_y)
    assert np.any(np.isclose(expected_y, kwargs["phi"]))
    interface_midpoints = mesh.coordinates[mesh.edges[mesh.interface_edges]].mean(axis=1)
    assert np.allclose(interface_midpoints[:, 1], kwargs["phi"])


def test_unrefined_and_refined_unstructured_meshes_scale_as_expected(tmp_path):
    coarse = make_unstructured_tri_mesh(N=4, phi=0.2, output_dir=tmp_path)
    refined = make_unstructured_tri_mesh(N=4, phi=0.2, num_refinements=1, output_dir=tmp_path)
    expected_y = make_unstructured_vertices(N=4, phi=0.2, num_refinements=1)

    assert refined.structured is False
    assert refined.cells.shape[0] > coarse.cells.shape[0]
    assert refined.edges.shape[0] > coarse.edges.shape[0]
    assert refined.h < coarse.h
    _assert_shared_y_columns(refined, expected_y)
    assert (tmp_path / "flow-cell-2d-unstructured-1.msh").exists()
