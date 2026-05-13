"""Mesh-generation helpers for structured and unstructured flow-cell runs."""

from pathlib import Path

from mpi4py import MPI
from dolfinx.mesh import create_cell_partitioner, GhostMode
from dolfinx.io import XDMFFile, gmsh as gmshio
import gmsh

from flowcell_1d.mesh_vertices import (
    make_structured_vertices,
    make_unstructured_vertices,
    refine_line_vertices,
)
from flowcell_1d.paths import MESH_ARTIFACTS_DIR, ensure_dir

def _mesh_output_path(
    prefix: str,
    num_refinements: int,
    output_dir: str | Path | None,
) -> Path:
    target_dir = ensure_dir(MESH_ARTIFACTS_DIR if output_dir is None else output_dir)
    return target_dir / f"{prefix}-{num_refinements}.xdmf"


def _make_gmsh_uniform(N, num_refinements=0, output_dir=None):
    # Uniform mesh on [0, 1] with 2N equal-length segments. Used for the
    # phi=1 control where the entire domain is the active (membrane) region
    # and the geometric ratio r = ((1-phi)/phi)**(1/N) is degenerate.
    gmsh.initialize()
    gdim = 2
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0

    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("Model")

    markers = {}

    z = 0.
    factory = gmsh.model.geo
    bottom_point = factory.addPoint(0., 0., z, tag=1)
    top_point = factory.addPoint(0., 1., z, tag=2)

    active_line = factory.addLine(1, 2)
    markers['active'] = active_line

    factory.synchronize()

    gmsh.model.addPhysicalGroup(1, [active_line], active_line)
    gmsh.model.setPhysicalName(1, active_line, "active")

    markers['bottom'] = gmsh.model.addPhysicalGroup(0, [bottom_point])
    markers['top'] = gmsh.model.addPhysicalGroup(0, [top_point])
    gmsh.model.setPhysicalName(0, bottom_point, "bottom")
    gmsh.model.setPhysicalName(0, top_point, "top")

    gmsh.model.mesh.setTransfiniteCurve(active_line, 2 * N + 1, "Progression", 1.0)

    gmsh.model.mesh.generate(1)

    if num_refinements > 0:
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    for _ in range(num_refinements):
        gmsh.model.mesh.refine()

    types, tags, _ = gmsh.model.mesh.getElements(dim=1)
    h = 100
    for tag in tags:
        qual = gmsh.model.mesh.getElementQualities(tag, qualityName="minEdge")
        smallest_diameter, t = min(zip(qual, tag))
        if smallest_diameter < h:
            h = smallest_diameter

    partitioner = create_cell_partitioner(GhostMode.shared_facet)
    mesh_data = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim, partitioner=partitioner
    )
    gmsh.finalize()

    mesh_file = _mesh_output_path("unstructured-mesh-uniform", num_refinements, output_dir)
    with XDMFFile(mesh_data.mesh.comm, str(mesh_file), 'w') as file:
        file.write_mesh(mesh_data.mesh)

    return (mesh_data.mesh, mesh_data.cell_tags, mesh_data.facet_tags, markers, h)


def make_gmsh_unstructured(N, phi, num_refinements=0, r=None, output_dir=None):
    # N is the number of elements in the active layer along the y-direction
    # N2 is the number of elements in the inactive layer along the y-direction
    assert 0.0 < phi <= 1.0, "phi must be in (0, 1]"
    del r
    if phi == 1.0:
        return _make_gmsh_uniform(
            N=N,
            num_refinements=num_refinements,
            output_dir=output_dir,
        )
    assert phi < 0.5, "phi must be in (0, 0.5) for the geometric mesh"
    r = ((1.0 - phi) / phi) ** (1.0 / N)

    gmsh.initialize()
    gdim = 2
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0

    gmsh.option.setNumber("General.Terminal", 0)  # to disable meshing info
    gmsh.model.add("Model")

    markers = {}

    z = 0.
    # first define top fluid
    factory = gmsh.model.geo
    bottom_point = factory.addPoint(0., 0., z, tag=1)
    interface_point = factory.addPoint(0., phi, z, tag=2)

    bottom_line = factory.addLine(1, 2)
    markers['active'] = bottom_line

    top_point = factory.addPoint(0., 1., z, tag=3)
    top_line = factory.addLine(2, 3)
    markers['inactive'] = top_line

    factory.synchronize()

    for key in markers.keys():
        gmsh.model.addPhysicalGroup(1, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(1, markers[key], key)

    markers['bottom'] = gmsh.model.addPhysicalGroup(0, [bottom_point])
    markers['top'] = gmsh.model.addPhysicalGroup(0, [top_point])
    gmsh.model.setPhysicalName(0, bottom_point, "bottom")
    gmsh.model.setPhysicalName(0, top_point, "top")

    gmsh.model.mesh.setTransfiniteCurve(top_line, N + 1, "Progression", r)

    gmsh.model.mesh.setTransfiniteCurve(bottom_line, N + 1, "Progression", r)

    # Create a geometry for the discrete curves and surfaces, so that we can remesh
    # them later on:
    gmsh.model.mesh.generate(1)

    if num_refinements > 0:
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    for i in range(num_refinements):
        # each refinement cuts each line into 2
        # bisecting by the midpoint
        gmsh.model.mesh.refine()

    types, tags, _ = gmsh.model.mesh.getElements(dim=1) # 1D elements only
    h = 100
    for tag in tags:
        qual = gmsh.model.mesh.getElementQualities(tag, qualityName="minEdge")
        smallest_diameter, t = min(zip(qual, tag))
        if smallest_diameter < h:
            h = smallest_diameter

    partitioner = create_cell_partitioner(GhostMode.shared_facet)
    mesh_data = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim, partitioner=partitioner
    )
    gmsh.finalize()

    mesh_file = _mesh_output_path("unstructured-mesh", num_refinements, output_dir)
    with XDMFFile(mesh_data.mesh.comm, str(mesh_file), 'w') as file:
        # mesh_data.mesh.topology.create_connectivity(1, 2)
        file.write_mesh(mesh_data.mesh)
        # if cells is not None:
        #     file.write_meshtags(
        #         cells,
        #         mesh_data.mesh.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     )
        # if facets is not None:
        #     file.write_meshtags(
        #         facets,
        #         mesh_data.mesh.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     

    return (mesh_data.mesh, mesh_data.cell_tags, mesh_data.facet_tags, markers, h)
def make_gmsh_structured(N=10, phi=0.1, num_refinements=0, N2=None, output_dir=None):
    # N is the number of elements in the active layer along the y-direction
    # N2 is the number of elements in the inactive layer along the y-direction
    if N2 is None:
        N2 = max(1, int(round(N * (1.0 - phi) / phi)))
    gmsh.initialize()
    gdim = 2
    mesh_comm = MPI.COMM_WORLD
    model_rank = 0

    gmsh.option.setNumber("General.Terminal", 0)  # to disable meshing info
    gmsh.model.add("Model")

    markers = {}

    z = 0.
    # first define top fluid
    factory = gmsh.model.geo
    bottom_point = factory.addPoint(0., 0., z, tag=1)
    factory.addPoint(0., phi, z, tag=2)

    bottom_line = factory.addLine(1, 2)
    top_point = factory.addPoint(0., 1., z, tag=3)

    top_line = factory.addLine(2, 3)
    markers['inactive'] = top_line
    markers['active'] = bottom_line

    factory.synchronize()

    for key in ('active', 'inactive'):
        gmsh.model.addPhysicalGroup(1, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(1, markers[key], key)

    markers['bottom'] = gmsh.model.addPhysicalGroup(0, [bottom_point])
    markers['top'] = gmsh.model.addPhysicalGroup(0, [top_point])
    gmsh.model.setPhysicalName(0, bottom_point, "bottom")
    gmsh.model.setPhysicalName(0, top_point, "top")

    gmsh.model.mesh.setTransfiniteCurve(top_line, N2 + 1, "Progression", 1.)

    gmsh.model.mesh.setTransfiniteCurve(bottom_line, N + 1, "Progression", 1.)

    # Create a geometry for the discrete curves and surfaces, so that we can remesh
    # them later on:
    gmsh.model.mesh.generate(1)

    if num_refinements > 0:
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)
    for i in range(num_refinements):
        # each refinement cuts each line into 2
        # bisecting by the midpoint
        gmsh.model.mesh.refine()

    types, tags, _ = gmsh.model.mesh.getElements(dim=1) # 1D elements only
    h = 100
    for tag in tags:
        qual = gmsh.model.mesh.getElementQualities(tag, qualityName="minEdge")
        smallest_diameter, t = min(zip(qual, tag))
        if smallest_diameter < h:
            h = smallest_diameter

    partitioner = create_cell_partitioner(GhostMode.shared_facet)
    domain, cells, facets, *other_tags = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim, partitioner=partitioner
    )
    gmsh.finalize()

    mesh_file = _mesh_output_path("structured-mesh", num_refinements, output_dir)
    with XDMFFile(domain.comm, str(mesh_file), 'w') as file:
        # domain.topology.create_connectivity(1, 2)
        file.write_mesh(domain)
        # if cells is not None:
        #     file.write_meshtags(
        #         cells,
        #         domain.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     )
        # if facets is not None:
        #     file.write_meshtags(
        #         facets,
        #         domain.geometry,
        #         geometry_xpath=f"/Xdmf/Domain/Grid[@Name='{name}']/Geometry",
        #     

    return (domain, cells, facets, markers, h)
