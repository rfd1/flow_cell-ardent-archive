from mpi4py import MPI
from dolfinx.mesh import create_cell_partitioner, GhostMode
from dolfinx.io import XDMFFile, gmsh as gmshio
import gmsh


def make_gmsh_unstructured(N, phi, r=1.2, num_refinements=0, N2=None):
    # N is the number of elements in the active layer along the y-direction
    # N2 is the number of elements in the inactive layer along the y-direction
    if N2 is None:
        N2 = N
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
    top_point = factory.addPoint(0., phi, z, tag=2)

    bottom_line = factory.addLine(1, 2)
    if phi < 0.999:
        top_point = factory.addPoint(0., 1., z, tag=3)

    markers['active'] = bottom_line

    # length of last element in y-direction
    h_inf = phi*(1. - r)/(1. - r**N)*r**(N-1)

    def fun(x):
        return (h_inf - (1-phi)*(1. - x)/(1 - x**N2))**2

    if phi < 0.999:
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(fun, bounds=(1.+1e-6, 3.), method='bounded')
        assert res.success, "Unsuccessful minimum"
        print("Optimal r2:", res.x)
        print(res)
        assert res.fun < 1e-8, f"Minimum {res.fun} not close to zero"

        top_line = factory.addLine(2, 3)
        markers['inactive'] = top_line

        r2 = res.x

        curve = factory.addCurveLoop([bottom_line, top_line])
    else:
        curve = factory.addCurveLoop([bottom_line])

    factory.synchronize()

    for key in markers.keys():
        gmsh.model.addPhysicalGroup(1, [markers[key]], markers[key])
        gmsh.model.setPhysicalName(1, markers[key], key)

    markers['bottom'] = gmsh.model.addPhysicalGroup(0, [bottom_point])
    markers['top'] = gmsh.model.addPhysicalGroup(0, [top_point])
    gmsh.model.setPhysicalName(0, bottom_point, "bottom")
    gmsh.model.setPhysicalName(0, top_point, "top")

    if phi < 0.999:
        gmsh.model.mesh.setTransfiniteCurve(top_line, N2 + 1, "Progression", r2)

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
    print(h, phi*(1. - r)/(1. - r**N)/2**num_refinements)

    partitioner = create_cell_partitioner(GhostMode.shared_facet)
    mesh_data = gmshio.model_to_mesh(
        gmsh.model, mesh_comm, model_rank, gdim=gdim, partitioner=partitioner
    )
    gmsh.finalize()

    with XDMFFile(mesh_data.mesh.comm, 'unstructured-mesh-%i.xdmf' % num_refinements, 'w') as file:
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



def make_gmsh_structured(N=10, phi=0.1, num_refinements=0, N2=90):
    # N is the number of elements in the active layer along the y-direction
    # N2 is the number of elements in the inactive layer along the y-direction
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

    with XDMFFile(domain.comm, 'structured-mesh-%i.xdmf' % num_refinements, 'w') as file:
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
