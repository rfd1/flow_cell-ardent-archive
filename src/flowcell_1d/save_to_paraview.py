"""Paraview export helpers for scalar, mixed, and time-series outputs."""

from mpi4py import MPI
from pathlib import Path
from dolfinx.io import VTXWriter, XDMFFile
import ufl
from dolfinx.fem import assemble_scalar, form
from basix.ufl import element
from dolfinx.fem import functionspace, Function

from flowcell_1d.paths import SIMULATION_ARTIFACTS_DIR, ensure_dir


results_folder = ensure_dir(SIMULATION_ARTIFACTS_DIR / "paraview")


def save_vtk(u, filename: str, name=None):
    if name is not None:
        u.name = name
    with VTXWriter(MPI.COMM_WORLD,
                   results_folder/filename,
                   [u],
                   engine="BP4") as vtx:
        vtx.write(0.0)


def save_mixed_feed(kls, wh, path=None):
    """Save mixed function space

    Note
    ----
    The first subspace must be the RT space,
    the second subspace must be the discontinuous
    polynomial space.
    Currently saves to one file name,
    overwriting the same files if in same directory.

    Parameters
    ----------
    kls : src.Gen2a
        class containing problem data
    wh : Function
        function space
    path : Path
        directory in which to save results
    """
    if path is None:
        path = results_folder
    path.mkdir(exist_ok=True, parents=True)

    Uh, Ph = wh.split()
    file = path/"Pf-mixed.xdmf"
    with XDMFFile(kls.mesh.comm, file, "w") as f:
        f.write_mesh(kls.mesh)
        f.write_function(Ph)

    file = path/"mesh-mixed.xdmf"
    with XDMFFile(kls.mesh.comm, file, "w") as f:
        f.write_mesh(kls.mesh)

    n_x = ufl.unit_vector(0, 2)
    n_y = ufl.unit_vector(1, 2)
    Uf_x = ufl.dot(Uh, n_x)
    Uf_y = ufl.dot(Uh, n_y)
    U_in = assemble_scalar(form(Uf_x*kls.dGl))
    U_out = assemble_scalar(form(Uf_x*kls.dGr))
    U_top = assemble_scalar(form(Uf_y*kls.dGt))
    U_bottom = assemble_scalar(form(Uf_y*kls.dGb))
    print("Ux_in: ", U_in)
    print("Ux_out: ", U_out)
    print("Uy_top: ", U_top)
    print("Uy_bottom: ", U_bottom)

    # create U to interpolate to
    u = element("Discontinuous Lagrange", kls.mesh.basix_cell(), 2, shape=(2,))
    U = functionspace(kls.mesh, u)
    f = Function(U)
    f.interpolate(Uh)

    file = path/"Uf-mixed.bp"
    with VTXWriter(kls.mesh.comm, file, [f], "BP4") as f:
        f.write(0.0)


def save_mixed_expanded(kls, wh, path=None,
                        Pname="Pl-mixed",
                        Vname="Vl-mixed",
                        Uname="Ul-mixed"):
    """Save mixed function space for liquid

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space
    Currently saves to one file name,
    overwriting the same files if in same directory.

    Parameters
    ----------
    kls : src.Gen2a
        class containing problem data
    wh : Function
        function space
    path : _type_
        directory in which to save results
    Pname: str, optional
        name for pressure output file
    Vname : str, optional
        name for velocity (gradient of pressure) output file
    Uname : str, optional
        name for flux
    """
    if path is None:
        path = results_folder
    path.mkdir(exist_ok=True, parents=True)
    Ph, Vh, Uh = wh.split()

    print("Average pressure on bottom: ", assemble_scalar(form(Ph*kls.dGb)))
    print("Average pressure on top: ", assemble_scalar(form(Ph*kls.dGt)))
    print("Average pressure on left: ", assemble_scalar(form(Ph*kls.dGl)))
    print("Average pressure on right: ", assemble_scalar(form(Ph*kls.dGr)))

    file = path/("%s.xdmf" % Pname)
    with XDMFFile(kls.mesh.comm, file, "w") as f:
        f.write_mesh(kls.mesh)
        f.write_function(Ph)

    u = element("Discontinuous Lagrange",
                kls.mesh.basix_cell(),
                Vh.function_space.ufl_element().degree,
                shape=(2,))
    U = functionspace(kls.mesh, u)
    fun = Function(U)
    fun.interpolate(Uh)
    file = path/("%s.bp" % Vname)
    with VTXWriter(kls.mesh.comm, file, [fun], "BP4") as f:
        f.write(0.0)

    n_x = ufl.unit_vector(0, 2)
    n_y = ufl.unit_vector(1, 2)
    Uf_x = ufl.dot(Uh, n_x)
    Uf_y = ufl.dot(Uh, n_y)
    print("Ux_left: ", assemble_scalar(form(Uf_x*kls.dGl)))
    print("Ux_right: ", assemble_scalar(form(Uf_x*kls.dGr)))
    print("Uy_top: ", assemble_scalar(form(Uf_y*kls.dGt)))
    print("Uy_bottom: ", assemble_scalar(form(Uf_y*kls.dGb)))

    # create U to interpolate to
    u = element("Discontinuous Lagrange",
                kls.mesh.basix_cell(), 2,
                shape=(2,))
    U = functionspace(kls.mesh, u)
    f = Function(U)
    f.interpolate(Uh)

    file = path/("%s.bp" % Uname)
    with VTXWriter(kls.mesh.comm, file, [f], "BP4") as f:
        f.write(0.0)
