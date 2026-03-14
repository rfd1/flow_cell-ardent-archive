"""Error norms and refinement-based comparison helpers for solver outputs."""

from dolfinx import default_scalar_type
from dolfinx.fem import (Function, functionspace, form, assemble_scalar,
                         create_interpolation_data)
from mpi4py import MPI
import numpy as np
import ufl
from basix.ufl import element, mixed_element


def error_L2nodal_refined(u1, u2, ord=None):
    """Ord=None means 2-norm for vectors, Ord=`np.inf` means max(abs(x))"""
    V1 = u1.function_space
    V2 = u2.function_space
    indices1 = np.arange(V1.dofmap.index_map.size_global, dtype=np.int32)
    indices2 = np.zeros_like(indices1, dtype=np.int32)
    coords1 = V1.tabulate_dof_coordinates()
    coords2 = V2.tabulate_dof_coordinates()
    assert len(coords1) <= len(coords2), "Too few coordinates in V2"
    for i, val in enumerate(indices1):
        indices2[i] = np.argmin(np.linalg.norm(coords1[i] - coords2, axis=1))
        erri = coords1[i] - coords2[indices2[i]]
        assert np.linalg.norm(erri) < np.sqrt(np.finfo(np.float64).eps), "Error too large"
    err = u1.x.array[indices1] - u2.x.array[indices2]
    return np.linalg.norm(err, ord=ord)


def error_L2nodal_refined_coarse(ucoarse, u1, u2, ord=None):
    """
    Here we only look at the errors with respect to the coordinates of
    the most coarse mesh.
    
    Ord=None means 2-norm for vectors, Ord=`np.inf` means max(abs(x))"""
    Vcoarse = ucoarse.function_space
    V1 = u1.function_space
    V2 = u2.function_space
    indices_coarse = np.arange(Vcoarse.dofmap.index_map.size_global, dtype=np.int32)
    indices1 = np.zeros_like(indices_coarse, dtype=np.int32)
    indices2 = np.zeros_like(indices_coarse, dtype=np.int32)
    coords_coarse = Vcoarse.tabulate_dof_coordinates()
    coords1 = V1.tabulate_dof_coordinates()
    coords2 = V2.tabulate_dof_coordinates()
    assert len(coords1) >= len(coords_coarse), "Too few coordinates in coarse"
    assert len(coords1) <= len(coords2), "Too few coordinates in V2"
    for i, val in enumerate(coords_coarse):
        indices1[i] = np.argmin(np.linalg.norm(coords_coarse[i] - coords1, axis=1))
        indices2[i] = np.argmin(np.linalg.norm(coords_coarse[i] - coords2, axis=1))
        erri = coords1[indices1[i]] - coords2[indices2[i]]
        assert np.linalg.norm(erri) < np.sqrt(np.finfo(np.float64).eps), "Error too large"
        erri = coords_coarse[i] - coords2[indices2[i]]
        assert np.linalg.norm(erri) < np.sqrt(np.finfo(np.float64).eps), "Error too large"
    err = u1.x.array[indices1] - u2.x.array[indices2]
    return np.sqrt(np.sum(err*err))/np.sum(np.ones_like(err))
    # return np.linalg.norm(err, ord=np.inf)


def error_L2_refined(uh, uh_refined, degree_raise=3, dx=None):
    """Evaluate L2 error

    Parameters
    ----------
    uh : dolfinx.fem.function.Function
        discretized solution
    uh_refined : dolfinx.fem.function.Function
        discretized solution of refined mesh
    degree_raise : int, optional
        degree to raise function space by in interpolation, by default 3

    Returns
    -------
    float
        global l2 error
    """
    # Create higher order function space
    degree = uh_refined.function_space.ufl_element().degree
    family = uh_refined.function_space.ufl_element().family_name
    mesh = uh_refined.function_space.mesh
    W = functionspace(mesh, (family, degree + degree_raise))
    # Interpolate approximate solution
    u_W = Function(W)

    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)
    interpolation_data = create_interpolation_data(
        W, uh.function_space, cells
    )
    u_W.interpolate_nonmatching(uh, cells,
                                interpolation_data=interpolation_data)

    # Interpolate refined solution
    u_r_W = Function(W)
    u_r_W.interpolate(uh_refined)

    # Compute the error in the higher order function space
    e_W = Function(W)
    e_W.x.array[:] = u_W.x.array - u_r_W.x.array

    if dx is None:
        dx = ufl.dx

    # Integrate the error
    error = form(ufl.inner(e_W, e_W) * dx)
    error_local = assemble_scalar(error)
    error_global = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global)


def E_HQ_refined(wh: Function, wh_refined: Function,
                 degree_raise=3):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the RT space,
    the second subspace must be the discontinuous
    polynomial space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    """
    # create mixed element with higher degree
    sigmah_refined, uh_refined = wh_refined.split()
    mesh = wh_refined.function_space.mesh

    deg_RT = sigmah_refined.function_space.ufl_element().degree
    family_RT = sigmah_refined.function_space.ufl_element().family_name

    deg_DG = uh_refined.function_space.ufl_element().degree
    family_DG = uh_refined.function_space.ufl_element().family_name

    Q_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    P_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                   discontinuous=True)
    V_el = mixed_element([Q_el, P_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution
    w_V = Function(V)
    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)

    w_V.sub(0).interpolate_nonmatching(
        wh.sub(0),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(0), wh.function_space.sub(0), cells
        )
    )
    w_V.sub(1).interpolate_nonmatching(
        wh.sub(1),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(1), wh.function_space.sub(1), cells
        )
    )

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.sub(0).interpolate(wh_refined.sub(0))
    w_r_V.sub(1).interpolate(wh_refined.sub(1))

    # Compute the L2 error in the higher order function space
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_r_V.x.array
    error = form(ufl.dot(e_V, e_V) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)

    # Integrate the error
    e_sigma_W = e_V.sub(0)
    error = form(ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global_L2 + error_global_div)


def E_HQ_analytical(wh: Function, kls, degree_raise=3):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the RT space,
    the second subspace must be the discontinuous
    polynomial space

    Parameters
    ----------
    wh : Function
        function space
    kls : object
        klass for analytical solution
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    """
    # create mixed element with higher degree
    sigmah, uh = wh.split()
    mesh = wh.function_space.mesh

    deg_RT = sigmah.function_space.ufl_element().degree
    family_RT = sigmah.function_space.ufl_element().family_name

    deg_DG = uh.function_space.ufl_element().degree
    family_DG = uh.function_space.ufl_element().family_name

    Q_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    P_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise)
    V_el = mixed_element([Q_el, P_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution onto higher degree
    w_V = Function(V)
    w_V.sub(0).interpolate(wh.sub(0))
    w_V.sub(1).interpolate(wh.sub(1))

    # Interpolate exact solution
    w_ex_V = Function(V)
    w_ex_V.sub(0).interpolate(kls.sigma_interpolate)
    w_ex_V.sub(1).interpolate(kls.u_exact)

    # Compute the L2 error in the higher order function space
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_ex_V.x.array
    error = form(ufl.dot(e_V, e_V) * ufl.dx)
    # NOTE: same answer with commented below
    # error = form(
    #     ufl.dot(e_V.sub(0), e_V.sub(0)) * ufl.dx
    #     + ufl.inner(e_V.sub(1), e_V.sub(1)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)

    # Integrate the error
    e_sigma_W = e_V.sub(0)
    error = form(ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global_L2 + error_global_div)


def error_H1_refined(uh, uh_refined, degree_raise=3):
    """Evaluate H1 error

    Note
    ----
    This is the seminorm for H1 not the actual H1 norm

    TODO: does this account for H1 errors

    Parameters
    ----------
    uh : dolfinx.fem.function.Function
        discretized solution
    uh_refined : dolfinx.fem.function.Function
        discretized solution of refined mesh
    degree_raise : int, optional
        degree to raise function space by in interpolation, by default 3

    Returns
    -------
    float
        global H1 error
    """
    # Create higher order function space
    degree = uh_refined.function_space.ufl_element().degree
    family = uh_refined.function_space.ufl_element().family_name
    mesh = uh_refined.function_space.mesh
    W = functionspace(mesh, (family, degree + degree_raise))
    # Interpolate approximate solution
    u_W = Function(W)

    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)
    interpolation_data = create_interpolation_data(
        W, uh.function_space, cells
    )
    u_W.interpolate_nonmatching(uh, cells,
                                interpolation_data=interpolation_data)

    # Interpolate refined solution
    u_r_W = Function(W)
    u_r_W.interpolate(uh_refined)

    # Compute the error in the higher order function space
    e_W = Function(W)
    e_W.x.array[:] = u_W.x.array - u_r_W.x.array

    # Integrate the error
    error = form(ufl.dot(ufl.grad(e_W), ufl.grad(e_W)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global)


def error_L2(uh, kls, degree_raise=3):
    """Evaluate L2 error

    Parameters
    ----------
    uh : dolfinx.fem.function.Function
        discretized solution
    kls : ManufacturedSolution
        manufactured solution
    degree_raise : int, optional
        degree to raise function space by in interpolation, by default 3

    Returns
    -------
    float
        global l2 error
    """
    # Create higher order function space
    degree = uh.function_space.ufl_element().degree
    family = uh.function_space.ufl_element().family_name
    mesh = uh.function_space.mesh
    W = functionspace(mesh, (family, degree + degree_raise))
    # Interpolate approximate solution
    u_W = Function(W)
    u_W.interpolate(uh)

    # Interpolate exact solution, special handling if exact solution
    # is a ufl expression or a python lambda function
    u_ex_W = Function(W)
    u_ex_W.interpolate(kls.u_exact)

    # Compute the error in the higher order function space
    e_W = Function(W)
    e_W.x.array[:] = u_W.x.array - u_ex_W.x.array

    # Integrate the error
    error = form(ufl.inner(e_W, e_W) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global)


def error_infinity(uh, kls):
    """Evaluate infinity norm

    Parameters
    ----------
    uh : dolfinx.fem.function.Function
        discretized solution
    kls : _type_
        _description_

    Returns
    -------
    float
        global infininty norm
    """
    # Create higher order function space
    mesh = uh.function_space.mesh

    u_ex_V = Function(uh.function_space)
    u_ex_V.interpolate(kls.u_exact)

    error_local = np.max(np.abs(uh.x.array - u_ex_V.x.array))
    error_global = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global)


def E_flux_refined(wh: Function, wh_refined: Function,
                   degree_raise=3):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    """
    # create mixed element with higher degree
    Ph_refined, Vh_refined, Uh_refined = wh_refined.split()
    mesh = wh_refined.function_space.mesh

    deg_RT = Uh_refined.function_space.ufl_element().degree
    family_RT = Uh_refined.function_space.ufl_element().family_name

    deg_DG = Ph_refined.function_space.ufl_element().degree
    family_DG = Ph_refined.function_space.ufl_element().family_name

    Q_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                   discontinuous=True)
    Q2_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                    discontinuous=True, shape=(2,))
    H_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    V_el = mixed_element([Q_el, Q2_el, H_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution
    w_V = Function(V)
    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)

    w_V.sub(0).interpolate_nonmatching(
        wh.sub(0),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(0), wh.function_space.sub(0), cells
        )
    )
    w_V.sub(1).interpolate_nonmatching(
        wh.sub(1),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(1), wh.function_space.sub(1), cells
        )
    )
    w_V.sub(2).interpolate_nonmatching(
        wh.sub(2),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(2), wh.function_space.sub(2), cells
        )
    )

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.sub(0).interpolate(wh_refined.sub(0))
    w_r_V.sub(1).interpolate(wh_refined.sub(1))
    w_r_V.sub(2).interpolate(wh_refined.sub(2))

    # Compute the the H(div) error
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_r_V.x.array
    e_sigma_W = e_V.sub(2)
    error = form(
        ufl.dot(e_sigma_W, e_sigma_W)*ufl.dx +
        ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global_div)


def E_HQQ2_refined(wh: Function, wh_refined: Function,
                   degree_raise=3):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    """
    # create mixed element with higher degree
    Ph_refined, Vh_refined, Uh_refined = wh_refined.split()
    mesh = wh_refined.function_space.mesh

    deg_RT = Uh_refined.function_space.ufl_element().degree
    family_RT = Uh_refined.function_space.ufl_element().family_name

    deg_DG = Ph_refined.function_space.ufl_element().degree
    family_DG = Ph_refined.function_space.ufl_element().family_name

    Q_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                   discontinuous=True)
    Q2_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                    discontinuous=True, shape=(2,))
    H_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    V_el = mixed_element([Q_el, Q2_el, H_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution
    w_V = Function(V)
    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)

    w_V.sub(0).interpolate_nonmatching(
        wh.sub(0),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(0), wh.function_space.sub(0), cells
        )
    )
    w_V.sub(1).interpolate_nonmatching(
        wh.sub(1),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(1), wh.function_space.sub(1), cells
        )
    )
    w_V.sub(2).interpolate_nonmatching(
        wh.sub(2),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(2), wh.function_space.sub(2), cells
        )
    )

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.sub(0).interpolate(wh_refined.sub(0))
    w_r_V.sub(1).interpolate(wh_refined.sub(1))
    w_r_V.sub(2).interpolate(wh_refined.sub(2))

    # Compute the L2 error in the higher order function space
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_r_V.x.array
    error = form(
        ufl.dot(e_V.sub(0), e_V.sub(0)) * ufl.dx
        + ufl.dot(e_V.sub(2), e_V.sub(2)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)

    # Add the divergence error
    e_sigma_W = e_V.sub(2)
    error = form(ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W)) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global_L2 + error_global_div)


def E_fluxonly_not_mixed_space(Uh: Function, Uh_refined: Function,
                               degree_raise=3, L2=True):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    L2 : bool, optional
        L2 norm or divergenc eof L2 norm, defautlt o Lt
    """
    # create mixed element with higher degree
    mesh = Uh_refined.function_space.mesh
    deg_RT = Uh_refined.function_space.ufl_element().degree
    family_RT = Uh_refined.function_space.ufl_element().family_name
    H_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    V = functionspace(mesh, H_el)

    # Interpolate approximate solution
    w_V = Function(V)

    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)
    interpolation_data = create_interpolation_data(
        V, Uh.function_space, cells
    )
    w_V.interpolate_nonmatching(Uh, cells,
                                interpolation_data=interpolation_data)

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.interpolate(Uh_refined)

    # Compute the L2 error in the higher order function space
    e_sigma_W = Function(V)
    e_sigma_W.x.array[:] = w_V.x.array - w_r_V.x.array

    if L2:
        error = form(
            ufl.dot(e_sigma_W, e_sigma_W) * ufl.dx)
        error_local = assemble_scalar(error)
        error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)
        return np.sqrt(error_global_L2)
    else:
        # return divergence error
        error = form(ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W))
                     * ufl.dx)
        error_local = assemble_scalar(error)
        error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
        return np.sqrt(error_global_div)


def E_L2squaredonly(wh: Function, wh_refined: Function,
                    degree_raise=3):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    L2 : bool, optional
        L2 norm or divergenc eof L2 norm, defautlt o Lt
    """
    # create mixed element with higher degree
    Ph_refined, Vh_refined, Uh_refined = wh_refined.split()
    mesh = wh_refined.function_space.mesh

    deg_RT = Uh_refined.function_space.ufl_element().degree
    family_RT = Uh_refined.function_space.ufl_element().family_name

    deg_DG = Ph_refined.function_space.ufl_element().degree
    family_DG = Ph_refined.function_space.ufl_element().family_name

    Q_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                   discontinuous=True)
    Q2_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                    discontinuous=True, shape=(2,))
    H_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    V_el = mixed_element([Q_el, Q2_el, H_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution
    w_V = Function(V)

    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)

    w_V.sub(0).interpolate_nonmatching(
        wh.sub(0),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(0), wh.function_space.sub(0), cells
        )
    )
    w_V.sub(1).interpolate_nonmatching(
        wh.sub(1),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(1), wh.function_space.sub(1), cells
        )
    )
    w_V.sub(2).interpolate_nonmatching(
        wh.sub(2),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(2), wh.function_space.sub(2), cells
        )
    )

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.sub(0).interpolate(wh_refined.sub(0))
    w_r_V.sub(1).interpolate(wh_refined.sub(1))
    w_r_V.sub(2).interpolate(wh_refined.sub(2))

    # Compute the L2 error in the higher order function space
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_r_V.x.array
    e_sigma_W = e_V.sub(1)

    error = form(
        ufl.dot(e_sigma_W, e_sigma_W) * ufl.dx)
    error_local = assemble_scalar(error)
    error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)
    return np.sqrt(error_global_L2)


def E_fluxonly(wh: Function, wh_refined: Function,
               degree_raise=3, L2=True):
    """Compute errors for mixed function space

    Note
    ----
    The first subspace must be the pressure space
    (discontinuous polynomial),
    the second subspace must be the velocity space
    (gradient of pressure),
    and the third subspace must be the RT space

    Parameters
    ----------
    wh : Function
        function space
    wh_refined : Function
        refined, mixed function space
    degree_raise : int, optional
        degree to try to raise each function space, by default 3
    L2 : bool, optional
        L2 norm or divergenc eof L2 norm, defautlt o Lt
    """
    # create mixed element with higher degree
    Ph_refined, Vh_refined, Uh_refined = wh_refined.split()
    mesh = wh_refined.function_space.mesh

    deg_RT = Uh_refined.function_space.ufl_element().degree
    family_RT = Uh_refined.function_space.ufl_element().family_name

    deg_DG = Ph_refined.function_space.ufl_element().degree
    family_DG = Ph_refined.function_space.ufl_element().family_name

    Q_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                   discontinuous=True)
    Q2_el = element(family_DG, mesh.basix_cell(), deg_DG+degree_raise,
                    discontinuous=True, shape=(2,))
    H_el = element(family_RT, mesh.basix_cell(), deg_RT+degree_raise)
    V_el = mixed_element([Q_el, Q2_el, H_el])

    V = functionspace(mesh, V_el)

    # Interpolate approximate solution
    w_V = Function(V)

    fine_mesh_cell_map = mesh.topology.index_map(mesh.topology.dim)
    num_cells = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells = np.arange(num_cells, dtype=np.int32)

    w_V.sub(0).interpolate_nonmatching(
        wh.sub(0),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(0), wh.function_space.sub(0), cells
        )
    )
    w_V.sub(1).interpolate_nonmatching(
        wh.sub(1),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(1), wh.function_space.sub(1), cells
        )
    )
    w_V.sub(2).interpolate_nonmatching(
        wh.sub(2),
        cells,
        interpolation_data=create_interpolation_data(
            V.sub(2), wh.function_space.sub(2), cells
        )
    )

    # Interpolate refined solution
    w_r_V = Function(V)
    w_r_V.sub(0).interpolate(wh_refined.sub(0))
    w_r_V.sub(1).interpolate(wh_refined.sub(1))
    w_r_V.sub(2).interpolate(wh_refined.sub(2))

    # Compute the L2 error in the higher order function space
    e_V = Function(V)
    e_V.x.array[:] = w_V.x.array - w_r_V.x.array
    e_sigma_W = e_V.sub(2)

    if L2:
        error = form(
            ufl.dot(e_sigma_W, e_sigma_W) * ufl.dx)
        error_local = assemble_scalar(error)
        error_global_L2 = mesh.comm.allreduce(error_local, op=MPI.SUM)
        return np.sqrt(error_global_L2)
    else:
        # Add the divergence error
        error = form(ufl.inner(ufl.div(e_sigma_W), ufl.div(e_sigma_W))
                     * ufl.dx)
        error_local = assemble_scalar(error)
        error_global_div = mesh.comm.allreduce(error_local, op=MPI.SUM)
        return np.sqrt(error_global_div)


class Error:
    def __init__(self, n: int, L2_quantities=None, H1_quantities=None):
        self.L2_quantities = L2_quantities
        if self.L2_quantities is None:
            self.L2_quantities = [
                "Pf_k", "cfo_k", "Tf_k",
                "Pg_k", "cgo_k", "Tg_k", "s_k"
            ]
        self.H1_quantities = H1_quantities
        if self.H1_quantities is None:
            self.H1_quantities = [
                "Pf_k", "Pg_k", "s_k"
            ]
        self.n = n
        self.L2_errors = {
            key: np.zeros(n, dtype=default_scalar_type)
            for key in self.L2_quantities
        }
        self.H1_errors = {
            key: np.zeros(n, dtype=default_scalar_type)
            for key in self.H1_quantities
        }
        self.hs = np.zeros(n, dtype=np.float64)

    def compute(self, N: int, i: int, kls1, kls2):
        self.hs[i] = 1./N
        for key in self.L2_quantities:
            self.L2_errors[key][i] = error_L2_refined(
                getattr(kls1, key), getattr(kls2, key)
            )
        for key in self.H1_quantities:
            self.H1_errors[key][i] = error_H1_refined(
                getattr(kls1, key), getattr(kls2, key)
            )

    def print(self):
        hs = self.hs
        for key, values in self.L2_errors.items():
            rs = np.log(values[1:]/values[:-1])/np.log(hs[1:]/hs[:-1])
            rates = " ".join(list(f"{i:.4f}" for i in rs))
            print(f"L2 error for {key} = {rates}")
        for key, values in self.H1_errors.items():
            rs = np.log(values[1:]/values[:-1])/np.log(hs[1:]/hs[:-1])
            rates = " ".join(list(f"{i:.4f}" for i in rs))
            print(f"H1 error for {key} = {rates}")
