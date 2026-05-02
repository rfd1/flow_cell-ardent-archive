"""PyVista visualizations for scalar and vector finite-element fields."""

import pyvista
from dolfinx.fem import functionspace, Function
from dolfinx.plot import vtk_mesh


pyvista.start_xvfb()


def plot_quantity(V, u, symbol):
    p = pyvista.Plotter(window_size=[800, 800])
    if (V.ufl_element().degree == 0):
        # interpolate into P1
        P1 = functionspace(V.mesh, ("Lagrange", 1))
        w = Function(P1)
        w.interpolate(u)
        grid = pyvista.UnstructuredGrid(*vtk_mesh(P1))
        grid.point_data[symbol] = w.x.array.real
    else:
        grid = pyvista.UnstructuredGrid(*vtk_mesh(V))
        grid.point_data[symbol] = u.x.array.real
    grid.set_active_scalars(symbol)
    p.add_text(symbol)
    p.add_mesh(grid, show_edges=False)
    p.show_bounds()
    p.view_xy()
    p.show_axes()
    if not pyvista.OFF_SCREEN:
        p.show()
    else:
        p.screenshot(symbol + ".png")
    p.close()


def plot_components_ofvector(Vi, U, symbol):
    """

    Parameters
    ----------
    Vi : _type_
        functionspace for each element of vector
    U : _type_
        vector function space
    symbol : str
        name of vector
    """
    symbol0 = symbol + " " + "sub(0)"
    symbol1 = symbol + " " + "sub(1)"

    # make first grid
    if (Vi.ufl_element().degree == 0):
        # interpolate into P1
        P1 = functionspace(Vi.mesh, ("Lagrange", 1))
        w = Function(P1)
        w.interpolate(U.sub(0))
        grid = pyvista.UnstructuredGrid(*vtk_mesh(P1))
        grid.point_data[symbol0] = w.x.array.real
        grid2 = pyvista.UnstructuredGrid(*vtk_mesh(P1))
    else:
        cells, types, x = vtk_mesh(*vtk_mesh(Vi))
        grid = pyvista.UnstructuredGrid(cells, types, x)
        grid.point_data[symbol0] = U.sub(0).collapse().x.array
        grid2 = pyvista.UnstructuredGrid(cells, types, x)

    grid.set_active_scalars(symbol0)

    pl = pyvista.Plotter()
    pl.add_text(symbol + " " + "sub(0)")
    pl.add_mesh(grid, show_edges=True, show_scalar_bar=True)

    pl.view_xy()
    pl.show_bounds()
    pl.show_axes()

    pl.show()
    pl.close()

    if (Vi.ufl_element().degree == 0):
        # interpolate into P1
        w.interpolate(U.sub(1))
        grid2.point_data[symbol1] = w.x.array.real
    else:
        grid2.point_data[symbol1] = U.sub(1).collapse().x.array

    grid2.set_active_scalars(symbol1)

    pl2 = pyvista.Plotter()
    pl2.add_text(symbol + " " + "sub(1)")
    pl2.add_mesh(grid2, show_edges=True, show_scalar_bar=True)
    pl2.show_bounds()
    pl2.show_axes()
    pl2.view_xy()

    pl2.show()
    pl2.close()


def plot_components_ofvector_vo(Vi, U, symbol):
    """

    Parameters
    ----------
    Vi : _type_
        functionspace for each element of vector
    U : _type_
        vector function space
    symbol : str
        name of vector
    """
    symbol0 = symbol + "(0)"
    symbol1 = symbol + "(1)"

    # make first grid
    # interpolate into P1
    P1 = functionspace(Vi.mesh, ("Lagrange", 1))
    w = Function(P1)
    w.interpolate(U.sub(0))
    grid = pyvista.UnstructuredGrid(*vtk_mesh(P1))
    grid.point_data[symbol0] = w.x.array.real
    grid2 = pyvista.UnstructuredGrid(*vtk_mesh(P1))
    # if (Vi.ufl_element().degree == 0):
    # else:
    #     cells, types, x = vtk_mesh(*vtk_mesh(Vi))
    #     grid = pyvista.UnstructuredGrid(cells, types, x)
    #     grid.point_data[symbol0] = U.sub(0).collapse().x.array
    #     grid2 = pyvista.UnstructuredGrid(cells, types, x)

    grid.set_active_scalars(symbol0)

    pl = pyvista.Plotter()
    pl.add_text(symbol0)
    pl.add_mesh(grid, show_edges=False, show_scalar_bar=True)

    pl.view_xy()
    pl.show_bounds()
    pl.show_axes()

    pl.show()
    pl.close()

    w.interpolate(U.sub(1))
    grid2.point_data[symbol1] = w.x.array.real

    grid2.set_active_scalars(symbol1)

    pl2 = pyvista.Plotter()
    pl2.add_text(symbol1)
    pl2.add_mesh(grid2, show_edges=False, show_scalar_bar=True)
    pl2.show_bounds()
    pl2.show_axes()
    pl2.view_xy()

    pl2.show()
    pl2.close()
