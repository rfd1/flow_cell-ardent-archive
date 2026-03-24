Testing
=======

The repository uses pytest and splits tests by cost and scope.

Test Layout
-----------

.. list-table::
   :header-rows: 1

   * - Path
     - Purpose
   * - ``tests/conftest.py``
     - Adds ``src/`` to ``sys.path`` and sets shared environment defaults such
       as the HDF5 file-locking workaround.
   * - ``tests/unit/test_units.py``
     - Fast checks for unit-conversion helpers and their doctest examples.
   * - ``tests/unit/test_vgm.py``
     - Symbolic validation for the van Genuchten closure expressions and their
       derivatives.
   * - ``tests/unit/test_error.py``
     - Mesh-refinement checks for interpolation- and norm-based error helpers.
   * - ``tests/unit/test_hand_Gateau.py``
     - Gateaux derivative and Jacobian consistency checks.
   * - ``tests/unit/test_memo_flow_cell.py``
     - Public memo-solver API checks.
   * - ``tests/integration/test_memo_flow_cell_integration.py``
     - Active memo-solver integration coverage.
   * - ``tests/integration/test_flow_cell_2d_petsc_integration.py``
     - Cross-checks against the internal memo reference backend.

Running Tests
-------------

.. code-block:: bash

   pytest --collect-only -q
   pytest tests/unit -q
   pytest tests/unit/test_memo_flow_cell.py -q
   pytest tests/integration/test_memo_flow_cell_integration.py -q

Markers
-------

The repo defines a single ``slow`` marker for solver-heavy integration tests.
Use it when a test launches a full nonlinear solve or would be expensive to run
on every quick feedback cycle.
