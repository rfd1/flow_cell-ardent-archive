Testing
=======

The repository uses pytest and splits tests by cost and scope.

Test Layout
-----------

.. list-table::
   :header-rows: 1

   * - Path
     - Purpose
   * - ``papers/flow-cell-1d/tests``
     - Unit and integration coverage for the active 1D paper workflow.
   * - ``papers/flow-cell-2d/tests``
     - Unit and integration coverage for the 2D/memo workflow.
   * - ``papers/*/tests/conftest.py``
     - Adds the paper-local ``src`` directory to ``sys.path`` and sets shared
       environment defaults such as the HDF5 file-locking workaround.

Running Tests
-------------

.. code-block:: bash

   pytest --collect-only -q
   pytest papers/flow-cell-1d/tests/unit -q
   pytest papers/flow-cell-2d/tests/unit -q
   pytest papers/flow-cell-2d/tests/integration/test_memo_flow_cell_integration.py -q

Markers
-------

The repo defines a single ``slow`` marker for solver-heavy integration tests.
Use it when a test launches a full nonlinear solve or would be expensive to run
on every quick feedback cycle.
