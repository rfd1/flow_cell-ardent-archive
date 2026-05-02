Scripts Reference
=================

The ``scripts/`` directory contains stable entrypoints for repeated workflows.
They are intentionally separated from the reusable ``flowcell`` package so that
batch runs, plotting jobs, and paper builds do not leak assumptions into the
library code.

Paper Build Scripts
-------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``scripts/build_paper.sh``
     - Resolves a manuscript or slide deck by name and builds it with
       ``latexmk`` or ``pdflatex``.
     - ``artifacts/papers/<document>.pdf``
   * - ``scripts/build_latexdiff.sh``
     - Builds a git-based ``latexdiff`` source under ``artifacts/papers/latexdiff``
       and compiles a ``-latexdiff.pdf`` comparison document.
     - ``artifacts/papers/<document>-latexdiff.pdf``

Convergence and Solver Runs
---------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``scripts/run_convergence_suite.sh``
     - Legacy suite wrapper for older convergence runs.
     - ``artifacts/simulations/test-results-k*.txt``
   * - ``papers/flow-cell-2d/scripts/run_memo_manufactured_convergence.py``
     - Primary manufactured-solution validation driver for the memo backend and
       manuscript figures.
     - Policy-specific manufactured error, diagnostics, iteration-history,
       field-error, and rate CSVs under ``artifacts/simulations``
   * - ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``
     - Physical flow-cell mesh-sensitivity and solver-diagnostics workflow.
     - Policy-specific simulation tables, CSV sidecars, and figures under
       ``artifacts/``

Plotting and Utility Scripts
----------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``papers/flow-cell-2d/scripts/plot_flowcell.py``
     - Reads the physical-study convergence CSVs and produces mesh-sensitivity
       and bottom-velocity figures.
     - ``artifacts/figures``
   * - ``papers/flow-cell-2d/scripts/plot_memo_manufactured.py``
     - Reads the manufactured benchmark CSVs and produces the main validation
       error and solver-diagnostic figures.
     - ``artifacts/figures``
   * - ``scripts/format_latex_equations.py``
     - Rewrites equation labels in a LaTeX document to a consistent numbering
       scheme.
     - A rewritten ``.tex`` file specified by the caller

Legacy Solver Scripts
---------------------

The files below are retained for historical comparison work. They are not part
of the active memo workflow and still depend on legacy solver modules.

.. list-table::
   :header-rows: 1

   * - File
     - Historical role
     - Active replacement
   * - ``scripts/run_convergence_suite.sh``
     - Older wrapper for convergence-study batches.
     - ``papers/flow-cell-2d/scripts/run_memo_manufactured_convergence.py`` and
       ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``
   * - ``scripts/run_flow_cell_structured_convergence.py``
     - Older structured-mesh full-model convergence study.
     - ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``
   * - ``scripts/run_flow_cell_petsc_convergence.py``
     - Older 1D PETSc convergence study.
     - ``papers/flow-cell-2d/scripts/run_memo_manufactured_convergence.py`` for validation or
       ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py`` for physical-study
       diagnostics
   * - ``scripts/run_gas_flow_convergence.py``
     - Older gas-only convergence study.
     - No direct manuscript replacement; keep only for archived comparison work
   * - ``scripts/run_liquid_water_convergence.py``
     - Older liquid-only convergence study.
     - No direct manuscript replacement; keep only for archived comparison work
   * - ``scripts/visualize_theta.py``
     - Older visualization helper built on ``flowcell_1d.flow_cell``.
     - ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``,
       ``papers/flow-cell-2d/scripts/plot_flowcell.py``, and ``scripts/visualize_memo_mesh.py``

Windows Helpers
---------------

``scripts/windows/make.bat``
   Convenience wrapper for local LaTeX builds on Windows hosts.

``scripts/windows/make-bibtex.bat``
   Convenience wrapper for bibliography-aware Windows LaTeX builds.

When to Move Logic Into ``papers/flow-cell-2d/src/flowcell_2d``
----------------------------------------

If a script starts exposing reusable functions, data structures, or solver
building blocks that are shared by tests or multiple workflows, that logic
should move into ``papers/flow-cell-2d/src/flowcell_2d`` and the script should become a thin wrapper.
