Scripts Reference
=================

Paper-specific scripts now live inside the owning paper project. The root
``scripts/`` directory only keeps thin build wrappers that are useful from the
repository root.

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
     - The owning paper's ``artifacts/papers/<document>.pdf``
   * - ``scripts/build_latexdiff.sh``
     - Builds a git-based ``latexdiff`` source inside the selected output
       directory and compiles a ``-latexdiff.pdf`` comparison document.
     - The owning paper's ``artifacts/papers/<document>-latexdiff.pdf``

Convergence and Solver Runs
---------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``papers/flow-cell-1d/scripts/run_flow_cell_1d_suite.sh``
     - Source-of-truth reproduction suite for ``manuscript_tipm.tex``.
     - ``papers/flow-cell-1d/artifacts``
   * - ``papers/flow-cell-2d/scripts/run_flow_cell_2d_suite.sh``
     - Source-of-truth reproduction suite for ``flow-cell.tex``.
     - ``papers/flow-cell-2d/artifacts``
   * - ``papers/flow-cell-2d/scripts/run_memo_manufactured_convergence.py``
     - Primary manufactured-solution validation driver for the memo backend and
       manuscript figures.
     - Policy-specific manufactured error, diagnostics, iteration-history,
       field-error, and rate CSVs under
       ``papers/flow-cell-2d/artifacts/simulations``
   * - ``papers/flow-cell-2d/scripts/run_flow_cell_unstructured_convergence.py``
     - Physical flow-cell mesh-sensitivity and solver-diagnostics workflow.
     - Policy-specific simulation tables, CSV sidecars, and figures under the
       2D paper artifact directory.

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
     - ``papers/flow-cell-2d/artifacts/figures``
   * - ``papers/flow-cell-2d/scripts/plot_memo_manufactured.py``
     - Reads the manufactured benchmark CSVs and produces the main validation
       error and solver-diagnostic figures.
     - ``papers/flow-cell-2d/artifacts/figures``

When to Move Logic Into a Paper Package
---------------------------------------

If a script starts exposing reusable functions, data structures, or solver
building blocks that are shared by tests or multiple workflows, that logic
should move into that paper's ``src`` package and the script should become a
thin wrapper.
