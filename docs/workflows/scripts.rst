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
   * - ``scripts/run_memo_manufactured_convergence.py``
     - Primary manufactured-solution validation driver for the memo backend and
       manuscript figures.
     - Manufactured error and rate CSVs under ``artifacts/simulations``
   * - ``scripts/run_flow_cell_unstructured_convergence.py``
     - Physical flow-cell mesh-sensitivity and solver-diagnostics workflow.
     - Simulation tables and figures under ``artifacts/``

Plotting and Utility Scripts
----------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``scripts/plot_flowcell.py``
     - Reads the physical-study convergence CSVs and produces mesh-sensitivity
       and bottom-velocity figures.
     - ``artifacts/figures``
   * - ``scripts/plot_memo_manufactured.py``
     - Reads the manufactured benchmark CSVs and produces the main validation
       error and solver-diagnostic figures.
     - ``artifacts/figures``
   * - ``scripts/format_latex_equations.py``
     - Rewrites equation labels in a LaTeX document to a consistent numbering
       scheme.
     - A rewritten ``.tex`` file specified by the caller

Legacy Solver Scripts
---------------------

Structured-mesh convergence, 1D PETSc runs, gas-only/liquid-only studies, and
older visualization helpers are still present in the repository, but they are
no longer part of the active memo workflow documented here.

Windows Helpers
---------------

``scripts/windows/make.bat``
   Convenience wrapper for local LaTeX builds on Windows hosts.

``scripts/windows/make-bibtex.bat``
   Convenience wrapper for bibliography-aware Windows LaTeX builds.

When to Move Logic Into ``src/flowcell``
----------------------------------------

If a script starts exposing reusable functions, data structures, or solver
building blocks that are shared by tests or multiple workflows, that logic
should move into ``src/flowcell`` and the script should become a thin wrapper.
