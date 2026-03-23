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
   * - ``scripts/build_paper_docker.sh``
     - Docker-backed fallback when a local TeX toolchain is unavailable.
     - ``artifacts/papers/<document>.pdf``

Convergence and Solver Runs
---------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``scripts/run_convergence_suite.sh``
     - Runs the unstructured flow-cell convergence study for several polynomial
       orders and stores text logs.
     - ``artifacts/simulations/test-results-k*.txt``
   * - ``scripts/run_flow_cell_petsc_convergence.py``
     - PETSc-backed 1D convergence study, including solver diagnostics and
       optional plots.
     - Simulation CSVs and figures under ``artifacts/``
   * - ``scripts/run_flow_cell_unstructured_convergence.py``
     - Legacy unstructured full-model convergence workflow.
     - Simulation tables and figures under ``artifacts/``
   * - ``scripts/run_flow_cell_structured_convergence.py``
     - Structured-mesh analogue of the full-model convergence workflow.
     - Simulation tables and figures under ``artifacts/``
   * - ``scripts/run_gas_flow_convergence.py``
     - Gas-only convergence study against a refined reference solution.
     - Simulation tables under ``artifacts/simulations``
   * - ``scripts/run_liquid_water_convergence.py``
     - Liquid-water convergence study against a refined reference solution.
     - Simulation tables under ``artifacts/simulations``

Plotting and Utility Scripts
----------------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
     - Output
   * - ``scripts/plot_flowcell.py``
     - Reads convergence CSVs and produces publication-oriented convergence
       figures.
     - ``artifacts/figures``
   * - ``scripts/plot_test_results.py``
     - Parses convergence-suite logs and plots solver timing/behavior trends.
     - ``artifacts/figures``
   * - ``scripts/visualize_theta.py``
     - Solves a representative case and plots the saturation source term
       ``g(s)``.
     - ``artifacts/figures``
   * - ``scripts/format_latex_equations.py``
     - Rewrites equation labels in a LaTeX document to a consistent numbering
       scheme.
     - A rewritten ``.tex`` file specified by the caller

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
