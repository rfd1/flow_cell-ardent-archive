Repo Map
========

Top-Level Layout
----------------

.. list-table::
   :header-rows: 1

   * - Path
     - Purpose
   * - ``README.md``
     - Short human-facing repo overview and common commands.
   * - ``pyproject.toml``
     - Python packaging metadata, optional dependencies, and pytest
       configuration.
   * - ``Makefile``
     - Convenience targets for paper builds and Sphinx docs.
   * - ``papers/flow-cell-2d/src/flowcell_2d/``
     - Reusable Python package.
   * - ``tests/``
     - Unit and integration coverage.
   * - ``scripts/``
     - Stable workflow entrypoints.
   * - ``research/``
     - Versioned data, experiments, and paper sources.
   * - ``tools/``
     - Environment/bootstrap helpers.
   * - ``artifacts/``
     - Generated output root.

Repository Conventions
----------------------

Package code vs. workflow code
   Reusable logic belongs in ``papers/flow-cell-2d/src/flowcell_2d``. One-off orchestration and batch
   runs stay under ``scripts`` or ``research/experiments``.

Tracked assets vs. generated assets
   Hand-maintained figures, CSV snapshots, manuscripts, and slide sources stay
   under ``research``. Generated meshes, plots, logs, and PDFs belong in
   ``artifacts``.

Fast tests vs. solver tests
   Pure logic and symbolic checks live under ``tests/unit``. Solver-heavy or
   PETSc-backed coverage lives under ``tests/integration`` and may use the
   ``slow`` marker.

Primary Entry Points
--------------------

The repo is designed around a few stable commands:

``make latex``
   Build ``papers/flow-cell-1d/latex/flow-cell-1D.tex`` into
   ``artifacts/papers``.

``make DOC=flow-cell.tex latex``
   Build the preserved 2D/memo manuscript into ``artifacts/papers``.

``make latexdiff``
   Build a ``latexdiff`` PDF for the selected manuscript against ``HEAD``.

``make docs``
   Bootstrap the local docs toolchain under ``artifacts/docs/.venv`` if needed
   and build the Sphinx site into ``artifacts/docs/html``.

``pytest tests/unit -q``
   Run the fast correctness checks.

``pytest tests/integration/test_memo_flow_cell_integration.py -q``
   Run a representative solver-backed regression test.

``./papers/flow-cell-1d/scripts/run_flow_cell_1d_convergence.py``
   Generate the primary legacy-1D convergence data for the active manuscript.
