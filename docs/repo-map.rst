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
   * - ``papers/flow-cell-1d/``
     - Self-contained 1D paper project: LaTeX, ``flowcell_1d``, scripts,
       experiments, tests, data, and artifacts.
   * - ``papers/flow-cell-2d/``
     - Self-contained 2D/memo paper project: LaTeX, ``flowcell_2d``, scripts,
       experiments, tests, data, and artifacts.
   * - ``papers/archive/``
     - Historical manuscripts, slides, notes, and superseded support material.
   * - ``scripts/``
     - Thin root-level build wrappers for LaTeX and docs compatibility.
   * - ``research/``
     - Miscellaneous notes and exploratory material that has not become part
       of a paper-local workflow.
   * - ``tools/``
     - Environment/bootstrap helpers.
   * - ``artifacts/``
     - Ignored scratch output root for exploratory runs.

Repository Conventions
----------------------

Package code vs. workflow code
   Reusable logic belongs in the owning paper package:
   ``papers/flow-cell-1d/src/flowcell_1d`` or
   ``papers/flow-cell-2d/src/flowcell_2d``. One-off orchestration and batch
   runs stay under that paper's ``scripts`` or ``experiments`` directory.

Tracked assets vs. generated assets
   Hand-maintained paper assets live beside the manuscript under
   ``papers/<project>/figures`` or ``papers/<project>/data``. Canonical
   referenced outputs may be tracked under ``papers/<project>/artifacts``.
   Root ``artifacts`` is ignored scratch output.

Fast tests vs. solver tests
   Pure logic and symbolic checks live under each paper's ``tests/unit``.
   Solver-heavy or PETSc-backed coverage lives under each paper's
   ``tests/integration`` and may use the ``slow`` marker.

Primary Entry Points
--------------------

The repo is designed around a few stable commands:

``make latex``
   Build ``papers/flow-cell-1d/latex/manuscript_tipm.tex`` into
   ``papers/flow-cell-1d/artifacts/papers``.

``make latex-flow-cell-2d``
   Build ``papers/flow-cell-2d/latex/flow-cell.tex`` into
   ``papers/flow-cell-2d/artifacts/papers``.

``make latexdiff``
   Build a ``latexdiff`` PDF for the selected manuscript against ``HEAD``.

``make docs``
   Bootstrap the local docs toolchain under ``artifacts/docs/.venv`` if needed
   and build the Sphinx site into ``artifacts/docs/html``.

``pytest papers/flow-cell-1d/tests/unit -q``
   Run the fast 1D correctness checks.

``pytest papers/flow-cell-2d/tests/unit -q``
   Run the fast 2D/memo correctness checks.

``./papers/flow-cell-1d/scripts/run_flow_cell_1d_convergence.py``
   Generate the primary legacy-1D convergence data for the active manuscript.
