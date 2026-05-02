Getting Started
===============

The repository is organized so that source files stay under version control and
routine outputs land under ``artifacts/``. The quickest way to get oriented is:

1. Install the package in editable mode with the dev dependencies:

   .. code-block:: bash

      python -m pip install -e ".[dev]"

2. Run the fast checks:

   .. code-block:: bash

      pytest tests/unit -q
      pytest tests/integration/test_memo_flow_cell_integration.py -q

3. Build the paper or slides:

   .. code-block:: bash

      make latex
      make latexdiff
      ./scripts/build_paper.sh presentation-aiche.tex

4. Build the Sphinx documentation site:

   .. code-block:: bash

      make docs

The HTML site is written to ``artifacts/docs/html``. The first docs build also
bootstraps a local Sphinx environment under ``artifacts/docs/.venv`` so it does
not need write access to the shared Python installation.

What Lives Where
----------------

``papers/flow-cell-2d/src/flowcell_2d/``
   Reusable solver code, numerics helpers, plotting helpers, and path
   constants.

``tests/unit`` and ``tests/integration``
   Assertion-based test coverage, split between fast symbolic/unit checks and
   solver-focused integration tests.

``scripts/``
   Stable command-line entrypoints for convergence studies, plotting, and paper
   builds.

``research/``
   Versioned data, experiment notebooks/scripts, LaTeX manuscripts, and slide
   decks.

``artifacts/``
   Generated meshes, simulation tables, figures, and PDFs. This directory is
   ignored by Git.

Common Commands
---------------

.. list-table::
   :header-rows: 1

   * - Task
     - Command
   * - Install editable package
     - ``python -m pip install -e ".[dev]"``
   * - Collect pytest suite
     - ``pytest --collect-only -q``
   * - Run fast unit tests
     - ``pytest tests/unit -q``
   * - Run the active memo integration test
     - ``pytest tests/integration/test_memo_flow_cell_integration.py -q``
   * - Build the default manuscript
     - ``make latex``
   * - Force a clean rebuild of the default manuscript
     - ``make latex-force``
   * - Build a diff against ``HEAD``
     - ``make latexdiff``
   * - Build another manuscript or slide deck
     - ``./scripts/build_paper.sh <name>.tex``
   * - Build docs
     - ``make docs``

Generated Output Policy
-----------------------

The cleanup pass standardized output locations so routine runs do not dirty the
source tree:

``artifacts/meshes``
   Structured and unstructured mesh exports.

``artifacts/simulations``
   Convergence tables, solver logs, Paraview exports, and experiment CSVs.

``artifacts/figures``
   Regenerated PNG and PDF figures.

``artifacts/papers``
   Built manuscripts and slide decks.
