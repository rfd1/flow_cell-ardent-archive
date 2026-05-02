Getting Started
===============

The repository is organized around two paper-local projects. Source, tests,
data, scripts, and canonical artifacts for each paper live together under
``papers/flow-cell-1d`` or ``papers/flow-cell-2d``. The quickest way to get
oriented is:

1. Install the package in editable mode with the dev dependencies:

   .. code-block:: bash

      python -m pip install -e ".[dev]"

2. Run the fast checks:

   .. code-block:: bash

      pytest papers/flow-cell-1d/tests/unit -q
      pytest papers/flow-cell-2d/tests/unit -q

3. Build the paper or slides:

   .. code-block:: bash

      make -C papers/flow-cell-1d latex
      make -C papers/flow-cell-2d latex
      make latexdiff

4. Build the Sphinx documentation site:

   .. code-block:: bash

      make docs

The HTML site is written to ``artifacts/docs/html``. The first docs build also
bootstraps a local Sphinx environment under ``artifacts/docs/.venv`` so it does
not need write access to the shared Python installation.

What Lives Where
----------------

``papers/flow-cell-1d/``
   Active 1D paper project, including ``flowcell_1d``, LaTeX, reproduction
   scripts, experiments, tests, data, figures, and artifacts.

``papers/flow-cell-2d/``
   2D/memo extension project, including ``flowcell_2d``, LaTeX, reproduction
   scripts, experiments, tests, data, figures, and artifacts.

``papers/archive/``
   Historical manuscripts, notes, slides, old scripts, and superseded assets.

``scripts/``
   Thin root-level wrappers for LaTeX and docs compatibility.

``research/``
   Miscellaneous notes and exploratory material that has not been promoted into
   a paper-local workflow.

``artifacts/``
   Ignored scratch output root. Canonical manuscript outputs live under
   ``papers/*/artifacts``.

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
     - ``pytest papers/flow-cell-1d/tests/unit papers/flow-cell-2d/tests/unit -q``
   * - Run the active memo integration test
     - ``pytest papers/flow-cell-2d/tests/integration/test_memo_flow_cell_integration.py -q``
   * - Build the default manuscript
     - ``make latex``
   * - Force a clean rebuild of the default manuscript
     - ``make latex-force``
   * - Build a diff against ``HEAD``
     - ``make latexdiff``
   * - Print reproduction suites
     - ``make suite-flow-cell-1d-dry-run && make suite-flow-cell-2d-dry-run``
   * - Build docs
     - ``make docs``

Generated Output Policy
-----------------------

The cleanup pass standardized output locations so routine runs do not dirty the
source tree:

``papers/*/artifacts``
   Canonical manuscript PDFs, referenced figures, and compact audit CSV/TXT
   files. Each paper artifact directory contains a ``MANIFEST.md``.

``artifacts``
   Exploratory meshes, logs, plots, LaTeX intermediates, and scratch outputs.
   This directory is ignored by Git.
