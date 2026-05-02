Tooling
=======

This page documents the repo-level files that support packaging, automation,
and environment setup.

Root Configuration
------------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
   * - ``README.md``
     - Short front door to the project for humans browsing the repo.
   * - ``pyproject.toml``
     - Packaging metadata, dependency groups, and pytest configuration.
   * - ``Makefile``
     - Thin wrappers around paper and docs builds.
   * - ``.github/workflows/python-app.yml``
     - Continuous-integration entrypoint for test automation.
   * - ``.gitignore``
     - Keeps generated outputs, caches, and LaTeX intermediates out of Git.

Bootstrap Helpers
-----------------

.. list-table::
   :header-rows: 1

   * - File
     - Role
   * - ``tools/setup.sh``
     - Bootstraps the DOLFINx runtime hints, package install, and Python
       dependencies used by CI and local solver runs.
   * - ``tools/build_latex.sh``
     - Installs the LaTeX toolchain used for paper and slide builds.

Documentation Build
-------------------

The Sphinx source lives in ``docs/`` and the HTML build is written to
``artifacts/docs/html``.

.. code-block:: bash

   python -m pip install -e ".[docs]"
   make docs

Paper Build
-----------

The paper build is intentionally separate from the docs build so the Sphinx
site stays light and reproducible:

.. code-block:: bash

   make latex
   make latex-flow-cell-2d
   make latexdiff LATEXDIFF_BASE=HEAD~1
   ./scripts/build_paper.sh memo-new-linearization.tex
