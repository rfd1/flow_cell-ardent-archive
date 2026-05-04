Research Assets
===============

Most paper-specific inputs now live inside the owning paper project. The
``research/`` tree is reserved for miscellaneous notes and exploratory material
that has not been promoted into a paper-local workflow.

Data
----

``papers/flow-cell-1d/data/reference`` and ``papers/flow-cell-2d/data/reference``
   Reference datasets and fitting utilities used to study constitutive
   relationships. The ``gostick-2006-fig4*.csv`` files are tracked source
   datasets, and ``plot_pc_s_lms.py`` regenerates reference plots from them.

``papers/flow-cell-1d/data/compare_to_flow_cell`` and
``papers/flow-cell-2d/data/compare_to_flow_cell``
   Experimental datasets, supporting images, and helper modules for the
   flow-cell comparison study. The directory contains:

   - CSV snapshots from water-only, gas-only, and two-phase experiments.
   - PNG photos and diagrams that document hardware orientation and observed
     behavior.
   - Python helpers such as ``water.py``, ``water_n2.py``, and
     ``water_transverse.py`` that load and plot those tracked datasets.

Experiments
-----------

``papers/*/experiments/compare_to_flow_cell``
   Experiment-specific analysis and calibration scripts for matching the model
   to the tracked datasets. Highlights include:

   .. list-table::
      :header-rows: 1

      * - File
        - Purpose
      * - ``run.py``
        - 2D/memo simulation driver for the compare-to-flow-cell study.
      * - ``run_legacy_1d.py``
        - Legacy-1D simulation driver used by ``manuscript_tipm.tex``.
      * - ``plot_liquid_results.py``
        - Regenerates water-flow comparison figures from the tracked data.
      * - ``fit_two_phase_results.py``
        - Fits selected model scales against experimental observations.
      * - ``fit_legacy_1d_results.py``
        - Computes the legacy-1D parameter scales used by
          ``run_legacy_1d.py``.
      * - ``compare_legacy_1d.py``
        - Regenerates the legacy-1D parameter-identification figure for
          ``manuscript_tipm.tex``.
      * - ``papers/flow-cell-1d/scripts/run_flow_cell_1d_diagnostics.py``
        - Regenerates the legacy-1D nonlinear diagnostic logs behind
          ``test-results-k*.txt`` and the line-search figure in
          ``manuscript_tipm.tex``.
      * - ``get_gas_results.py``
        - Legacy gas-flow calibration helper retained for archived comparison
          work; the active memo path is ``run.py`` plus
          ``fit_two_phase_results.py``.
      * - ``compare.py`` and ``convergence.py``
        - Scratch analysis helpers for result inspection and refinement
          studies.
      * - ``TODO.md``
        - Local backlog and experiment notes kept near the study.

Papers and Slides
-----------------

``papers/``
   Active paper projects plus ``papers/archive`` for historical manuscripts,
   notes, slides, and superseded assets. See ``papers/README.md`` for the
   inventory.

``papers/archive/slides``
   Beamer slide decks for talks and conference presentations.

``papers/flow-cell-1d/figures``
   Tracked figures that are considered source assets for papers and slides.

``papers/flow-cell-2d/figures``
   Tracked source figures for the 2D/memo manuscript.

``papers/flow-cell-1d/assets``
   Editable PowerPoint or diagram source files used to create the tracked paper
   figures.

Relationship to ``artifacts/``
------------------------------

Paper-local ``data`` and ``figures`` directories store tracked inputs and
hand-maintained assets. Canonical regenerated outputs may be tracked under
``papers/*/artifacts`` when they are directly referenced by the manuscript;
exploratory outputs should remain under ignored scratch directories.
