Research Assets
===============

The ``research/`` tree keeps versioned inputs and hand-maintained assets that
support the model and accompanying papers.

Data
----

``research/data/reference``
   Reference datasets and fitting utilities used to study constitutive
   relationships. The ``gostick-2006-fig4*.csv`` files are tracked source
   datasets, and ``plot_pc_s_lms.py`` regenerates reference plots from them.

``research/data/compare_to_flow_cell``
   Experimental datasets, supporting images, and helper modules for the
   flow-cell comparison study. The directory contains:

   - CSV snapshots from water-only, gas-only, and two-phase experiments.
   - PNG photos and diagrams that document hardware orientation and observed
     behavior.
   - Python helpers such as ``water.py``, ``water_n2.py``, and
     ``water_transverse.py`` that load and plot those tracked datasets.

Experiments
-----------

``research/experiments/compare_to_flow_cell``
   Experiment-specific analysis and calibration scripts for matching the model
   to the tracked datasets. Highlights include:

   .. list-table::
      :header-rows: 1

      * - File
        - Purpose
      * - ``run.py``
        - Main simulation driver for the compare-to-flow-cell study.
      * - ``run_legacy_1d.py``
        - Legacy-1D simulation driver used by ``flow-cell-1D.tex``.
      * - ``plot_liquid_results.py``
        - Regenerates water-flow comparison figures from the tracked data.
      * - ``fit_two_phase_results.py``
        - Fits selected model scales against experimental observations.
      * - ``fit_legacy_1d_results.py``
        - Computes the legacy-1D parameter scales used by
          ``run_legacy_1d.py``.
      * - ``compare_legacy_1d.py``
        - Regenerates the legacy-1D parameter-identification figure for
          ``flow-cell-1D.tex``.
      * - ``scripts/run_flow_cell_1d_diagnostics.py``
        - Regenerates the legacy-1D nonlinear diagnostic logs behind
          ``test-results-k*.txt`` and the line-search figure in
          ``flow-cell-1D.tex``.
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

``research/papers/manuscripts``
   LaTeX manuscripts, including the primary ``flow-cell-1D.tex`` paper, the
   preserved ``flow-cell.tex`` 2D/memo manuscript, older manuscript snapshots
   retained for reference, and ``references.bib``. See
   ``research/papers/manuscripts/README.md`` for the active/supporting/future/
   archival inventory.

``research/papers/slides``
   Beamer slide decks for talks and conference presentations.

``research/papers/figures``
   Tracked figures that are considered source assets for papers and slides.

``research/papers/assets``
   Editable PowerPoint or diagram source files used to create the tracked paper
   figures.

Relationship to ``artifacts/``
------------------------------

``research`` stores tracked inputs and hand-maintained assets. Regenerated
figures, simulation CSVs, and built PDFs should be written to ``artifacts`` so
that reruns do not create noise in Git. In the legacy 1D workflow, only the
manuscript-default runs keep the historical paper filenames; exploratory runs
write suffixed artifact names so they do not silently replace the canonical
paper assets.
