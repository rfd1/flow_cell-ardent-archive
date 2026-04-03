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
      * - ``plot_liquid_results.py``
        - Regenerates water-flow comparison figures from the tracked data.
      * - ``fit_two_phase_results.py``
        - Fits selected model scales against experimental observations.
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
   LaTeX manuscripts, including the primary ``flow-cell.tex`` paper, older
   manuscript snapshots retained for reference, and ``references.bib``. See
   ``research/papers/manuscripts/README.md`` for the active/supporting/archival
   inventory.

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
that reruns do not create noise in Git.
