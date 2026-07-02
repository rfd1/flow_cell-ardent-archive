# Submission Checklist

Manuscript package: `latex/manuscript_tipm.tex`

- [x] PDF compiles.
- [x] Abstract is 150--250 words.
- [x] Keywords present.
- [x] Article Highlights present (4 bullets, each <= 85 characters).
- [x] Author-year references configured.
- [x] DOI links checked where available in cited references.
- [x] Statements and Declarations present (Funding, Competing Interests,
      Author Contributions, Data Availability, Code Availability, Ethics,
      Commercial products, AI use) — placeholder text marked with
      `%% TODO(author)` comments requires author confirmation.
- [x] Confidential markings removed from the submission source.
- [x] Table of contents removed from the submission source.
- [x] `twoside` dropped from both document classes.
- [ ] ORCID iDs: placeholder for the corresponding author needs the real iD;
      co-author iDs optional but recommended.
- [ ] Figures legible at final journal size and not reliant only on color.
- [ ] Supplementary files identified (supplementary_information.pdf is the
      single supplementary file; confirm designation at submission).

## Notes for Authors

- No official Springer Nature `sn-jnl.cls` template was found in the repository.
  The submission source is a cleaned `article`-class package; TIPM accepts
  format-neutral initial submissions, so migration to `sn-jnl` is deferred to
  a revision if the journal requires it. The bibliography still uses
  `plainnat`; switch to a Springer author-year `.bst` (e.g. `spbasic`) if
  requested at submission.
- Funding, competing interests, author contributions, data availability, code
  availability, and the corresponding-author ORCID are placeholders marked
  `%% TODO(author)` in the Statements and Declarations section.
- Figure legibility and supplementary-file designation require human review
  before submission.
- The historical fit CSVs `fit-results-rational-*`/`fit-results-relative-*`
  under `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/` predate the
  characteristic-flux convention fix in
  `experiments/compare_to_flow_cell/run_relative_bounded_refit.py` and
  `fit_legacy_1d_results.py` (their `pi_scale` columns are in feed-pressure
  units); the manuscript-cited capped-VGM fit artifacts were regenerated with
  the corrected outlet-pressure convention.
