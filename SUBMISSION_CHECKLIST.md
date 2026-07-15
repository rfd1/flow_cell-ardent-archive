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
      Commercial products, AI use) – placeholder text marked with
      `%% TODO(author)` comments requires author confirmation.
- [x] Confidential markings removed from the submission source.
- [x] Table of contents removed from the submission source.
- [x] `twoside` dropped from both document classes.
- [x] ORCID iDs: corresponding-author iD entered (0000-0001-9925-5748);
      co-author iDs optional but recommended.
- [x] Funding and Competing Interests statements restored after review
      (mandatory under Springer/TIPM "Statements and Declarations";
      submissions without them are returned as incomplete). The same
      information must also be entered in Editorial Manager at submission.
- [ ] Figures legible at final journal size and not reliant only on color.
- [ ] Supplementary files identified (supplementary_information.pdf is the
      single supplementary file; confirm designation at submission).
- [ ] Suggested reviewers verified and entered in Editorial Manager (slate
      and 15-minute pre-submission check in `SUGGESTED_REVIEWERS.md`).

## Notes for Authors

- No official Springer Nature `sn-jnl.cls` template was found in the repository.
  The submission source is a cleaned `article`-class package; TIPM accepts
  format-neutral initial submissions, so migration to `sn-jnl` is deferred to
  a revision if the journal requires it. The bibliography still uses
  `plainnat`; switch to a Springer author-year `.bst` (e.g. `spbasic`) if
  requested at submission.
- Funding, competing interests, author contributions, data availability, and
  code availability carry `%% TODO(author)` confirmation comments in the
  Statements and Declarations section; the corresponding-author ORCID is
  entered. The manuscript and code now use the exact dry-N2 gas balance
  (2026-07-12); the latexdiff base for the review round is `bd1104e`.
- Figure legibility and supplementary-file designation require human review
  before submission.
- The historical fit CSVs `fit-results-rational-*`/`fit-results-relative-*`
  under `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/` predate the
  characteristic-flux convention fix in
  `experiments/compare_to_flow_cell/run_relative_bounded_refit.py` and
  `fit_legacy_1d_results.py` (their `pi_scale` columns are in feed-pressure
  units); the manuscript-cited capped-VGM fit artifacts were regenerated with
  the corrected outlet-pressure convention.
