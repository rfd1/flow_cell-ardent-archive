# Submission Checklist

Manuscript package: `submission/` – build it with `make latex`, zip it with
`make submission-zip` (writes `artifacts/papers/tipm-submission.zip`).

- [x] PDF compiles.
- [x] Abstract is 150--250 words.
- [x] Keywords present.
- [ ] Article Highlights: 3 bullets present. The third runs ~118 characters
      ("Experimental outlet data calibrate spacer and membrane parameters,
      matching gas and water flows to 6.57 % and 5.92 %."), over the 85-character
      guidance. Author decision: shorten it, or confirm the limit does not apply.
- [x] Author-year references configured.
- [x] DOI links checked where available in cited references.
- [x] Statements and Declarations present (Funding, Competing Interests,
      Author Contributions, Commercial products, AI use). Data Availability,
      Code Availability, and Ethics approval were removed deliberately
      (2026-07-31): the author confirmed against the journal guidelines that
      they are optional for this submission. Do not re-add them.
- [x] Confidential markings removed from the submission source.
- [x] Table of contents removed from the submission source.
- [x] `twoside` dropped from both document classes.
- [x] Main text is a self-contained folder: `submission/` holds the manuscript,
      `references.bib`, `sn-jnl.cls`, `sn-basic.bst`, and flat copies of both
      included figures at one level. Proven by extracting
      `artifacts/papers/tipm-submission.zip` into an empty directory and running
      `pdflatex -> bibtex -> pdflatex -> pdflatex` there.
- [x] Main text is in the Springer Nature `sn-jnl` template with the Springer
      Basic author-year reference style.
- [ ] ORCID iDs entered in Editorial Manager. `sn-jnl` has no ORCID macro, so the
      corresponding-author iD (0000-0001-9925-5748) is recorded here rather than in
      the manuscript source; co-author iDs optional but recommended.
- [x] Funding and Competing Interests statements present (mandatory under
      Springer/TIPM "Statements and Declarations"; submissions without them are
      returned as incomplete). Both declare none: no funds, grants, or other
      support were received, and no relevant financial or non-financial
      interests exist. The same information must also be entered in Editorial
      Manager at submission, where it has to match the manuscript exactly.
- [ ] Figures legible at final journal size and not reliant only on color.
- [ ] Supplementary files identified (supplementary_information.pdf is the
      single supplementary file; confirm designation at submission).
- [ ] Suggested reviewers verified and entered in Editorial Manager (slate
      and 15-minute pre-submission check in `SUGGESTED_REVIEWERS.md`).

## Notes for Authors

- The main text uses the Springer Nature template:
  `\documentclass[pdflatex,sn-basic,referee]{sn-jnl}`. `sn-basic` without the
  `Numbered` option is the Springer Basic author-year style TIPM specifies, and
  `referee` gives the double line spacing Springer asks for at the review stage;
  drop it for a single-spaced copy. `sn-jnl.cls` and `sn-basic.bst` are vendored
  into `submission/` and included in the zip, as the class file requires and the
  submission system needs. Their upstream source, versions, and license are
  recorded under "Vendored template files" in `README.md`.
- The zip is source-only, six files: manuscript, bibliography, class, style, and
  the two figures. The journal compiles the PDF. `make verify-artifacts` checks
  that the `SUBMISSION_FILES` list in the `Makefile` still matches what the
  manuscript needs, so nothing can be dropped from the upload unnoticed.
- If the template ever has to be abandoned, commit `bce131c` is the same
  manuscript as a format-neutral `article`-class package.
- The manuscript and code use the exact dry-N2 gas balance (2026-07-12). The
  internal pre-submission review round diffed against `bd1104e`; the peer-review
  round diffs against the submission tag below.
- The submitted state is the annotated tag `submitted/tipm-2026-07-31` on commit
  `6cfb949`, which is what Editorial Manager received: the six `submission/`
  upload files, `cover_letter.tex`, and the supplementary information. It is the
  default `LATEXDIFF_BASE`, so `make latexdiff` builds the change-marked PDF that
  accompanies a response to reviewers. Do not move or delete the tag once
  reviewers hold a copy of that PDF; a revised submission gets its own tag
  (`submitted/tipm-<date>-r1`).
- `make latexdiff` needs the manuscript to exist at the same repo path in the base
  revision, so a base older than the 2026-07-31 move to `submission/` fails. For an
  older base, run
  `git show <base>:latex/manuscript_tipm.tex > old.tex && latexdiff old.tex submission/manuscript_tipm.tex`.
- Figure legibility and supplementary-file designation require human review
  before submission.
- The historical fit CSVs `fit-results-rational-*`/`fit-results-relative-*`
  under `artifacts/simulations/flow-cell-1d/compare_to_flow_cell/` predate the
  characteristic-flux convention fix in
  `experiments/compare_to_flow_cell/run_relative_bounded_refit.py` and
  `fit_legacy_1d_results.py` (their `pi_scale` columns are in feed-pressure
  units); the manuscript-cited capped-VGM fit artifacts were regenerated with
  the corrected outlet-pressure convention.
