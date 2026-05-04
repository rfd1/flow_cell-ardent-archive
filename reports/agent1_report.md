# Agent 1 Report: Submission Compliance and LaTeX Packaging

## Files changed by Agent 1

- `papers/flow-cell-1d/latex/manuscript_tipm.tex` (new): submission-facing
  TeX source derived from the current 1D manuscript.
- `papers/flow-cell-1d/latex/references.bib`: added verified DOI/URL metadata
  for cited references and stable URLs for the newly cited Chen expanded mixed
  FEM papers.
- `papers/flow-cell-1d/artifacts/papers/manuscript_tipm.pdf` (new build
  artifact): compiled submission PDF.
- `SUBMISSION_CHECKLIST.md` (new): submission readiness checklist.
- `tasks/todo-submission-compliance-latex-packaging.md` (new): tracked task
  plan and verification status.
- `reports/agent1_report.md` (new): this report.

I did not intentionally edit `papers/flow-cell-1d/latex/flow-cell-1D.tex`,
`papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf`, `tasks/lessons.md`,
or the numerical/experimental artifacts listed in `git status`; those were
already dirty or appeared during parallel work.

Branch note: I created and worked on `agent/submission-format` as required.
During parallel work, the shared workspace branch was switched to
`agent/narrative-prose`. I attempted to switch back to `agent/submission-format`,
but Git blocked the switch because the modified tracked PDF
`papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf` would be overwritten. I
did not stash, force, or revert that unrelated file.

## Submission changes

- Removed confidential headers/footers and the table of contents from the
  submission source.
- Converted the numbered abstract section to an unnumbered `abstract`
  environment.
- Shortened the abstract to 216 words.
- Added 6 keywords and 3 Article Highlights (64, 73, and 66 characters).
- Added corresponding author email and ORCID placeholders without inventing
  values.
- Added `Statements and Declarations` placeholders for funding, competing
  interests, author contributions, data availability, code availability, and
  ethics approval.
- Switched the submission source to `natbib` author-year citations with
  `plainnat`, which alphabetizes printed references and emits DOI fields.
- Added method citations to the existing Chen expanded mixed FEM references and
  retained generalized saddle-point references already present in the draft.
- Disabled visible hyperlink boxes with `hyperref`'s `hidelinks` option.
- Replaced the lone `\paragraph` heading with a `\subsection`, keeping the
  hierarchy within section/subsection levels.
- Fixed one caption capitalization inconsistency ("As Figure ...").

## Build status

- Build command: `make -C papers/flow-cell-1d latex DOC=manuscript_tipm.tex`
- Result: success.
- Output PDF:
  `papers/flow-cell-1d/artifacts/papers/manuscript_tipm.pdf`
- Post-merge refresh on `main`: after Agents 2--4 were merged, the submission
  source was refreshed from the stabilized `flow-cell-1D.tex`, the submission
  wrapper was reapplied, and the PDF was rebuilt successfully on May 4, 2026.
  The refreshed abstract is 221 words.
- Final log scan found no unresolved citations, no unresolved references, and
  no fatal LaTeX errors.
- Remaining log warnings are float-placement changes (`h`/`!h` to `ht`) and
  underfull vboxes on figure-heavy pages.
- `pdftotext` and `pdfinfo` are not installed in this environment, so I could
  not perform a PDF text extraction check; source and build-log checks were
  used instead.

## Commands run

All commands were run from `/workspace-flowcell` unless noted.

| Command | Status / notes |
| --- | --- |
| `git status` | Success. Initial branch was `agent/numerics-repro`; worktree already dirty with modified `flow-cell-1D.pdf`, modified `tasks/lessons.md`, and many untracked artifacts. |
| `ls` | Success. Listed repo root. |
| `find . -maxdepth 3 -type f \| sort \| sed -n '1,200p'` | Success. Required startup inventory. |
| `git branch --list` | Success. `agent/submission-format` did not exist. |
| `test -f tasks/lessons.md && sed -n '1,200p' tasks/lessons.md || true` | Success. Reviewed project lessons. |
| `find papers -maxdepth 5 -type f \( -name '*.tex' -o -name '*.bib' -o -name '*.bst' -o -name '*.cls' -o -name '*.sty' -o -name 'Makefile' -o -name 'latexmkrc' -o -name '*.pdf' \) \| sort` | Success. Located TeX/Bib/build/PDF files. |
| `git switch -c agent/submission-format` | Success. Created required Agent 1 branch. |
| `sed -n '1,220p' papers/flow-cell-1d/Makefile` | Success. Identified repo LaTeX target. |
| `sed -n '1,260p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected preamble/front matter. |
| `find . -type f \( -iname '*springer*' -o -iname 'sn-jnl.cls' -o -iname '*.cls' -o -iname '*.bst' -o -iname '*.sty' \) \| sort` | Success. No Springer Nature class/template found. |
| `rg --files papers/flow-cell-1d \| sort \| sed -n '1,240p'` | Success. Located figure/data/code-generation files. |
| `rg -n "\(documentclass|...)" papers/flow-cell-1d/latex/flow-cell-1D.tex` | Failed with regex parse error; reran with separate `-e` patterns. |
| `tail -n 180 papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected ending/appendix. |
| `wc -l papers/flow-cell-1d/latex/flow-cell-1D.tex papers/flow-cell-1d/latex/references.bib` | Success. Source sizes recorded. |
| `rg -n "^@|doi\s*=|DOI|url\s*=|URL" papers/flow-cell-1d/latex/references.bib` | Success. DOI/URL coverage scan. |
| `rg -n -e '\\documentclass' ... papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Located submission blockers and citation commands. |
| `sed -n '760,1040p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected mixed FEM section. |
| `sed -n '1040,1340p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected numerical section. |
| `sed -n '1340,1660p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected convergence/parameter section. |
| `sed -n '1660,1805p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected bibliography position. |
| `sed -n '1805,1885p' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected appendix. |
| `sed -n '1,220p' scripts/build_paper.sh` | Success. Confirmed latexmk/bibtex build behavior. |
| `sed -n '1,220p' papers/flow-cell-1d/latex/references.bib` | Success. Inspected bibliography. |
| `sed -n '220,420p' papers/flow-cell-1d/latex/references.bib` | Success. Inspected bibliography. |
| `kpsewhich plainnat.bst && sh -c 'grep -n "doi" "$(kpsewhich plainnat.bst)" \| sed -n "1,80p"'` | Success. Confirmed `plainnat` emits DOI fields. |
| `kpsewhich sn-jnl.cls || true` | Success. No installed Springer `sn-jnl.cls` found. |
| `rg -n -F '\\cite{' papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Found all current citation commands. |
| `rg -n "includegraphics|graphicspath|label\{fig:|caption\{" papers/flow-cell-1d/latex/flow-cell-1D.tex` | Success. Inspected figure paths/captions. |
| `sed -n '60,94p' papers/flow-cell-1d/latex/flow-cell-1D.tex \| detex \| wc -w` | Success. Original abstract count was 262 words. |
| `rg -n -F '\\ucolor' ...`, `rg -n -F '\\textcolor' ...`, `rg -n -F 'Ardent Confidential' ...`, `rg -n -F '\\url' ...` | Success. Checked unused color command, confidential strings, and URL use. |
| `cp papers/flow-cell-1d/latex/flow-cell-1D.tex papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Created submission source copy before patching. |
| `nl -ba papers/flow-cell-1d/latex/manuscript_tipm.tex \| sed -n '1,125p'` | Success. Inspected new source before front-matter patch. |
| `rg -n -F '\\cite{' papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success before citation conversion; later returned no matches after conversion. |
| `nl -ba papers/flow-cell-1d/latex/manuscript_tipm.tex \| sed -n '675,725p;1740,1775p;2050,2070p'` | Success. Inspected citation/declaration/heading patch locations. |
| `sed -n '/\\begin{abstract}/,/\\end{abstract}/p' papers/flow-cell-1d/latex/manuscript_tipm.tex \| detex \| wc -w` | Success. Final abstract count is 216 words. |
| `rg -n -e 'Ardent Confidential' -e '\\tableofcontents' -e '\\section\{Abstract\}' -e '\\paragraph' -e 'hidelinks' -e '\\bibliographystyle' papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Only `hidelinks` and `plainnat` remain. |
| `awk '/\\item /{s=$0; sub(/^.*\\item /,"",s); print length(s), s}' papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Highlight lengths are 64, 73, 66. |
| `rg -n -e '^\\s*\\section' -e '^\\s*\\subsection' -e '^\\s*\\subsubsection' -e '^\\s*\\paragraph' papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Heading hierarchy is section/subsection only. |
| `rg -n -e '\\includegraphics' -e '\\graphicspath' papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Figure paths are relative/local. |
| `rg -n -e 'doi\s*=|url\s*=' papers/flow-cell-1d/latex/references.bib` | Success. DOI/URL metadata scan. |
| `git diff -- papers/flow-cell-1d/latex/manuscript_tipm.tex papers/flow-cell-1d/latex/references.bib \| sed -n '1,260p'` | Success. Diff sanity pass. |
| `test -f SUBMISSION_CHECKLIST.md && sed -n '1,200p' SUBMISSION_CHECKLIST.md || true` | Success. Checklist did not previously exist. |
| `make -C papers/flow-cell-1d latex DOC=manuscript_tipm.tex` | Success. Built `manuscript_tipm.pdf`; repeated after final caption capitalization change. |
| `rg -n "LaTeX Warning|Package natbib Warning|undefined|Error|Overfull|Underfull|changed|Rerun" papers/flow-cell-1d/artifacts/papers/manuscript_tipm.log` | Success. First scan showed only expected rerun/float/underfull warnings; final scan showed no unresolved refs/citations. |
| `pdftotext papers/flow-cell-1d/artifacts/papers/manuscript_tipm.pdf - \| rg ...` | Failed: `pdftotext` not installed. |
| `sed -n '1,220p' papers/flow-cell-1d/artifacts/papers/manuscript_tipm.bbl` | Success. Verified author-year, alphabetized references and DOI/URL output. |
| `pdfinfo papers/flow-cell-1d/artifacts/papers/manuscript_tipm.pdf \| sed -n '1,80p'` | Failed: `pdfinfo` not installed. |
| `command -v mutool || command -v qpdf || command -v gs || command -v python3` | Success. Only Python was available among these tools. |
| `strings papers/flow-cell-1d/artifacts/papers/manuscript_tipm.pdf \| rg -n ...` | Success but not useful for text proof because PDF text is compressed; only metadata matched. |
| `python3 - <<'PY' ... importlib.util.find_spec(...) ... PY` | Success. `pypdf`, `PyPDF2`, `fitz`, and `pdfminer` were not installed. |
| `command -v pdftoppm || command -v convert || command -v gm || true` | Success. No PDF/image conversion tools found. |
| `rg -n "as figure|As figure|figure~|Figure~" papers/flow-cell-1d/latex/manuscript_tipm.tex` | Success. Found and fixed one lowercase caption phrase. |
| `git diff --check -- papers/flow-cell-1d/latex/references.bib` | Success. No whitespace errors in the tracked BibTeX diff. |
| `git diff --stat` | Success. Output includes unrelated parallel-agent modifications because the worktree is shared. |
| `git status --short` | Success. Shows Agent 1 files plus unrelated dirty files/untracked artifacts. |
| `git diff -- papers/flow-cell-1d/latex/references.bib \| sed -n '1,220p'` | Success. Reviewed bibliography diff. |
| `git status --short --branch` | Success. Showed the shared workspace on `agent/narrative-prose` after parallel branch switching. |
| `git branch --list` | Success. Confirmed `agent/submission-format` still exists. |
| `git switch agent/submission-format` | Failed safely. Git refused because modified `papers/flow-cell-1d/artifacts/papers/flow-cell-1D.pdf` would be overwritten. |

Read-only subagents used:

- `Kepler`: inspected TeX/build/template/front-matter blockers.
- `Curie`: inspected bibliography/citations/DOI coverage and method references.

External checks used for reference metadata:

- Numdam pages for Chen's expanded mixed FEM papers:
  `https://www.numdam.org/item/M2AN_1998__32_4_479_0/` and
  `https://www.numdam.org/item/M2AN_1998__32_4_501_0/`.
- DOI lookup/search results for van Genuchten (1980):
  `10.2136/sssaj1980.03615995004400050002x`.
- DOI lookup/search results for Mualem (1976):
  `10.1029/WR012i003p00513`.

## Remaining issues

- No official Springer Nature template/class was found in the repository or TeX
  installation. The submission source is a clean `article`-class package; the
  authors should migrate it to the official Springer Nature template if
  Transport in Porous Media requires that exact class at submission.
- Declarations, corresponding author email, and ORCID iDs are placeholders.
- Figure legibility and color independence need human review at final journal
  size. I did not regenerate figures.
- Supplementary files are not yet identified.
- PDF text-extraction tools were unavailable, so I could not independently scan
  the compiled PDF text for confidential markings. The submission source and log
  no longer contain the confidential strings.

## Items requiring Rob/coauthor decision

- Confirm the short title and the shortened abstract.
- Supply corresponding author email and any ORCID iDs.
- Finalize funding, competing interests, author contributions, data
  availability, code availability, and ethics approval statements.
- Decide whether to disclose AI assistance/tool use according to Springer
  Nature and coauthor policy.
- Confirm which data, code, figures, logs, and generated artifacts should be
  submitted as source/supplementary material.
- Decide whether to remove uncited `.bib` entries such as the duplicate `Boffi`
  entry; they are not printed by BibTeX in the submission build.

## Scientific-content note

No data, fitted parameters, numerical results, or experimental values were
changed. Substantive text changes were limited to submission compliance:
shortening the abstract while preserving the stated scientific meaning, adding
method citations to existing bibliography entries, changing citation commands to
author-year form, and adding placeholder declarations.

## AI/tool-use disclosure note

This package was prepared with AI assistance for formatting, LaTeX packaging,
reference-style conversion, and compliance checks. Human authors should decide
whether and how to disclose that assistance under Springer Nature and
institutional policies.
