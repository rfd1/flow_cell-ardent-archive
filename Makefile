DOC ?= manuscript_tipm.tex
SI_DOC ?= supplementary_information.tex
LATEX_OUT_DIR ?= $(CURDIR)/artifacts/papers

# Self-contained main-text package uploaded to Editorial Manager. The manuscript
# compiles inside this directory, so its aux/log/bbl/pdf land here too, and a zip
# of SUBMISSION_FILES is everything the journal needs to rebuild the PDF.
SUBMISSION_DIR ?= $(CURDIR)/submission
SUBMISSION_PDF ?= $(SUBMISSION_DIR)/$(DOC:.tex=.pdf)
SUBMISSION_ZIP ?= $(LATEX_OUT_DIR)/tipm-submission.zip
SUBMISSION_FILES ?= \
	$(DOC) \
	references.bib \
	sn-jnl.cls \
	sn-basic.bst \
	flow-cell-sketch.png \
	parameter-identification-results-capped-vgm-bm0p18-sc0p15-relative-w10-final.png

SIGMA_LABEL ?= manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010
# Baseline for the peer-review round: the annotated tag on the state uploaded to
# Editorial Manager. `make latexdiff` then shows exactly what a reviewer's copy of
# the manuscript would gain. Override for a different pair, e.g.
# `make latexdiff LATEXDIFF_BASE=<rev>`.
LATEXDIFF_BASE ?= submitted/tipm-2026-07-31
LATEXDIFF_OPTIONS ?= --math-markup=off --disable-citation-markup --graphics-markup=none --type=CFONT --subtype=SAFE --floattype=FLOATSAFE

# Path to a local rfd1/revision-skills checkout, used by the revise-for-review skill sync.
# Override on the command line, e.g. `make update-skill REVISION_SKILLS=~/src/revision-skills`.
REVISION_SKILLS ?= ../revision-skills

.PHONY: latex latex-si latex-force latex-bibtex bibtex latexdiff submission-zip suite suite-dry-run suite-flow-cell-1d suite-flow-cell-1d-dry-run update-artifacts verify-artifacts tests check-skill update-skill

latex:
	LATEX_OUT_DIR="$(SUBMISSION_DIR)" ./scripts/build_paper.sh "$(SUBMISSION_DIR)/$(DOC)"
	mkdir -p "$(LATEX_OUT_DIR)"
	cp "$(SUBMISSION_PDF)" "$(LATEX_OUT_DIR)/$(DOC:.tex=.pdf)"

latex-si:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ./scripts/build_paper.sh "$(CURDIR)/latex/$(SI_DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 $(MAKE) latex

latex-bibtex:
	$(MAKE) latex-force

bibtex: latex-bibtex

latexdiff:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" LATEXDIFF_BASE="$(LATEXDIFF_BASE)" LATEXDIFF_OPTIONS="$(LATEXDIFF_OPTIONS)" ./scripts/build_latexdiff.sh "$(SUBMISSION_DIR)/$(DOC)"

# Package the main text for upload. Sources only: the journal compiles the PDF.
# python3 -m zipfile stores basenames, so every file lands at the archive root.
submission-zip:
	mkdir -p "$(LATEX_OUT_DIR)"
	rm -f "$(SUBMISSION_ZIP)"
	cd "$(SUBMISSION_DIR)" && python3 -m zipfile -c "$(SUBMISSION_ZIP)" $(SUBMISSION_FILES)
	@echo "Wrote $(SUBMISSION_ZIP)"

suite:
	./scripts/run_flow_cell_1d_suite.sh

suite-dry-run:
	FLOWCELL_1D_DRY_RUN=1 ./scripts/run_flow_cell_1d_suite.sh

suite-flow-cell-1d: suite

suite-flow-cell-1d-dry-run: suite-dry-run

update-artifacts:
	./scripts/run_flow_cell_1d_manuscript_artifacts.sh

verify-artifacts:
	PYTHONPATH="$(CURDIR)/src$${PYTHONPATH:+:$$PYTHONPATH}" python3 scripts/verify_manuscript_artifacts.py --sigma-label "$(SIGMA_LABEL)"

tests:
	pytest tests/unit -q

# Report whether the vendored revise-for-review skill matches REVISION_SKILLS (no changes).
check-skill:
	./scripts/sync-revise-skill.sh --check "$(REVISION_SKILLS)"

# Re-vendor the revise-for-review skill from REVISION_SKILLS, then review + commit + push.
update-skill:
	./scripts/sync-revise-skill.sh "$(REVISION_SKILLS)"
