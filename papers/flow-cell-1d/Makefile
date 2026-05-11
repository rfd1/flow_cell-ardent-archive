DOC ?= manuscript_tipm.tex
SI_DOC ?= supplementary_information.tex
LATEX_OUT_DIR ?= $(CURDIR)/artifacts/papers
SIGMA_LABEL ?= manuscript-kirchhoff-capped-vgm-bm0p18-sc0p15-phi010

.PHONY: latex latex-si latex-force latexdiff suite suite-dry-run update-artifacts verify-artifacts tests

latex:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latex-si:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(SI_DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latexdiff:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_latexdiff.sh "$(CURDIR)/latex/$(DOC)"

suite:
	./scripts/run_flow_cell_1d_suite.sh

suite-dry-run:
	FLOWCELL_1D_DRY_RUN=1 ./scripts/run_flow_cell_1d_suite.sh

update-artifacts:
	./scripts/run_flow_cell_1d_manuscript_artifacts.sh

verify-artifacts:
	PYTHONPATH="$(CURDIR)/src$${PYTHONPATH:+:$$PYTHONPATH}" python3 scripts/verify_manuscript_artifacts.py --sigma-label "$(SIGMA_LABEL)"

tests:
	pytest tests/unit -q
