DOC ?= flow-cell-1D.tex
LATEX_OUT_DIR ?= $(CURDIR)/artifacts/papers

.PHONY: latex latex-force latexdiff suite suite-dry-run tests

latex:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latexdiff:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_latexdiff.sh "$(CURDIR)/latex/$(DOC)"

suite:
	./scripts/run_flow_cell_1d_suite.sh

suite-dry-run:
	FLOWCELL_1D_DRY_RUN=1 ./scripts/run_flow_cell_1d_suite.sh

tests:
	pytest tests/unit -q
