DOC ?= flow-cell-1D.tex
LATEXDIFF_BASE ?= HEAD
DOCS_BUILD_DIR ?= artifacts/docs
DOCS_SCRIPT ?= ./scripts/build_docs.sh

.PHONY: latex latex-force latexdiff latex-flow-cell latex-flow-cell-1d latex-flow-cell-2d latex-wellposedness latex-new-linearization docs docs-clean

latex:
	./scripts/build_paper.sh "$(DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 ./scripts/build_paper.sh "$(DOC)"

latexdiff:
	LATEXDIFF_BASE="$(LATEXDIFF_BASE)" ./scripts/build_latexdiff.sh "$(DOC)"

latex-flow-cell:
	./scripts/build_paper.sh flow-cell-1D.tex

latex-flow-cell-1d:
	./scripts/build_paper.sh flow-cell-1D.tex

latex-flow-cell-2d:
	./scripts/build_paper.sh flow-cell.tex

latex-wellposedness:
	./scripts/build_paper.sh wellposedness_final.tex

latex-new-linearization:
	./scripts/build_paper.sh memo-new-linearization.tex

docs:
	DOCS_BUILD_DIR="$(DOCS_BUILD_DIR)" "$(DOCS_SCRIPT)"

docs-clean:
	rm -rf "$(DOCS_BUILD_DIR)"
