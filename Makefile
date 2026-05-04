DOC ?= manuscript_tipm.tex
LATEXDIFF_BASE ?= HEAD
LATEXDIFF_OPTIONS ?= --math-markup=off --disable-citation-markup --graphics-markup=none --type=CFONT --subtype=SAFE --floattype=FLOATSAFE
DOCS_BUILD_DIR ?= artifacts/docs
DOCS_SCRIPT ?= ./scripts/build_docs.sh

.PHONY: latex latex-force latex-bibtex bibtex latexdiff latex-flow-cell latex-flow-cell-1d latex-flow-cell-2d latex-wellposedness latex-new-linearization suite-flow-cell-1d suite-flow-cell-2d suite-flow-cell-1d-dry-run suite-flow-cell-2d-dry-run docs docs-clean

latex:
	$(MAKE) -C papers/flow-cell-1d latex

latex-force:
	$(MAKE) -C papers/flow-cell-1d latex-force

latex-bibtex:
	$(MAKE) -C papers/flow-cell-1d latex-force

bibtex: latex-bibtex

latexdiff:
	LATEXDIFF_BASE="$(LATEXDIFF_BASE)" LATEXDIFF_OPTIONS="$(LATEXDIFF_OPTIONS)" $(MAKE) -C papers/flow-cell-1d latexdiff

latex-flow-cell:
	$(MAKE) -C papers/flow-cell-1d latex

latex-flow-cell-1d:
	$(MAKE) -C papers/flow-cell-1d latex

latex-flow-cell-2d:
	$(MAKE) -C papers/flow-cell-2d latex

latex-wellposedness:
	./scripts/build_paper.sh wellposedness_final.tex

latex-new-linearization:
	LATEX_OUT_DIR="$(CURDIR)/papers/flow-cell-2d/artifacts/papers" ./scripts/build_paper.sh memo-new-linearization.tex

suite-flow-cell-1d:
	$(MAKE) -C papers/flow-cell-1d suite

suite-flow-cell-2d:
	$(MAKE) -C papers/flow-cell-2d suite

suite-flow-cell-1d-dry-run:
	$(MAKE) -C papers/flow-cell-1d suite-dry-run

suite-flow-cell-2d-dry-run:
	$(MAKE) -C papers/flow-cell-2d suite-dry-run

docs:
	DOCS_BUILD_DIR="$(DOCS_BUILD_DIR)" "$(DOCS_SCRIPT)"

docs-clean:
	rm -rf "$(DOCS_BUILD_DIR)"
