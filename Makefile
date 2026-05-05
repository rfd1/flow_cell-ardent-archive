DOC ?= manuscript_tipm.tex
LATEXDIFF_BASE ?= HEAD
LATEXDIFF_OPTIONS ?= --math-markup=off --disable-citation-markup --graphics-markup=none --type=CFONT --subtype=SAFE --floattype=FLOATSAFE

.PHONY: latex latex-force latex-bibtex bibtex latexdiff latex-flow-cell latex-flow-cell-1d suite-flow-cell-1d suite-flow-cell-1d-dry-run update-artifacts verify-artifacts tests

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

suite-flow-cell-1d:
	$(MAKE) -C papers/flow-cell-1d suite

suite-flow-cell-1d-dry-run:
	$(MAKE) -C papers/flow-cell-1d suite-dry-run

update-artifacts:
	$(MAKE) -C papers/flow-cell-1d update-artifacts

verify-artifacts:
	$(MAKE) -C papers/flow-cell-1d verify-artifacts

tests:
	$(MAKE) -C papers/flow-cell-1d tests
