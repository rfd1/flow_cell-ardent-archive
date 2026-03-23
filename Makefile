DOC ?= flow-cell.tex
LATEXDIFF_BASE ?= HEAD
SPHINX_BUILD ?= python -m sphinx.cmd.build
DOCS_BUILD_DIR ?= artifacts/docs

.PHONY: latex latex-force latexdiff latex-flow-cell latex-wellposedness latex-new-linearization docs docs-clean

latex:
	./scripts/build_paper.sh "$(DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 ./scripts/build_paper.sh "$(DOC)"

latexdiff:
	LATEXDIFF_BASE="$(LATEXDIFF_BASE)" ./scripts/build_latexdiff.sh "$(DOC)"

latex-flow-cell:
	./scripts/build_paper.sh flow-cell.tex

latex-wellposedness:
	./scripts/build_paper.sh wellposedness_final.tex

latex-new-linearization:
	./scripts/build_paper.sh memo-new-linearization.tex

docs:
	mkdir -p "$(DOCS_BUILD_DIR)/doctrees" "$(DOCS_BUILD_DIR)/html"
	export PYTHONPATH="src$${PYTHONPATH:+:$${PYTHONPATH}}"; \
	$(SPHINX_BUILD) -b html -d "$(DOCS_BUILD_DIR)/doctrees" docs "$(DOCS_BUILD_DIR)/html" -W --keep-going

docs-clean:
	rm -rf "$(DOCS_BUILD_DIR)"
