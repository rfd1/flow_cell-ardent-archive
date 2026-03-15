DOC ?= flow-cell.tex
SPHINX_BUILD ?= python -m sphinx.cmd.build
DOCS_BUILD_DIR ?= artifacts/docs

.PHONY: latex latex-flow-cell latex-wellposedness docs docs-clean

latex:
	./scripts/build_paper.sh "$(DOC)"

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
