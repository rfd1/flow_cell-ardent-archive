DOC ?= flow-cell.tex
LATEX_OUT_DIR ?= $(CURDIR)/artifacts/papers

.PHONY: latex latex-force latexdiff suite-dry-run tests

latex:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latex-force:
	LATEX_FORCE_REBUILD=1 LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_paper.sh "$(CURDIR)/latex/$(DOC)"

latexdiff:
	LATEX_OUT_DIR="$(LATEX_OUT_DIR)" ../../scripts/build_latexdiff.sh "$(CURDIR)/latex/$(DOC)"

suite-dry-run:
	@printf '%s\n' 'PYTHONPATH="$(CURDIR)/src" python scripts/run_memo_manufactured_convergence.py --ks 1 --refinement-min 0 --refinement-max 1'

tests:
	pytest tests/unit -q
