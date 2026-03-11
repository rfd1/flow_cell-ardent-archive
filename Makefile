DOC ?= flow-cell.tex

.PHONY: latex latex-docker latex-flow-cell latex-wellposedness

latex:
	./latex/build-latex.sh "$(DOC)"

latex-docker:
	./latex/docker-latex.sh "$(DOC)"

latex-flow-cell:
	./latex/build-latex.sh flow-cell.tex

latex-wellposedness:
	./latex/build-latex.sh wellposedness_final.tex
