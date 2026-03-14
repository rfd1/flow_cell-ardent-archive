DOC ?= flow-cell.tex

.PHONY: latex latex-docker paper paper-docker latex-flow-cell latex-wellposedness

latex:
	./scripts/build_paper.sh "$(DOC)"

latex-docker:
	./scripts/build_paper_docker.sh "$(DOC)"

paper:
	./scripts/build_paper.sh "$(DOC)"

paper-docker:
	./scripts/build_paper_docker.sh "$(DOC)"

latex-flow-cell:
	./scripts/build_paper.sh flow-cell.tex

latex-wellposedness:
	./scripts/build_paper.sh wellposedness_final.tex
