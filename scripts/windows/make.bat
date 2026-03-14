docker run --rm -v %cd%:/workspace-flowcell -w /workspace-flowcell/research/papers/manuscripts -t -i thomasweise/texlive pdflatex --output-directory=/workspace-flowcell/artifacts/papers flow-cell.tex
