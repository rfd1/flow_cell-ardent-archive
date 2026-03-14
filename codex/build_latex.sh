#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

echo "Updating apt index..."
apt-get update

echo "Installing LaTeX toolchain..."
apt-get install -y \
  latexmk \
  biber \
  texlive-latex-base \
  texlive-latex-recommended \
  texlive-latex-extra \
  texlive-fonts-recommended \
  texlive-pictures \
  texlive-science \
  texlive-publishers \
  texlive-plain-generic \
  texlive-bibtex-extra \
  texlive-xetex \
  texlive-luatex \
  ghostscript \
  poppler-utils \
  make

echo "Optional: convenience aliases for the agent shell"
cat >> ~/.bashrc <<'EOF'
alias mkpdf='latexmk -pdf'
alias mkxelatex='latexmk -xelatex'
alias cleanlatex='latexmk -c'
EOF

echo "Verifying installation..."
latexmk -v
pdflatex --version | head -n 1
xelatex --version | head -n 1 || true
lualatex --version | head -n 1 || true
biber --version | head -n 1

echo "Codex LaTeX environment ready."