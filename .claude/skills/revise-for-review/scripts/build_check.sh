#!/usr/bin/env bash
# build_check.sh <texfile> [outdir] [TEXINPUTS]
# Three-pass LaTeX build + reference/label check. Empty issue list = clean.
#   e.g. build_check.sh docs/truth/HFMC_dimensionless.tex /tmp/b "docs:docs/truth:"
set -euo pipefail
f="$1"; o="${2:-/tmp/clean_doc_build}"; mkdir -p "$o"
export TEXINPUTS="${3:-.:}"
for i in 1 2 3; do
  if ! pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$o" "$f" >"$o/pass$i.log" 2>&1; then
    echo "BUILD FAILED (pass $i):"; tail -25 "$o/pass$i.log"; exit 1
  fi
done
pages=$(grep -oE 'Output written.*\([0-9]+ page' "$o/pass3.log" | grep -oE '[0-9]+ page' | grep -oE '[0-9]+' || echo '?')
echo "build OK, ${pages} pages -> $o/$(basename "${f%.tex}").pdf"
echo "--- reference / label issues (empty = clean) ---"
grep -nE 'Reference .* undefined|Citation .* undefined|multiply defined|may have changed|\?\?' "$o/pass3.log" \
  | grep -iv 'Font' || echo "(clean)"
