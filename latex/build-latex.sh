#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
OUT_DIR=${LATEX_OUT_DIR:-out}
DOC=${1:-flow-cell.tex}

case "$DOC" in
  latex/*)
    DOC=${DOC#latex/}
    ;;
esac

if [ ! -f "$SCRIPT_DIR/$DOC" ]; then
  echo "LaTeX source not found: $DOC" >&2
  echo "Expected path: $SCRIPT_DIR/$DOC" >&2
  exit 1
fi

BASE_NAME=$(basename "$DOC")
DOC_STEM=${BASE_NAME%.tex}
PDFLATEX_ARGS="-interaction=nonstopmode -halt-on-error -file-line-error"

mkdir -p "$SCRIPT_DIR/$OUT_DIR"

run_pdflatex() {
  (
    cd "$SCRIPT_DIR"
    pdflatex $PDFLATEX_ARGS -output-directory="$OUT_DIR" "$DOC"
  )
}

if command -v latexmk >/dev/null 2>&1; then
  (
    cd "$SCRIPT_DIR"
    latexmk -pdf $PDFLATEX_ARGS -outdir="$OUT_DIR" "$DOC"
  )
elif command -v pdflatex >/dev/null 2>&1; then
  run_pdflatex
  AUX_FILE=$SCRIPT_DIR/$OUT_DIR/$DOC_STEM.aux
  if [ -f "$AUX_FILE" ] && grep -Eq '^(\\citation|\\bibdata)' "$AUX_FILE"; then
    if ! command -v bibtex >/dev/null 2>&1; then
      echo "bibtex is required to build $DOC but is not installed." >&2
      exit 1
    fi
    (
      cd "$SCRIPT_DIR"
      bibtex "$OUT_DIR/$DOC_STEM"
    )
    run_pdflatex
    run_pdflatex
  fi
elif command -v docker >/dev/null 2>&1; then
  exec "$SCRIPT_DIR/docker-latex.sh" "$DOC"
else
  echo "No LaTeX toolchain found." >&2
  echo "Rebuild the devcontainer to install TeX, or run docker-latex.sh on a host with Docker." >&2
  exit 1
fi

echo "Built $OUT_DIR/$DOC_STEM.pdf"
