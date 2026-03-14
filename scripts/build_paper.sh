#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
MANUSCRIPTS_DIR="$PROJECT_ROOT/research/papers/manuscripts"
SLIDES_DIR="$PROJECT_ROOT/research/papers/slides"
OUT_DIR=${LATEX_OUT_DIR:-"$PROJECT_ROOT/artifacts/papers"}
DOC=${1:-flow-cell.tex}

resolve_doc() {
  case "$1" in
    "$PROJECT_ROOT"/*)
      printf '%s\n' "$1"
      return
      ;;
    research/papers/*)
      printf '%s\n' "$PROJECT_ROOT/$1"
      return
      ;;
    */*)
      printf '%s\n' "$PROJECT_ROOT/$1"
      return
      ;;
  esac

  if [ -f "$MANUSCRIPTS_DIR/$1" ]; then
    printf '%s\n' "$MANUSCRIPTS_DIR/$1"
    return
  fi

  if [ -f "$SLIDES_DIR/$1" ]; then
    printf '%s\n' "$SLIDES_DIR/$1"
    return
  fi

  echo "LaTeX source not found: $1" >&2
  exit 1
}

DOC_PATH=$(resolve_doc "$DOC")
DOC_DIR=$(dirname "$DOC_PATH")
DOC_FILE=$(basename "$DOC_PATH")
DOC_STEM=${DOC_FILE%.tex}
PDFLATEX_ARGS="-interaction=nonstopmode -halt-on-error -file-line-error"

mkdir -p "$OUT_DIR"

run_pdflatex() {
  (
    cd "$DOC_DIR"
    pdflatex $PDFLATEX_ARGS -output-directory="$OUT_DIR" "$DOC_FILE"
  )
}

if command -v latexmk >/dev/null 2>&1; then
  (
    cd "$DOC_DIR"
    latexmk -pdf $PDFLATEX_ARGS -outdir="$OUT_DIR" "$DOC_FILE"
  )
elif command -v pdflatex >/dev/null 2>&1; then
  run_pdflatex
  AUX_FILE=$OUT_DIR/$DOC_STEM.aux
  if [ -f "$AUX_FILE" ] && grep -Eq '^(\\citation|\\bibdata)' "$AUX_FILE"; then
    if ! command -v bibtex >/dev/null 2>&1; then
      echo "bibtex is required to build $DOC_FILE but is not installed." >&2
      exit 1
    fi
    (
      cd "$DOC_DIR"
      bibtex "$OUT_DIR/$DOC_STEM"
    )
    run_pdflatex
    run_pdflatex
  fi
elif command -v docker >/dev/null 2>&1; then
  exec "$SCRIPT_DIR/build_paper_docker.sh" "$DOC"
else
  echo "No LaTeX toolchain found." >&2
  echo "Rebuild the devcontainer to install TeX, or use build_paper_docker.sh on a host with Docker." >&2
  exit 1
fi

echo "Built $OUT_DIR/$DOC_STEM.pdf"
