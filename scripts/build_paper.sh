#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUT_DIR=${LATEX_OUT_DIR:-"$PROJECT_ROOT/artifacts/papers"}
DOC=${1:-manuscript_tipm.tex}

choose_build_locale() {
  if ! command -v locale >/dev/null 2>&1; then
    printf '%s\n' C
    return
  fi

  AVAILABLE_LOCALES=$(locale -a 2>/dev/null || true)
  for CANDIDATE in C.UTF-8 C.utf8 en_US.UTF-8 en_US.utf8 C; do
    if printf '%s\n' "$AVAILABLE_LOCALES" | grep -F -x "$CANDIDATE" >/dev/null 2>&1; then
      printf '%s\n' "$CANDIDATE"
      return
    fi
  done

  printf '%s\n' C
}

configure_build_locale() {
  # latexmk and related tools invoke Perl, which warns if an inherited locale
  # is unavailable in minimal containers and dev environments.
  BUILD_LOCALE=$(choose_build_locale)
  export LANG=$BUILD_LOCALE
  export LC_ALL=$BUILD_LOCALE
}

configure_build_locale

is_truthy() {
  case "${1:-0}" in
    1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn])
      return 0
      ;;
  esac

  return 1
}

force_rebuild_requested() {
  is_truthy "${LATEX_FORCE_REBUILD:-${FORCE:-0}}"
}

resolve_doc() {
  case "$1" in
    "$PROJECT_ROOT"/*)
      printf '%s\n' "$1"
      return
      ;;
    papers/*|research/papers/*)
      printf '%s\n' "$PROJECT_ROOT/$1"
      return
      ;;
    */*)
      printf '%s\n' "$PROJECT_ROOT/$1"
      return
      ;;
  esac

  for SEARCH_DIR in \
    "$PROJECT_ROOT/papers/flow-cell-1d/latex" \
    "$PROJECT_ROOT/papers/flow-cell-2d/latex" \
    "$PROJECT_ROOT/papers/flow-cell-2d/latex/notes" \
    "$PROJECT_ROOT/papers/archive/manuscripts" \
    "$PROJECT_ROOT/papers/archive/slides"
  do
    if [ -f "$SEARCH_DIR/$1" ]; then
      printf '%s\n' "$SEARCH_DIR/$1"
      return
    fi
  done

  echo "LaTeX source not found: $1" >&2
  exit 1
}

DOC_PATH=$(resolve_doc "$DOC")
DOC_DIR=$(dirname "$DOC_PATH")
DOC_FILE=$(basename "$DOC_PATH")
DOC_STEM=${DOC_FILE%.tex}
BUILD_DIR=${LATEX_SOURCE_DIR:-$DOC_DIR}
OUTPUT_STEM=${LATEX_JOBNAME:-$DOC_STEM}
PDFLATEX_ARGS="-interaction=nonstopmode -halt-on-error -file-line-error"
LATEXMK_FORCE_ARG=
JOBNAME_ARG=

if force_rebuild_requested; then
  LATEXMK_FORCE_ARG=-gg
fi

if [ "$OUTPUT_STEM" != "$DOC_STEM" ]; then
  JOBNAME_ARG="-jobname=$OUTPUT_STEM"
fi

if [ "$BUILD_DIR" = "$DOC_DIR" ]; then
  DOC_INPUT=$DOC_FILE
else
  DOC_INPUT=$DOC_PATH
fi

mkdir -p "$OUT_DIR"

run_pdflatex() {
  (
    cd "$BUILD_DIR"
    pdflatex $PDFLATEX_ARGS $JOBNAME_ARG -output-directory="$OUT_DIR" "$DOC_INPUT"
  )
}

if command -v latexmk >/dev/null 2>&1; then
  (
    cd "$BUILD_DIR"
    latexmk $LATEXMK_FORCE_ARG -pdf $PDFLATEX_ARGS $JOBNAME_ARG -outdir="$OUT_DIR" "$DOC_INPUT"
  )
elif command -v pdflatex >/dev/null 2>&1; then
  run_pdflatex
  AUX_FILE=$OUT_DIR/$OUTPUT_STEM.aux
  if [ -f "$AUX_FILE" ] && grep -Eq '^(\\citation|\\bibdata)' "$AUX_FILE"; then
    if ! command -v bibtex >/dev/null 2>&1; then
      echo "bibtex is required to build $DOC_FILE but is not installed." >&2
      exit 1
    fi
    (
      cd "$BUILD_DIR"
      bibtex "$OUT_DIR/$OUTPUT_STEM"
    )
    run_pdflatex
    run_pdflatex
  fi
else
  echo "No LaTeX toolchain found." >&2
  echo "Rebuild the devcontainer to install TeX, or run this script on a host with latexmk/pdflatex installed." >&2
  exit 1
fi

echo "Built $OUT_DIR/$OUTPUT_STEM.pdf"
