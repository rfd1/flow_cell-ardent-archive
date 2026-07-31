#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OUT_DIR=${LATEX_OUT_DIR:-"$PROJECT_ROOT/artifacts/papers"}
DOC=${1:-manuscript_tipm.tex}
LATEXDIFF_BASE=${LATEXDIFF_BASE:-HEAD}
LATEXDIFF_OPTIONS=${LATEXDIFF_OPTIONS:-"--math-markup=off --disable-citation-markup --graphics-markup=none --type=CFONT --subtype=SAFE --floattype=FLOATSAFE"}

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
  BUILD_LOCALE=$(choose_build_locale)
  export LANG=$BUILD_LOCALE
  export LC_ALL=$BUILD_LOCALE
}

configure_build_locale

# See scripts/build_paper.sh: references.bib lives in submission/, and the latexdiff
# source is built out of a scratch directory, so bibtex needs an absolute search path.
if [ -n "${BIBINPUTS:-}" ]; then
  BIBINPUTS="$PROJECT_ROOT/submission:$BIBINPUTS"
else
  BIBINPUTS="$PROJECT_ROOT/submission:"
fi
export BIBINPUTS

resolve_doc() {
  case "$1" in
    "$PROJECT_ROOT"/*)
      printf '%s\n' "$1"
      return
      ;;
    */*)
      printf '%s\n' "$PROJECT_ROOT/$1"
      return
      ;;
  esac

  for SEARCH_DIR in \
    "$PROJECT_ROOT/submission" \
    "$PROJECT_ROOT/latex"
  do
    if [ -f "$SEARCH_DIR/$1" ]; then
      printf '%s\n' "$SEARCH_DIR/$1"
      return
    fi
  done

  echo "LaTeX source not found: $1" >&2
  exit 1
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "$1 is required to build a latexdiff for $DOC." >&2
    exit 1
  fi
}

DOC_PATH=$(resolve_doc "$DOC")
DOC_DIR=$(dirname "$DOC_PATH")
DOC_FILE=$(basename "$DOC_PATH")
DOC_STEM=${DOC_FILE%.tex}
DIFF_SOURCE_DIR="$OUT_DIR/latexdiff/$DOC_STEM"
DIFF_TEX="$DIFF_SOURCE_DIR/$DOC_FILE"
DIFF_JOBNAME="$DOC_STEM-latexdiff"

case "$DOC_PATH" in
  "$PROJECT_ROOT"/*)
    DOC_REPO_PATH=${DOC_PATH#"$PROJECT_ROOT"/}
    ;;
  *)
    echo "latexdiff requires a document inside the repository: $DOC_PATH" >&2
    exit 1
    ;;
esac

require_command git
require_command latexdiff-vc

if ! git -C "$PROJECT_ROOT" rev-parse --verify "$LATEXDIFF_BASE^{commit}" >/dev/null 2>&1; then
  echo "Git revision not found: $LATEXDIFF_BASE" >&2
  exit 1
fi

if ! git -C "$PROJECT_ROOT" cat-file -e "$LATEXDIFF_BASE:$DOC_REPO_PATH" 2>/dev/null; then
  echo "Document $DOC_REPO_PATH does not exist at revision $LATEXDIFF_BASE" >&2
  exit 1
fi

mkdir -p "$OUT_DIR" "$DIFF_SOURCE_DIR"

# --flatten inlines a sibling .bbl in place of \bibliography{...}. The bibliography
# preamble that natbib-style .bst files emit contains
# \expandafter\ifx\csname urlstyle\endcsname, and latexdiff's markup inside \csname
# makes the diff source uncompilable. The manuscript builds in its own directory now,
# so that .bbl is sitting right there; hide it for the duration of the run and let
# the diff document keep its \bibliography line, which bibtex resolves normally.
BBL_FILE="$DOC_DIR/$DOC_STEM.bbl"
BBL_STASH="$BBL_FILE.latexdiff-stash"
restore_bbl() {
  if [ -f "$BBL_STASH" ]; then
    mv "$BBL_STASH" "$BBL_FILE"
  fi
}

# INT and TERM get their own handlers: a bare handler restores the file and then lets
# sh resume the script, so Ctrl-C during latexdiff-vc would fall through into the build.
if [ -f "$BBL_FILE" ]; then
  trap 'restore_bbl' EXIT
  trap 'restore_bbl; exit 130' INT
  trap 'restore_bbl; exit 143' TERM
  mv "$BBL_FILE" "$BBL_STASH"
fi

(
  cd "$DOC_DIR"
  latexdiff-vc --git --flatten $LATEXDIFF_OPTIONS -r "$LATEXDIFF_BASE" --dir="$DIFF_SOURCE_DIR" --force "$DOC_FILE"
)

restore_bbl
trap - EXIT INT TERM

LATEX_FORCE_REBUILD=1 LATEX_SOURCE_DIR="$DOC_DIR" LATEX_JOBNAME="$DIFF_JOBNAME" "$SCRIPT_DIR/build_paper.sh" "$DIFF_TEX"

echo "Diff source: $DIFF_TEX"
