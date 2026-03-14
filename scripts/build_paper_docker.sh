#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
IMAGE=${LATEX_DOCKER_IMAGE:-thomasweise/texlive}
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

  if [ -f "$PROJECT_ROOT/research/papers/manuscripts/$1" ]; then
    printf '%s\n' "$PROJECT_ROOT/research/papers/manuscripts/$1"
    return
  fi

  if [ -f "$PROJECT_ROOT/research/papers/slides/$1" ]; then
    printf '%s\n' "$PROJECT_ROOT/research/papers/slides/$1"
    return
  fi

  echo "LaTeX source not found: $1" >&2
  exit 1
}

DOC_PATH=$(resolve_doc "$DOC")
DOC_FILE=$(basename "$DOC_PATH")
DOC_DIR=$(dirname "$DOC_PATH")
DOC_STEM=${DOC_FILE%.tex}

DOCKER_USER_ARGS=""
case "$(uname -s)" in
  CYGWIN*|MINGW*|MSYS*)
    ;;
  *)
    DOCKER_USER_ARGS="--user $(id -u):$(id -g)"
    ;;
esac

mkdir -p "$OUT_DIR"

run_in_container() {
  # shellcheck disable=SC2086
  docker run --rm \
    $DOCKER_USER_ARGS \
    -v "$PROJECT_ROOT:/workspace-flowcell" \
    -w "$(printf '%s' "$DOC_DIR" | sed "s#^$PROJECT_ROOT#/workspace-flowcell#")" \
    "$IMAGE" \
    "$@"
}

PDFLATEX_ARGS="-interaction=nonstopmode -halt-on-error -file-line-error"
CONTAINER_OUT_DIR=$(printf '%s' "$OUT_DIR" | sed "s#^$PROJECT_ROOT#/workspace-flowcell#")

run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$CONTAINER_OUT_DIR" "$DOC_FILE"

AUX_FILE=$OUT_DIR/$DOC_STEM.aux
if [ -f "$AUX_FILE" ] && grep -Eq '^(\\citation|\\bibdata)' "$AUX_FILE"; then
  run_in_container bibtex "$CONTAINER_OUT_DIR/$DOC_STEM"
  run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$CONTAINER_OUT_DIR" "$DOC_FILE"
  run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$CONTAINER_OUT_DIR" "$DOC_FILE"
fi

echo "Built $OUT_DIR/$DOC_STEM.pdf"
