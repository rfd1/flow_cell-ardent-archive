#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
IMAGE=${LATEX_DOCKER_IMAGE:-thomasweise/texlive}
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

DOCKER_USER_ARGS=""
case "$(uname -s)" in
  CYGWIN*|MINGW*|MSYS*)
    ;;
  *)
    DOCKER_USER_ARGS="--user $(id -u):$(id -g)"
    ;;
esac

mkdir -p "$SCRIPT_DIR/$OUT_DIR"

run_in_container() {
  # shellcheck disable=SC2086
  docker run --rm \
    $DOCKER_USER_ARGS \
    -v "$SCRIPT_DIR:/doc" \
    -w /doc \
    "$IMAGE" \
    "$@"
}

PDFLATEX_ARGS="-interaction=nonstopmode -halt-on-error -file-line-error"

run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$OUT_DIR" "$DOC"

AUX_FILE=$SCRIPT_DIR/$OUT_DIR/$DOC_STEM.aux
if [ -f "$AUX_FILE" ] && grep -Eq '^(\\citation|\\bibdata)' "$AUX_FILE"; then
  run_in_container bibtex "$OUT_DIR/$DOC_STEM"
  run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$OUT_DIR" "$DOC"
  run_in_container pdflatex $PDFLATEX_ARGS -output-directory="$OUT_DIR" "$DOC"
fi

echo "Built $OUT_DIR/$DOC_STEM.pdf"
