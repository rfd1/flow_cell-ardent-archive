#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
DOCS_SOURCE_DIR="$PROJECT_ROOT/docs"
DOCS_BUILD_DIR=${DOCS_BUILD_DIR:-"$PROJECT_ROOT/artifacts/docs"}
DOCS_VENV_DIR=${DOCS_VENV_DIR:-"$DOCS_BUILD_DIR/.venv"}
DOCS_PYTHON=${DOCS_PYTHON:-"$DOCS_VENV_DIR/bin/python"}
DOCS_STAMP="$DOCS_VENV_DIR/.requirements-stamp"
DEFAULT_SPHINX_ARGS="-W --keep-going"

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

choose_python() {
  if command -v python3 >/dev/null 2>&1; then
    printf '%s\n' python3
    return
  fi
  if command -v python >/dev/null 2>&1; then
    printf '%s\n' python
    return
  fi
  echo "No Python interpreter found for docs bootstrap." >&2
  exit 1
}

ensure_docs_venv() {
  if [ -x "$DOCS_PYTHON" ]; then
    return
  fi

  BOOTSTRAP_PYTHON=$(choose_python)
  mkdir -p "$DOCS_BUILD_DIR"
  "$BOOTSTRAP_PYTHON" -m venv "$DOCS_VENV_DIR"
}

install_docs_requirements() {
  "$DOCS_PYTHON" - "$PROJECT_ROOT" <<'PY'
import subprocess
import sys
import tomllib
from pathlib import Path

project_root = Path(sys.argv[1])
pyproject = tomllib.loads(project_root.joinpath("pyproject.toml").read_text(encoding="utf-8"))
requirements = ["numpy>=1.26", *pyproject["project"]["optional-dependencies"]["docs"]]
subprocess.check_call([sys.executable, "-m", "pip", "install", *requirements])
PY
  touch "$DOCS_STAMP"
}

configure_build_locale

ensure_docs_venv

if [ ! -f "$DOCS_STAMP" ] || [ "$PROJECT_ROOT/pyproject.toml" -nt "$DOCS_STAMP" ]; then
  install_docs_requirements
fi

mkdir -p "$DOCS_BUILD_DIR/doctrees" "$DOCS_BUILD_DIR/html"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

"$DOCS_PYTHON" -m sphinx.cmd.build \
  -b html \
  -d "$DOCS_BUILD_DIR/doctrees" \
  "$DOCS_SOURCE_DIR" \
  "$DOCS_BUILD_DIR/html" \
  $DEFAULT_SPHINX_ARGS \
  "$@"

echo "Built $DOCS_BUILD_DIR/html/index.html"
