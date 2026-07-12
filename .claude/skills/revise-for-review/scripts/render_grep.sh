#!/usr/bin/env bash
# render_grep.sh <pdf> <query>...
# PRESENT/MISSING for each query in a PDF's rendered text, using
# whitespace-collapsed Unicode substring match. Fixed-byte grep misses
# LaTeX->Unicode math (\co->CO2, \lambda->lambda-glyph, \nablaL->nabla-glyph);
# match prose anchors (the surrounding sentence you wrote), not the formula.
#   e.g. render_grep.sh docs/build/HFMC_variational.pdf "traction-free" "conservation law"
# Deliberately does NOT strip lineno right-margin numbers or de-hyphenate line wraps:
# after the newline->space collapse a margin number is indistinguishable from a prose
# number, and de-hyphenation joins legitimately hyphenated compounds that happen to
# wrap. Keep anchors short and apostrophe-free instead (SKILL.md section 7).
set -euo pipefail
pdf="$1"; shift
txt="$(mktemp)"; pdftotext -layout "$pdf" - | tr '\n' ' ' | tr -s ' ' > "$txt"
python3 - "$txt" "$@" <<'PY'
import sys
hay = open(sys.argv[1], encoding="utf-8").read()
for q in sys.argv[2:]:
    print(("PRESENT  " if q in hay else "MISSING  ") + repr(q))
PY
