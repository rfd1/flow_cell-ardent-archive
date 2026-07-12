#!/usr/bin/env bash
# cite_sweep.sh <doc-basename-without-ext>
# Find external citations to a document, split label-based (safe across
# renumbering) vs number-based (break on renumber -> reconcile in the §8 gate).
#   e.g. cite_sweep.sh HFMC_dimensionless
set -euo pipefail
d="$1"
echo "=== label-based citations to ${d} (safe across renumbering) ==="
grep -rnE "${d}.{0,60}ref\{(eq|tab|sec|fig|app):" \
  --include='*.tex' --include='*.py' --include='*.md' . | grep -v "/${d}\." || true
echo
echo "=== NUMBER-based references near '${d}' (verify + reconcile) ==="
grep -rnE "${d}.{0,40}(eq\.?[ ]*\(|Eq\.?[ ]|Table[ ]|Tab\.?[ ]|sec\.?[ ]*[0-9]|§[0-9])" \
  --include='*.tex' --include='*.py' --include='*.md' . | grep -v "/${d}\." || true
