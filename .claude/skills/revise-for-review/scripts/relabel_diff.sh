#!/usr/bin/env bash
# relabel_diff.sh <old.aux> <new.aux>
# Old->new numbers for every \label across a rebuild, to drive number-based
# citation reconciliation (the §8 gate), and flag COLLISIONS (a number reused by
# a DIFFERENT label of the same kind, e.g. eq number (20) moving to another eq).
# Collisions are scoped by label kind (eq:/sec:/tab:/fig:/app:) because section,
# equation and table counters share the integer namespace.
# Snapshot the .aux BEFORE editing, then compare after the §8 rebuild:
#   cp docs/build/<doc>.aux /tmp/<doc>.aux.before
#   relabel_diff.sh /tmp/<doc>.aux.before docs/build/<doc>.aux
set -euo pipefail
python3 - "$1" "$2" <<'PY'
import re, sys
from collections import defaultdict
def parse(f):
    s = open(f, encoding="utf-8", errors="ignore").read()
    return {m.group(1): m.group(2)
            for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}', s)}
a, b = parse(sys.argv[1]), parse(sys.argv[2])
kind = lambda k: k.split(":", 1)[0] if ":" in k else "_"
print("# changed numbers (old -> new ; label):")
for k in sorted(set(a) | set(b)):
    if k in a and k in b and a[k] != b[k]:
        print(f"  ({a[k]}) -> ({b[k]})  {k}")
rev = defaultdict(dict)
for k, v in a.items():
    rev[kind(k)][v] = k
print("# collisions (a number now denotes a DIFFERENT label of the same kind):")
for k, v in b.items():
    old = rev[kind(k)].get(v)
    if old and old != k:
        print(f"  {kind(k)} number ({v}): was {old}, now {k}")
PY
