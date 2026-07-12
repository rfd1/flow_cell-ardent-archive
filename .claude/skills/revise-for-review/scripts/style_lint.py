"""Portable house-style linter for LaTeX (.tex) and Markdown (.md) documents.

Sweeps mechanically-checkable house-style rules so the revise-for-review §3
pre-sweep, and a quick `make lint` / pre-commit, no longer rediscover them by
reading. Judgment rules (define-before-use, scaling-section structure, symbol
intent) are NOT checked here -- a line regex cannot judge them; they stay in the
repo's CLAUDE.md and the revise-for-review sweep.

Portable by design. The CORE rules ship with the plugin in
`../references/style_rules.core.json`; a consumer repo adds its own notation rules
in a second JSON (same schema) passed with `--rules .claude/lint/rules.json`. The
two rule sets are concatenated (core first, repo second), so an upstream linter
improvement reaches every repo via a plugin update while each repo keeps its own
notation rules. A repo with no notation rules omits `--rules` and gets the core
set; a repo that wants no linter at all sets `lint: "none"` in review-config.yaml
and never calls this.

Two tiers:
  * gate rules  -- near-zero false positives; a violation fails the lint.
  * review rules ([review]) -- heuristic; reported for a human to judge, but do
    not fail unless --strict (e.g. `\\sim 10^n`, wrong for "approximately a value"
    but right for an order-of-magnitude estimate).

Scope: .tex and .md under the given roots (or individual files passed directly).
Generated trees (build/, out/) are skipped. Paths are reported relative to
--repo-root (default: the current working directory).

Each violation prints as `path:line: rule-id  message` (review rules add a leading
[review]). Exempt one rule on one line with a trailing directive:
    LaTeX:    foo % style-lint: allow sim-value
    Markdown: foo <!-- style-lint: allow inline-display -->
Exit status is non-zero when any gate violation (above the optional baseline)
remains, or with --strict on any review violation, or on any unmapped Python char
when --scrub is supplied.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CORE_RULES = SCRIPT_DIR.parent / "references" / "style_rules.core.json"

# Directories whose .tex/.md are generated, not authored -- never lint them.
SKIP_DIR_PARTS = {"build", "out", ".git", "_minted", "node_modules"}

Rule = tuple[str, str, "re.Pattern[str]"]


def _strip_tex_comment(line: str) -> str:
    """Drop a trailing LaTeX comment (an unescaped %), keeping escaped \\%."""
    return re.sub(r"(?<!\\)%.*$", "", line)


def _allowed_rules(raw_line: str) -> set[str]:
    """Rule ids exempted on this line via a style-lint: allow directive."""
    m = re.search(r"style-lint:\s*allow\s+([\w\s,-]+?)(?:-->\s*)?$", raw_line)
    if not m:
        return set()
    return {tok for tok in re.split(r"[\s,]+", m.group(1)) if tok}


def _load_rule_files(paths: list[Path]):
    """Load + merge rule JSON files in order. Returns (tex, md, macros, review_ids).

    `tex`/`md` are ordered [(id, message, compiled-regex)]; earlier rules claim
    character spans first (so na-cell wins over the more general emdash-tex). Core
    rules are listed before any repo rules, preserving that priority.
    """
    tex: list[Rule] = []
    md: list[Rule] = []
    macros: list[str] = []
    review: set[str] = set()
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        for key, bucket in (("tex_rules", tex), ("md_rules", md)):
            for r in data.get(key, []):
                bucket.append((r["id"], r["message"], re.compile(r["regex"])))
                if r.get("tier") == "review":
                    review.add(r["id"])
        macros.extend(data.get("md_pkg_macros", []))
    return tex, md, macros, review


def _md_pkg_macro_hits(content: str, macros: list[str]) -> list[str]:
    r"""\bm and package shorthands used in a .md math line (one that has a $)."""
    if "$" not in content or not macros:
        return []
    out = []
    for macro in macros:
        if re.search(re.escape(macro) + r"(?![A-Za-z])", content):
            out.append(f"'{macro}' is not a native KaTeX/MathJax command; "
                       "use \\boldsymbol/\\mathbf/native commands in .md math")
    return out


def _inline_display_hit(content: str) -> bool:
    """A $$...$$ that is not a standalone display on its own line."""
    s = content.strip()
    return "$$" in s and not (s.startswith("$$") and s.endswith("$$"))


def _scan_tex(text: str, tex_rules: list[Rule]):
    """Yield (lineno, rule-id, message) for a .tex source string."""
    in_verbatim = False
    verb_close = ""
    for lineno, raw in enumerate(text.splitlines(), 1):
        if in_verbatim:
            if verb_close and verb_close in raw:
                in_verbatim = False
            continue
        vm = re.search(r"\\begin\{(verbatim|lstlisting|Verbatim|minted)\}", raw)
        if vm:
            in_verbatim = True
            verb_close = r"\end{%s}" % vm.group(1)
            continue
        allowed = _allowed_rules(raw)
        content = _strip_tex_comment(raw)
        claimed: list[tuple[int, int]] = []
        for rid, msg, rx in tex_rules:
            if rid in allowed:
                continue
            for m in rx.finditer(content):
                span = (m.start(), m.end())
                if any(span[0] < c[1] and c[0] < span[1] for c in claimed):
                    continue
                claimed.append(span)
                yield lineno, rid, msg


def _scan_md(text: str, md_rules: list[Rule], macros: list[str]):
    """Yield (lineno, rule-id, message) for a .md source string."""
    in_fence = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        if raw.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        allowed = _allowed_rules(raw)
        for rid, msg, rx in md_rules:
            if rid not in allowed and rx.search(raw):
                yield lineno, rid, msg
        if "md-pkg-macro" not in allowed:
            for msg in _md_pkg_macro_hits(raw, macros):
                yield lineno, "md-pkg-macro", msg
        if "inline-display" not in allowed and _inline_display_hit(raw):
            yield (lineno, "inline-display",
                   "no inline $$...$$; reserve $$ for a standalone display line")


def _files(roots: list[str], repo_root: Path):
    """Expand roots (dirs or files) into (path, suffix) pairs, skipping generated trees."""
    for name in roots:
        base = (repo_root / name) if not Path(name).is_absolute() else Path(name)
        if not base.exists():
            print(f"SKIP {name}: does not exist", file=sys.stderr)
            continue
        candidates = [base] if base.is_file() else sorted(
            p for suf in (".tex", ".md") for p in base.rglob(f"*{suf}"))
        for p in candidates:
            if p.suffix not in (".tex", ".md") or (SKIP_DIR_PARTS & set(p.parts)):
                continue
            yield p


def _load_baseline(path: Path | None) -> dict[tuple[str, str], int]:
    """Read the per (path, rule) gate-violation counts that are known debt."""
    counts: dict[tuple[str, str], int] = {}
    if not path or not path.exists():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n, rel, rid = line.split("\t")
        counts[(rel, rid)] = int(n)
    return counts


def _write_baseline(path: Path, counts: dict[tuple[str, str], int]) -> None:
    lines = ["# style_lint baseline: known gate-violation debt (count<TAB>path<TAB>rule).",
             "# Regenerate with `style_lint.py ... --baseline <this> --update-baseline`.",
             "# Burn down per-document during revise-for-review; counts only shrink."]
    for (rel, rid), n in sorted(counts.items()):
        lines.append(f"{n}\t{rel}\t{rid}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Portable house-style linter (.tex/.md).")
    ap.add_argument("roots", nargs="*", default=["."],
                    help="directories or files to scan (default: the repo root)")
    ap.add_argument("--repo-root", default=".",
                    help="base dir for resolving roots and reporting relative paths "
                         "(default: current working directory)")
    ap.add_argument("--core-rules", default=str(DEFAULT_CORE_RULES),
                    help="path to the shipped CORE rule JSON")
    ap.add_argument("--rules", action="append", default=[],
                    help="extra repo rule JSON (same schema); may be repeated. "
                         "Missing files are skipped.")
    ap.add_argument("--baseline", default=None,
                    help="path to the per-repo gate-violation debt baseline")
    ap.add_argument("--strict", action="store_true",
                    help="also fail on [review]-tier heuristic rules")
    ap.add_argument("--scrub", default=None,
                    help="path to a scrub_unicode.py; runs a Python Unicode check on "
                         "any python-bearing roots (skipped if not supplied)")
    ap.add_argument("--no-baseline", action="store_true",
                    help="ignore the debt baseline; fail on every gate violation "
                         "(use for per-document review and CI of new files)")
    ap.add_argument("--update-baseline", action="store_true",
                    help="rewrite --baseline to the current gate-violation counts")
    ap.add_argument("--review", action="store_true",
                    help="also list [review]-tier heuristic hits (off by default)")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()

    rule_paths = [Path(args.core_rules)]
    rule_paths += [Path(r) for r in args.rules if Path(r).exists()]
    rule_paths = [p for p in rule_paths if p.exists()]
    if not rule_paths:
        print(f"style_lint: no rule files found (looked for {args.core_rules})",
              file=sys.stderr)
        return 2
    tex_rules, md_rules, macros, review_ids = _load_rule_files(rule_paths)
    baseline_path = Path(args.baseline).resolve() if args.baseline else None

    # Collect every violation, grouped so we can compare gate counts to baseline.
    review_lines: list[str] = []
    gate_lines: dict[tuple[str, str], list[str]] = {}
    files_with_hits: set[str] = set()
    rule_counts: dict[str, int] = {}
    for path in _files(args.roots, repo_root):
        rel = str(path.relative_to(repo_root)) if repo_root in path.parents \
            else str(path)
        text = path.read_text(encoding="utf-8")
        scan = (_scan_tex(text, tex_rules) if path.suffix == ".tex"
                else _scan_md(text, md_rules, macros))
        for lineno, rid, msg in scan:
            rule_counts[rid] = rule_counts.get(rid, 0) + 1
            files_with_hits.add(rel)
            if rid in review_ids:
                review_lines.append(f"[review] {rel}:{lineno}: {rid}  {msg}")
            else:
                gate_lines.setdefault((rel, rid), []).append(
                    f"{rel}:{lineno}: {rid}  {msg}")

    observed = {k: len(v) for k, v in gate_lines.items()}
    if args.update_baseline:
        if not baseline_path:
            print("style_lint: --update-baseline needs --baseline <path>",
                  file=sys.stderr)
            return 2
        _write_baseline(baseline_path, observed)
        print(f"style_lint: wrote baseline ({sum(observed.values())} gate "
              f"violation(s) across {len(observed)} file+rule groups) to "
              f"{baseline_path}", file=sys.stderr)
        return 0

    baseline = {} if args.no_baseline else _load_baseline(baseline_path)
    gate_total = sum(observed.values())
    new_groups = {k: c for k, c in observed.items() if c > baseline.get(k, 0)}

    # Print regressions (and, with --no-baseline, all gate lines), then reviews.
    for k in sorted(new_groups):
        for line in gate_lines[k]:
            print(line)
        if not args.no_baseline and baseline.get(k, 0):
            print(f"  ^ {k[0]} [{k[1]}]: {observed[k]} now vs "
                  f"{baseline[k]} baselined ({observed[k] - baseline[k]} new)")
    if args.review or args.no_baseline or args.strict:
        for line in review_lines:
            print(line)

    baselined = gate_total - sum(observed[k] for k in new_groups)
    if rule_counts:
        summary = ", ".join(f"{r}={n}" for r, n in sorted(rule_counts.items()))
        print(f"\nstyle_lint: {gate_total} gate ({baselined} baselined, "
              f"{gate_total - baselined} new) + {len(review_lines)} review "
              f"violation(s) in {len(files_with_hits)} file(s) [{summary}]",
              file=sys.stderr)
    else:
        print("style_lint: clean (.tex/.md)", file=sys.stderr)

    py_rc = 0
    if args.scrub:
        scrub = Path(args.scrub)
        py_paths = [r for r in args.roots
                    if (repo_root / r).is_dir() and any((repo_root / r).rglob("*.py"))]
        if py_paths and scrub.exists():
            print("\nstyle_lint: Python Unicode check (scrub_unicode --check):",
                  file=sys.stderr)
            py_rc = subprocess.call(
                [sys.executable, str(scrub), "--check", "--paths", *py_paths])

    failed = bool(new_groups) or py_rc or (args.strict and review_lines)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
