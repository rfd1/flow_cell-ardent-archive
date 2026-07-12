#!/usr/bin/env bash
# sync-revise-skill.sh — refresh (or check) the vendored revise-for-review skill in this
# repo against a local checkout of rfd1/revision-skills.
#
# The skill is vendored (flattened) into .claude/skills/revise-for-review/ as a SNAPSHOT
# of the plugin; it does NOT auto-track ongoing edits in revision-skills. This script
# copies an update in (default) or reports whether the snapshot is current (--check).
# See .claude/skills/revise-for-review/VENDORED.md for the rationale.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEST="$REPO_ROOT/.claude/skills/revise-for-review"
SOURCE_FILE="$DEST/SOURCE.md"

usage() {
  cat <<'EOF'
Usage: scripts/sync-revise-skill.sh [--check] <path-to-revision-skills-checkout>

  (no flag)  Copy the plugin from the checkout into .claude/skills/revise-for-review/,
             re-patch SKILL.md for the vendored layout, stamp the source commit into
             SOURCE.md, and stage the result for you to commit.
  --check    Do not modify anything. Compare the vendored SOURCE.md commit against the
             checkout's current HEAD and report up-to-date / behind (exit 0 current,
             1 behind, 2 error). Pull the checkout first for a meaningful answer.

  <path-to-revision-skills-checkout>  repo root of your rfd1/revision-skills clone (the
             dir containing plugin/), or the plugin/ dir itself.
             Pull it first:  (cd ../revision-skills && git pull)

After a sync: review `git diff`, commit & push this repo, then `git pull` where you run
Claude Code (the skill reloads live; no container rebuild unless a new system dep appeared).
EOF
}

MODE=sync
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --check)   MODE=check; shift ;;
esac
[ $# -eq 1 ] || { usage; exit 2; }
SRC_ARG="$1"
[ -d "$SRC_ARG" ] || { echo "error: '$SRC_ARG' is not a directory" >&2; exit 2; }

# Locate the plugin/ payload.
if [ -d "$SRC_ARG/plugin/skills/revise-for-review" ]; then
  PLUGIN="$SRC_ARG/plugin"
elif [ -d "$SRC_ARG/skills/revise-for-review" ]; then
  PLUGIN="$SRC_ARG"                      # caller passed the plugin/ dir itself
else
  echo "error: no plugin payload under '$SRC_ARG'" >&2
  echo "       expected '$SRC_ARG/plugin/skills/revise-for-review/' (repo root) or a plugin/ dir" >&2
  exit 2
fi

src_head()    { git -C "$PLUGIN" rev-parse HEAD 2>/dev/null || true; }
src_subject() { git -C "$PLUGIN" log -1 --format='%s' 2>/dev/null || true; }
src_dirty()   { [ -n "$(git -C "$PLUGIN" status --porcelain -- . 2>/dev/null)" ] && echo 1 || true; }

# --- check mode: compare, modify nothing ---
if [ "$MODE" = check ]; then
  VEND_SHA=$(sed -n 's/^source-commit: *//p' "$SOURCE_FILE" 2>/dev/null | head -1 || true)
  SRC_SHA=$(src_head)
  [ -n "$SRC_SHA" ] || { echo "error: '$SRC_ARG' is not a git checkout; can't read its commit" >&2; exit 2; }
  [ -n "$(src_dirty)" ] && SRC_SHA="$SRC_SHA-dirty"
  echo "vendored in this repo : ${VEND_SHA:-<none: SOURCE.md missing; run a sync>}"
  echo "revision-skills HEAD  : $SRC_SHA  ($(src_subject))"
  if [ -n "$VEND_SHA" ] && [ "$VEND_SHA" = "$SRC_SHA" ]; then
    echo "=> up to date."
    exit 0
  fi
  echo "=> BEHIND (or unknown). To update:  scripts/sync-revise-skill.sh \"$SRC_ARG\"  then commit & push."
  echo "   First make sure the checkout is current:  git -C \"$SRC_ARG\" pull"
  exit 1
fi

# --- sync mode ---
SKILL_SRC="$PLUGIN/skills/revise-for-review/SKILL.md"
[ -f "$SKILL_SRC" ] || { echo "error: missing $SKILL_SRC" >&2; exit 2; }
echo "Source plugin: $PLUGIN"
echo "Destination  : $DEST"

# Copy the skill + its runtime deps, flattened alongside SKILL.md. Mirror each dep dir
# (remove-then-copy) so files deleted upstream also disappear here. VENDORED.md is a
# repo-local doc and is intentionally left untouched.
mkdir -p "$DEST"
cp "$SKILL_SRC" "$DEST/SKILL.md"
for d in scripts knowledge references commands templates; do
  if [ -d "$PLUGIN/$d" ]; then
    rm -rf "${DEST:?}/$d"
    cp -r "$PLUGIN/$d" "$DEST/$d"
  else
    echo "warn: source has no '$d/' — leaving existing $DEST/$d untouched" >&2
  fi
done
chmod +x "$DEST"/scripts/*.sh "$DEST"/scripts/*.py 2>/dev/null || true

# Re-apply the vendored-layout fallback: upstream SKILL.md resolves ${CLAUDE_PLUGIN_ROOT}
# (when unset) to "the plugin/ dir two levels above SKILL.md"; in the flattened vendored
# layout the deps sit beside SKILL.md, so point the fallback at the skill's own directory.
VEND_TEXT=$(cat <<'VEND'
If `${CLAUDE_PLUGIN_ROOT}` is unset (this skill is
  **vendored into the consumer repo** as a project skill under
  `.claude/skills/revise-for-review/`, rather than installed as a marketplace plugin —
  or you are developing it in its own source repo), the plugin root is **the directory
  containing this `SKILL.md`**, which holds `scripts/`, `knowledge/`, `references/`,
  `commands/`, and `templates/` bundled alongside it.
VEND
)
# Perl (present in Git Bash, the devcontainer, and Linux) so this runs on a Windows host
# without a python install. Fails loudly if the upstream fallback sentence changed.
SKILL_MD="$DEST/SKILL.md" VEND_TEXT="$VEND_TEXT" perl -CSD -MEncode -e '
my $p = $ENV{SKILL_MD};
open my $fh, "<:encoding(UTF-8)", $p or die "open $p: $!\n";
local $/; my $s = <$fh>; close $fh;
if (index($s, "containing this `SKILL.md`") >= 0) {
    print "  SKILL.md fallback: already in vendored form - no change\n"; exit 0;
}
my $v = decode("UTF-8", $ENV{VEND_TEXT});
my $n = ($s =~ s/If `\$\{CLAUDE_PLUGIN_ROOT\}` is unset \(you are\s+developing the skill in its own source repo, not running it as an installed\s+plugin\), the plugin root is the `plugin\/` directory two levels above this\s+`SKILL\.md` \(i\.e\. `plugin\/skills\/revise-for-review\/SKILL\.md` \x{2192} `plugin\/`\), which\s+holds `scripts\/`, `knowledge\/`, `references\/`, and `commands\/`\./$v/s);
if ($n != 1) {
    die "ERROR: could not find the expected upstream \x27\${CLAUDE_PLUGIN_ROOT} is unset\x27\n".
        "fallback sentence in SKILL.md. The \x27Where files live\x27 section likely changed\n".
        "upstream. Update the pattern in scripts/sync-revise-skill.sh, or hand-edit SKILL.md\n".
        "so the fallback points at the directory containing SKILL.md.\n";
}
open my $out, ">:encoding(UTF-8)", $p or die "write $p: $!\n";
print $out $s; close $out;
print "  SKILL.md fallback: patched to vendored layout\n";
'

# Stamp source provenance so `--check` and readers can tell which commit is vendored.
# No timestamp on purpose: the file changes only when the source HEAD changes, so a
# re-sync from the same commit is a no-op (idempotent).
SRC_SHA=$(src_head); SRC_SUBJ=$(src_subject); DIRTY=$(src_dirty)
if [ -n "$SRC_SHA" ]; then
  [ -n "$DIRTY" ] && SRC_SHA="$SRC_SHA-dirty"
else
  SRC_SHA="unknown (source is not a git checkout)"; SRC_SUBJ="n/a"
fi
cat > "$SOURCE_FILE" <<EOF
# revise-for-review — vendored source provenance

This skill is a snapshot vendored from rfd1/revision-skills. The line below is the
revision-skills commit (HEAD) it was synced from. Check you are current with:
  scripts/sync-revise-skill.sh --check <revision-skills-checkout>

source-commit: $SRC_SHA
source-subject: $SRC_SUBJ
EOF

git -C "$REPO_ROOT" add "$DEST" >/dev/null 2>&1 || true
echo
[ -n "$DIRTY" ] && echo "note: source checkout has UNCOMMITTED plugin changes (stamped -dirty); commit them in revision-skills for clean provenance." >&2
echo "Synced from revision-skills @ $SRC_SHA"
echo "Next:"
echo "  git -C \"$REPO_ROOT\" diff --staged -- .claude/skills/revise-for-review   # review"
echo "  git commit && git push                                                    # publish to this repo"
echo "  git pull   # where you run Claude Code; the skill reloads live"
