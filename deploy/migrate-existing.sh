#!/usr/bin/env bash
# migrate-existing.sh -- bring the data of an older checkout forward to an appliance install.
#
# The installer never moves identity data: gallery.json (biometric templates), sources.json
# (camera credentials), zone.json and metrics/ (decision rows) are the only copies on the box,
# and a program upgrade must not be able to lose them. This script is the explicit, one-time
# step; it refuses to run unless both sides are provably identical first.
#
#   sudo ./migrate-existing.sh ~/face-recognition-app            # old checkout -> /opt
#   sudo ./migrate-existing.sh ~/face-recognition-app --dry-run
#
# What it does, in order:
#   1. checks every data file on both sides and STOPS on any difference
#      (the caller resolves the difference; this script never picks a winner)
#   2. copies anything present only in the old tree into the new prefix
#   3. re-checks, then replaces the old files with symlinks into the new prefix
#      -- one copy, two names, no divergence later
#
# The old tree keeps its code (it may still be a useful checkout); only the data is linked.
set -euo pipefail

APP="face-recognition-app"
NEW="${PREFIX:-/opt/$APP}"
OLD="${1:-}"
DRY=0
[ "${2:-}" = "--dry-run" ] && DRY=1
[ "${1:-}" = "--dry-run" ] && { DRY=1; OLD="${2:-}"; }

say() { printf '  %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo"
[ -n "$OLD" ] || die "usage: migrate-existing.sh <old-checkout> [--dry-run]"
[ -d "$OLD" ] || die "no such directory: $OLD"
[ -d "$NEW" ] || die "$NEW does not exist -- install the appliance first"

say "old $OLD"
say "new $NEW"
[ "$DRY" = 1 ] && say "dry run: nothing is changed"

FILES="gallery.json sources.json zone.json"
DIRS="metrics"

# ---------------------------------------------------------------- 1. compare
say ""
say "comparing (a difference stops the migration, it is never resolved here)"
CONFLICTS=0
for f in $FILES; do
  if [ -L "$OLD/$f" ]; then
    say "  $f: already a link -> $(readlink "$OLD/$f")"        # migrated before
    continue
  fi
  if [ ! -f "$OLD/$f" ] && [ ! -f "$NEW/$f" ]; then
    say "  $f: absent on both sides, nothing to carry"
    continue
  fi
  if [ ! -f "$NEW/$f" ]; then
    say "  $f: only in the old tree -> will be copied"
    continue
  fi
  if [ ! -f "$OLD/$f" ]; then
    say "  $f: only in $NEW, left alone"
    continue
  fi
  A="$(md5sum "$OLD/$f" | cut -d' ' -f1)"
  B="$(md5sum "$NEW/$f" | cut -d' ' -f1)"
  if [ "$A" = "$B" ]; then
    say "  $f: identical ($A)"
  else
    say "  $f: DIFFERENT  old=$A  new=$B"
    CONFLICTS=$((CONFLICTS + 1))
  fi
done
for d in $DIRS; do
  if [ -L "$OLD/$d" ]; then
    say "  $d/: already a link -> $(readlink "$OLD/$d")"
    continue
  fi
  [ -d "$OLD/$d" ] || continue
  if [ -d "$NEW/$d" ] && [ -n "$(ls -A "$NEW/$d" 2>/dev/null)" ]; then
    # the metrics tree grows one file per day; overlapping names must match, new ones are copied
    while IFS= read -r line; do
      cmp -s "$OLD/$d/$line" "$NEW/$d/$line" 2>/dev/null || {
        say "  $d/$line: DIFFERENT or missing in $NEW"; CONFLICTS=$((CONFLICTS + 1)); }
    done < <(cd "$OLD/$d" && find . -type f | sed 's|^\./||')
    say "  $d/: compared file by file"
  else
    say "  $d/: only in the old tree -> will be copied"
  fi
done

[ "$CONFLICTS" = 0 ] || die "$CONFLICTS conflict(s): resolve them by hand, then run this again"

[ "$DRY" = 1 ] && { say ""; say "dry run: would copy + link now"; exit 0; }

# ---------------------------------------------------------------- 2. copy what is missing
say ""
say "copying"
for f in $FILES; do
  [ -L "$OLD/$f" ] && continue
  if [ -f "$OLD/$f" ] && [ ! -f "$NEW/$f" ]; then
    install -o "$(stat -c %U "$NEW")" -g "$(stat -c %G "$NEW")" -m 0600 "$OLD/$f" "$NEW/$f"
    say "  $f copied"
  fi
done
for d in $DIRS; do
  [ -L "$OLD/$d" ] && continue
  if [ -d "$OLD/$d" ]; then
    rsync -a "$OLD/$d/" "$NEW/$d/"
    say "  $d/ copied"
  fi
done

# ---------------------------------------------------------------- 3. verify, then link
say ""
say "re-checking before the swap"
for f in $FILES; do
  [ -L "$OLD/$f" ] && continue
  [ -f "$OLD/$f" ] || continue
  cmp -s "$OLD/$f" "$NEW/$f" || die "$f differs after the copy -- nothing was linked"
done
for d in $DIRS; do
  [ -L "$OLD/$d" ] && continue
  [ -d "$OLD/$d" ] || continue
  diff -rq "$OLD/$d" "$NEW/$d" >/dev/null || die "$d/ differs after the copy -- nothing was linked"
done

say "swapping the old files for links into $NEW"
for f in $FILES; do
  [ -L "$OLD/$f" ] && continue
  if [ -f "$NEW/$f" ]; then
    rm -f "$OLD/$f"
    ln -s "$NEW/$f" "$OLD/$f"
    say "  $f -> $NEW/$f"
  fi
done
for d in $DIRS; do
  [ -L "$OLD/$d" ] && continue
  if [ -d "$NEW/$d" ]; then
    rm -rf "$OLD/$d"
    ln -s "$NEW/$d" "$OLD/$d"
    say "  $d -> $NEW/$d"
  fi
done

say ""
say "done: one copy of the data, two names. Verify with:"
say "  curl -s localhost:8765/v1/gallery?set=retinaface-arcface | head -c 80"
say "  curl -s localhost:8765/v1/health"
