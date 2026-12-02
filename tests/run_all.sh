#!/usr/bin/env bash
# run_all.sh -- run every test, report one line each, fail only on a real failure.
#
# The suite has two kinds of test: those that always run (no GPU, no camera, no network, no
# personal data) and those that need face images or the uniface package, which are not in the
# repo. The second kind says SKIP and does not fail the run -- a missing fixture is not a bug.
#
#   ./tests/run_all.sh              # from the project root
#   YUZ_FIXTURES=~/faces ./tests/run_all.sh
set -uo pipefail
cd "$(dirname "$0")"

fail=0
ran=0
skipped=0
for t in test_*.py; do
  printf '%-26s ' "$t"
  out="$(timeout 180 python3 "$t" 2>&1)"
  rc=$?
  last="$(printf '%s' "$out" | tail -1)"
  case "$rc" in
    0) printf 'ok   %s\n' "$(printf '%s' "$last" | head -c 70)"; ran=$((ran+1)) ;;
    *)
      if printf '%s' "$out" | head -3 | grep -q '^SKIP'; then
        printf 'skip %s\n' "$(printf '%s' "$out" | grep -m1 '^SKIP' | sed 's/^SKIP  //' | head -c 60)"
        skipped=$((skipped+1))
      else
        printf 'FAIL\n'
        printf '%s\n' "$out" | tail -12 | sed 's/^/    /'
        fail=1
      fi
      ;;
  esac
done
echo
printf '%d ok, %d skipped' "$ran" "$skipped"
[ "$fail" = 0 ] && { echo ", 0 failed"; exit 0; } || { echo ", FAILURES ABOVE"; exit 1; }
