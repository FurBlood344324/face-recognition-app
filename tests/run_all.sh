#!/usr/bin/env bash
# run_all.sh -- run one test layer, report one line per test, fail only on a real failure.
#
#   ./tests/run_all.sh unit            # pure Python, no GPU, no camera, no network (CI: every commit)
#   ./tests/run_all.sh integration     # starts the app in-process; needs the ONNX models
#   ./tests/run_all.sh                 # both, unit first
#
# Why layers: a unit test proves a function; an integration test proves the HTTP contract against
# a live app. They have different dependencies (the integration layer needs models/, which are not
# in the repo), so they belong in separate CI jobs rather than one command that skips half itself.
#
# Tests that need something absent (face images, the uniface package, the models) print SKIP and
# do not fail: a missing personal-data fixture is not a bug.
set -uo pipefail
cd "$(dirname "$0")"

LAYER="${1:-all}"

run_layer() {
  local dir="$1"
  [ -d "$dir" ] || { echo "  no $dir"; return 0; }
  local fail=0 ran=0 skipped=0
  echo "== $dir"
  for t in "$dir"/test_*.py; do
    [ -e "$t" ] || continue
    printf '  %-30s ' "$(basename "$t")"
    out="$(timeout 300 python3 "$t" 2>&1)"
    rc=$?
    if [ "$rc" = 0 ]; then
      printf 'ok   %s\n' "$(printf '%s' "$out" | tail -1 | head -c 64)"; ran=$((ran+1))
    elif printf '%s' "$out" | head -3 | grep -q '^SKIP'; then
      printf 'skip %s\n' "$(printf '%s' "$out" | grep -m1 '^SKIP' | sed 's/^SKIP  //' | head -c 56)"
      skipped=$((skipped+1))
    else
      printf 'FAIL\n'; printf '%s\n' "$out" | tail -14 | sed 's/^/      /'
      fail=1
    fi
  done
  printf '  %d ok, %d skipped%s\n\n' "$ran" "$skipped" "$([ "$fail" = 0 ] && echo '' || echo ', FAILURES ABOVE')"
  return "$fail"
}

case "$LAYER" in
  unit)        run_layer unit; exit $? ;;
  integration) run_layer integration; exit $? ;;
  all)         run_layer unit; a=$?; run_layer integration; b=$?
               [ "$a" = 0 ] && [ "$b" = 0 ] && exit 0 || exit 1 ;;
  *)           echo "usage: $0 [unit|integration|all]" >&2; exit 2 ;;
esac
