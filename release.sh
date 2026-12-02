#!/usr/bin/env bash
# release.sh -- build the appliance and publish it as a GitHub release.
#
#   ./release.sh v0.1.0                 # tag must not exist yet, working tree must be clean
#   ./release.sh v0.1.0 --dry-run       # build and verify, print the gh command, publish nothing
#
# Why this exists: `build_appliance.sh` produces the artefact, but a file in ./out says nothing
# about which source built it once it is copied to a box or a disk fills up. A release ties the
# artefact to a tag, a commit and a checksum in one place, so a box can answer "what is running
# here and where did it come from" without the build machine.
set -euo pipefail
cd "$(dirname "$0")"

TAG=""
DRY=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY=1 ;;
    -*) echo "unknown option: $arg" >&2; exit 2 ;;
    *) TAG="$arg" ;;
  esac
done

say() { printf '  %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ -n "$TAG" ] || die "usage: ./release.sh v0.1.0 [--dry-run]"
case "$TAG" in
  v[0-9]*) ;;
  *) die "the tag must look like v0.1.0 (git describe needs the v prefix to sort versions)" ;;
esac

echo "== preflight"
# A release must be reproducible from the tag alone: an uncommitted change means the artefact
# was built from something nobody can check out later.
if [ -n "$(git status --porcelain)" ]; then
  git status --short | sed 's/^/    /' >&2
  die "the working tree is dirty -- commit or stash first, a release must build from the tag"
fi
if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  die "$TAG already exists (releases are immutable: bump the version instead of moving a tag)"
fi
# main is protected by a pull request, but a tag can be cut from anything: a local branch with an
# unpushed (or unmerged) commit would publish an artefact nobody reviewed and `main` does not
# contain. The tag must be an ancestor-or-equal of main, and main must be what origin has.
if ! git merge-base --is-ancestor HEAD main 2>/dev/null; then
  die "HEAD is not on main -- a release is cut from main, after the pull request is merged"
fi
if [ "$(git rev-parse main)" != "$(git rev-parse origin/main 2>/dev/null || echo local)" ]; then
  die "local main differs from origin/main -- pull (or push) so the release matches what CI tested"
fi
say "on $(git branch --show-current), main is in sync with origin"
for m in retinaface_mnet_v2.static.onnx arcface_mnet.static.onnx; do
  [ -f "${FRA_MODELS:-./models}/$m" ] || die "missing ${FRA_MODELS:-./models}/$m (run: python3 scripts/export_models.py)"
done
say "clean tree, $TAG is free, models present"

echo "== tag"
git tag -a "$TAG" -m "face-recognition-app $TAG"
say "created $TAG at $(git rev-parse --short HEAD)"

echo "== build"
# Build from the tag, not from the branch: this is what makes the artefact match the release.
ARCH=aarch64 ./build_appliance.sh --with-wheels
RUN="$(ls -t out/*.run | head -1)"
[ -f "$RUN" ] || die "the build produced no .run"
say "artefact $(basename "$RUN") ($(du -h "$RUN" | cut -f1))"

echo "== verify"
# Prove the artefact carries its own provenance before it is published.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
( cd "$TMP" && bash "$OLDPWD/$RUN" --noexec --target ex >/dev/null 2>&1 ) || die "the package does not extract"
for f in VERSION BUILD-INFO; do
  [ -f "$TMP/ex/$f" ] || die "the package has no $f -- provenance would be lost"
done
grep -q "^commit=$(git rev-parse HEAD)$" "$TMP/ex/BUILD-INFO" \
  || die "BUILD-INFO commit does not match HEAD ($(grep '^commit=' "$TMP/ex/BUILD-INFO"))"
grep -q "^dirty=no$" "$TMP/ex/BUILD-INFO" || die "BUILD-INFO says the tree was dirty"
say "VERSION=$(cat "$TMP/ex/VERSION") · commit matches · dirty=no"

echo "== checksums"
SUMS="$(dirname "$RUN")/SHA256SUMS"
( cd "$(dirname "$RUN")" && sha256sum "$(basename "$RUN")" > "$(basename "$SUMS")" )
say "$(cat "$SUMS")"

echo "== notes"
NOTES="$TMP/notes.md"
{
  echo "## face-recognition-app $TAG"
  echo
  echo '```'
  cat "$TMP/ex/BUILD-INFO"
  echo '```'
  echo
  echo "**Install on a box:**"
  echo '```bash'
  echo "scp $(basename "$RUN") <host>:~ && ssh <host> 'sudo ./$(basename "$RUN")'"
  echo '```'
  echo
  echo "The installer builds the TensorRT engines on the target board (~14 min) unless it finds"
  echo "engines already present; they are bound to the board and the TensorRT build, so they are"
  echo "never shipped in this artefact."
} > "$NOTES"

if [ "$DRY" = 1 ]; then
  echo
  echo "== dry run: nothing published. To publish:"
  say "git push origin $TAG"
  say "gh release create $TAG '$RUN' '$SUMS' --title '$TAG' --notes-file <notes>"
  say "(notes written to $NOTES -- rerun without --dry-run to use them)"
  exit 0
fi

echo "== publish"
git push origin "$TAG"
gh release create "$TAG" "$RUN" "$SUMS" --title "$TAG" --notes-file "$NOTES"

echo
echo "== done"
gh release view "$TAG" --json url,assets --jq '"  " + .url + "\n  assets: " + ([.assets[].name] | join(", "))'
