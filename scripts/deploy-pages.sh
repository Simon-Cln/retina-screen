#!/usr/bin/env bash
# Build the static site and publish it to the gh-pages branch (GitHub Pages).
# The model must already be exported to frontend/public/model/ (see README).
# PAGES_REMOTE overrides the push address (the CI workflow passes one with a token).
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
repo="${PAGES_REMOTE:-$(git -C "$root" remote get-url origin)}"
name="$(basename -s .git "$repo")"
author="$(git -C "$root" config user.name || echo "github-actions[bot]")"
email="$(git -C "$root" config user.email || echo "41898282+github-actions[bot]@users.noreply.github.com")"

if [ ! -f "$root/frontend/public/model/model.onnx" ]; then
  echo "frontend/public/model/model.onnx is missing: run 'python -m retina_screen.export' first." >&2
  exit 1
fi

cd "$root/frontend"
VITE_BASE="/$name/" npm run build

cd dist
touch .nojekyll
rm -rf .git
git init --quiet --initial-branch=gh-pages
git add --all
git -c user.name="$author" -c user.email="$email" \
  commit --quiet --message "Deploy $(git -C "$root" rev-parse --short HEAD)"
git push --force "$repo" gh-pages
rm -rf .git
