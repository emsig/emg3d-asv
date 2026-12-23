#!/bin/sh
# Build the website in the local branch gh-pages: the current results, and the
# (final) pages of suite-v1 in v1/. Needed because "asv gh-pages" replaces the
# whole website. It does not push.
set -e
cd "$(dirname "$0")"

# Last website of suite-v1, in the history of gh-pages.
V1=0038eb16e84714699a6e13072e288264a5659311

git fetch origin gh-pages
git branch -f gh-pages origin/gh-pages
${ASV:-uvx asv} gh-pages --no-push

tree=$( (git ls-tree gh-pages
         printf '040000 tree %s\tv1\n' "$(git rev-parse "$V1^{tree}")"
        ) | git mktree)
commit=$(git commit-tree "$tree" -p gh-pages -m "Add pages of suite-v1")
git branch -f gh-pages "$commit"

git archive gh-pages v1 | tar x -C html  # for asv preview

echo "Check it with 'asv preview' (also /v1/), then: git push origin gh-pages"
