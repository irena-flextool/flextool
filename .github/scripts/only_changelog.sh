#!/usr/bin/env bash
# Does a pull request change CHANGELOG.md and no other file?
#
#   PR_HEAD=<the pull request's commit> bash .github/scripts/only_changelog.sh
#
# Runs in a checkout, with fetch-depth 2, of the merge commit that GitHub makes of a pull request: the first parent is
# the target branch, the second PR_HEAD, so the merge against its first parent is what the pull request changes.  Writes
# only_changelog=true to $GITHUB_OUTPUT in that one case, and false for everything else, also when the commit is not such
# a merge: the checks then run.
set -euo pipefail

answer=false
if [ "$(git rev-parse --quiet --verify 'HEAD^2' || true)" = "$PR_HEAD" ]; then
  changed="$(git diff --name-only --no-renames 'HEAD^1' HEAD)"
  echo "changed files:"
  echo "$changed"
  if [ "$changed" = "CHANGELOG.md" ]; then
    answer=true
  fi
else
  echo "HEAD is not the merge commit of $PR_HEAD: cannot tell what the pull request changes."
fi
echo "only_changelog=$answer" >> "$GITHUB_OUTPUT"
