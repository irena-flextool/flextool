#!/usr/bin/env bash
# The gate of a scheduled test workflow: has the branch new commits since the workflow's last successful scheduled run?
#
#   GH_TOKEN=... GH_REPO=owner/repo bash .github/scripts/new_commits.sh <workflow file>
#
# Writes run=true or run=false to $GITHUB_OUTPUT.  A manual run always tests.  A failed run does not count as successful,
# so the next scheduled one tests the same commit again; nor does a manual one, which may have run a part only.
set -euo pipefail

workflow="$1"
last="$(gh run list --workflow "$workflow" --branch "$GITHUB_REF_NAME" --event schedule \
  --status success --limit 1 --json headSha --jq '.[0].headSha // ""')"
echo "this commit: $GITHUB_SHA; last successful scheduled run: ${last:-none}"
if [ "$GITHUB_EVENT_NAME" = "schedule" ] && [ "$last" = "$GITHUB_SHA" ]; then
  echo "No new commits since the last successful run: skipping."
  echo "run=false" >> "$GITHUB_OUTPUT"
else
  echo "run=true" >> "$GITHUB_OUTPUT"
fi
