#!/usr/bin/env bash
# Keeps the forecast chain running. Usage: keep_alive.sh <own workflow> <other workflow>
# Needs GH_TOKEN (actions: write), REPO, RUN_ID and REF.
# 1. Starts the next run of the workflow this run belongs to.
# 2. Restarts the other workflow if its chain has stopped.
set -euo pipefail
own=$1
other=$2

latest() { # id, status, seconds since created, seconds since updated
  gh api "repos/$REPO/actions/workflows/$1/runs?per_page=1" \
    --jq '.workflow_runs[0] | [.id, .status, (now - (.created_at | fromdate) | floor), (now - (.updated_at | fromdate) | floor)] | @tsv'
}
start() { gh api -X POST "repos/$REPO/actions/workflows/$1/dispatches" -f ref="$REF"; }

read -r id _ age _ < <(latest "$own")
if [ "$id" != "$RUN_ID" ]; then
  echo "A newer run ($id) carries the chain on."
  exit 0
fi
if [ "$age" -lt 900 ]; then
  echo "Only ${age}s since this run started: no wait timer is set. Not chaining."
  exit 0
fi
start "$own"

read -r id status _ idle < <(latest "$other") || true
if [ -z "${id:-}" ]; then
  echo "$other has never run: starting it."
  start "$other"
elif { [ "$status" = completed ] && [ "$idle" -gt 1200 ]; } ||
  { [ "$status" = waiting ] && [ "$idle" -gt 7200 ]; }; then
  echo "::warning::$other stopped (run $id, $status, idle for ${idle}s): restarting it."
  start "$other"
else
  echo "$other is alive (run $id, $status, idle for ${idle}s)."
fi
