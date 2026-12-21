#!/usr/bin/env bash
# Wait for lechuza-prod's CI and then its Deploy workflow on one commit, and
# say how they ended. Polls the GitHub REST API through gh; changes nothing.
#
#   wait-runs.sh OWNER/REPO SHA
#
# Exit status: 0 CI and Deploy passed; 1 CI failed; 2 Deploy failed;
# 3 CI passed but no Deploy run started for SHA; 4 timed out waiting.
set -euo pipefail

[ $# -eq 2 ] || { echo "usage: $0 OWNER/REPO SHA" >&2; exit 2; }
repo="$1" sha="$2"
poll=30
# The worker image compiles insightface; with a cold cache the images job
# alone may take its full 90 minutes, and the rollout up to 30 more.
ci_timeout=$((45 * 60))
deploy_timeout=$((130 * 60))
# workflow_run starts Deploy a few seconds after CI ends; allow for a slow queue.
deploy_start_grace=$((5 * 60))

# latest FILE: "id status conclusion url" of the newest run of the workflow
# .github/workflows/FILE on SHA, or nothing. By file, not by name: a run's
# name is its run-name when the workflow sets one, and Deploy's carries the
# commit ("Deploy <sha>").
latest() {
  gh api "repos/$repo/actions/runs?head_sha=$sha&per_page=50" \
    --jq "[.workflow_runs[] | select(.path == \".github/workflows/$1\")] | sort_by(.created_at) | last
          | select(. != null) | \"\(.id) \(.status) \(.conclusion // \"-\") \(.html_url)\""
}

failed_steps() {
  gh api "repos/$repo/actions/runs/$1/jobs?per_page=100" \
    --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "timed_out" or .conclusion == "cancelled")
          | .name as $job
          | ([.steps[]? | select(.conclusion == "failure" or .conclusion == "timed_out" or .conclusion == "cancelled") | .name] | join(", ")) as $steps
          | "  \($job): \(.conclusion)\(if $steps == "" then "" else " at " + $steps end)"' || true
}

# wait_for FILE TIMEOUT START_GRACE: wait until the newest run of workflow
# FILE on SHA completes. Sets run_id, conclusion and url. Returns 3 if no run appears
# within START_GRACE seconds (0 means wait the whole TIMEOUT), 4 on timeout.
wait_for() {
  local file="$1" timeout="$2" grace="$3" start=$SECONDS line status
  while :; do
    line="$(latest "$file" || true)"
    if [ -n "$line" ]; then
      read -r run_id status conclusion url <<< "$line"
      [ "$status" != completed ] || return 0
    elif [ "$grace" -gt 0 ] && [ $((SECONDS - start)) -ge "$grace" ]; then
      return 3
    fi
    [ $((SECONDS - start)) -lt "$timeout" ] || return 4
    sleep "$poll"
  done
}

echo "waiting for CI on $repo@${sha:0:7}"
rc=0
wait_for ci.yml "$ci_timeout" 0 || rc=$?
if [ "$rc" -eq 4 ]; then
  echo "TIMEOUT: CI did not finish within $((ci_timeout / 60)) minutes ${url:-}"
  exit 4
fi
echo "CI: $conclusion $url"
if [ "$conclusion" != success ]; then
  failed_steps "$run_id"
  exit 1
fi

echo "waiting for Deploy on $repo@${sha:0:7}"
rc=0
wait_for deploy.yml "$deploy_timeout" "$deploy_start_grace" || rc=$?
case "$rc" in
  3) echo "DEPLOY_NOT_TRIGGERED: no Deploy run on ${sha:0:7} within $((deploy_start_grace / 60)) minutes of CI passing"
     exit 3 ;;
  4) echo "TIMEOUT: Deploy did not finish within $((deploy_timeout / 60)) minutes $url"
     exit 4 ;;
esac
echo "Deploy: $conclusion $url"
if [ "$conclusion" != success ]; then
  failed_steps "$run_id"
  exit 2
fi
