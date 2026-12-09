#!/usr/bin/env bash
# Create the edge-release environment that .github/workflows/release-edge.yml
# runs in: a release to the edge sites waits there for a reviewer's approval,
# and only main may use it. The AWS role that writes the edge image trusts
# this environment alone (infra/aws/terraform/github.tf), so run this before
# applying that role. Needs gh, signed in as an admin of the repository.
#
#   infra/aws/github-environment.sh             # you are the reviewer
#   REVIEWER=octocat infra/aws/github-environment.sh
#
# Run again, it leaves an environment that already requires a reviewer as it
# is: change reviewers in the repository's Settings, Environments.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

ENVIRONMENT=edge-release
repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
path="repos/$repo/environments/$ENVIRONMENT"

reviewers="$(gh api "$path" \
  --jq '[.protection_rules[] | select(.type == "required_reviewers")] | length' 2>/dev/null || echo 0)"
if [ "${reviewers:-0}" -ge 1 ]; then
  echo "$ENVIRONMENT on $repo already requires a reviewer; left as it is"
else
  if [ -n "${REVIEWER:-}" ]; then
    reviewer_id="$(gh api "users/$REVIEWER" --jq .id)"
  else
    reviewer_id="$(gh api user --jq .id)"
  fi
  [ -n "$reviewer_id" ] || die "could not find the reviewer's GitHub account"
  # Only the branches listed below, and main is the only one listed.
  printf '{"reviewers":[{"type":"User","id":%s}],"deployment_branch_policy":{"protected_branches":false,"custom_branch_policies":true}}' \
    "$reviewer_id" | gh api -X PUT "$path" --input - >/dev/null
  echo "created $ENVIRONMENT on $repo; releases wait for ${REVIEWER:-you} to approve"
fi

branches="$(gh api "$path/deployment-branch-policies" --jq '.branch_policies[].name' 2>/dev/null || true)"
if ! printf '%s\n' "$branches" | grep -qx main; then
  gh api -X POST "$path/deployment-branch-policies" -f name=main -f type=branch >/dev/null
  echo "only main may release through $ENVIRONMENT"
fi
