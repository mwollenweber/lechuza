#!/usr/bin/env bash
# Store what .github/workflows/deploy.yml needs as repository variables:
# the deploy role's ARN and the non-sensitive Terraform outputs (the runner
# cannot read the state, which holds the database password). Run it after
# any `terraform apply` that changes an output. Needs gh, signed in.
#
#   infra/aws/github-vars.sh
#   ALLOW_MISSING="ecr_caddy" infra/aws/github-vars.sh  # an apply still pending
set -euo pipefail
source "$(dirname "$0")/lib.sh"
# This publishes the state; never read the copy of it that it replaces.
unset LECHUZA_TF_OUTPUTS

repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
state="$(terraform -chdir="$TF_DIR" output -json)" || die "could not read the Terraform outputs"
# Every output the configuration declares must be in the state: one that is
# not was added without a `terraform apply`, and publishing without it would
# only fail later, in a deploy. ALLOW_MISSING names any to publish without,
# for a rollout applied in stages (docs/DEPLOY.md). And only what it declares
# is published: an output it has dropped, as it dropped the address lists,
# can stay in the state until the next full apply.
declared="$(sed -n 's/^output "\([^"]*\)".*/\1/p' "$TF_DIR"/*.tf)"
outputs="$(printf '%s' "$state" | DECLARED="$declared" ALLOW_MISSING="${ALLOW_MISSING:-}" python3 -c '
import json, os, sys
state = json.load(sys.stdin)
declared = set(os.environ["DECLARED"].split())
missing = sorted(declared - set(state))
blocking = [name for name in missing if name not in os.environ["ALLOW_MISSING"].split()]
if blocking:
    sys.exit("error: the Terraform state has no " + ", ".join(blocking)
             + "; run terraform apply first, or name them in ALLOW_MISSING to publish"
             " without them (docs/DEPLOY.md)")
if missing:
    print("note: publishing without " + ", ".join(missing) + " (ALLOW_MISSING)", file=sys.stderr)
print(json.dumps({k: v["value"] for k, v in state.items()
                  if k in declared and not v["sensitive"]}))')"
tf_load_json state "$state" github_deploy_role_arn region
role_arn="$(tf_out github_deploy_role_arn)"
region="$(tf_out region)"

gh variable set AWS_DEPLOY_ROLE_ARN --repo "$repo" --body "$role_arn"
gh variable set AWS_REGION --repo "$repo" --body "$region"
gh variable set LECHUZA_TF_OUTPUTS --repo "$repo" --body "$outputs"
echo "set AWS_DEPLOY_ROLE_ARN, AWS_REGION and LECHUZA_TF_OUTPUTS on $repo"
