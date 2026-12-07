#!/usr/bin/env bash
# Write the lechuza/api secret: DATABASE_URL from Terraform plus the agent
# key, first admin's password and alert credentials from a .env file
# (default: the repo's .env). Values never reach argv or the terminal.
#
#   infra/aws/put-secrets.sh [path/to/.env]
set -euo pipefail
source "$(dirname "$0")/lib.sh"

env_file="${1:-$REPO_ROOT/.env}"
[ -f "$env_file" ] || die "no $env_file; pass the .env path"

# database_url is sensitive, so only the state has it: never read the
# LECHUZA_TF_OUTPUTS copy, even if it is set in this shell.
unset LECHUZA_TF_OUTPUTS
tf_load database_url region api_secret_id
database_url="$(tf_out database_url)"
region="$(tf_out region)"
api_secret_id="$(tf_out api_secret_id)"

tmp="$(mktemp)"
chmod 0600 "$tmp"
trap 'rm -f "$tmp"' EXIT

DATABASE_URL="$database_url" ENV_FILE="$env_file" python3 - "$tmp" <<'PY'
import json, os, sys

keys = ("LECHUZA_AGENT_KEY", "LECHUZA_ADMIN_PASSWORD", "SLACK_WEBHOOK_URL",
        "ALERT_WEBHOOK_URL", "SMTP_USER", "SMTP_PASS")
env = {}
with open(os.environ["ENV_FILE"], encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        env[name.strip()] = value.strip().strip("'\"")
secret = {"DATABASE_URL": os.environ["DATABASE_URL"]}
secret.update({k: env[k] for k in keys if env.get(k)})
if "LECHUZA_AGENT_KEY" not in secret:
    sys.exit("LECHUZA_AGENT_KEY is missing from the .env file")
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(secret, fh)
print("keys:", ", ".join(sorted(secret)))
PY

aws secretsmanager put-secret-value --region "$region" \
  --secret-id "$api_secret_id" --secret-string "file://$tmp" >/dev/null
echo "wrote $api_secret_id; restart the api (deploy.sh) to pick it up"
