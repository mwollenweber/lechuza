#!/usr/bin/env bash
# Until DNS exists Caddy serves the Elastic IP with its own CA. This writes
# var/aws-ca.pem: certifi's public roots plus Caddy's root, so the edge can
# verify the host and still reach Slack and webhooks. Then run the edge with
#   SSL_CERT_FILE=var/aws-ca.pem uv run edge run --config edge.local.yaml
# Not needed once the domain has a Let's Encrypt certificate.
set -euo pipefail
source "$(dirname "$0")/lib.sh"

tf_load instance_id region # for ssm_run
out="$REPO_ROOT/var/aws-ca.pem"
mkdir -p "$(dirname "$out")"
root="$(ssm_run "read caddy root" "docker compose -f /opt/lechuza/compose.yml exec -T caddy cat /data/caddy/pki/authorities/local/root.crt" |
  sed -n '/BEGIN CERTIFICATE/,/END CERTIFICATE/p')"
[ -n "$root" ] || die "no root certificate from caddy"
certifi="$(cd "$REPO_ROOT" && UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-.venv.nosync}" uv run python -c 'import certifi; print(certifi.where())')"
{ cat "$certifi"; printf '\n# lechuza caddy local root\n%s\n' "$root"; } > "$out"
echo "wrote $out"
