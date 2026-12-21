#!/usr/bin/env bash
# Check that production is up after a deploy: the images match the release,
# every container runs and is healthy, the database and S3 answer, migrations
# are at head, the api and worker logged no new errors, and the edge sites
# still check in. Needs the AWS CLI signed in; reaches the host only through
# Session Manager, as infra/aws/deploy.sh does. Changes nothing.
#
#   verify-host.sh PROD_CHECKOUT [IMAGE_TAG]
#
# PROD_CHECKOUT is a lechuza-prod checkout (for infra/aws/lib.sh and the
# Terraform outputs). A fresh clone has no Terraform state to read, so there
# the outputs come from the copy infra/aws/github-vars.sh stored in the
# repository (needs gh). With IMAGE_TAG, the running digests must be the ones
# ECR holds for that tag. Prints PASS, WARN and FAIL lines and exits 1 if
# any check failed.
set -euo pipefail

[ $# -ge 1 ] && [ $# -le 2 ] || { echo "usage: $0 PROD_CHECKOUT [IMAGE_TAG]" >&2; exit 2; }
# shellcheck source=/dev/null
source "$1/infra/aws/lib.sh"
tag="${2:-}"
if [ -z "${LECHUZA_TF_OUTPUTS:-}" ] && [ ! -d "$1/infra/aws/terraform/.terraform" ]; then
  LECHUZA_TF_OUTPUTS="$(cd "$1" && gh variable get LECHUZA_TF_OUTPUTS)" ||
    die "$1 has no Terraform state and its repository's LECHUZA_TF_OUTPUTS variable could not be read"
  export LECHUZA_TF_OUTPUTS
fi
tf_load region instance_id ecr_api ecr_worker ecr_caddy
region="$(tf_out region)"

expected=""
if [ -n "$tag" ]; then
  [[ "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]] || die "invalid image tag: $tag"
  for pair in "API:$(tf_out ecr_api)" "WORKER:$(tf_out ecr_worker)" "CADDY:$(tf_out ecr_caddy)"; do
    var="${pair%%:*}" image="${pair#*:}"
    digest="$(aws ecr describe-images --region "$region" --repository-name "${image#*/}" \
      --image-ids "imageTag=$tag" --query 'imageDetails[0].imageDigest' --output text)" \
      || die "no $var image tagged $tag in ECR"
    expected+="${var}_IMAGE=$image@$digest"$'\n'
  done
fi

# The host's .env also holds the address lists, which must stay off this
# machine's output (docs/DEPLOY.md); only the *_IMAGE lines are read here.
ssm_run "verify release" "set -uo pipefail
cd /opt/lechuza || exit 1
fail=0
pass() { echo \"PASS \$*\"; }
warn() { echo \"WARN \$*\"; }
bad() { echo \"FAIL \$*\"; fail=1; }
dc() { docker compose --project-directory /opt/lechuza \"\$@\"; }

running=\$(grep -E '^(API|WORKER|CADDY)_IMAGE=' .env | sort)
expected=\$(printf '%s' '$(printf '%s' "$expected" | base64 | tr -d '\n')' | base64 -d | sort)
if [ -z \"\$expected\" ]; then
  pass 'images (not compared: no tag given)'
elif [ \"\$running\" = \"\$expected\" ]; then
  pass 'images match the release tag'
else
  bad 'images differ from the release tag'
fi
printf '%s\n' \"\$running\" | sed 's/^/  /'

for svc in \$(dc config --services); do
  state=\$(dc ps -a --format '{{.State}} {{.Health}}' \"\$svc\" 2>/dev/null | head -n 1)
  case \"\$state\" in
    'running healthy'|'running ') pass \"container \$svc: \$state\" ;;
    'running starting') warn \"container \$svc: still starting\" ;;
    *) bad \"container \$svc: \${state:-missing}\" ;;
  esac
done

ready=\$(dc exec -T api python -c \"import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=10).read().decode())\" 2>&1)
if printf '%s' \"\$ready\" | grep -q '\"ready\"'; then
  pass 'readyz: database and S3 answer'
else
  bad 'readyz'
  printf '%s\n' \"\$ready\" | tail -n 5 | sed 's/^/  /'
fi

current=\$(dc exec -T api alembic current 2>&1)
heads=\$(dc exec -T api alembic heads 2>&1)
if [ \"\$(printf '%s\n' \"\$heads\" | grep -c '(head)')\" -ne 1 ]; then
  bad 'migrations: not exactly one alembic head'
elif printf '%s' \"\$current\" | grep -q '(head)'; then
  pass \"migrations at head: \$(printf '%s' \"\$current\" | grep '(head)' | awk '{print \$1}')\"
else
  bad 'migrations: database is not at head'
fi
printf 'current: %s\nheads: %s\n' \"\$current\" \"\$heads\" | sed 's/^/  /'

# The awslogs driver keeps a local cache, so docker compose logs still reads.
if logs=\$(dc logs --no-color --since 15m api worker 2>&1); then
  errors=\$(printf '%s\n' \"\$logs\" | grep -E 'ERROR|CRITICAL|Traceback' || true)
  if [ -z \"\$errors\" ]; then
    pass 'no errors in api or worker logs in the last 15 minutes'
  else
    warn \"\$(printf '%s\n' \"\$errors\" | wc -l) error lines in api or worker logs in the last 15 minutes (last 15 below)\"
    printf '%s\n' \"\$errors\" | tail -n 15 | cut -c1-300 | sed 's/^/  /'
  fi
else
  warn 'could not read the container logs; use aws logs tail /lechuza/app'
fi

if systemctl is-active --quiet lechuza-retention.timer; then
  pass 'retention timer active'
else
  warn 'retention timer is not active'
fi

used=\$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
if [ \"\$used\" -ge 85 ]; then warn \"root disk \$used% full\"; else pass \"root disk \$used% full\"; fi

echo 'INFO edge agents (last seen):'
dc exec -T api python -m api.agents list 2>&1 | sed 's/^/  /'
exit \$fail"
