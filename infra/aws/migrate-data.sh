#!/usr/bin/env bash
# One-time move of the local Compose data into AWS: Postgres into RDS and the
# crops bucket into S3. Run from home (the bucket only accepts the home IP).
#
# Before: stop the local api and worker (`docker compose stop api worker`)
# so the edge spools new events instead of writing them locally; keep the
# local db and s3 services up. After: point the edge's api.url at AWS and
# restart it; the spool drains into AWS.
#
#   infra/aws/migrate-data.sh          # refuses if RDS already has events
#   FORCE=1 infra/aws/migrate-data.sh  # replaces whatever RDS holds
set -euo pipefail
source "$(dirname "$0")/lib.sh"

project="${LOCAL_COMPOSE_PROJECT:-lechuza}"
local_s3="${LOCAL_S3_URL:-http://127.0.0.1:${LECHUZA_S3_PORT:-9000}}"
local_bucket="${LOCAL_BUCKET:-lechuza-crops}"
# Every output this script and ssm_run use, checked before anything moves.
tf_load region bucket worker_secret_id site instance_id
region="$(tf_out region)"
bucket="$(tf_out bucket)"
worker_secret_id="$(tf_out worker_secret_id)"
site="$(tf_out site)"

db="$(docker ps -q --filter "label=com.docker.compose.project=$project" --filter label=com.docker.compose.service=db)"
[ -n "$db" ] || die "local db container for compose project '$project' is not running"
if [ -n "$(docker ps -q --filter "label=com.docker.compose.project=$project" --filter label=com.docker.compose.service=api)" ]; then
  die "stop the local api and worker first: docker compose stop api worker"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# --- Postgres ----------------------------------------------------------------
echo "dumping local Postgres"
docker exec "$db" pg_dump -U lechuza -d lechuza -Fc --no-owner --no-acl > "$work/lechuza.dump"
dump_key="ops/lechuza-$(date -u +%Y%m%dT%H%M%SZ).dump"
aws s3 cp --region "$region" --only-show-errors "$work/lechuza.dump" "s3://$bucket/$dump_key"

# The host restores inside the VPC (RDS has no public endpoint). The api and
# worker stop for the swap so nothing writes mid-restore.
ssm_run "restore $dump_key" "set -euo pipefail
cd /opt/lechuza
url=\$(aws secretsmanager get-secret-value --region $region --secret-id $worker_secret_id \
  --query SecretString --output text | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"DATABASE_URL\"].replace(\"+psycopg\", \"\"))')
aws s3 cp --region $region --only-show-errors s3://$bucket/$dump_key /tmp/lechuza.dump
aws s3 rm --region $region --only-show-errors s3://$bucket/$dump_key
psql() { docker run --rm -i -v /tmp:/dump postgres:16-alpine psql \"\$url\" -v ON_ERROR_STOP=1 -qtA \"\$@\"; }
events=\$(psql -c \"select case when to_regclass('public.event') is null then 0 else (select count(*) from event) end\")
if [ \"\$events\" != 0 ] && [ '${FORCE:-}' != 1 ]; then
  rm -f /tmp/lechuza.dump
  echo \"RDS already holds \$events events; rerun with FORCE=1 to replace them\" >&2
  exit 1
fi
[ -f compose.yml ] && docker compose stop api worker
psql -c 'drop schema public cascade; create schema public;'
docker run --rm -v /tmp:/dump postgres:16-alpine pg_restore --no-owner --no-acl --exit-on-error -d \"\$url\" /dump/lechuza.dump
rm -f /tmp/lechuza.dump
echo \"restored \$(psql -c 'select count(*) from event') events\"
[ -f compose.yml ] && docker compose up -d
true"

# --- S3 ------------------------------------------------------------------------
echo "copying $local_bucket from $local_s3"
env -u AWS_SESSION_TOKEN -u AWS_PROFILE AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test \
  aws s3 sync --endpoint-url "$local_s3" --region us-east-1 --only-show-errors \
  "s3://$local_bucket" "$work/s3"
aws s3 sync --region "$region" --only-show-errors "$work/s3" "s3://$bucket"
echo "copied $(find "$work/s3" -type f | wc -l | tr -d ' ') objects to s3://$bucket"
echo "now set the edge's api.url to https://$site and restart it"
