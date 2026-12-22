#!/usr/bin/env bash
# Build and push the api, worker and caddy images, then roll out on the host.
# The api runs migrations on start; a failed rollout is not an automatic rollback.
#
#   infra/aws/deploy.sh                       # build, push, roll out
#   SKIP_BUILD=1 infra/aws/deploy.sh          # only if one complete image set
#   SKIP_BUILD=1 IMAGE_TAG=abc1234 infra/aws/deploy.sh  # already pushed set
set -euo pipefail
source "$(dirname "$0")/lib.sh"

# Every output this script and ssm_run use, read once and checked here so
# that a missing or empty one stops the deploy before building or touching
# the host. The address lists Caddy enforces are not among them: the host
# reads those itself, from the Parameter Store parameter cidrs_parameter
# names, so the home and site IPs never reach this machine or a runner's log.
tf_load region ecr_registry ecr_api ecr_worker ecr_caddy cidrs_parameter bucket face_queue \
  api_secret_id worker_secret_id log_group site tls_issuer instance_id
region="$(tf_out region)"
registry="$(tf_out ecr_registry)"
ecr_api="$(tf_out ecr_api)"
ecr_worker="$(tf_out ecr_worker)"
ecr_caddy="$(tf_out ecr_caddy)"
cidrs_parameter="$(tf_out cidrs_parameter)"
bucket="$(tf_out bucket)"
face_queue="$(tf_out face_queue)"
api_secret_id="$(tf_out api_secret_id)"
worker_secret_id="$(tf_out worker_secret_id)"
log_group="$(tf_out log_group)"
site="$(tf_out site)"
tls_issuer="$(tf_out tls_issuer)"
image_gb="$(tf_out_or public_image_gb_per_day 20)"
ga_id="$(tf_out_or ga_measurement_id "")"
geocoder_url="$(tf_out_or geocoder_url "")"

tmp="$(mktemp -d)"
cleanup_local() {
  rm -f -- "$tmp/api.json" "$tmp/worker.json" "$tmp/caddy.json"
  rmdir -- "$tmp"
}
trap cleanup_local EXIT

if [ "${SKIP_BUILD:-}" != 1 ]; then
  commit="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
  # Include untracked inputs as well as tracked/staged changes. Every build also
  # gets a UUID, so even ignored inputs or repeated builds cannot reuse a tag.
  changes="$(git -C "$REPO_ROOT" status --porcelain --untracked-files=all -- \
    api common vision worker infra/aws/host/caddy pyproject.toml uv.lock README.md alembic.ini)"
  dirty=""
  [ -z "$changes" ] || dirty="-dirty"
  tag="${commit}${dirty}-$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
  aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
  docker build --platform linux/arm64 -f "$REPO_ROOT/api/Dockerfile" -t "$ecr_api:$tag" "$REPO_ROOT"
  docker build --platform linux/arm64 -f "$REPO_ROOT/worker/Dockerfile" -t "$ecr_worker:$tag" "$REPO_ROOT"
  docker build --platform linux/arm64 -t "$ecr_caddy:$tag" "$AWS_DIR/host/caddy"
  docker push "$ecr_api:$tag"
  docker push "$ecr_worker:$tag"
  docker push "$ecr_caddy:$tag"
else
  if [ "${IMAGE_TAG+x}" = x ]; then
    tag="$IMAGE_TAG"
    [[ "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]] || die "invalid image tag: $tag"
  else
    tag=""
  fi
fi

# AWS CLI's JSON paginator combines every page. A failed request stops the
# deployment, and a leftover nextToken is rejected below rather than ignored.
# Query by tag when one was specified; otherwise inspect all three repositories.
for repo in api worker caddy; do
  case "$repo" in
    api) image="$ecr_api" ;;
    worker) image="$ecr_worker" ;;
    caddy) image="$ecr_caddy" ;;
  esac
  if [ -n "$tag" ]; then
    # Validate before passing a tag through the CLI's shorthand syntax.
    [[ "$tag" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]] || die "invalid image tag: $tag"
    aws ecr describe-images --region "$region" --repository-name "${image#*/}" \
      --image-ids "imageTag=$tag" --output json --no-cli-pager > "$tmp/$repo.json" || die "cannot resolve $repo image tag $tag"
  else
    aws ecr describe-images --region "$region" --repository-name "${image#*/}" \
      --page-size 100 --output json --no-cli-pager > "$tmp/$repo.json" || die "cannot list $repo images"
  fi
done

# A shared Caddy digest can have multiple release tags with the same push time,
# so registry timestamps cannot reliably identify the most recently deployed
# set. When multiple different sets exist, require an explicit tag.
# Pin each resolved digest: a tag may change after this snapshot was read.
resolved="$(python3 - "$tag" "$tmp/api.json" "$tmp/worker.json" "$tmp/caddy.json" <<'PY'
import json
import re
import sys

try:
    requested, *paths = sys.argv[1:]
    repositories = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("nextToken") or not isinstance(data.get("imageDetails"), list):
            raise ValueError(f"incomplete or invalid ECR response: {path}")
        tags = {}
        for detail in data["imageDetails"]:
            digest = detail.get("imageDigest", "")
            image_tags = detail.get("imageTags", [])
            if not isinstance(image_tags, list):
                raise ValueError(f"invalid image tags: {path}")
            for tag in image_tags:
                if not isinstance(tag, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", tag):
                    continue
                if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
                    raise ValueError(f"invalid digest for {tag}: {path}")
                if tag in tags:
                    raise ValueError(f"duplicate tag {tag}: {path}")
                tags[tag] = digest
        repositories.append(tags)
    complete = set.intersection(*(set(repo) for repo in repositories))
    if requested:
        if requested not in complete:
            raise ValueError(f"image tag {requested} is not present in all three repositories")
        tag = requested
    else:
        if not complete:
            raise ValueError("no complete image tag exists in all three repositories")
        sets = {tuple(repo[t] for repo in repositories) for t in complete}
        if len(sets) != 1:
            raise ValueError("multiple complete image sets exist; specify IMAGE_TAG to avoid selecting the wrong release")
        tag = min(complete)
    print(tag)
    for repo in repositories:
        print(repo[tag])
except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
    print(f"error resolving images: {exc}", file=sys.stderr)
    sys.exit(1)
PY
)"
# Bash 3 on macOS has no mapfile. Resolver output contains only validated tokens.
# shellcheck disable=SC2086
set -- $resolved
tag="$1"
api_digest="$2"
worker_digest="$3"
caddy_digest="$4"

host_env="$(cat <<ENV
AWS_REGION=$region
API_IMAGE=$ecr_api@$api_digest
WORKER_IMAGE=$ecr_worker@$worker_digest
CADDY_IMAGE=$ecr_caddy@$caddy_digest
S3_BUCKET=$bucket
FACE_QUEUE=$face_queue
API_SECRET_ID=$api_secret_id
WORKER_SECRET_ID=$worker_secret_id
LOG_GROUP=$log_group
LECHUZA_SITE=$site
LECHUZA_TLS_ISSUER=$tls_issuer
PUBLIC_IMAGE_GB_PER_DAY=$image_gb
LECHUZA_GA_ID=$ga_id
LECHUZA_GEOCODER_URL=$geocoder_url
ENV
)"

b64() { base64 < "$1" | tr -d '\n'; }
printf -v region_arg '%q' "$region"
printf -v registry_arg '%q' "$registry"
printf -v caddy_image_arg '%q' "$ecr_caddy@$caddy_digest"
printf -v cidrs_parameter_arg '%q' "$cidrs_parameter"
ssm_run "deploy $tag" "set -euo pipefail
cloud-init status --wait >/dev/null
cd /opt/lechuza
# Serialize deployments so that staging and promotion cannot interleave.
exec 9>.deploy.lock
flock -n 9 || { echo 'another deployment is in progress' >&2; exit 1; }
stage_compose=''
stage_caddy=''
stage_env=''
promotion_started=0
cleanup() {
  status=\$?
  rm -f -- \"\$stage_compose\" \"\$stage_caddy\" \"\$stage_env\"
  if [ \"\$status\" -ne 0 ] && [ \"\$promotion_started\" = 1 ]; then
    echo 'Deployment failed during promotion or rollout; live files or services may be partially updated. Migrations are not automatically reversed.' >&2
  fi
}
trap cleanup EXIT
# Staging files share the live directory: Compose resolves relative bind mounts
# against the first Compose file. Keep the existing project directory/name too.
stage_compose=\$(mktemp /opt/lechuza/.compose.XXXXXX)
stage_caddy=\$(mktemp /opt/lechuza/.Caddyfile.XXXXXX)
stage_env=\$(mktemp /opt/lechuza/.env.XXXXXX)
echo '$(b64 "$AWS_DIR/host/compose.yml")' | base64 -d > \"\$stage_compose\"
echo '$(b64 "$AWS_DIR/host/Caddyfile")' | base64 -d > \"\$stage_caddy\"
echo '$(printf '%s\n' "$host_env" | base64 | tr -d '\n')' | base64 -d > \"\$stage_env\"
# The address lists, straight from Parameter Store. Only its three
# LECHUZA_*_CIDRS lines are staged, each set exactly once and holding nothing
# but addresses, so the parameter cannot override a line above or leave a
# list to a default. The errors name the list, never its contents.
cidrs=\$(aws ssm get-parameter --region $region_arg --name $cidrs_parameter_arg --query Parameter.Value --output text) \\
  || { echo 'error: could not read the address lists from Parameter Store; run terraform apply (docs/DEPLOY.md)' >&2; exit 1; }
ipv4='^([0-9]{1,3}\.){3}[0-9]{1,3}(/[0-9]{1,2})?\$'
ipv6='^[0-9A-Fa-f:]*:[0-9A-Fa-f:]*(/[0-9]{1,3})?\$'
for name in LECHUZA_ALLOWED_CIDRS LECHUZA_PUBLIC_CIDRS LECHUZA_AGENT_CIDRS; do
  lines=\$(printf '%s\n' \"\$cidrs\" | sed -n \"/^\$name=/p\")
  [ -n \"\$lines\" ] \\
    || { echo \"error: the address lists in Parameter Store have no \$name; run terraform apply (docs/DEPLOY.md)\" >&2; exit 1; }
  value=\${lines#*=}
  case \"\$value\" in
    *\"\$name=\"*) echo \"error: the address lists in Parameter Store set \$name more than once; run terraform apply (docs/DEPLOY.md)\" >&2; exit 1 ;;
    *[!0-9A-Fa-f.:/\ ]*) echo \"error: \$name in Parameter Store holds something other than addresses; run terraform apply (docs/DEPLOY.md)\" >&2; exit 1 ;;
  esac
  count=0
  for address in \$value; do
    [[ \$address =~ \$ipv4 || \$address =~ \$ipv6 ]] \\
      || { echo \"error: \$name in Parameter Store holds something other than addresses; run terraform apply (docs/DEPLOY.md)\" >&2; exit 1; }
    count=\$((count + 1))
  done
  # Only the public list may be empty: that keeps the UI home-only.
  [ \"\$count\" -gt 0 ] || [ \"\$name\" = LECHUZA_PUBLIC_CIDRS ] \\
    || { echo \"error: the address lists in Parameter Store have no \$name; run terraform apply (docs/DEPLOY.md)\" >&2; exit 1; }
  printf '%s=%s\n' \"\$name\" \"\$value\" >> \"\$stage_env\"
done
# checked WHAT COMMAND...: run a check of the staged env. Its complaint may
# quote an address, in the list's spelling or its own, and this script's
# output is the deploy's log, so the complaint stays here on the host, in a
# file only root can read. Once both checks pass, nothing later is given a
# list it could reject.
check_log=/opt/lechuza/.deploy-check.log
checked() {
  local what=\"\$1\"
  shift
  rm -f -- \"\$check_log\"
  if ! (umask 077; \"\$@\" > \"\$check_log\" 2>&1); then
    echo \"error: \$what failed; what it printed may quote the address lists, so it is kept on the host in \$check_log\" >&2
    exit 1
  fi
  rm -f -- \"\$check_log\"
}
chmod 644 \"\$stage_compose\" \"\$stage_caddy\"
aws ecr get-login-password --region $region_arg | docker login --username AWS --password-stdin $registry_arg
checked 'docker compose config' docker compose --project-directory /opt/lechuza --env-file \"\$stage_env\" -f \"\$stage_compose\" config --quiet
docker compose --project-directory /opt/lechuza --env-file \"\$stage_env\" -f \"\$stage_compose\" pull --quiet
# Validate the actual staged Caddyfile against the image and its staged env.
checked 'caddy validate' docker run --rm --env-file \"\$stage_env\" --mount \"type=bind,src=\$stage_caddy,dst=/etc/caddy/Caddyfile,readonly\" $caddy_image_arg caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile
promotion_started=1
mv -f -- \"\$stage_compose\" compose.yml
mv -f -- \"\$stage_env\" .env
mv -f -- \"\$stage_caddy\" Caddyfile
docker compose --project-directory /opt/lechuza up -d --pull never --remove-orphans
# An atomic file replacement leaves an existing bind mount on the old inode.
docker compose --project-directory /opt/lechuza up -d --pull never --no-deps --force-recreate caddy
docker image prune -f >/dev/null
sleep 10
docker compose --project-directory /opt/lechuza ps"

echo "deployed $tag to https://$site/"
