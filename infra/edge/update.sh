#!/bin/sh
# On a site box: log Docker in to ECR with the pull-only key, pull the edge
# image named in .env and (re)start it. Run it again to update. Needs only
# Docker with the Compose plugin; the AWS CLI runs from its own image.
set -eu
cd "$(dirname "$0")"
[ -f .env ] || { echo "error: no .env here (copy env.example)" >&2; exit 1; }
[ -f pull.env ] || { echo "error: no pull.env here (copy pull.env.example)" >&2; exit 1; }
[ -f edge.yaml ] || { echo "error: no edge.yaml here (start from edge.example.yaml)" >&2; exit 1; }

val() { sed -n "s/^$1=//p" "$2" | tail -n 1; }
image="$(val EDGE_IMAGE .env)"
registry="${image%%/*}"

docker run --rm \
  -e AWS_ACCESS_KEY_ID="$(val ECR_ACCESS_KEY_ID pull.env)" \
  -e AWS_SECRET_ACCESS_KEY="$(val ECR_SECRET_ACCESS_KEY pull.env)" \
  -e AWS_DEFAULT_REGION="$(val ECR_REGION pull.env)" \
  amazon/aws-cli:2.22.0 ecr get-login-password |
  docker login --username AWS --password-stdin "$registry"

docker compose pull --quiet
docker compose up -d --remove-orphans
docker image prune -f >/dev/null
docker compose ps
