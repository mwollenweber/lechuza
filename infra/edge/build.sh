#!/usr/bin/env bash
# Build the edge image for amd64 and arm64 and push it to ECR, tagged with
# the commit and latest. Sites pick it up with their update.sh. amd64 is
# emulated on Apple silicon, so the first build is slow.
#
#   infra/edge/build.sh
set -euo pipefail
source "$(dirname "$0")/../aws/lib.sh"

tf_load region ecr_edge
region="$(tf_out region)"
repo="$(tf_out ecr_edge)"
tag="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
git -C "$REPO_ROOT" diff --quiet HEAD -- edge common vision pyproject.toml uv.lock || tag="$tag-dirty"

# Multi-platform pushes need a BuildKit container builder, not the Docker driver.
docker buildx inspect lechuza-multiarch >/dev/null 2>&1 ||
  docker buildx create --name lechuza-multiarch --driver docker-container >/dev/null

aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "${repo%%/*}"
docker buildx build --builder lechuza-multiarch --platform linux/amd64,linux/arm64 \
  --build-arg GIT_SHA="$tag" \
  -f "$REPO_ROOT/edge/Dockerfile" -t "$repo:$tag" -t "$repo:latest" --push "$REPO_ROOT"
echo "pushed $repo:$tag (and :latest)"
