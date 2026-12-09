#!/bin/sh
# On a site box: log Docker in to ECR with the pull-only key, pull the edge
# image named in .env and (re)start it. Run it again to update. Needs only
# Docker with the Compose plugin; the AWS CLI runs from its own image.
#
#   ./update.sh          pull and (re)start now
#   ./update.sh --auto   what the hourly job (./edge.sh autoupdate on) runs:
#                        update a running edge only, check that the new image
#                        comes up healthy, and go back to the old one if not
#
# --auto never starts an edge that is stopped: a box stopped with
# ./edge.sh stop, or retired by MOVING.md, stays stopped, so two boxes never
# post the same cameras. It does nothing with AUTOUPDATE=off in .env, with an
# image built on the box (lechuza-edge:local), or while another run holds the
# lock. An image that fails its health check is recorded in .hold and skipped
# until a newer one is published. Each run appends to autoupdate.log.
set -eu
cd "$(dirname "$0")"

AUTO=0
case "${1:-}" in
  --auto) AUTO=1 ;;
  "") ;;
  *) echo "usage: ./update.sh [--auto]" >&2; exit 2 ;;
esac

# How long a new image has to report healthy: the image's start period is
# 180 s and its check runs every 30 s, so a healthy edge shows it within 4 min.
HEALTH_WAIT_S="${HEALTH_WAIT_S:-300}"
HEALTH_POLL_S="${HEALTH_POLL_S:-10}"
LOG=autoupdate.log
LOG_KEEP=2000
LOCK=.autoupdate.lock
HOLD=.hold
PREVIOUS=lechuza-edge:previous

val() { sed -n "s/^$1=//p" "$2" | tail -n 1; }
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

[ -f .env ] || { echo "error: no .env here (copy env.example)" >&2; exit 1; }
[ -f pull.env ] || { echo "error: no pull.env here (copy pull.env.example)" >&2; exit 1; }
[ -f edge.yaml ] || { echo "error: no edge.yaml here (start from edge.example.yaml)" >&2; exit 1; }

image="$(val EDGE_IMAGE .env)"
registry="${image%%/*}"

login() {
  docker run --rm \
    -e AWS_ACCESS_KEY_ID="$(val ECR_ACCESS_KEY_ID pull.env)" \
    -e AWS_SECRET_ACCESS_KEY="$(val ECR_SECRET_ACCESS_KEY pull.env)" \
    -e AWS_DEFAULT_REGION="$(val ECR_REGION pull.env)" \
    amazon/aws-cli:2.22.0 ecr get-login-password |
    docker login --username AWS --password-stdin "$registry" >/dev/null
}

if [ "$AUTO" -eq 0 ]; then
  login
  docker compose pull --quiet
  docker compose up -d --remove-orphans
  docker image prune -f >/dev/null
  docker compose ps
  exit 0
fi

# --- automatic update ---------------------------------------------------------

# The job's output goes to the log, kept to its last lines.
if [ -f "$LOG" ] && [ "$(wc -l <"$LOG")" -gt "$LOG_KEEP" ]; then
  tail -n "$LOG_KEEP" "$LOG" >"$LOG.tmp" && mv -f "$LOG.tmp" "$LOG"
fi
exec >>"$LOG" 2>&1

# mkdir is atomic everywhere, flock is not on macOS. A lock older than two
# hours is left over from a run that was killed.
if ! mkdir "$LOCK" 2>/dev/null; then
  if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +120 2>/dev/null)" ]; then
    say "removing a stale lock"
    rmdir "$LOCK" 2>/dev/null || true
    mkdir "$LOCK" 2>/dev/null || { say "skip: another update holds the lock"; exit 0; }
  else
    say "skip: another update is running"
    exit 0
  fi
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

if [ "$(val AUTOUPDATE .env)" = off ]; then
  say "skip: AUTOUPDATE=off in .env"
  exit 0
fi
case "$image" in
  *.dkr.ecr.*) ;;
  *) say "skip: EDGE_IMAGE=$image is not an ECR image; builds made on the box update by hand"; exit 0 ;;
esac

container="$(docker compose ps --status running --quiet edge)"
if [ -z "$container" ]; then
  say "skip: the edge is not running; an automatic update never starts it"
  exit 0
fi

running="$(docker inspect --format '{{.Image}}' "$container")"
login
docker compose pull --quiet edge
latest="$(docker image inspect --format '{{.Id}}' "$image")"
if [ "$latest" = "$running" ]; then
  say "up to date: $latest"
  exit 0
fi
if [ -f "$HOLD" ] && [ "$(cat "$HOLD")" = "$latest" ]; then
  say "skip: $latest failed its health check before; waiting for a newer image"
  exit 0
fi

say "updating $running -> $latest"
docker tag "$running" "$PREVIOUS"
docker compose up -d --remove-orphans edge

# Healthy, and not restarted by its watchdog while starting: then it stays.
new="$(docker compose ps --quiet edge)"
waited=0
state=starting
while [ "$waited" -lt "$HEALTH_WAIT_S" ]; do
  sleep "$HEALTH_POLL_S"
  waited=$((waited + HEALTH_POLL_S))
  state="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}}' "$new" 2>/dev/null || echo "gone 0")"
  case "$state" in
    "healthy 0")
      rm -f "$HOLD"
      docker image prune -f >/dev/null
      say "updated: $latest is healthy"
      exit 0
      ;;
    unhealthy* | gone* | *" "[1-9]*) break ;;
  esac
done

say "rolling back: $latest was '$state' after ${waited}s; it is held until a newer image is published"
echo "$latest" >"$HOLD"
EDGE_IMAGE="$PREVIOUS" docker compose up -d --remove-orphans edge
say "rolled back to $running"
exit 1
