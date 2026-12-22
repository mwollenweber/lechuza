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
# lock. A new image is watched for HEALTH_WAIT_S: it has to stay up, without a
# watchdog restart, and report healthy at the end. One that does not is
# recorded in .hold and skipped until a newer one is published. A run that
# is stopped while it watches (a reboot, a power cut) leaves .pending behind,
# and the next run finishes the check, or puts the previous image back if the
# new one keeps restarting. Each run appends to autoupdate.log.
set -eu
cd "$(dirname "$0")"

AUTO=0
case "${1:-}" in
  --auto) AUTO=1 ;;
  "") ;;
  *) echo "usage: ./update.sh [--auto]" >&2; exit 2 ;;
esac

# How long a new image is watched before it is kept. The whole time, not until
# the first healthy report: the agent reports healthy from its first seconds,
# while its watchdog only checks for frames after startup_grace_s (180 s) and
# exits for a stream silent no_frames_s (300 s). An image that cannot decode
# the cameras therefore fails 5 to 8 minutes in (edge/config.py WatchdogConfig).
# The wait also outlasts a health file left on the volume by the old container,
# which the image's check stops trusting after 60 s.
HEALTH_WAIT_S="${HEALTH_WAIT_S:-540}"
HEALTH_POLL_S="${HEALTH_POLL_S:-10}"
LOG=autoupdate.log
LOG_KEEP=2000
LOCK=.autoupdate.lock
HOLD=.hold
# The image a run has started and not yet finished checking.
PENDING=.pending
# One per site directory: two sites on a box must not restore each other's.
PREVIOUS="lechuza-edge:previous-$(printf '%s' "$PWD" | cksum | cut -d ' ' -f 1)"
# The AWS CLI by digest (2.22.0, amd64 and arm64): it is handed the pull key
# on every run, so a tag moved on Docker Hub must not change what runs.
AWS_CLI=amazon/aws-cli@sha256:de60944022e023e69cc50e3cfc91766d0788c27586b01fb77806bc435b484a35

val() { sed -n "s/^$1=//p" "$2" | tail -n 1; }
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

[ -f .env ] || { echo "error: no .env here (copy env.example)" >&2; exit 1; }
[ -f pull.env ] || { echo "error: no pull.env here (copy pull.env.example)" >&2; exit 1; }

# Mount edge.yaml (compose.legacy.yml) exactly while this site has one, as
# edge.sh does: a missing file must never be mounted (Docker would make a
# directory of it).
files="$(val COMPOSE_FILE .env)"
case "$(test -f edge.yaml && echo y):$files:" in
  y:*:compose.legacy.yml:*) ;;
  y:*) files="${files:-compose.yml}:compose.legacy.yml" ;;
  :*:compose.legacy.yml:*)
    files="$(printf '%s' ":$files:" | sed 's/:compose\.legacy\.yml:/:/g; s/^://; s/:$//')"
    files="${files:-compose.yml}"
    ;;
esac
if [ "$files" != "$(val COMPOSE_FILE .env)" ]; then
  tmp=".env.tmp.$$"
  { grep -v '^COMPOSE_FILE=' .env; printf 'COMPOSE_FILE=%s\n' "$files"; } >"$tmp"
  chmod 600 "$tmp"
  mv "$tmp" .env
  say "COMPOSE_FILE=$files in .env"
fi

image="$(val EDGE_IMAGE .env)"
registry="${image%%/*}"

# The key reaches the CLI through the environment, by name: a value on
# docker's command line would show in `ps` to every user of the box.
login() {
  AWS_ACCESS_KEY_ID="$(val ECR_ACCESS_KEY_ID pull.env)" \
    AWS_SECRET_ACCESS_KEY="$(val ECR_SECRET_ACCESS_KEY pull.env)" \
    AWS_DEFAULT_REGION="$(val ECR_REGION pull.env)" \
    docker run --rm -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_DEFAULT_REGION \
    "$AWS_CLI" ecr get-login-password |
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

# mkdir is atomic everywhere, flock is not on macOS. The lock names the run
# that holds it. A reboot or a kill skips the trap below and leaves the lock
# behind: it is stale once that run is gone, so the next hourly run goes on to
# check a .pending image, or, where ps cannot say, once it is two hours old.
lock_stale() {
  [ -n "$(find "$LOCK" -maxdepth 0 -mmin +120 2>/dev/null)" ] && return 0
  holder="$(cat "$LOCK/pid" 2>/dev/null)" || return 1
  case "$holder" in
    "" | *[!0-9]*) return 1 ;;
  esac
  # Believe ps only if it finds this run. After a reboot another process can
  # have the holder's number, so the holder counts only if it is an update.sh.
  case "$(ps -p "$$" -o args= 2>/dev/null)" in
    *update.sh*) ;;
    *) return 1 ;;
  esac
  case "$(ps -p "$holder" -o args= 2>/dev/null)" in
    *update.sh*) return 1 ;;
  esac
  return 0
}

if ! mkdir "$LOCK" 2>/dev/null; then
  if lock_stale; then
    say "removing a stale lock"
    rm -f "$LOCK/pid"
    rmdir "$LOCK" 2>/dev/null || true
    mkdir "$LOCK" 2>/dev/null || { say "skip: another update holds the lock"; exit 0; }
  else
    say "skip: another update is running"
    exit 0
  fi
fi
echo "$$" >"$LOCK/pid"
trap 'rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null || true' EXIT

if [ "$(val AUTOUPDATE .env)" = off ]; then
  say "skip: AUTOUPDATE=off in .env"
  exit 0
fi
case "$image" in
  *.dkr.ecr.*) ;;
  *) say "skip: EDGE_IMAGE=$image is not an ECR image; builds made on the box update by hand"; exit 0 ;;
esac

container="$(docker compose ps --status running --quiet edge)"
# An image that exits as it starts is restarted by Docker over and over, and
# is "restarting", not running, nearly all the time. If a run stopped while it
# checked such an image, find it here so the check below can put the previous
# image back. Without .pending a restarting edge is left alone, like a stopped one.
looping=0
if [ -z "$container" ] && [ -f "$PENDING" ]; then
  container="$(docker compose ps --status restarting --quiet edge)"
  looping=1
fi
if [ -z "$container" ]; then
  say "skip: the edge is not running; an automatic update never starts it"
  exit 0
fi

running="$(docker inspect --format '{{.Image}}' "$container")"

# Put the previous image back and hold $1 until a newer one is released. The
# hold is written first: a run stopped before the edge is back finds it.
roll_back() {
  echo "$1" >"$HOLD"
  EDGE_IMAGE="$PREVIOUS" docker compose up -d --remove-orphans edge
  rm -f "$PENDING"
  say "rolled back to $PREVIOUS"
  exit 1
}

# Watch container $1, running image $2, for the whole wait: gone, unhealthy or
# restarted by its watchdog at any point fails it at once, and it is kept only
# if it is healthy at the end.
watch_new() {
  waited=0
  state="starting 0"
  while [ "$waited" -lt "$HEALTH_WAIT_S" ]; do
    sleep "$HEALTH_POLL_S"
    waited=$((waited + HEALTH_POLL_S))
    state="$(docker inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}}' "$1" 2>/dev/null || echo "gone 0")"
    case "$state" in
      unhealthy* | gone* | *" "[1-9]*) break ;;
    esac
  done
  if [ "$state" = "healthy 0" ]; then
    rm -f "$HOLD" "$PENDING"
    docker image prune -f >/dev/null
    say "updated: $2 stayed healthy for ${waited}s"
    exit 0
  fi
  say "rolling back: $2 was '$state' after ${waited}s; it is held until a newer image is published"
  roll_back "$2"
}

# A run stopped while it watched a new image left .pending behind, and that
# image now runs unchecked: say after a reboot, which Docker restarts it from.
# Check it again, or finish putting the previous image back if it had already
# failed. If the edge runs something else, a person has changed it since.
if [ -f "$PENDING" ]; then
  pending="$(cat "$PENDING")"
  if [ "$pending" = "$running" ]; then
    if [ -f "$HOLD" ] && [ "$(cat "$HOLD")" = "$pending" ]; then
      say "rolling back: an earlier run failed $pending and stopped before the previous image was back"
      roll_back "$pending"
    fi
    if [ "$looping" -eq 1 ]; then
      say "rolling back: an earlier run stopped while it checked $pending, and it keeps restarting; it is held until a newer image is published"
      roll_back "$pending"
    fi
    say "an earlier run stopped while it checked $pending; checking it again"
    watch_new "$container" "$pending"
  fi
  say "dropping $PENDING: the edge runs $running, not $pending"
  rm -f "$PENDING"
fi
if [ "$looping" -eq 1 ]; then
  say "skip: the edge is not running; an automatic update never starts it"
  exit 0
fi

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
echo "$latest" >"$PENDING"
docker compose up -d --remove-orphans edge
watch_new "$(docker compose ps --quiet edge)" "$latest"
