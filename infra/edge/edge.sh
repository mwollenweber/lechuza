#!/bin/sh
# Set up an edge site and start, stop or restart it. See README.md.
#
# From a repo checkout, make or refresh a site directory:
#   infra/edge/edge.sh setup <dir> [--build]
#     Copies this bundle into <dir> (this script included), creates .env
#     from its example if it is missing, and never overwrites it. A worker
#     has no other configuration: the API sends it the rest. --build builds lechuza-edge:local from the checkout
#     and points EDGE_IMAGE at it (no ECR); the image it replaces is kept
#     as lechuza-edge:previous, and what older builds left behind is
#     deleted. Run it again to update the bundle or, with --build, the
#     image; then `<dir>/edge.sh restart`. On a Mac whose Colima VM is
#     smaller than the site wants (VM_CPUS, VM_DISK_GB in .env), it first
#     grows the VM, which restarts it and stops the edge for a few minutes.
#
# In the site directory:
#   ./edge.sh start      start the edge (pulls from ECR first if the image is missing)
#   ./edge.sh stop       stop it; it stays stopped across reboots until start
#   ./edge.sh restart    recreate it, picking up changes to .env
#   ./edge.sh export     print what an old edge.yaml and .env here hold, to
#                        paste into the API's edge workers page (/edge)
#   ./edge.sh status     container state, unsent events and heartbeats
#   ./edge.sh clean      free disk: delete untagged images and unused Docker
#                        build cache. Keeps sightings, running containers and
#                        lechuza-edge:previous; the next build is slower
#   ./edge.sh logs [..]  follow the edge's log (extra args go to docker compose logs)
#   ./edge.sh autoupdate on|off|status
#                        an hourly cron job that runs ./update.sh --auto: a
#                        running edge takes each image released to the
#                        sites (EDGE_IMAGE ending in :stable) within the hour
#
# Each worker has its own key. Never run two with the same key: the API
# would give both the same cameras and each sighting would be posted twice.
set -eu

API_URL=https://lechuza.perdidoinstitute.com
LOCAL_IMAGE=lechuza-edge:local
# The Colima VM's disk unless .env says otherwise, and what its growth must
# leave free on the Mac.
VM_DISK_GB=150
MAC_SPARE_GB=20
BUNDLE="compose.yml compose.logs.yml compose.legacy.yml logs.conf logs-parsers.conf update.sh edge.sh
env.example pull.env.example logs.env.example README.md TROUBLESHOOTING.md MOVING.md"

HERE="$(cd "$(dirname "$0")" && pwd)"

die() { echo "error: $*" >&2; exit 1; }
warn() { echo "warning: $*" >&2; }
say() { echo "== $*"; }

# The value of KEY in an env file, without echoing the file.
val() { sed -n "s/^$1=//p" "$2" | tail -n 1; }

# Set KEY=VALUE in an env file, keeping it private.
set_env() {
  tmp="$3.tmp.$$"
  if grep -q "^$1=" "$3"; then
    sed "s|^$1=.*|$1=$2|" "$3" >"$tmp"
  else
    cp "$3" "$tmp"
    printf '%s=%s\n' "$1" "$2" >>"$tmp"
  fi
  chmod 600 "$tmp"
  mv "$tmp" "$3"
}

stamp() { date +%Y%m%d-%H%M%S; }

# Mount edge.yaml (compose.legacy.yml) exactly while the site in $1 has one:
# a site set up before workers took their settings from the API keeps
# running from its file, and one whose file is gone never mounts a missing
# path. Kept in step through COMPOSE_FILE in .env, which compose reads.
sync_legacy() {
  [ -f "$1/.env" ] || return 0
  files="$(val COMPOSE_FILE "$1/.env")"
  if [ -f "$1/edge.yaml" ]; then
    case ":$files:" in
      *:compose.legacy.yml:*) ;;
      *)
        set_env COMPOSE_FILE "${files:-compose.yml}:compose.legacy.yml" "$1/.env"
        echo "  this site has an edge.yaml: compose.legacy.yml mounts it (COMPOSE_FILE in .env)"
        ;;
    esac
  else
    case ":$files:" in
      *:compose.legacy.yml:*)
        files="$(printf '%s' ":$files:" | sed 's/:compose\.legacy\.yml:/:/g; s/^://; s/:$//')"
        set_env COMPOSE_FILE "${files:-compose.yml}" "$1/.env"
        echo "  edge.yaml is gone: compose.legacy.yml taken out of COMPOSE_FILE in .env"
        ;;
    esac
  fi
}

in_repo() { [ -f "$1/../../edge/Dockerfile" ]; }

need_docker() {
  command -v docker >/dev/null 2>&1 || die "docker is not installed"
  docker compose version >/dev/null 2>&1 || die "the docker compose plugin is not installed"
  if ! docker info >/dev/null 2>&1; then
    if [ "$(uname -s)" = Darwin ] && command -v colima >/dev/null 2>&1; then
      die "Docker is not running; start it with: colima start"
    fi
    die "Docker is not running (or this user may not use it)"
  fi
}

# Warn when Docker will not come back after a reboot, since the edge's
# restart policy only works while Docker runs.
check_boot() {
  case "$(uname -s)" in
    Linux)
      if command -v systemctl >/dev/null 2>&1 &&
        ! systemctl is-enabled docker >/dev/null 2>&1; then
        warn "Docker does not start at boot: sudo systemctl enable docker"
      fi
      ;;
    Darwin)
      if command -v brew >/dev/null 2>&1 && command -v colima >/dev/null 2>&1 &&
        ! colima_service; then
        warn "Colima does not start at login: brew services start colima"
      fi
      ;;
  esac
}

# Print what keeps the site in the current directory from starting; return
# nonzero if anything does.
problems() {
  bad=0
  if [ ! -f .env ]; then
    echo "  no .env (copy env.example)"
    return 1
  fi
  [ -n "$(val EDGE_IMAGE .env)" ] || { echo "  EDGE_IMAGE is empty in .env"; bad=1; }
  [ -n "$(val LECHUZA_AGENT_KEY .env)" ] ||
    { echo "  LECHUZA_AGENT_KEY is empty in .env (add the worker on the API's /edge page)"; bad=1; }
  # An old site still mounting an edge.yaml runs from it until it is exported.
  [ -n "$(val LECHUZA_API_URL .env)" ] || [ -f edge.yaml ] ||
    { echo "  LECHUZA_API_URL is empty in .env (the API's address, such as $API_URL)"; bad=1; }
  case "$(val COMPOSE_FILE .env)" in
    *compose.logs.yml*) [ -f logs.env ] || { echo "  COMPOSE_FILE ships logs but there is no logs.env"; bad=1; } ;;
  esac
  return $bad
}

check_site() {
  in_repo "$HERE" && die "run this from the site directory, or: infra/edge/edge.sh setup <dir>"
  cd "$HERE"
  [ -f compose.yml ] || die "no compose.yml in $HERE; set it up with: infra/edge/edge.sh setup $HERE"
  sync_legacy "$HERE"
  if ! out="$(problems)"; then
    echo "$out" >&2
    die "not ready to start; fix the above in $HERE"
  fi
  # .env holds the worker's key.
  if [ -n "$(find .env -perm -004 2>/dev/null)" ] || [ -n "$(find .env -perm -040 2>/dev/null)" ]; then
    warn ".env is readable by others: chmod 600 .env"
  fi
}

whole() { case "$1" in "" | *[!0-9]*) return 1 ;; esac; }

# Whether Homebrew starts Colima at login. A loaded service shows as "started"
# only while its process runs; one that found the VM already up has none.
colima_service() {
  command -v brew >/dev/null 2>&1 &&
    brew services list 2>/dev/null | awk '$1 == "colima" && $2 != "none" { on = 1 } END { exit !on }'
}

# Stop the Colima VM. Tried a few times: the login service may be stopping it at
# the same moment.
stop_vm() {
  tries=1
  until colima stop -p "$vm"; do
    [ $tries -lt 3 ] || return 1
    tries=$((tries + 1))
    sleep 5
  done
}

# Wait up to $1 seconds for Docker to answer.
wait_docker() {
  waited=0
  until docker info >/dev/null 2>&1; do
    [ $waited -lt "$1" ] || return 1
    sleep 5
    waited=$((waited + 5))
  done
}

# Bring the VM up from whatever a resize left, at the size it last ran with. A
# stop or start cut short leaves a VM that runs without Docker, and Colima
# ignores a start while it runs: it must be stopped first. The login service is
# loaded last, as MOVING.md does it; without it a reboot would not start the edge.
recover_vm() {
  {
    [ "$service" -eq 0 ] || brew services stop colima || true
    stop_vm || colima stop -p "$vm" --force || true
    colima start -p "$vm" --cpu "$back_cpus" --disk "$back_disk" || true
    [ "$service" -eq 0 ] || brew services start colima || true
  } >/dev/null 2>&1
}

# The EXIT trap of a resize: it ended before Docker was back. A passing failure
# must not keep the next setup from trying, so the note of the attempt goes too,
# unless the new size was tried.
abort_resize() {
  trap "" HUP INT TERM PIPE
  [ "$sized" -eq 1 ] || rm -f "$note"
  [ "$settled" -eq 1 ] || recover_vm
}

# Restart the Colima VM $vm with $1 CPUs and $2 GB of disk, or as it was ($cpus,
# $disk) if it will not start so. Containers come back with it, by their restart
# policy. $3 is the note of this attempt.
resize_vm() {
  note="$3" back_cpus=$cpus back_disk=$disk service=0 sized=0 settled=0
  trap abort_resize EXIT
  trap 'exit 1' HUP INT TERM PIPE
  if [ "$vm" = default ] && colima_service; then service=1; fi

  # The login service starts the VM again as soon as it stops: take it off first.
  if [ "$service" -eq 1 ] && ! brew services stop colima >/dev/null; then
    warn "could not stop the Colima service; the next setup tries again"
    brew services start colima >/dev/null 2>&1 || true
  # Colima ignores a start, and its new size, while the VM runs.
  elif ! stop_vm; then
    warn "could not stop the Colima VM; the next setup tries again"
    recover_vm
  elif colima start -p "$vm" --cpu "$1" --disk "$2"; then
    sized=1 back_cpus=$1 back_disk=$2
    if [ "$service" -eq 1 ]; then
      # The service runs the VM itself and remembers the size.
      stop_vm || true
      brew services start colima >/dev/null || recover_vm
    fi
  else
    sized=1
    warn "the VM did not start with $1 CPUs and $2 GB; going back to $cpus and $disk"
    recover_vm
  fi

  if ! wait_docker 180; then
    warn "Docker did not come back after the VM restarted; starting the VM once more"
    recover_vm
    if ! wait_docker 60; then
      settled=1
      die "the VM does not start, so the edge is down: colima stop --force, then colima start"
    fi
  fi
  [ "$sized" -eq 1 ] || rm -f "$note"
  trap - EXIT HUP INT TERM PIPE
}

# The disk file of the Colima VM named $1 under $lima; nothing if not found.
vm_disk_file() {
  for f in "$lima/_disks/$1/datadisk" "$lima/$1/disk" "$lima/$1/diffdisk"; do
    [ ! -f "$f" ] || { echo "$f"; return 0; }
  done
}

# Set cpus and disk (GB) to the size of the Colima VM $1, named $2 in Lima.
# `colima list` shows the disk size last asked for, also when Colima could not
# resize it, so the size of a data disk comes from Lima.
read_vm() {
  now="$(colima list --json 2>/dev/null | grep "\"name\":\"$1\"" || true)"
  cpus="$(printf '%s' "$now" | sed -n 's/.*"cpus":\([0-9]*\).*/\1/p')"
  bytes="$(printf '%s' "$now" | sed -n 's/.*"disk":\([0-9]*\).*/\1/p')"
  case "$(vm_disk_file "$2")" in
    */datadisk)
      bytes="$(LIMA_HOME="$lima" limactl disk list --json 2>/dev/null |
        grep "\"name\":\"$2\"" | sed -n 's/.*"size":\([0-9]*\).*/\1/p')"
      ;;
  esac
  whole "$cpus" && whole "$bytes" || return 1
  disk=$((bytes / 1073741824))
}

# GB of the Mac the disk file of the Colima VM named $1 takes now. The file is
# sparse, so this is less than the disk's size; 0, the safe answer, if not found.
vm_disk_used() {
  file="$(vm_disk_file "$1")"
  [ -n "$file" ] || { echo 0; return 0; }
  du -k "$file" | awk '{ print int($1 / 1048576) }'
}

# GB the root disk of the VM named $1 may still grow by on the Mac. Colima keeps
# it apart from the data disk; an older VM has one disk, and no such growth.
vm_root_unwritten() {
  case "$(vm_disk_file "$1")" in */datadisk) ;; *) echo 0; return 0 ;; esac
  for f in "$lima/$1/disk" "$lima/$1/diffdisk"; do
    [ -f "$f" ] || continue
    echo "$(wc -c <"$f") $(du -k "$f")" |
      awk '{ gb = $1 / 1073741824 - $2 / 1048576; print (gb > 0 ? int(gb + 0.99) : 0) }'
    return 0
  done
  echo 0
}

# The size $1 in the env file $3, or $2 when it is not set. One that is not a
# whole number is reported and read as 0, leave it alone: a disk never shrinks.
wanted() {
  size="$(val "$1" "$3")"
  [ -n "$size" ] || size=$2
  whole "$size" || { warn "$1 in .env is not a whole number; that size is left as it is"; size=0; }
  echo "$size"
}

# Grow the Colima VM Docker runs in to what the site in $1 wants: VM_CPUS
# (every CPU the Mac has) and VM_DISK_GB. Never shrinks it; 0 leaves it alone.
grow_vm() {
  [ "$(uname -s)" = Darwin ] && command -v colima >/dev/null 2>&1 || return 0
  vm="${COLIMA_PROFILE:-default}"
  case "$vm" in default) host=colima ;; *) host="colima-$vm" ;; esac
  # Docker may be another VM's (Docker Desktop, OrbStack): not ours to resize.
  [ "$(docker info --format '{{.Name}}' 2>/dev/null)" = "$host" ] || return 0
  lima="${LIMA_HOME:-${COLIMA_HOME:-$HOME/.colima}/_lima}"
  mac_cpus="$(sysctl -n hw.ncpu)"
  mac_free="$(df -Pk "$HOME" | awk 'NR == 2 { print int($4 / 1048576) }')"
  used="$(vm_disk_used "$host")"
  unwritten="$(vm_root_unwritten "$host")"
  if ! read_vm "$vm" "$host" || ! whole "$mac_cpus" || ! whole "$mac_free" || ! whole "$used" ||
    ! whole "$unwritten"; then
    warn "could not read the size of the Colima VM; it is left as it is"
    return 0
  fi

  new_cpus="$(wanted VM_CPUS "$mac_cpus" "$1/.env")"
  new_disk="$(wanted VM_DISK_GB "$VM_DISK_GB" "$1/.env")"
  want="$new_cpus CPUs, $new_disk GB"
  [ "$new_cpus" -le "$mac_cpus" ] || new_cpus=$mac_cpus
  [ "$new_cpus" -ge "$cpus" ] || new_cpus=$cpus

  # $tried notes what was last tried and not reached. Trying again at every
  # setup would only stop the edge each time.
  tried="$1/.vm-tried"
  before="$(cat "$tried" 2>/dev/null || true)"
  partly="$want as far as the Mac had room"
  # What the VM's disk files do not take yet must fit on the Mac too.
  most=$((used + mac_free - MAC_SPARE_GB - unwritten))
  limited=0
  if [ "$new_disk" -gt "$disk" ] && [ "$new_disk" -gt "$most" ]; then
    limited=1
    warn "the Mac has $mac_free GB free, too little for the $new_disk GB disk this site wants"
    new_disk=$most
    # Grown to what fitted once already: now wait for room for all of it.
    [ "$before" != "$partly" ] || new_disk=$disk
  fi
  [ "$new_disk" -ge "$disk" ] || new_disk=$disk
  if [ "$new_cpus" -eq "$cpus" ]; then
    [ "$new_disk" -ne "$disk" ] || return 0
    if [ "$new_disk" -lt $((disk + 10)) ]; then
      say "Colima VM: left at $disk GB; $((new_disk - disk)) GB more is not worth stopping the edge for"
      return 0
    fi
  fi
  if [ "$before" = "$want" ]; then
    warn "the VM could not be grown to $want before; it stays at $cpus CPUs and $disk GB." \
      "Another VM_CPUS or a larger VM_DISK_GB tries again"
    return 0
  fi

  say "Colima VM: $cpus -> $new_cpus CPUs, $disk -> $new_disk GB disk; the edge stops for a few minutes"
  echo "$want" >"$tried"
  old_disk=$disk
  resize_vm "$new_cpus" "$new_disk" "$tried"
  # Colima starts with the old disk, and only logs it, when it cannot resize it.
  # It then takes the disk for resized, so only a larger size is tried again.
  if ! read_vm "$vm" "$host" || [ "$cpus" -lt "$new_cpus" ] || [ "$disk" -lt "$new_disk" ]; then
    warn "the VM was not grown: it has ${cpus:-?} CPUs and ${disk:-?} GB, not $new_cpus and $new_disk"
  elif [ $limited -eq 1 ] && [ "$new_disk" -ge $((old_disk + 10)) ]; then
    echo "$partly" >"$tried"
  else
    rm -f "$tried"
  fi
}

# Delete images no tag names and unused build cache; extra arguments go to the
# cache prune. Both are Docker's, so other projects on the box lose theirs too.
# Never prunes volumes: edge-data holds the sightings still to be sent.
prune_builds() {
  docker image prune -f >/dev/null && docker builder prune -f "$@" >/dev/null
}

cmd_setup() {
  dir="" build=0
  for arg in "$@"; do
    case "$arg" in
      --build) build=1 ;;
      -*) die "unknown option $arg" ;;
      *) [ -z "$dir" ] || die "one directory only"; dir="$arg" ;;
    esac
  done
  [ -n "$dir" ] || die "usage: infra/edge/edge.sh setup <dir> [--build]"
  in_repo "$HERE" || die "setup runs from a repo checkout: infra/edge/edge.sh setup <dir>"
  repo="$(cd "$HERE/../.." && pwd)"

  need_docker
  mkdir -p "$dir"
  dir="$(cd "$dir" && pwd)"
  [ "$dir" != "$HERE" ] || die "pick a directory outside the repo, such as ~/lechuza-site"
  case "$dir" in
    "$repo"/*) die "pick a directory outside the repo, such as ~/lechuza-site" ;;
  esac
  if [ "$(uname -s)" = Darwin ]; then
    case "$dir" in
      "$HOME"/*) ;;
      *) warn "on Colima, bind-mounted files must live under $HOME" ;;
    esac
  fi

  say "bundle -> $dir"
  for f in $BUNDLE; do
    if [ -f "$dir/$f" ] && ! cmp -s "$HERE/$f" "$dir/$f"; then
      cp -p "$dir/$f" "$dir/$f.bak-$(stamp)"
      echo "  $f changed (old copy kept as $f.bak-*)"
    fi
    cp "$HERE/$f" "$dir/$f"
  done
  chmod 755 "$dir/edge.sh" "$dir/update.sh"

  if [ ! -f "$dir/.env" ]; then
    cp "$HERE/env.example" "$dir/.env"
    chmod 600 "$dir/.env"
    echo "  created .env from env.example"
  fi
  if [ -z "$(val LECHUZA_API_URL "$dir/.env")" ] && [ ! -f "$dir/edge.yaml" ]; then
    set_env LECHUZA_API_URL "$API_URL" "$dir/.env"
    echo "  LECHUZA_API_URL=$API_URL in .env"
  fi
  sync_legacy "$dir"
  if [ -f "$dir/edge.yaml" ]; then
    echo "  this site has an edge.yaml: run ./edge.sh export there and paste it into $API_URL/edge,"
    echo "  then set LECHUZA_API_URL in .env, remove edge.yaml and ./edge.sh restart"
  fi

  # Before the build, which needs room on the disk.
  grow_vm "$dir"

  if [ $build -eq 1 ]; then
    say "build $LOCAL_IMAGE from $(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo "$repo")"
    # Build under a tag of its own and move the tags only once it succeeds: a
    # failed build (a full disk) must leave both the running image and the
    # previous one as they were, so a retry does not lose the way back.
    building=lechuza-edge:building
    docker build --build-arg GIT_SHA="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || true)" \
      -f "$repo/edge/Dockerfile" -t "$building" "$repo" ||
      die "build failed; $LOCAL_IMAGE and lechuza-edge:previous are unchanged, the edge was not touched"
    new_id="$(docker image inspect -f '{{.Id}}' "$building")"
    old_id="$(docker image inspect -f '{{.Id}}' "$LOCAL_IMAGE" 2>/dev/null || true)"
    if [ -n "$old_id" ] && [ "$old_id" != "$new_id" ]; then
      docker tag "$LOCAL_IMAGE" lechuza-edge:previous
      echo "  the current image is kept as lechuza-edge:previous"
    fi
    docker tag "$building" "$LOCAL_IMAGE"
    docker rmi "$building" >/dev/null
    # Each build strands the image before last and its cache on the disk the
    # sightings share. The last day's cache stays, so a rebuild is quick.
    prune_builds --filter until=24h || warn "could not delete old images and build cache"
    if [ "$(val EDGE_IMAGE "$dir/.env")" != "$LOCAL_IMAGE" ]; then
      cp -p "$dir/.env" "$dir/.env.bak-$(stamp)"
      set_env EDGE_IMAGE "$LOCAL_IMAGE" "$dir/.env"
      echo "  EDGE_IMAGE=$LOCAL_IMAGE in .env (old .env kept as .env.bak-*)"
    fi
  elif [ ! -f "$dir/pull.env" ]; then
    cp "$HERE/pull.env.example" "$dir/pull.env"
    chmod 600 "$dir/pull.env"
    echo "  created pull.env from pull.env.example (fill in the ECR pull key)"
  fi

  check_boot
  echo
  if out="$(cd "$dir" && problems)"; then
    echo "Ready. Start it with: $dir/edge.sh start"
  else
    echo "Before starting, in $dir:"
    echo "$out"
    echo "Then: $dir/edge.sh start"
  fi
}

# When the image is not on this box, fetch it from ECR with update.sh, which
# also starts the edge, and do not return.
fetch_if_missing() {
  image="$(val EDGE_IMAGE .env)"
  docker image inspect "$image" >/dev/null 2>&1 && return 0
  [ -f pull.env ] && [ -n "$(val ECR_ACCESS_KEY_ID pull.env)" ] ||
    die "image $image is not on this box and pull.env has no ECR pull key (or build it: infra/edge/edge.sh setup $HERE --build)"
  say "pull $image"
  exec ./update.sh
}

cmd_start() {
  check_site
  need_docker
  fetch_if_missing
  docker compose up -d --remove-orphans
  docker compose ps
}

cmd_stop() {
  check_site
  need_docker
  docker compose stop
  echo "Stopped. It stays stopped across reboots until: $HERE/edge.sh start"
}

cmd_restart() {
  check_site
  need_docker
  fetch_if_missing
  docker compose up -d --force-recreate --remove-orphans
  docker compose ps
}

cmd_status() {
  check_site
  need_docker
  docker compose ps
  docker compose exec -T edge python -c '
import urllib.request
names = ("lechuza_uplink_pending", "lechuza_uplink_heartbeats_total")
text = urllib.request.urlopen("http://127.0.0.1:9100/metrics", timeout=5).read().decode()
for line in text.splitlines():
    if line.startswith(names):
        print(line)
' 2>/dev/null || echo "(no metrics: the edge is not running or still starting)"
}

cmd_clean() {
  need_docker
  say "before"
  docker system df
  prune_builds || die "could not delete old images and build cache"
  say "after"
  docker system df
}

# The cron line for this site: hourly at a minute of its own, so sites do not
# all pull at once, with the PATH that found docker here (cron's is minimal).
CRON_MARK="# lechuza-edge-autoupdate"

# The path is written into a crontab line inside single quotes: refuse one
# that would end the quotes or the line (cron reads % as a newline).
cron_path_ok() {
  case "$HERE" in
    *"'"* | *%* | *'
'*) die "the site directory's path has a quote, a % or a newline in it; cron cannot run it" ;;
  esac
}

cron_line() {
  minute=$(($(printf '%s' "$HERE" | cksum | cut -d ' ' -f 1) % 60))
  docker_dir="$(dirname "$(command -v docker)")"
  printf "%s * * * * PATH=%s:/usr/local/bin:/usr/bin:/bin '%s/update.sh' --auto %s %s\\n" \
    "$minute" "$docker_dir" "$HERE" "$CRON_MARK" "$HERE"
}

# This site's line ends with the mark and its path. The whole ending is
# compared: a substring match would also take /srv/site2's line for /srv/site.
cron_mine() {
  case "$1" in
    *"$CRON_MARK $HERE") return 0 ;;
  esac
  return 1
}

# The crontab without this site's line.
cron_others() {
  crontab -l 2>/dev/null | while IFS= read -r line || [ -n "$line" ]; do
    cron_mine "$line" || printf '%s\n' "$line"
  done
}

cron_on() {
  crontab -l 2>/dev/null | while IFS= read -r line || [ -n "$line" ]; do
    if cron_mine "$line"; then echo on; fi
  done | grep -q on
}

# Replace the crontab with $1, read in full first: a crontab that wrote while
# it was still being listed would lose the other lines.
cron_set() { printf '%s\n' "$1" | crontab -; }

cmd_autoupdate() {
  check_site
  case "${1:-status}" in
    on)
      need_docker
      cron_path_ok
      case "$(val EDGE_IMAGE .env)" in
        *.dkr.ecr.*:stable) ;;
        *.dkr.ecr.*) warn "EDGE_IMAGE does not end in :stable; it updates only when that tag moves" ;;
        *) die "EDGE_IMAGE is not an ECR image; automatic updates pull from ECR (README.md)" ;;
      esac
      [ -n "$(val ECR_ACCESS_KEY_ID pull.env 2>/dev/null)" ] || die "pull.env has no ECR pull key"
      table="$(cron_others)"
      cron_set "${table:+$table
}$(cron_line)"
      echo "On: $(cron_line)"
      echo "Each run appends to $HERE/autoupdate.log."
      if [ "$(val AUTOUPDATE .env)" = off ]; then warn "AUTOUPDATE=off in .env still pauses it"; fi
      ;;
    off)
      cron_set "$(cron_others)"
      echo "Off. The edge keeps running the image it has."
      ;;
    status)
      if cron_on; then
        echo "autoupdate: on (hourly)"
      else
        echo "autoupdate: off"
      fi
      if [ "$(val AUTOUPDATE .env)" = off ]; then echo "AUTOUPDATE=off in .env: runs are paused"; fi
      if [ -f .pending ]; then echo "not yet checked (the next run checks it): $(cat .pending)"; fi
      if [ -f .hold ]; then echo "held back (failed its health check): $(cat .hold)"; fi
      if [ -f autoupdate.log ]; then tail -n 5 autoupdate.log; fi
      ;;
    *) die "usage: ./edge.sh autoupdate on|off|status" ;;
  esac
}

cmd_logs() {
  check_site
  need_docker
  if [ $# -eq 0 ]; then
    set -- -f --tail 100
  fi
  exec docker compose logs "$@" edge
}

# What the edge.yaml and .env of a site set up before workers took their
# settings from the API hold, as JSON for the API's edge workers page. The
# output has the cameras' passwords in it: paste it, do not keep it.
cmd_export() {
  cd "$HERE"
  [ -f edge.yaml ] || die "no edge.yaml in $HERE: nothing to export"
  [ -f .env ] || die "no .env in $HERE"
  docker compose run --rm --no-deps -T -v "$HERE/edge.yaml:/config/edge.yaml:ro" \
    edge edge export --config /config/edge.yaml
}

usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; }

cmd="${1:-}"
[ $# -eq 0 ] || shift
case "$cmd" in
  setup) cmd_setup "$@" ;;
  export) cmd_export ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_restart ;;
  status) cmd_status ;;
  clean) cmd_clean ;;
  logs) cmd_logs "$@" ;;
  autoupdate) cmd_autoupdate "$@" ;;
  -h | --help | help) usage ;;
  *) usage >&2; exit 2 ;;
esac
