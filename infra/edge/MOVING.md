# Moving a site's edge to another host

Written for a site that keeps an `edge.yaml`. A worker that takes its
settings from the API (`README.md`) has nothing to move but the events it
has not sent: add a worker on the new box, pin the site's cameras to it,
and stop the old one once `./edge.sh status` shows nothing unsent.

How to move a running edge from one Mac to another on the same LAN, for
example the front gate from this MacBook Pro to a second one. The site
keeps its agent, its key, its cameras and its events; only the box
changes. The same steps work for a Linux box, minus the Colima parts.

Checked on 2026-11-08 against the front gate (`~/lechuza-site`, image
`lechuza-edge:local`, arm64, Colima 0.10 with 12 CPUs and 16 GB): the
volume export and restore and the image export below were run and the
restored volume was readable and writable by the container's `edge` user.

## What moves

| Thing | Where on the old Mac | Size | Notes |
|-------|----------------------|------|-------|
| Site directory | `~/lechuza-site/` | under 1 MB | `compose.yml`, `.env` (agent key, camera password), `edge.yaml`, `update.sh` (`aws-ca.pem` is no longer needed; see step 3) |
| Data volume | `lechuza-site_edge-data` | about 750 MB | events under `var/edge/` (each without a `.sent` marker is still unsent), model caches (`.insightface`, `.cache`) |
| Image | `lechuza-edge:local` | about 800 MB gzipped | local build; there is no ECR image yet |

Nothing in AWS has to change. The agent is identified by its key, so the
new host is the same agent to the API, and cameras assigned to it stay
assigned. Only the public IP matters to AWS (443 is open to the home IP
only), and both Macs on the same LAN share it.

Never run both hosts at once: two edges with the same key and cameras
post every sighting twice.

## Before you start, on the new Mac

1. Docker through Colima, sized like the old one:

   ```sh
   brew install colima docker docker-compose
   mkdir -p ~/.docker/cli-plugins
   ln -sfn /opt/homebrew/opt/docker-compose/bin/docker-compose ~/.docker/cli-plugins/docker-compose
   colima start --cpu 12 --memory 16 --disk 150 --vm-type vz --mount-type virtiofs
   brew services start colima        # start the VM at login
   ```

   `restart: unless-stopped` brings the edge back after a crash or a
   reboot only if the Colima VM is running, so the `brew services` line is
   what makes the site survive a reboot. The old Mac starts Colima by
   hand.

2. Keep it awake. In System Settings, Battery (or Energy), turn on
   "Prevent automatic sleeping on power adapter when the display is off"
   and "Wake for network access", or run `sudo pmset -c sleep 0`. Leave it
   on power. Closing the lid sleeps a MacBook unless an external display
   is attached.

3. Check the network from the new Mac:

   ```sh
   curl -s https://checkip.amazonaws.com        # same as the old Mac's
   nc -vz 192.168.86.52 554                     # the camera's RTSP port
   curl -s -o /dev/null -w '%{http_code}\n' https://lechuza.perdidoinstitute.com/healthz
   ```

   A different public IP means the API will refuse the edge until
   `agent_cidrs` (or `allowed_cidrs`, its default) is updated
   (`docs/DEPLOY.md`, "Day to day"). If an
   outbound firewall (Little Snitch, LuLu) is installed, expect prompts
   for the Colima VM's connections and allow them. Nest cameras also need
   outbound UDP.

4. Turn on Remote Login (System Settings, General, Sharing) if you will
   copy with `scp`; AirDrop or a USB drive work too.

## Move

On the old Mac:

```sh
cd ~/lechuza-site

# 1. Let the spool drain; wait for 0.
docker compose exec edge python -c "import urllib.request; print([l for l in urllib.request.urlopen('http://127.0.0.1:9100/metrics').read().decode().splitlines() if l.startswith('lechuza_uplink_pending')])"

# 2. Stop the edge. From here until step 8 sightings are not recorded.
docker compose stop edge

# 3. Export the volume and the image (as root so ownership is kept).
docker run --rm --user 0 --entrypoint tar -v lechuza-site_edge-data:/data \
  lechuza-edge:local -C /data -czf - . > ~/edge-data.tgz
docker save lechuza-edge:local | gzip -1 > ~/edge-image.tgz

# 4. Copy the site directory and both archives.
scp -rp ~/lechuza-site ~/edge-data.tgz ~/edge-image.tgz <user>@<new-mac>.local:~/
```

Unsent events are carried in the volume anyway (step 1 only makes the
gap smaller), and an event sent twice is ignored by the API (it skips
event ids it already holds).

On the new Mac:

```sh
cd ~/lechuza-site
chmod 600 .env                                   # scp -p keeps it, AirDrop does not

# 5. Load the image.
gunzip -c ~/edge-image.tgz | docker load

# 6. Restore the volume. Compose names it after the directory, so keep
#    the directory name lechuza-site.
docker volume create lechuza-site_edge-data
docker run --rm -i --user 0 --entrypoint tar -v lechuza-site_edge-data:/data \
  lechuza-edge:local -C /data -xzf - < ~/edge-data.tgz

# 7. Optional: rename the host in the heartbeat (agent.name in edge.yaml,
#    "laptop" today). The API takes the new name from the next heartbeat.

# 8. Start it.
docker compose up -d
docker compose logs -f edge
```

Skipping step 6 also works: the edge downloads its models again on
first start (about 730 MB; names and hashes are in `docs/MODELS.md`) and
the old events stay behind on the old Mac, where `edge backfill` could
still send them.

Instead of steps 3 and 5 you can build the image on the new Mac from a
checkout (`docker build -f edge/Dockerfile -t lechuza-edge:local .`),
but it will then be whatever commit that checkout is on, not the image
that was running.

## Check

- `docker compose logs edge` shows the camera streams opening and
  heartbeats succeeding, with no TLS errors (see `TROUBLESHOOTING.md`;
  `.env` should not set `SSL_CERT_FILE`).
- The pending count from step 1 returns to 0 and
  `lechuza_uplink_heartbeats_total` rises.
- On the API host, `docker compose exec api python -m api.agents list`
  shows the agent's last-seen time as current.
- A new sighting appears on the timeline after a car passes.
- CPU: `docker stats` should show about 270% for the edge; much more
  means the Colima VM got fewer CPUs than the old one.

## Clean up

After a day or two of normal running:

- On the old Mac: `./edge.sh autoupdate off`, then `docker compose down -v` in `~/lechuza-site` (this
  deletes the old volume), then delete the directory or keep it as a
  spare. Do not just leave it stopped: a `docker compose up` there later
  would double-post.
- Delete `~/edge-data.tgz` and `~/edge-image.tgz` on both Macs. The data
  archive holds plate reads and face crops.
- `edge.local.yaml` in the repo is the source of `edge.yaml`; keep the two
  in step as before, now on the new Mac.
- Update "What runs where" in `docs/STATUS.md`.

## Moving back

The same steps in reverse. If the new host fails before cleanup, `docker
compose up -d` on the old Mac resumes from its old volume after stopping
the new one; events recorded only on the new host stay there until it is
reachable again.
