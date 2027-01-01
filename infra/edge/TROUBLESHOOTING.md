# Troubleshooting an edge site

Written 2026-11-09 for whoever picks this up next, human or AI, without
the history. Read `docs/STATUS.md` first for what runs where today; this
file covers how to tell what is wrong with an edge and how to fix it.

## The shape in one paragraph

An edge site is one container (`lechuza-edge`) on a box on the camera's
LAN. It pulls RTSP from the camera, runs detection, plates and faces
locally, stores every event on its data volume under `var/edge/`, and
sends each event to the API at `https://lechuza.perdidoinstitute.com`
(`/v1/agent/*`, authenticated by the `X-Agent-Key` header) plus crops to
S3 through presigned URLs. Nothing in AWS connects to the site. An event
is pending until a `.sent` marker exists in its directory, so a WAN or API
outage delays sightings; it does not lose them.

## Where things are

| What | Where |
|------|-------|
| Site directory (front gate) | `~/lechuza-site/` on the Mac that runs it: `compose.yml`, `.env`, `edge.yaml` |
| Template for any site | `infra/edge/` in the repo (`README.md`, `env.example`, `compose.yml`, `update.sh`) |
| Edge config | `edge.yaml` in the site directory, mounted at `/config/edge.yaml`; the repo's `edge.local.yaml` is a copy, change both |
| API address | `api.url` in `edge.yaml`: `https://lechuza.perdidoinstitute.com` |
| Data volume | `lechuza-site_edge-data` (events, spool, model caches), mounted at `/data` |
| Image | `lechuza-edge:local`, built from `edge/Dockerfile`; no ECR image yet |
| Camera | Dahua front gate at `192.168.86.52`, RTSP on 554 |
| Moving the site to another host | `infra/edge/MOVING.md` |
| API side | AWS host, Compose in `/opt/lechuza`, reached only through Session Manager; `docs/DEPLOY.md` |

`.env` holds `EDGE_IMAGE`, `DAHUA_USER`, `DAHUA_PASS` and
`LECHUZA_AGENT_KEY`. It is secret: never `cat` it, paste it into a
conversation or a log, or commit it. To see which keys it sets, use
`cut -d= -f1 .env`. To use a value in a command, read it into a variable
(`key=$(sed -n 's/^LECHUZA_AGENT_KEY=//p' .env)`) without echoing it.
Back a file up before editing it (`cp -p .env .env.bak-<reason>-<date>`).

## Checks, outside in

Run them in order and stop at the first that fails.

1. **The API answers.** `curl -s -o /dev/null -w '%{http_code}\n' https://lechuza.perdidoinstitute.com/healthz`
   should print 200. A connection timeout from a network other than home
   is expected: 443 is open only to the home IP (`allowed_cidrs` in
   `terraform.tfvars`) until the held Terraform changes are applied.
2. **The certificate verifies.** `echo | openssl s_client -connect lechuza.perdidoinstitute.com:443 -servername lechuza.perdidoinstitute.com 2>/dev/null | grep 'Verify return code'`
   should show `0 (ok)`, issued by Let's Encrypt. No CA bundle is needed;
   the image's own roots cover it.
3. **The key is accepted.** From the site directory:
   `key=$(sed -n 's/^LECHUZA_AGENT_KEY=//p' .env); curl -s -o /dev/null -w '%{http_code}\n' -H "X-Agent-Key: $key" https://lechuza.perdidoinstitute.com/v1/agent/cameras`
   should print 200; 401 means the key is wrong or was rotated or the agent
   was deleted. This marks the agent as seen.
4. **The camera is reachable.** `nc -vz 192.168.86.52 554` from the host.
5. **The container runs.** `docker compose ps` in the site directory.
6. **The logs.** `docker compose logs --since 10m edge` (JSON lines).
   Healthy: `opening stream`, then `event sent` lines as cars pass, and no
   `heartbeat failed`.
   For a site that ships its log (`README.md`, "Logs in AWS"), the same
   lines are in AWS without reaching the box:
   `aws logs tail /lechuza/edge --since 10m --log-stream-names <site-id>`.
7. **The metrics**, inside the container (bound to 127.0.0.1:9100):
   `docker compose exec edge python -c "import urllib.request;print(urllib.request.urlopen('http://127.0.0.1:9100/metrics').read().decode())" | grep -E 'lechuza_(stream_connected|uplink_pending_events|uplink_heartbeats_total|uplink_failed_total|decode_fps|last_frame_age_seconds)'`
   Healthy: `stream_connected` 1, `uplink_pending_events` near 0,
   `uplink_heartbeats_total` rising, `decode_fps` about 12.5.
8. **The API sees it.** On the AWS host (Session Manager, `sudo -i; cd /opt/lechuza`):
   `docker compose exec api python -m api.agents list` shows the agent's
   last-seen time; `docker compose logs --since 10m api` shows its requests.
   Without a shell: the admin `/health` page lists each agent's last health
   report, which every heartbeat carries (`edge/health_report.py`): the
   watchdog's verdict and problems, the box's load, memory and free disk,
   each stream's frame rate and newest frame, each model's time per frame,
   and the settings in force, with a fingerprint that changes when the
   config does. An agent whose report says `stale` has stopped sending
   one; an edge older than the report sends none, and an API older than it
   refuses the report, so that edge sends heartbeats without it and tries
   again an hour later.

## Symptoms and fixes

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `heartbeat failed` / `event send failed, will retry` with a certificate error | `.env` sets `SSL_CERT_FILE` to an old or missing bundle, or the host clock is wrong | Remove `SSL_CERT_FILE` from `.env` (it was for the bare IP with Caddy's internal CA, retired 2026-11-09) and any `aws-ca.pem` mount in `compose.yml`; `docker compose up -d --force-recreate`. Check the clock. |
| Same, with connection refused or timeout | Network: home public IP changed, outbound firewall prompt (Little Snitch, LuLu), or the API host is down | `curl -s https://checkip.amazonaws.com` and compare with `LECHUZA_ALLOWED_CIDRS` in `aws ssm get-parameter --name /lechuza/deploy/cidrs --query Parameter.Value --output text`; if it changed, the owner updates `allowed_cidrs` and applies (see `docs/DEPLOY.md`). Check for a firewall prompt on the host. Check `/healthz`. |
| Same, with 401 or 403 | Key wrong or rotated; or the site's public IP is not in `agent_cidrs` (Caddy answers 403 for `/v1/agent/*` from anywhere else) | Compare `curl -s https://checkip.amazonaws.com` with `LECHUZA_AGENT_CIDRS` in the same parameter; add the IP, apply and deploy. Otherwise compare with the agent list on the API host; rotate with `python -m api.agents rotate <site-id>` there and put the new key in `.env`. |
| Errors naming a bare IP address rather than the domain | `edge.yaml` still has the old bare-IP `api.url` | Set `api.url: https://lechuza.perdidoinstitute.com` in both `edge.yaml` and `edge.local.yaml`; recreate the container. |
| `stream did not open` / `stream read failed, reconnecting` | Camera unreachable, wrong `DAHUA_USER`/`DAHUA_PASS`, or camera rebooting | `nc -vz 192.168.86.52 554`; check the camera's own UI. |
| `camera health` logs `"ok": false` once a minute | Outbound TCP 80 is blocked on the Mac on purpose, so the probe of the camera's CGI fails from inside Colima | Harmless; video and uploads do not depend on it. |
| Every sighting appears twice | Two edges run at once (container and a native `uv run edge run`, or both Macs) | Stop one. Stop a native edge with Ctrl-C or `kill -INT` on the Python process, not the `uv` parent. |
| Nothing recorded for hours, container "running" | The Mac slept (lid closed on battery; keep-awake apps do not prevent clamshell sleep) | Keep the host on power with the lid open or an external display. |
| Container restarts; logs end with `watchdog: agent unhealthy, exiting so it restarts` and `problems` | The watchdog found the agent not working (no frames for `no_frames_s`, a wedge storm, an error burst, a dead thread) and exited so Docker starts it fresh. This is the intended recovery. | Nothing if it recovers. If it restarts again and again, the `problems` field names the cause: fix the camera or network it points at, or raise the threshold under `agent.watchdog` in `edge.yaml`. `docker inspect -f '{{.RestartCount}}' lechuza-site-edge-1` counts restarts. |
| `docker compose ps` shows `unhealthy` | The last watchdog check failed, or the agent stopped checking (hung) | `docker compose exec edge edge health --config /config/edge.yaml` prints why. The agent exits by itself within `exit_grace_s` of a failed check; if it does not, `docker compose restart edge`. |
| Container not running after a reboot | Docker or Colima not started, or the container was set to `restart: no` | `colima start`, then `docker compose up -d` in the site directory (restores `unless-stopped`). |
| Edge CPU far above about 270% | Colima VM has fewer CPUs, or `every_nth_frame`/`onnx_threads` changed | `colima list`; compare `edge.yaml` with `edge.local.yaml`. |
| Backyard Nest camera errors with HTTP 409 | The Google account was never reconnected after the move to AWS | Owner signs in at `https://lechuza.perdidoinstitute.com/cameras/nest`. |
| Pending events stay above 0 after the API is back | Backoff delay (up to its maximum) or a malformed event | Wait a few minutes; then `docker compose exec edge edge backfill --config /config/edge.yaml`. Look at `event send failed` errors naming one directory. |
| `/health` calls the worker `low on disk` | The agent deletes sent events to keep about 15% of the disk free, so what is left is something else: old images, the Docker build cache, or events that cannot be sent | `docker system df -v` on the box says which. `docker image prune` and `docker builder prune` clear images without a tag and the build cache; neither touches the data volume. Never `docker volume prune` or `docker system prune --volumes`. For unsent events, fix the uplink first. |

After any `.env` change: `docker compose up -d --force-recreate`. After an
`edge.yaml` change: `docker compose restart edge`. After a code change:
`docker build -f edge/Dockerfile -t lechuza-edge:local .` in the repo, then
recreate.

## Rules for whoever fixes it

- Run only one edge for a camera at a time.
- Don't use `run-lechuza.sh`; it restarts the local API, which must stay
  stopped (events go to AWS only).
- On a Mac with Colima, bind-mounted files must live under the home
  directory.
- `main` is protected: every repo change goes through a PR with six green
  checks, and each merge to `main` deploys the API to AWS
  (`.github/workflows/deploy.yml`). Hand edits on the AWS host are
  overwritten by the next merge.
- AWS: sign in with `aws login` as the owner's IAM admin user, never root. Ask
  the owner before any `terraform apply`; several committed changes are
  held on purpose (`docs/DEPLOY.md`, "Rolling out the committed changes").
- A failed network connection on the owner's Mac is often the local
  firewall waiting for approval: retry, and ask the owner.
- Record what you changed and why in `docs/STATUS.md` through a PR.
