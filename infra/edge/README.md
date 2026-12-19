# Edge sites

Each site runs one box: an always-on Linux machine (an Intel N100 mini PC,
a Raspberry Pi 5, anything amd64 or arm64 with Docker) on the same network
as its cameras. The box runs the edge agent in a container, does all the
video work there, and posts events and crops to the API in AWS over HTTPS
with its own key. Nothing in AWS connects to a site, so a site needs no
port forwarding and can sit behind any NAT.

The UI is reachable only from the home IP (`allowed_cidrs`). The agent
API, `/v1/agent/*`, answers only the sites' public IPs (`agent_cidrs`,
which defaults to `allowed_cidrs`); add a new site's IP there and run
`terraform apply` and a deploy before starting its edge. Crops upload
straight to S3 through presigned URLs.

## Adding a site

On your Mac, with AWS signed in:

1. Create the site's agent and note the key it prints once:

   ```sh
   aws ssm start-session --target $(terraform -chdir=infra/aws/terraform output -raw instance_id)
   sudo -i; cd /opt/lechuza
   docker compose exec api python -m api.agents add <site-id> --name "<Site name>"
   ```

2. Create a pull key for the image, once for all sites or once per site
   (the IAM user may hold two keys):

   ```sh
   aws iam create-access-key --user-name lechuza-edge-pull
   ```

3. On the box, from a checkout of the repo, make the site directory
   (outside the repo; on a Mac, under the home directory):

   ```sh
   infra/edge/edge.sh setup ~/lechuza-site            # image from ECR
   infra/edge/edge.sh setup ~/lechuza-site --build    # or build it here
   ```

   It copies this bundle there, `edge.sh` included, and creates `.env`
   and `pull.env` (mode 600) and `edge.yaml` from their examples, with
   `api.url` already set to `https://lechuza.perdidoinstitute.com`. It
   never overwrites those three, and keeps a `.bak-*` copy of any other
   file it replaces, so running it again on an existing site is safe.
   Then fill in:
   - `.env`: the agent key, camera credentials, alert channels.
   - `pull.env` (ECR only): the pull key.
   - `edge.yaml`: `agent.name`, and any cameras kept in the file. Cameras
     onboarded in the UI need no entry here; with `cameras: []` the site
     runs only what the UI assigns its agent.

   Setup ends by listing whatever still keeps the site from starting.
   With no checkout on the box, copy this directory there and fill in the
   same files by hand.

4. `./edge.sh start` in the site directory starts the edge, first pulling
   the image from ECR (through `update.sh`) if it is not on the box.
   Docker restarts it after crashes and reboots (`restart: unless-stopped`;
   setup warns when Docker, or Colima on a Mac, does not start at boot).
   Check it with `./edge.sh status` (the container, unsent events,
   heartbeats) and `./edge.sh logs`, and the agent's "last seen" with
   `python -m api.agents list`.

   The other commands, also in the site directory:
   - `./edge.sh restart` recreates the container, so changes to `.env`
     and `edge.yaml` take effect.
   - `./edge.sh stop` stops it; it stays stopped across reboots until
     `./edge.sh start`. Stopping can take up to 45 s
     (`stop_grace_period`): the agent first lets each camera queue its
     last events and alerts, then sends the alerts.

   Never start a second box with the same key and cameras: each sighting
   would be posted twice. Stop the old one first (`MOVING.md`).

   The agent also restarts itself: its watchdog exits with code 3 when a
   stream has gone 5 minutes without a frame, readers keep wedging, errors
   pile up, or one of its threads dies, and the restart policy starts a
   fresh container (events waiting to be sent are on disk and go out after
   the restart). `docker compose ps` shows `healthy`/`unhealthy` from the
   image's HEALTHCHECK (`edge health`); that status is for looking at only,
   since Docker does not restart a container for being unhealthy. Thresholds
   are under `agent.watchdog` in `edge.yaml` (see `edge.example.yaml`).

Cameras can also be onboarded in the UI (`/cameras/new`): pick the site's
agent, not "any agent". A camera left on "any agent" is offered to every
site, and each one would try to open it.

## Running from a local build (no ECR)

Until the edge image is in ECR, or on a box that should not pull, build it
from a checkout with `infra/edge/edge.sh setup <dir> --build`: it builds
`lechuza-edge:local`, keeps the image it replaces as
`lechuza-edge:previous`, and sets `EDGE_IMAGE=lechuza-edge:local` in
`.env` (backing `.env` up first). `pull.env` is not needed. To update,
pull the checkout, run the same command again, then `./edge.sh restart`
in the site directory. To go back, `docker tag lechuza-edge:previous
lechuza-edge:local` and restart.

Moving to ECR later means changing `EDGE_IMAGE` and running `./update.sh`;
the volume, `.env` and `edge.yaml` stay as they are. The front gate runs
this way from `~/lechuza-site`. On Colima, bind-mounted files must live
under the home directory.

## Logs in AWS

Optional, per site. A small shipper (Fluent Bit, about 20 MB of memory)
runs beside the edge and sends its log to CloudWatch, so a site can be
read without reaching the box:

```sh
aws logs tail /lechuza/edge --follow                        # every site
aws logs tail /lechuza/edge --follow --log-stream-names <site-id>
```

Every site writes to the one log group `/lechuza/edge`, in a stream named
after its site id, with its own IAM user (`lechuza-edge-logs-<site-id>`)
that can write that stream and read nothing. Deleting the user's key cuts
one box off without touching the others.

To turn it on for a site:

1. On your Mac, add the site id to `edge_log_sites` in `terraform.tfvars`,
   `terraform apply`, and make the site's key:

   ```sh
   aws iam create-access-key --user-name lechuza-edge-logs-<site-id>
   ```

2. Copy `compose.logs.yml`, `logs.conf`, `logs-parsers.conf` and
   `logs.env.example` to the site directory. Fill in `logs.env` from
   `logs.env.example` (the key, and `LOG_STREAM=<site-id>`);
   `chmod 600 logs.env`.

3. Add this line to `.env` and run `./update.sh` (or `docker compose up
   -d`):

   ```sh
   COMPOSE_FILE=compose.yml:compose.logs.yml
   ```

`docker compose logs edge` keeps working: Docker keeps a local copy. The
edge does not wait for the shipper or for AWS; lines queue on the box (up
to 50 MB) through an outage. If nothing arrives, `docker compose logs
logs` says why (a wrong key or stream name shows as `AccessDenied`).

What it costs: CloudWatch charges $0.50 per GB sent and $0.03 per GB-month
kept, and the group keeps 14 days (`edge_log_retention_days`). A site at
the default level sends a few megabytes a day, well under a cent a month.
Two settings in `.env` hold it there:

- `LOG_DROP_LEVELS` (default `DEBUG`): levels left on the box.
  `DEBUG|INFO` ships warnings and errors only.
- `LOG_MAX_LINES_PER_MINUTE` (default 300, averaged over five minutes):
  lines beyond it are dropped from the shipment, so a log loop on one box
  costs at most about $2 a month.

To turn it off, remove the `COMPOSE_FILE` line and run `docker compose up
-d --remove-orphans`; delete the key with `aws iam delete-access-key`.

## Updating

Every production deploy that succeeds starts
`.github/workflows/release-edge.yml`, which waits for a reviewer to
approve it in the Actions tab. Once approved it builds the edge image for
amd64 and arm64 from the commit the API now runs, pushes it to ECR as
`:<commit>` and moves `:stable` to it. Nothing reaches a site without that
approval: the AWS role that may write the edge repository can only be
used from the approved job ("Releasing to edge sites" in
`docs/DEPLOY.md`). A site whose `EDGE_IMAGE` ends in `:stable` takes it
with `./update.sh`, by hand or on its own:

```sh
./edge.sh autoupdate on       # hourly, at a minute of this site's own
./edge.sh autoupdate status   # on or off, a held image, the last runs
./edge.sh autoupdate off
```

`on` adds one line to the user's crontab, which runs `./update.sh --auto`.
A run pulls `:stable` and, when it is a new image, keeps the running one
as `lechuza-edge:previous-<n>` (a number of the site directory's own),
recreates the edge, and watches it for 9 minutes. That is the whole wait
and not the first healthy report: the watchdog only gives up on a camera
that sends no frames after 5 to 8 minutes. The new image has to stay up,
with no watchdog restart, and report healthy at the end. If it does not,
the run puts the previous image back and writes the new one's ID to
`.hold`; later runs skip that image until a newer one is released. The
run writes the new image's ID to `.pending` before it starts it, so a run
stopped during the watch (a reboot, a power cut) does not leave an
unchecked image in place: the next run watches it again for the full 9
minutes, or puts the previous image back if it had already failed or
keeps restarting. A new
image reaches every site within an hour of its release, while the box is
awake.

A run does nothing when the edge is not running (stopped by hand or
retired, so a run never starts a second box on the same cameras), with
`AUTOUPDATE=off` in `.env`, or for an image built on the box. Each run
appends a line or two to `autoupdate.log` in the site directory, kept to
its last 2,000 lines. After a rollback the edge runs the
`lechuza-edge:previous-<n>` image; `./edge.sh restart` would start the
held image again, so leave it until a newer one is released or pin a
commit tag.

What the gate does not cover:

- An image that stays up and healthy but misbehaves (drops events, sends
  wrong alerts) is kept.
- The image is not signed, and a site trusts whatever `:stable` names in
  ECR. From GitHub only an approved release can write there; an AWS
  administrator, or `infra/edge/build.sh` run with admin credentials,
  still can.
- `:stable` moves only when a release is approved. Rolling the API back
  by hand with `infra/aws/deploy.sh` leaves the sites on the newer
  commit; run the Release edge workflow by hand with the older commit, or
  pin the sites.
- ECR keeps the last ten tagged images. A site pinned to a commit tag
  cannot pull it again after ten more deploys.

The edge reports the commit it was built from with each heartbeat;
`python -m api.agents list` on the API host shows it beside "last seen".

`infra/edge/build.sh` on the Mac still builds and pushes `:<commit>` and
`:latest` by hand, outside a deploy; sites on `:stable` do not take those.
A box that builds its own image updates with `setup --build` (above). Pin
a commit tag in `EDGE_IMAGE` to hold a site back.

## When something is wrong

See `TROUBLESHOOTING.md`: checks from the API inward, symptoms and fixes.

## Moving a site to another box

See `MOVING.md`: stop the old box, carry the site directory, the data
volume and the image across, start the new one. The key and cameras stay.

## Retiring a site

`docker compose down -v` on the box (the volume holds its spooled events
and model caches), then `python -m api.agents delete <site-id>` so its key
stops working. Its events stay. If it shipped logs, delete its log key and
take it out of `edge_log_sites`.
