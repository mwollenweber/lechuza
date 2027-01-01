# Edge workers

An edge worker is a box that reads cameras: an always-on Linux machine (an
Intel N100 mini PC, a Raspberry Pi 5, anything amd64 or arm64 with Docker)
or a Mac. It runs the edge agent in a container, does all the video work
there, and posts events and crops to the API in AWS over HTTPS with its own
key. Nothing in AWS connects to a worker, so it needs no port forwarding and
can sit behind any NAT.

**A worker stores no configuration.** Its `.env` holds two things: where
the API is (`LECHUZA_API_URL`) and its key (`LECHUZA_AGENT_KEY`). Everything
else is kept by the API and sent to the worker over that connection:

- **Its settings** (thumbnails, watchdog, alert channels, hot list
  strictness): one document for every worker, edited on the API's edge
  workers page (`/edge`). A worker asks for it when it starts; when it
  changes, each worker restarts itself within a heartbeat to take it.
- **Its cameras**, each with its settings, at every heartbeat. A camera is
  onboarded and edited in the UI (`/cameras/new`, `/camera/<id>/config`).
- **Secret values**: a camera's user name and password or stream address,
  and the alert channels' webhooks and SMTP sign-in. They are kept in
  Secrets Manager (`lechuza/edge`), never in the database, and are sent
  only with what names them. The worker holds them in memory; they are not
  written to its disk and are redacted from its log.

So workers are interchangeable. A camera with "any worker" chosen is given
to one running worker at a time, and the cameras are shared out evenly
among the workers that are running: add a worker and the others hand it
cameras at their next heartbeat; stop or remove one and its cameras are
taken over three minutes after its last heartbeat. A camera only one
worker can reach (one on its network, such as a Dahua camera at a house)
is pinned to that worker on its form ("Which worker runs it").

What stays on a worker is data, not configuration: the events it has yet
to send, and the downloaded models (the `edge-data` volume).

The UI is reachable only from the home IP (`allowed_cidrs`). The agent
API, `/v1/agent/*`, answers only the workers' public IPs (`agent_cidrs`,
which defaults to `allowed_cidrs`); add a new worker's IP there and run
`terraform apply` and a deploy before starting it. Crops upload straight
to S3 through presigned URLs.

## Adding a worker

1. On the API's edge workers page (`/edge`), type an id for the worker and
   press "Add a worker". The page shows its two `.env` lines once; only a
   hash of the key is kept. (`python -m api.agents add <id>` on the API
   host does the same from a shell.)

2. With images from ECR, create a pull key, once for all workers or once
   per worker (the IAM user may hold two keys):

   ```sh
   aws iam create-access-key --user-name <the edge pull user>
   ```

3. On the box, from a checkout of the repo, make the worker's directory
   (outside the repo; on a Mac, under the home directory):

   ```sh
   infra/edge/edge.sh setup ~/lechuza-site            # image from ECR
   infra/edge/edge.sh setup ~/lechuza-site --build    # or build it here
   ```

   It copies this bundle there, `edge.sh` included, and creates `.env`
   and `pull.env` (mode 600) from their examples, with `LECHUZA_API_URL`
   already set. It never overwrites those, and keeps a `.bak-*` copy of
   any other file it replaces, so running it again is safe. Then fill in:
   - `.env`: `LECHUZA_AGENT_KEY`, from step 1.
   - `pull.env` (ECR only): the pull key.

   With no checkout on the box, copy this directory there and fill in the
   same files by hand.

4. `./edge.sh start` in that directory starts the worker, first pulling
   the image from ECR (through `update.sh`) if it is not on the box. It
   waits for the API to answer, then runs whatever cameras it is given.
   Docker restarts it after crashes and reboots (`restart: unless-stopped`;
   setup warns when Docker, or Colima on a Mac, does not start at boot).
   Check it with `./edge.sh status` and `./edge.sh logs`, and on `/edge`,
   which lists each worker, when it was last heard from and how many
   cameras it runs.

   The health page (`/health`) says whether the workers are healthy, and
   for each its load and the cameras it is processing. When they are not
   (one stopped, is overloaded or fails its self-check, or a camera waits
   for a worker), its "Provision a new worker" button does step 1 with the
   next free id (`worker-2`, `worker-3`, ...). The button adds the worker
   and shows its key; the computer it runs on is still set up with steps
   2 to 4.

   The other commands, also in that directory:
   - `./edge.sh restart` recreates the container, so a change to `.env`
     takes effect.
   - `./edge.sh clean` frees disk: it deletes untagged images and the
     Docker build cache, other projects' included. Sightings, running
     containers and `lechuza-edge:previous` stay.
   - `./edge.sh stop` stops it; it stays stopped across reboots until
     `./edge.sh start`. Stopping can take up to 45 s
     (`stop_grace_period`): the agent first lets each camera queue its
     last events and alerts, then sends the alerts. Its cameras go to the
     other workers three minutes later.

   Give each worker its own key. Two workers with one key are one worker
   to the API: both would be given the same cameras, and each sighting
   would be posted twice.

   The agent also restarts itself: its watchdog exits with code 3 when a
   stream has gone 5 minutes without a frame, readers keep wedging, errors
   pile up, or one of its threads dies, and the restart policy starts a
   fresh container (events waiting to be sent are on disk and go out after
   the restart). `docker compose ps` shows `healthy`/`unhealthy` from the
   image's HEALTHCHECK (`edge health`); that status is for looking at only,
   since Docker does not restart a container for being unhealthy. Thresholds
   are under `agent.watchdog` in the settings on `/edge`.

To remove a worker, stop it and press "remove" beside it on `/edge`: its
key stops working. A worker that is only stopped keeps its key.

## A site that still has an edge.yaml

Before workers took their settings from the API, a site kept an
`edge.yaml` and its camera passwords in `.env`. Such a site keeps running
on a new image for as long as its `.env` has no `LECHUZA_API_URL`, and
says so at every start. `edge.sh` and `update.sh` mount the file
(`compose.legacy.yml`, added to `COMPOSE_FILE` in `.env`) while it is
there, and stop mounting it once it is gone, so re-running `setup` does not
stop the site. To move it over:

1. In the site directory: `./edge.sh export`. It prints the file's
   settings and cameras, and the passwords and webhooks `.env` holds for
   them, as JSON. The output is secret: paste it, do not save it.
2. On `/edge`, paste it under "Take over an edge config file", pick the
   site's worker for its cameras, and press Import. The cameras become
   cameras kept by the API, pinned to that worker.
3. Set `LECHUZA_API_URL` in `.env`, delete `edge.yaml` and the camera and
   alert lines of `.env`, then `./edge.sh restart`, which also takes
   `compose.legacy.yml` out of `COMPOSE_FILE`.

Hot lists kept in a `hotlist.yaml` are not exported: add them on the
plate rules page (`/plates`).

## Running from a local build (no ECR)

Until the edge image is in ECR, or on a box that should not pull, build it
from a checkout with `infra/edge/edge.sh setup <dir> --build`: it builds
`lechuza-edge:local`, keeps the image it replaces as
`lechuza-edge:previous`, and sets `EDGE_IMAGE=lechuza-edge:local` in
`.env` (backing `.env` up first). `pull.env` is not needed. To update,
pull the checkout, run the same command again, then `./edge.sh restart`
in the site directory. To go back, `docker tag lechuza-edge:previous
lechuza-edge:local` and restart. Each build also deletes the images and
build cache that older builds left behind, except the last day's cache.

Moving to ECR later means changing `EDGE_IMAGE` and running `./update.sh`;
the volume and `.env` stay as they are. The front gate runs
this way from `~/lechuza-site`. On Colima, bind-mounted files must live
under the home directory.

## More CPU or disk on a Mac

The worker gets what Colima's VM has, not what the Mac has. Every
`infra/edge/edge.sh setup <dir>`, with `--build` or without, first grows a
VM that is too small to every CPU the Mac has and a 150 GB disk. `VM_CPUS`
and `VM_DISK_GB` in `.env` set other sizes, and 0 leaves one alone. It:

- restarts the VM, so every container in it stops for a few minutes. Those
  with a restart policy, the edge included, come back; data is kept;
- never shrinks the VM, and leaves 20 GB free on the Mac even once the
  VM's disks are full. With less room it grows the disk once to what fits,
  and again only when there is room for all of it;
- does not restart a VM for less than 10 GB more disk;
- goes back to the old size if the VM does not start with the new one;
- does not try a size again that the VM did not reach (`.vm-tried` in the
  site directory) until `VM_CPUS` changes or `VM_DISK_GB` is raised: Colima
  takes a disk it could not resize for resized, and ignores the same size;
- leaves a size alone, with a warning, when its setting is not a whole number;
- leaves Docker alone when it does not run in Colima.

The agent sees the new CPU count when it starts and runs more analyses at
once (`inference_slots` in the settings on `/edge`, when left at 0).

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
