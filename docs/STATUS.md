# Project status

Written 2026-11-05 and last updated 2026-12-28 so work can resume later.
Everything below is committed; `git log` has the detail. "Where the code
is" lists PRs one by one only up to 2026-11-09; later ones are summed up
at its end.

## Where the code is

- `main` on GitHub holds phases 1 to 4 (PR #1, faces, merged at
  `2b69336`): edge ingest, detection and ALPR, the Postgres API with
  Compose, camera registry, plate rules, faces and identities, the
  Secrets Manager loader.
- PR #2 (accounts, plus `run-lechuza.sh`, hiding sightings by frame reads,
  versitygw for local S3, `purge-lechuza.sh` and the self-refreshing
  timeline) merged into `main` at `3b498dd` on 2026-11-06. The working
  copy is on `main`; no branches are open.
- Committed straight to `main` on 2026-11-06 at the owner's direction
  (small UI changes): `bc722d7` Hide button on timeline vehicle cards;
  `15b117e` identities page as one list (an unclaimed face is shown as an
  unknown identity) and merging any mix of identities and faces;
  `c5973a5` identity job and nicknames, tags, and unclaimed faces in the
  "same person as" menus; `902351d` Hide on face cards and a hidden
  timeline view.
- PR #3 (Google Nest cameras) and PR #4 (public `/stats`) merged into
  `main` on 2026-11-07, then `2d125c4` (verified sightings on the
  timeline by default). Nest: cameras are onboarded in the UI at
  `/cameras/nest`; the Google account is saved to Secrets Manager
  (`lechuza/nest`) by the API; migration 0009 adds `camera.device_id`.
  Since 2026-11-10 the edge gets no token: the API makes the SDM calls
  (`/v1/agent/nest/{camera_id}/...`) for onboarded cameras only.
  Open Nest items:
  - The consent step (paste back Google's redirect) has not been run
    live; the test reused nest-rtc's refresh token.
  - Nest's retransmissions (RTX payload type 102) are accepted since
    2026-11-16; aiortc had been discarding them. Measured that day from
    the development Mac: 1920x1080 at about 15 fps with no packet loss,
    but only about 0.6 Mbps of video, which is why the picture is soft
    (see `docs/DECISIONS.md`). The 4 fps seen on 2026-11-06 has not been
    measured again on the edge box.
  - The account was not carried into AWS (it lived in LocalStack), so the
    Backyard camera gets 409 from the token endpoint until the account is
    reconnected at `/cameras/nest` on the AWS site.
- PR #5 (AWS backend) merged into `main` at `9b51d2a` and its follow-up
  PR #6 at `25306e9`, both on 2026-11-07: the edge container and site
  bundle (`edge/Dockerfile`, `infra/edge/`), `python -m api.agents`, the
  Terraform for edge sites (ECR edge repo, pull-only user, 443 open with
  the UI kept home-only by Caddy), the Caddy `X-Agent-Key` log filter, the
  request limit that stops the API wedging (`api/db.py` `max_in_flight`),
  resending unsent face events after a restart, the ONNX thread cap
  (`vision/onnx.py`, `onnx_threads`), apt over HTTPS in the images, and
  the docs. The `aws-deploy` worktree is retired. Terraform's settings
  (`terraform.tfvars`: home IP, budget email) are kept outside the repo at
  `~/.config/lechuza/terraform.tfvars`; copy them into
  `infra/aws/terraform/` and run `infra/aws/bootstrap.sh` before the next
  apply (the state itself is in S3).
- PR #7 (`af66fa4`, 2026-11-07) runs every offline check in GitHub
  Actions (`.github/workflows/ci.yml`): lint and types, tests,
  infrastructure files, and the api, worker and edge images. `main` is
  protected since then: every change goes through a PR with those six
  checks green, with no direct pushes.
- Merged on 2026-11-08; `main` is at `6f3b609` with no open PRs:
  - PR #8: search returns a timeline of every match, grouped by day, with
    no 200 cap. Plates match on any part of the best read or of any frame
    read, with `?` and `*` wildcards, or with one character wrong for
    queries of four or more characters. Faces match on name or nickname,
    and any sighting matches on its tags. The code is in `api/search.py`.
  - PR #9: `infra/edge/MOVING.md`, the runbook for moving a site's edge
    to another host (for example this Mac's front gate to a second Mac on
    the same LAN), keeping its key, cameras and events.
  - PR #10: a missing `hotlist.yaml` is loaded once instead of on every
    lookup. The site container has no hot list file and was logging
    `hot lists loaded` about 12 times a second.
- Merged on 2026-11-08: PR #11 and PR #12 (this file), and PR #13: hot
  lists and the hidden lists need a sign-in.
- Merged on 2026-11-09; `main` is at `588f2f8` with no open PRs:
  - PR #14: every merge to `main` deploys to AWS once CI passes
    (`.github/workflows/deploy.yml`; `docs/DEPLOY.md`, "Deploying from
    GitHub Actions"). It signs in as the `lechuza-github-deploy` role
    through GitHub OIDC (`infra/aws/terraform/github.tf`) and reads the
    non-sensitive Terraform outputs from the repository variable
    `LECHUZA_TF_OUTPUTS`, which `infra/aws/github-vars.sh` sets.
  - PR #15: the role trusts the repository's immutable OIDC subject,
    `repo:mwollenweber@300283/lechuza@1446036080:ref:refs/heads/main`;
    the name-based subject was refused on the first run.
- Merged from 2026-11-10 to 2026-12-07, PRs #16 to #60 (`git log` and
  `docs/DECISIONS.md` have the detail). The ones that change how things
  run:
  - PR #52: the address lists (`allowed_cidrs`, `public_cidrs`,
    `agent_cidrs`) moved from Terraform outputs and the
    `LECHUZA_TF_OUTPUTS` variable to Parameter Store,
    `/lechuza/deploy/cidrs`, which the host reads during a deploy.
  - PR #53: `infra/edge/edge.sh` sets up and runs an edge site (`setup
    <dir> [--build]`, `start`, `stop`, `restart`, `status`, `logs`).
  - PRs #54, #55, #56 and #58: police vehicles. Lettering read by
    RapidOCR and flashing blue lights on vehicle boxes, an optional
    TinyCLIP appearance signal, alerts through the edge's alert channels
    with a per-camera cooldown, and Correct / Not police verdicts
    (migrations 0017 to 0019).
  - PR #57: plate and face tracks are keyed by Norfair's
    `initializing_id`; keyed by `id()`, a new plate or face could join
    the track of one that had just left.
  - PR #60: police vehicle detection is on by default
    (`analytics.police`); alerts and the appearance signal stay off.
  - mwollenweber/lechuza#4 (draft, opened 2026-12-08): police personnel.
    Lettering on a person makes an `officer` event; a face on that person
    and the identity it matches are tagged `police`. The uniform, tactical
    and badge heads ship off and evidence only; they are unmeasured.

  On 2026-12-07 `main` was at `9fb7c64`; the only open PR was
  Dependabot's #59 (filelock).

- Ring cameras (2026-12-22): an admin signs in to the Ring account at
  `/cameras/ring`, the grant is kept in Secrets Manager (`lechuza/ring`),
  and the edge keeps a live view of each onboarded camera open with a
  ticket from the API (`/v1/agent/ring/{camera_id}/live`). See README
  "Onboarding a Ring camera" and `docs/DECISIONS.md`. Open Ring items:
  - Nothing has been run against a Ring account. The tests use local
    stand-ins for Ring's endpoints and signalling server. The first
    sign-in and the first live view are still to do, on a wired camera.
  - On AWS, `terraform apply` must add `RingSecret` to the host's role
    before an account can be connected.
  - Edge sites need an image built from this change (it adds the
    `websockets` package).

## What runs where

- **AWS** (us-east-1, since 2026-11-07): one
  t4g.small host running Caddy, the API and the face worker under Compose,
  RDS Postgres 16 with pgvector, S3, SQS and Secrets Manager, about $33 a
  month. Served at `https://lechuza.perdidoinstitute.com` with a Let's
  Encrypt certificate since 2026-11-09 (expires 2027-02-07, renewed by
  Caddy). 443 is open to all; Caddy gives the full UI only to
  `allowed_cidrs` (the home IP, so sign-in works only from home), a
  view-only UI to `public_cidrs` (everyone since 2026-11-18), and
  `/v1/agent/*` only to `agent_cidrs`. The lists are kept in Parameter
  Store at `/lechuza/deploy/cidrs` (PR #52), not in GitHub. 80 is open to
  all for the ACME challenge. Merges to `main` deploy themselves once CI
  passes: since 2026-12-07 the host runs api, worker and caddy at
  `9fb7c64`, with the database at migration 0019. Every deploy from
  2026-11-18 to 2026-12-07 failed, because PR #52 was merged before its
  parameter existed, so the host ran `898b221` all that time. The
  parameter was applied on 2026-12-07, and the logs of every earlier
  Deploy run, which printed the home IP, were deleted. ECR keeps only the
  newest few images in each repository, so an older release cannot be
  pulled back. Terraform state is in `s3://lechuza-tfstate-<account id>`;
  the last full apply was on 2026-11-16, and since then only targeted and
  refresh-only applies have run.
- **Edge**: the front gate's edge runs on the second MacBook Pro on the
  home LAN, as agent `laptop`, from its own `~/lechuza-site` with an image
  it builds itself (`lechuza-edge:local`; ECR's `lechuza/edge` is empty).
  It reports three cameras. front-gate sent about 250 events in the day
  to 2026-12-07. front-door and backyard2 have sent no events since
  2026-11-28 and 2026-11-30, though their heartbeats continue; nobody has
  looked into why yet. It sends no logs to CloudWatch (`/lechuza/edge` has
  no streams), so its health can only be read on that Mac. The commit its
  image was built from cannot be seen from outside. It does not have
  PR #54's RapidOCR dependency, #57's tracker fix or #60's police default,
  and may also lack #40, #45 and #47. To update it, on that Mac:
  `git pull origin main && infra/edge/edge.sh setup ~/lechuza-site
  --build`, then `./edge.sh restart` in `~/lechuza-site`
  (`infra/edge/README.md`). The build needs about 10 GB free on Colima's
  disk; on this Mac it ran out of space on 2026-12-07 until old images
  and the build cache were cleared. The old container in this Mac's
  `~/lechuza-site` is stopped with `restart: no`; keep it stopped, one
  edge per site. `infra/edge/TROUBLESHOOTING.md` is the guide when it
  misbehaves. As measured on this Mac on 2026-11-08: both Dahua streams
  decoded at 12.5 fps (the camera's real rate), RF-DETR detection on the
  sub stream, plates and faces on the main stream every second frame,
  about 270 to 365% of Colima's 12 cores. Police detection adds lettering
  reads on vehicle boxes, so watch CPU after the update. Whatever the
  host, it must stay awake: on power, with the lid open or an external
  display attached. A keep-awake app (Amphetamine, `caffeinate`) does not
  stop a MacBook sleeping when its lid is closed on battery.
- **Compose** (`docker compose up -d --build`): Postgres (pgvector) on
  127.0.0.1:5433, S3 (versitygw, `s3data` volume) on 9000, LocalStack
  (SQS, Secrets Manager) on 4566, API on http://127.0.0.1:8001/, face
  worker. All stopped since 2026-11-08 (`docker compose stop`; containers
  and volumes kept). Colima itself was running on 2026-12-07. To bring
  them back: `colima start` if needed, then `docker compose start` in the repo; not `up` or
  `down`, because recreating LocalStack loses its secrets. Since the move
  to AWS, `api` and `worker` should stay stopped so edge events go to AWS
  alone. Dev secrets `lechuza/api` and `lechuza/worker` are created
  in LocalStack from `.env`.
- **Pages**: an explanation page for visitors at `/` and for everyone at
  `/about` (what the site is, live counts from the stats queries, how
  long sightings and unnamed faces are kept, and sourced lines on Flock
  and Project NOLA; `api/templates/about.html`; the counts are kept for
  5 minutes or until a change is made through the pages, and a line the
  database contradicts is left off, see `api/about.py`), the navigation page at
  `/` for signed-in accounts, timeline (a filter card narrows it to license
  plates, faces or police and to chosen cameras; unlabeled, all
  and hidden views; vehicle cards have a Hide button that adds the
  plate's ignore rule), search, plate
  page with hide / hot-list / error rules, camera pages (timeline, plates
  seen, configuration with enable/disable and unknown-face grouping),
  cameras list and onboarding, identities, sighting page `/event/{id}`
  with every management action, tags. `/stats` keeps its counts for a
  minute for each range of days, or until a change is made through the
  pages (`api/stats.py` `StatsCache`, on `api/kept.py`, which the
  explanation page's counts use too), so a sighting from the edge shows
  there up to a minute late. The API serves no `/openapi.json`.
- **Identities** (`/identities`): one list, newest sighting first. Stored
  identities and unclaimed faces (matched nobody, `no_face`, or pending)
  sit side by side; an unclaimed face shows as "Unknown XXXX" (last four
  of its event id) until attached or deleted. Admins tick two or more
  rows and "Merge selected", or use the "same person as" menu (identities
  and unclaimed faces) on a row, an identity, a sighting or a timeline
  card. The survivor is the named, then enrolled, then most-seen, then
  oldest identity; faces alone become a new unnamed identity with no
  expiry. Profiles: first/last name, nicknames, job, phone, email,
  consent note, notes, exemplars, timeline, delete. A visitor who is not
  signed in sees the name and nicknames only: job, phone, email, consent
  note and notes are left out of the identity page, the identities list
  and the tag page (since 2026-11-12). Since 2026-12-27 the same goes for
  a `user` account, and neither is shown anyone but the people tagged
  `police`.
- **Hiding faces** (migration 0008, `face_match.hidden` and
  `identity.hidden`): Hide on a face card (timeline, camera timeline,
  sighting page) hides the person when the face is attached, so every
  sighting now and later stays off the timelines and landing page; an
  unattached face hides only that sighting, which also leaves the
  unclaimed rows and "same person as" menus. The timeline's `show=hidden`
  view lists hidden faces (with Unhide) and hidden plates (undone on the
  plate page). Identity pages have Hide/Unhide; the identities list
  badges hidden people; a merge stays hidden if either side was. The edge
  is not told: face matching happens in the worker, and hiding only
  filters the listings.
- **Tags** (`tag` table, migration 0007): free-form, lower-case labels on
  a picture (sighting), an identity or a plate, added comma-separated by
  admins on those pages and shown as chips (timeline cards, identity
  lists). `/tags` lists every tag with counts; `/tag/<name>` shows what
  carries it. Tags are removed with their sighting or identity, move on
  merge, and `purge-lechuza.sh` clears them.
- **Accounts**: anyone views, except hot lists and whatever is hidden
  (a 404 for visitors by direct link too, since 2026-11-10); admins
  change anything; signed-in users view only for now. Since 2026-12-27
  the pages track law enforcement: a visitor is shown the police at work
  and nothing else, a `user` also the police sightings kept off the
  public pages and the plate hot list hits, and an admin everything,
  with a face hot list (migration 0031, `identity.hotlist`) whose hits
  only admins see (`api/audience.py`, `docs/DECISIONS.md` 2026-12-27).
  Since 2026-12-28 a worker match to someone on a face hot list sends an
  alert through the camera's edge (migration 0032, `api/facealerts.py`). Failed sign-ins are limited per
  username and per address (`api/throttle.py`). `/login`, `/account`,
  `/users`, and `python -m api.users` for shell management. The `admin` account was
  created from `LECHUZA_ADMIN_PASSWORD` on 2026-11-06.

## Decisions the owner made that changed the design

Recorded with dates in `docs/DESIGN.md` and `docs/DECISIONS.md`:
plate text in edge logs; thumbnails only on detection; face recognition
on by default; grouping of unknown faces as a per-camera switch (off by
default, 7-day retention); all secrets in Secrets Manager. On
2026-11-07: the database and UI moved to AWS in the cheapest shape that
keeps RDS (one host plus RDS, about $33 a month), reachable from the home
IP only; video stays on each site's LAN in a portable edge container, and
the system must not depend on the laptop or one network (multiple sites,
each with its own agent key); further AWS changes wait for the owner's
go-ahead.

## Operational notes

- Run `uv` with `UV_PROJECT_ENVIRONMENT=.venv.nosync` (the checkout is in
  iCloud Drive, which breaks a plain `.venv`); the Makefile sets it.
- Docker is Colima; `tests/api/conftest.py` sets the socket override
  testcontainers needs. API tests spin up a throwaway Postgres.
- `.env` holds `DAHUA_USER`, `DAHUA_PASS`, `LECHUZA_AGENT_KEY`,
  `LECHUZA_ADMIN_PASSWORD` and the Compose ports. It is git-ignored; never commit it.
- Front gate camera zones exclude the two ONE WAY signs; the camera's
  unknown-face grouping is on (set from its configuration page).
- Checks: `make check` runs ruff, pylint (10/10), mypy strict and pytest
  (297 tests collected, 4 live tests skipped without `--live`); GitHub
  Actions runs the same on every PR. `api/routes/ui.py` (1016 lines) is
  over pylint's 1000-line limit and carries a `too-many-lines` exception
  until it is split.
- AWS CLI: sign in with `!aws login` (no space before the `!`) as the
  owner's IAM admin user; sessions lapse after some hours. Never use the
  root login. Terraform is not installed on the
  Mac; a copy was downloaded per session.
- AWS host: shell and every deploy step through Session Manager
  (`aws ssm start-session --target <instance_id>`); Compose lives in
  `/opt/lechuza`. Swapping one container: set its image in
  `/opt/lechuza/.env`, then `docker compose up -d --no-deps <service>`.
  A hand edit on the host lasts only until the next merge to `main`,
  because each deploy rewrites `compose.yml`, `Caddyfile` and `.env`.
  After any `terraform apply` that changes an output, rerun
  `infra/aws/github-vars.sh`.
- Edge container: `cd ~/lechuza-site`, then `docker compose ps`,
  `logs -f edge`, `restart edge`; `up -d --force-recreate` after editing
  `.env`. Rebuild after code changes with `docker build -f
  edge/Dockerfile -t lechuza-edge:local .`. Run only one edge at a time,
  container or native (`uv run edge run`), or each sighting is posted
  twice; the camera itself accepted two edges' streams at once on
  2026-11-08. Don't use `run-lechuza.sh`, which restarts the local API.
  Metrics are inside the container on 127.0.0.1:9100. To stop a native
  edge, use Ctrl-C in its terminal or `kill -INT` the Python process;
  signalling the `uv run` parent does not reach it.
- Colima: containers on the Mac must bind-mount files from the home
  directory. Outbound TCP 80 is blocked on this Mac on purpose, the LAN
  included, so apt uses HTTPS and the edge's front-gate health probe
  (the camera's CGI on port 80) fails from inside Colima: "camera health"
  logs "ok": false once a minute. Only that log line and the local
  `lechuza_camera_health_ok` metric depend on it; video, detection and
  uploads do not. Allow just `192.168.86.52:80` to get it back.
- The agent key was rotated on 2026-11-07 after the old one leaked into
  CloudWatch through Caddy's error log; backups holding the dead key are
  `var/env.bak-before-key-rotation` and
  `~/lechuza-site/.env.bak-before-key-rotation`.
- On 2026-11-16 backyard2 (Nest) went about 3.5 hours with no detections
  while its video kept arriving: at 12:50 UTC the agent replaced a wedged
  reader, the new reader's frame `seq` started again at 1, and the
  detection, plate and face workers kept waiting for a `seq` above the old
  reader's (about 1.79 million, some 30 hours away). The watchdog did not
  fire because frames were flowing. A `restart edge` at about 16:30
  cleared it; the fix is `edge.capture.FrameSampler`, which starts over
  whenever the reader object changes. backyard2 runs no plate reader
  (`analytics.alpr` off in the registry) by the owner's decision: it never
  sees plates.
- Nest faces are judged against their own sharpness limit
  (`nest_min_sharpness`, 60) since 2026-11-16; the general one (140)
  excluded every backyard2 person sighting as blurred, so each one left the
  timeline seconds after it appeared. See `docs/DECISIONS.md`.
- EarthCam faces likewise have their own limit (`earthcam_min_sharpness`,
  40) since 2026-12-09; under the general one nearly every EarthCam face
  was excluded as blurred. See `docs/DECISIONS.md`.
- Merging an enrolled identity into an expiring auto one now clears the
  expiry (fixed in `15b117e`); before, the expiry purge would have deleted
  the enrolled exemplars.

## Next steps, in order

1. Answer the open questions on accounts (below).
2. Phase 2 leftovers: search for plates only inside vehicle boxes,
   open the main stream on demand, 60 s ring buffer with clips on events,
   recorded-clip regression suite (`tests/fixtures/README.md` lists the
   clips to record).
3. Phase 3 leftovers: monthly partitioning of `event`, the 24-hour unattended gate run.
4. Phase 4 leftovers: move plate OCR to the worker behind `alpr-read`,
   face-match rate and latency metrics, threshold tuning on day/night
   fixtures.
5. Phase 5 (AWS): alarms. The address lists' move to Parameter Store
   (PR #52) was finished on 2026-12-07: parameter applied, variable
   regenerated by `infra/aws/github-vars.sh`, old Deploy logs deleted.
   The domain with Let's Encrypt, deploying on merge, Terraform, the
   retention timer and per-site agent keys are done.
6. Edge sites: rebuild the front gate's edge on the second MacBook Pro
   from `main` (see "What runs where"), then check that police detection
   runs (`lechuza_police_ready` in its metrics) and what CPU it costs.
   Find out why front-door and backyard2 stopped sending events. Ship the
   edge's logs to CloudWatch (`infra/edge/README.md`): the write-only user
   for site `default` exists since 2026-11-16, and still needs an access
   key and `COMPOSE_FILE=compose.yml:compose.logs.yml` in the site's
   `.env`. Reconnect the Google account at
   `/cameras/nest` on the AWS site if the backyard Nest camera still gets
   HTTP 409. Later, buy and set up an always-on Linux box (an Intel N100
   mini PC was the suggestion) with the `infra/edge/` bundle, so the
   system depends on no laptop.
7. Phase 6: second camera through the ONVIF adapter.

Before the UI opens to the public (security review, 2026-11-10; the
hidden-item leaks, the sign-in limit, the confirm-prompt XSS, the
Content-Security-Policy, the event key check and the `back` redirect check
are done; the pages stay public by the owner's decision):
- Rate-limit anonymous traffic in front of the API (stock `caddy:2.8` has
  no rate-limit module) and give `/v1/agent/*` its own share of
  `max_in_flight`, so a flood of page loads cannot starve edge uploads.
- Click through the confirm prompts, the camera form's adapter switch and
  the live timeline once deployed: they moved from inline handlers to
  `api/static/lechuza.js` and `timeline.js`, which the tests do not run.
- Done 2026-11-18: the UI is open to everyone through `public_cidrs`.
  Visitors can view and
  nothing else: Caddy refuses them every write and the sign-in page, and
  the API sends them images itself under a daily limit, so
  `restrict_bucket_to_allowed_cidrs` stays on (docs/DEPLOY.md).

Open questions on accounts, for the owner:
- Visitors who are not signed in can view everything that is not hidden
  and can search by name and nickname. An identity's job, phone, email,
  consent note and notes need a sign-in since 2026-11-12. Should names
  need one too?
- What may the `user` role do? It is view-only for now; labeling plates
  is the obvious first step.

Incidents on 2026-11-08, for the record:
- The front gate was not recorded from 15:02 to 21:17 CST: the MacBook
  Pro running the edge went to sleep when its lid was closed on battery
  ("Clamshell Sleep" in `pmset -g log`), and an Amphetamine session did
  not prevent it. That footage is gone.
- A native edge (`uv run edge run`, started by hand at 14:44 CST) ran
  alongside the container until both were stopped. It sent nothing, so
  AWS has no duplicates; its 11 events are marked `.sent` in the repo's
  `var/edge/` so `edge backfill` never posts them.

Incidents on 2026-11-07, for the record:
- The front gate was not recorded from about 08:27 to 18:07 CST: a
  launchd service for the edge could not read iCloud Drive and then lacked
  macOS Local Network permission, and the edge was not restarted by hand
  in time. That footage is gone.
- The AWS API wedged three times (about 18:14 to 18:28, 18:38 to 18:42
  and around 19:10) when a timeline page loaded its images: requests held
  database connections between threadpool hops. A bigger pool did not fix
  it; the request limit in `d8b1ebc` did, and held 300 signed-in image
  requests in 3.9 s in production.
- Seven face sightings were stranded on the Mac because the spool did not
  rescan `var/edge/faces` after a restart; they were sent and the bug is
  fixed (`7973839`). Fifteen faces from 2026-11-06 sat at `pending`
  because their jobs were lost with LocalStack's in-memory queue; they
  were requeued on AWS and matched.

Open question on faces: storing every unknown face as an identity
(instead of only on cameras with grouping on) would keep embeddings of
everyone seen, which the per-camera switch exists to avoid; unchanged
until the owner decides. Faces marked `no_face` or `low_quality` have no
embedding and can only be grouped by hand.

Face quality filter, in a draft PR (branch `face-quality-filter`,
2026-11-10): the worker measures every face crop and excludes those too
small, too blurred or too unclear to identify, and those with no face.
Excluded faces are off the timelines and the identities page and are
never matched; an admin reviews them and sets the limits at
`/faces/excluded` (`docs/DECISIONS.md`, 2026-11-10). It replaces
`FACE_MIN_QUALITY`. Migration 0012. After it deploys, open
`/faces/excluded` and check the limits against what they caught; the
worker log says `face not matched` with the reason and measurements.

Face matching, in a draft PR (branch `face-consolidation`, 2026-11-09):
the worker pads tight crops so the detector finds the face (most `no_face`
sightings were this), refuses faces too unclear to match
(`FACE_MIN_QUALITY`, status `low_quality`), and every
`FACE_MERGE_INTERVAL_S` retries recent `no_face` sightings and merges
unnamed identities whose mean embeddings reach `FACE_MERGE_THRESHOLD`.
`docs/DECISIONS.md` (2026-11-09, faces) has the measurements and what it
leaves alone. After it deploys, check the worker log for `faces
consolidated` and `identities merged`, and the identities page for wrong
merges before trusting the thresholds.

Edge logs in AWS, in a PR (branch `edge-logs-to-cloudwatch-202611161700`,
2026-11-16): a site can ship its edge log to the `/lechuza/edge` log
group, one stream and one write-only IAM user per site
(`infra/edge/README.md`, "Logs in AWS"; `infra/aws/terraform/edge.tf`).
Not yet applied or run on a box: after it merges, list the sites in
`edge_log_sites`, `terraform apply`, make each site's key, and turn the
shipper on per site. Check on the first box that lines arrive and that
`docker compose logs logs` shows no `AccessDenied`.

Open decisions: a secrets-scanner pre-commit hook (needs a dependency
outside the approved list); counsel review before face grouping is used
on cameras that see the public street.
