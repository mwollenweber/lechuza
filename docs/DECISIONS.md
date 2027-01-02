# Decisions

Choices made where `docs/DESIGN.md` is silent or where reality differed from
it. Newest at the bottom. Each entry says what was decided and why.

## 2026-11-04 Python 3.14 everywhere; no 3.12 pin needed

Probed on macOS arm64 with uv 0.13.7 and CPython 3.14.10. Every vision
package installs and imports on 3.14 in one joint resolution:
onnxruntime 1.31.1, opencv-python 5.0.0.93 (bundled FFmpeg 7.1, avformat
61.7.100), norfair 2.1.1, fast-alpr 0.4.0 with fast-plate-ocr 1.1.0 and
open-image-models 0.6.0, insightface 2.1 (built from its sdist without
error), onvif-zeep 0.2.12. The worker image therefore stays on 3.14.
`requires-python` is `>=3.14`.

Two things to know from the probe:

- norfair resolves to 2.1.1, not the latest 2.3.0, because 2.3.0 pins
  numpy below 2 and everything else needs numpy 2. 2.1.1 has no numpy bound
  and imports cleanly with numpy 2.5.4.
- fast-alpr depends on `opencv-python-headless`, so the worker environment
  ends up with both `opencv-python` and the headless build. They share the
  `cv2` import and whichever installs last wins. Harmless for a headless
  worker; revisit if the worker image should carry only one.

## 2026-11-04 PyPI name of the ONVIF client

The approved list says `python-onvif-zeep`, which is the GitHub project
name. The distribution on PyPI is `onvif-zeep` (import `onvif`). That is
what `pyproject.toml` declares.

## 2026-11-04 `dahua_video.py` was not in the repository

The brief says to fold the existing `dahua_video.py` client into the Dahua
adapter and keep its tests passing. The repo at the first commit contains
only `README.md`, and no copy of the file exists elsewhere on this machine.
`edge/adapters/dahua.py` was written fresh to the pattern the brief
describes (DAHUA_USER / DAHUA_PASS from the environment, masked URLs in
logs, read-only CGI). When the original file turns up, reconcile it against
the adapter and port its tests into `tests/unit/test_adapters_dahua.py`.

## 2026-11-04 Phase 1 config comes from YAML, not the API

The design has the agent pull its camera list from the API on start and
every 60 s. The API does not exist until phase 3, so phase 1 reads
`edge.local.yaml` (schema in `edge/config.py`). The YAML schema already
matches the camera row (adapter, host, analytics flags, main-stream policy)
so phase 3 can swap the source without changing the runner.

## 2026-11-04 Main stream is open continuously in phase 1

The design's tuning notes say to open the main stream only when a track is
about to emit. Phase 1 has no tracks, and its deliverable is "pulls both
Dahua streams", so `main_stream: always` is the default and keeps a second
RTSP session open. `on_demand` is accepted by the config now and becomes the
default in phase 2 when crop upgrades exist.

## 2026-11-04 Wedged-read supervision

OpenCV's FFmpeg backend gets `rtsp_transport=tcp` plus a 5 s socket timeout
(`timeout` for FFmpeg 5+, `stimeout` for FFmpeg 4; both are passed, the
unknown one is ignored) and `CAP_PROP_OPEN_TIMEOUT_MSEC` /
`CAP_PROP_READ_TIMEOUT_MSEC`. A Wi-Fi drop therefore surfaces as a failed
read, and the reader reconnects with exponential backoff (1 s to 30 s,
reset after 10 s of steady frames). As a backstop, the camera runner polls
each reader once a second and, if a connected reader has produced nothing
for `stale_after_s` (30 s), abandons it and starts a new one. The old
thread is a daemon and exits when FFmpeg's own timeout fires.

## 2026-11-04 Metrics endpoint binds to localhost by default

The design exposes `:9100/metrics` "on the LAN". The default bind is
`127.0.0.1`; set `metrics_bind: 0.0.0.0` to reach it from another host. An
unauthenticated endpoint should be opened deliberately, not by default.

## 2026-11-04 Secrets scanner in pre-commit is pending approval

The design wants pre-commit to run ruff and a secrets scanner. Ruff hooks
are configured. A scanner (gitleaks or detect-secrets) is not on the
approved dependency list, so it is not added until approved.

## 2026-11-04 Thumbnail freshness

A thumbnail is written only if the latest decoded frame is younger than
`stale_after_s`. Otherwise the previous thumbnail stays and a warning is
logged, so the UI never shows a stale frame as if it were live.

## 2026-11-04 Virtual environment lives in `.venv.nosync`

The checkout sits in iCloud Drive (`~/src` is a symlink into it). iCloud
sets the macOS `hidden` flag on files it manages, and Python 3.13+ skips
hidden `.pth` files, so the editable install's `_editable_impl_lechuza.pth`
was ignored and `uv run edge` failed with "No module named 'edge'" even
though pytest, which runs from the project root, still worked. Directories
named `*.nosync` are excluded from iCloud, so the project environment is
`.venv.nosync` via `UV_PROJECT_ENVIRONMENT`. The Makefile exports it; a
shell that calls `uv` directly needs `export UV_PROJECT_ENVIRONMENT=.venv.nosync`.

## 2026-11-04 ALPR evaluation runs on the edge, before the cloud exists

The design puts plate OCR in a cloud worker (phase 4). To evaluate the
models on the real street now, the edge runs detection and OCR itself on
the sampled frames and writes events to local disk only, under
`<data_dir>/alpr/<camera>/`. This respects the hard constraints: nothing
leaves the host, ALPR is off until `analytics.alpr: true` is set on the
camera, and every event records model versions and thresholds. When the
API exists the same `vision.alpr` code moves to the worker unchanged; the
edge keeps detection and tracking.

## 2026-11-04 Plates are detected on the main stream, not the sub stream

The design detects on the 704x576 sub stream and crops from the main
stream, via a vehicle detector that does not exist yet. A plate in the sub
stream is 20 to 40 px wide, below what the OCR model can read, so for the
evaluation the plate detector runs directly on 2560x1440 main-stream
frames, one in five (5 fps). This needs `main_stream: always`, which the
config validator enforces when `alpr.stream` is `main`. Cost on an Apple
Silicon laptop is 21 ms per analysed frame.

## 2026-11-04 ONNX Runtime is pinned to the CPU execution provider

On macOS onnxruntime 1.31 picks CoreML by default. CoreML cannot run the
detector's end-to-end NMS node when a frame contains zero plates (dynamic
shape of size 0), and open-image-models swallows the error and returns no
detections, so every frame silently came back empty. The backend passes
`CPUExecutionProvider` explicitly for both detector and OCR. This matches
the design's "CPU by default" rule and makes the edge and the future
worker behave identically.

## 2026-11-04 Tracking uses centroid distance, not box overlap

Norfair's IoU distance with the default Kalman filter dropped a plate that
moved 40 px between analysed frames (the estimate lagged and overlap fell
below the threshold). At 5 fps a car can move its own length between
frames, so the tracker uses centroid distance as a fraction of frame width
(`max_jump_fraction`, default 0.25), a responsive filter (R=1, Q=10), and
halves the distance when the OCR text of the two reads agrees. Norfair's
initializing objects are walked too so the first read on a track is kept.

## 2026-11-04 Event ids are UUIDv7 for now

The design specifies ULIDs. Python 3.14's `uuid.uuid7()` is time-ordered,
needs no new dependency, and sorts the same way. The API can keep UUIDv7
or convert at ingest; either way ids stay sortable by time.

## 2026-11-04 Plate review page is a local stdlib server with Jinja2

`edge review` serves `var/edge/alpr` on 127.0.0.1:9101 with the standard
library's HTTP server and the approved Jinja2, no JavaScript framework and
no external assets. Verdicts append to `labels.jsonl` beside the events,
the latest label per event wins, and accuracy is correct over correct plus
wrong (events marked "not a plate" count as detector false positives, not
OCR errors). This is an evaluation tool; the operator UI in phase 3 is
HTMX served by the API as designed.

## 2026-11-04 A general object detector is available inside an approved package

open-image-models 0.6.0 ships RF-DETR COCO detectors
(`rf-detr-nano-384-coco` and larger), Apache 2.0, through the same ONNX
path as the plate detector. That is the candidate for the phase 2 vehicle
and person detector, which avoids adding Ultralytics (AGPL) or a new
dependency.

## 2026-11-04 Plate text in edge logs, on by default (design changed)

The design originally said logs never contain plate text. The owner wants
to watch reads arrive in the terminal, so the design doc's logging section
now allows plate text in edge logs, and `alpr.log_plate_text` defaults to
true. With it off, the `plate detected`, `vehicle detected` and
`plate event` lines carry only the character count. Cloud-side logging
(phase 3 onward) keeps to ids as before.

## 2026-11-04 Per-camera zones, and muting of stationary reads

The plate detector boxes the two ONE WAY street signs at the front-gate
camera and the OCR reads them as "ONEWAY", which produced a never-ending
track and a log line five times a second. Two fixes: the design's
per-camera zones (`alpr.exclude_zones`, `alpr.include_zone`, polygons in
frame fractions so one config fits both streams; a plate counts only if
its box centre passes them), and a log mute: a read with the same text in
the same place for three consecutive analysed frames drops to DEBUG until
it moves. The example config carries exclusion polygons for both signs.

## 2026-11-04 Thumbnails only while a vehicle is in frame (design changed)

The design wrote a thumbnail every 10 s as a live-ish view. The owner only
wants thumbnails of vehicles, so `agent.thumbnails` now defaults to
`on_vehicle`: a thumbnail is written, at most every `thumbnail_interval_s`,
while plate recognition has a confirmed track in frame (within the last
2 s). Until the phase 2 vehicle detector exists, "vehicle" means "plate
track", so a car without a readable plate produces no thumbnail. `always`
restores the design's behaviour and `off` disables thumbnails. The design
doc's edge-agent section records the change.

## 2026-11-04 Vehicle and person detection lands early, with RF-DETR nano

Thumbnails should trigger on people as well as vehicles, which needs the
phase 2 detector now. `rf-detr-nano-384-coco` from open-image-models
(Apache 2.0, already a dependency) runs on the sub stream one frame in
five at 33 ms per frame on CPU. Only the COCO labels car, truck, bus,
motorcycle (category `vehicle`) and person (category `person`) are kept;
bicycles and everything else are ignored. The worker keeps the last time
each category was seen and logs one line on arrival and one on departure
rather than one per frame. Zones moved to the camera level (`zones`) so
the same polygons gate detection and plate reads; the ALPR-level zone
fields still work and are merged. `thumbnails: on_detection` replaces
`on_vehicle`, with `thumbnail_triggers` choosing the categories.

Faces are deliberately not a trigger yet. The brief's hard constraint
keeps face analytics off per camera until enabled, and face detection
(InsightFace SCRFD) arrives with phase 4 behind `analytics.face`; a person
in frame already triggers the thumbnail, face visible or not.

## 2026-11-04 Local SQLite index, hot lists and alerts on the edge

The owner wants camera name and location on every event, plate search,
per-plate and per-camera history, hot lists and alerts now, before the
cloud exists. The edge therefore keeps a SQLite file (stdlib, no new
dependency) with the design's `camera`, `event` and `plate_read` tables
plus `hotlist_hit`. The per-event files and `events.jsonl` remain the
archive and `edge reindex` rebuilds the index from them, so the database
can be thrown away. `edge purge` enforces `retention_days` per camera by
deleting rows and files; there is no archive tier, as the design requires.

Hot lists are a separate YAML file reloaded on change so plates can be
added without a restart. Matching is on the normalized form with an
optional one-character tolerance. Alerts go out from a background queue
with three attempts each so the recognition thread never waits on the
network. Slack and generic webhooks POST JSON; email uses the standard
library's SMTP client with STARTTLS. URLs and SMTP passwords are named by
environment variable; the config loader rejects a literal `url` or
`webhook_url` key. These outbound calls are user-configured
notifications, not telemetry.

## 2026-11-05 Ignore list beside the hot lists

Some reads should never become events: a street sign the OCR reads as a
plate, or the household's own cars, which the design's data-minimization
rules say the pipeline should not record. `hotlist.yaml` therefore has an
`ignore:` list next to `lists:`, matched on the normalized form with the
same `max_distance`, reloaded on change. An ignored read is dropped
before tracking, so it produces no event, no thumbnail trigger, no
database row and no alert; it is counted in
`lechuza_alpr_ignored_reads_total` and logged at DEBUG.

## 2026-11-05 Plate format rules

Researched 2026-11-05: Louisiana's current standard series is ``123 ABC``
(six characters, January 2025); personalized Louisiana plates run to seven.
Across the US, 23 states issue six-character and 15 seven-character
standard plates, AAMVA recommends a seven-character maximum, and a few
states allow eight on personalized plates. Every standard plate mixes
letters and digits; only vanity plates can be all letters. Sources:
Wikipedia "Vehicle registration plates of Louisiana", Louisiana DPS
personalized plate rules, privateauto.com character-count survey.

The default rules in `vision/plates.py` are therefore 4 to 8 characters,
at least one digit, and not a single repeated character; all four are
configurable under `alpr.plate_rules`. A non-conforming read is dropped
before tracking, counted in `lechuza_alpr_rejected_reads_total`, and
logged at WARNING once per distinct text per minute (DEBUG in between)
so a sign in frame does not flood the log. `require_digit` rejects
all-letter vanity plates; the owner can turn it off per camera.

## 2026-11-05 Parked cars are reported once on arrival and once on departure

A parked car produced an event every time detection flickered and a new
track formed (34 events of one plate in an evening), and kept the vehicle
detector saying "present", so thumbnails never stopped. Two mechanisms
now apply. For plates, each finished track is classified by displacement
(`alpr.parking.min_move`, a fraction of frame width): a moving track is
``passing``, or ``departing`` if it starts where a known parked car sits;
a stationary track is ``parked`` the first time and suppressed while the
same plate (allowing OCR wobble) stays within `radius` of the spot. The
motion is recorded on the event. For detections, a box that has stayed in
place for `detection.parked_after_s` no longer counts as present, so a
parked car does not drive thumbnails or "vehicle detected" lines. Both
registries live in memory on the edge and reset on restart.

## 2026-11-12 A still plate where a parked car sits is that car, whatever it reads

The parked car at the front gate was still reported again and again: 34
``parked`` events in a day, nearly all one car. Its plate reads
differently from track to track (300KKR came back as C0DK11, 669KKK,
G60KK, 400KKK; the characters are changed here), by more than the OCR-wobble allowance, and a different
plate in the same spot was taken for a new car that replaced the old
entry. Each misread was therefore reported and set up the next one. Now a
stationary track whose plate centre is within `alpr.parking.min_move` of
a parked car's is that car regardless of the text, and is suppressed. A
dissimilar plate further away than that is a second parked car and no
longer removes the first, so two cars parked side by side cannot evict
each other in turn. The cost: a car that takes a vacated spot is not
reported as ``parked`` until the old entry expires (`memory_s`). It is
still reported as ``passing`` when it drives in.

## 2026-11-12 Parked cars are kept in SQLite on the edge and forgotten after 8 hours

The parked-car registry lived in memory, so every edge restart reported
each parked car once more. Each camera's parked cars are now saved to
`<data_dir>/alpr/<camera_id>/parked.db` (SQLite, standard library)
whenever a track ends, and read back at start. It sits on the edge rather
than in Postgres because the edge must suppress a parked car while the
API is unreachable, and the decision is made on the edge before an event
exists. It is under `alpr/` so `purge-lechuza.sh` clears it with the
events. A failed read or write is logged and the registry carries on in
memory. `alpr.parking.memory_s` now defaults to 8 hours, down from a day
(the owner's direction): a car not seen for that long is forgotten, and
is reported again if it is still there.

## 2026-11-12 Pages show local time; stats count local days and leave out parked cars

A review of the public pages as a visitor sees them found numbers and
labels that did not hold up.

- **One clock.** The camera stamps each frame with its own wall clock and
  the cards printed UTC beside it, so one sighting showed two times hours
  apart. Every time a page shows now goes through `api/localtime.py`
  (the `local` template filter) and carries the zone's short name. The zone
  is `LECHUZA_TIMEZONE`, default `America/Chicago`, the same single-site
  assumption `HIDDEN_LOCATION` makes. It is `Settings.timezone`, and the
  default is written once, in `api/localtime.py`. The stats queries and
  the template filter both need the zone and neither is handed the
  settings, so `create_app` passes it to `localtime.configure` at startup
  and they read it from that module. An unknown zone, or an image with no
  timezone database, falls back to UTC with one warning at startup
  (importing the module loads no zone, so it does not warn a first time); a
  wrong clock that says so is better than an API that does not start.
  Storage stays UTC.
- **Local days.** The stats counted UTC days, which turn over at 18:00 or
  19:00 in New Orleans. A car that left at 17:40 and came back at 18:20
  counted as "seen on 2 days", which is the number the page uses to argue
  that repeat sightings reveal a routine. Days, the hour-of-day chart and
  the range itself are now in the display zone.
- **Sightings per day.** The tile divided by the length of the range, so
  on 2026-11-12 the 30-day page showed 41.0 a day (1230 sightings over 30)
  while its charts had data for about a week. It now divides by the days
  of the range from the oldest sighting on file to its end, and the lead
  sentence says how many days that is when the range is not full. A
  range with any sighting on file from before it is a full one, so a
  range that opens on a quiet day still is. That is asked as "is there
  one", which stops at the first, and the oldest is then looked for only
  inside the range; the oldest of everything on file was a scan of every
  sighting kept, on each load of the stats and about pages. Reads of parked
  cars count toward it, since the camera was recording that day; hidden
  plates and faces do not, so the page does not give away their dates.
- **Parked cars.** Before the edge fix above, one parked car produced a new
  event for each way its plate was misread, each a "different license
  plate" in the stats. The stats now leave out every read the edge marked
  `parked` and say how many that was. This also drops parked cars that
  were read correctly, so the plate counts are a floor, as the face counts
  already were. Counting parked reads above an OCR confidence was the
  alternative; there was no labeled data to pick the cut-off from. The
  timelines, search and plate pages still show parked reads.
- **Card text.** Face cards printed the plate models' line as
  `None + None · det ≥ None, ocr ≥ None`; they now name the face detector,
  the recognizer once the worker has run, and the face limits, and nothing
  unrecorded is printed. A plate page's tab title used the folded form
  (`8738AC`) while its heading used the read (`873BAC`); both use the read,
  and "normalized" became "filed as", shown only when a character was
  folded, with a line on why O/0, I/1 and B/8 are. A read that only lost
  a dash or a space does not get it.
- **Previews.** Pages had no description, so a shared link previewed blank.
  `base.html` now carries a description and Open Graph tags. No image is
  set: a preview picture would be a stranger's face or plate.

## 2026-11-05 Postgres behind the API replaces the edge SQLite index

The owner wants the backend datastore to be Postgres and to work on AWS.
The design never lets the edge reach the database (RDS is private, the
edge posts to the API), so this brought phase 3 forward: FastAPI with
SQLAlchemy 2 and Alembic on pgvector/pg16, S3 via presigned URLs
(LocalStack locally, the same code on AWS with `AWS_ENDPOINT_URL` unset),
per-agent API keys stored as SHA-256 and sent as `X-Agent-Key`, and the
pages moved from the edge into the API. The edge keeps its per-event
files, spools unsent events on disk and retries with backoff, and
`edge backfill` sends older events. The SQLite index, `edge review` and
`edge reindex` are gone.

Choices along the way: three S3 objects per event under
`crops/{camera}/{yyyy}/{mm}/{dd}/{event}/` rather than one; `event` is a
plain table with the design's indexes, monthly partitioning deferred
until volume warrants it; the motion class rides in `model_versions`
until a column is added; local pages have no login (the ALB's Cognito
action covers AWS, the design's local admin account is still to do); the
landing page is a navigation page and the per-frame reads sit in a
collapsible element with a hover summary, both at the owner's direction.

## 2026-11-05 Camera registry in the API, with enable and disable

The design's F1 has cameras registered in the UI and the agent pulling
its camera list from the API. `/cameras/new` onboards a camera (id,
name, location, adapter, host and ports, the credential variable prefix
or URL variable names, agent, analytics flags, retention) and `/cameras`
lists them with Enable and Disable. The edge polls
`GET /v1/agent/cameras` after each heartbeat: a camera onboarded in the
UI starts on its agent, a disabled camera's streams stop, a re-enabled
one starts again. Cameras from an edge config file are registered by
the heartbeat as `source=edge` and keep their local settings but obey
the registry's enabled flag; cameras onboarded in the UI are
`source=ui` and the heartbeat never overwrites them. Zones and
per-camera thresholds for UI cameras come from the edge defaults until
an edit page exists. The form rejects anything that looks like a URL or
password, keeping to the rule that the camera row stores references.

## 2026-11-05 Plate rules from the plate page: hide, hot-list, mark as error

Each plate page offers three decisions, stored in `plate_rule` and
exported to the edge through `GET /v1/agent/plates`, which the agent
polls after every heartbeat and merges with its local hotlist.yaml.
Hide (`ignore`) removes the plate from the timeline, search, camera and
landing pages and makes the edge drop future reads, which is how the
owner keeps their own cars out of the record. Add to a hot list
(`hotlist`, named) makes the edge alert on future sightings. Mark as an
error (`error`) labels every current sighting ``wrong`` with the true
plate if given, hides the bad read from listings, and has the edge drop
it as well. Every rule has an undo on the plate page and on `/plates`.
Hidden plates remain reachable by URL so a decision can be reviewed.

## 2026-11-05 Camera pages and navigation

A camera's page is its timeline by default, with a sub-navigation to the
plates it has seen and to its configuration. The configuration page
carries enable/disable for every camera and an edit form for cameras
onboarded in the UI; cameras from an edge config file show their
settings read-only with a pointer to the file. The navbar's "cameras"
entry is a link to the list and a hover dropdown of every camera; the
per-camera navbar links are gone because they do not scale.

## 2026-11-05 Faces: detection on the edge, recognition in a worker, grouping behind a switch

The owner asked for face detection, identification, grouping of repeat
faces under an identity, a timeline per identity, and editable profiles.
Detection runs on the edge inside the person boxes the RF-DETR detector
already finds, cut from the main stream for resolution, with InsightFace's
SCRFD; one event per face track with the best crop (largest and sharpest),
no embedding computed on the edge. The API stores a pending `face_match`
and dispatches a `face.match` job over SQS; the face worker embeds the crop
with ArcFace (buffalo_l), finds the nearest identity by cosine distance in
pgvector (HNSW index), and records a match at or above `FACE_THRESHOLD`
(0.45 to start, per the design). Gender, age and landmark models in the
pack are never loaded.

Grouping unknown faces means persisting embeddings of unenrolled people,
which the brief lists as a constraint not to relax and the design's
non-goals exclude. It is therefore a per-camera switch,
`face_cluster_unknowns`, off by default and set only in the UI. When on,
an unmatched face becomes an "auto" identity with a retention
(`UNKNOWN_RETENTION_DAYS`, 7); every sighting extends it, and the worker
drops expired auto identities, unlinking their matches. Naming an auto
identity removes its expiry. When off, unknown faces produce an event
with a crop and the embedding is discarded, as before. Enrolled
identities come from uploaded photos (stored under `enroll/` in S3 and
embedded by the worker) and never expire. Identities can be renamed,
annotated, merged, deleted (embeddings go, past matches become unlinked,
per F7), and a sighting can be reassigned by hand.

## 2026-11-05 Face recognition on by default (design changed)

The brief and the design had face analytics off per camera until
enabled. The owner directed that face recognition default to on, so
`analytics.face` now defaults to true in the edge config, the onboarding
form and the heartbeat. ALPR stays opt-in, and grouping of unknown faces
(`face_cluster_unknowns`) stays off by default with its own retention.
The design doc's data-minimization section records the change and date.

## 2026-11-05 Face jobs tolerate arriving before the event commits

The API dispatches the SQS job after flushing the event but the request's
transaction commits after the response is built, so the worker could read
the job before the row existed and the sighting stayed pending. Jobs are
now sent with a short delivery delay and the worker treats a missing row
as "retry later" (the message stays on the queue) instead of a failure.

## 2026-11-05 Secrets through Secrets Manager, delivered as environment variables

Every component already named its secrets by environment variable, so the
AWS path is a loader (`common/secrets.py`) that reads one JSON secret per
component (`LECHUZA_SECRETS_ID`) and exports its keys before anything
else runs. The API and worker call it from `Settings.from_env()`, the
edge from `edge run` and `edge backfill`. A named secret that cannot be
read stops the component rather than letting it start half-configured.
Compose creates the same secrets in LocalStack from `.env`, so the
production path is exercised locally. docs/DEPLOY.md records the
topology: the edge posts outbound over HTTPS and never reaches the
database, which stays private in AWS.

## 2026-11-06 S3 served by versitygw locally, not LocalStack

Crop images broke in the UI after a restart: LocalStack's free edition
keeps S3 objects in memory (persistence is a paid feature), so recreating
its container emptied the bucket while Postgres, on a volume, still
pointed at the old keys. Compose now runs versitygw, which stores each
bucket as a directory on the `s3data` volume, and the API and worker take
`S3_ENDPOINT_URL` for S3 separately from `AWS_ENDPOINT_URL`, which still
points SQS and Secrets Manager at LocalStack. MinIO was the first choice
but its images are no longer published. AWS is unchanged: both endpoints
are unset there.

## 2026-11-10 Content-Security-Policy, event keys, redirects

The API now sends `Content-Security-Policy` on every response: scripts
from the site only, images from the site and the bucket's presigned-URL
origin (worked out at startup by presigning a probe key), no framing, and
forms posting only back to the site; plus `X-Frame-Options: DENY` for old
browsers. Setting it in the API rather than Caddy lets the image origin
follow the S3 endpoint and lets tests check it. To allow scripts from the
site only, the inline handlers became `data-confirm`, `data-min-picks` and
`data-enter-clicks` attributes wired up by `api/static/lechuza.js`, and the
live timeline moved to `api/static/timeline.js`; `/static` needs no
sign-in. Inline styles stay allowed, since the templates use them
throughout. An event's S3 keys must now be exactly the ones `/uploads`
issued for its camera, start time and id (422 otherwise), so an agent
cannot point an event at another object that deleting the event would
remove. Every `back` redirect goes through `users.safe_next`, which also
refuses `/\host`.

## 2026-11-10 Pages stay public; hidden things are closed to visitors

Before opening the site to the internet, a review found that visitors who
were not signed in could read every face, name, phone number, email,
note, plate history and frame, and could search them by name or plate;
hidden people and pictures still opened by direct link and on tag pages.
A first version required a sign-in for every page. The owner refused
that: the public views stay visible without signing in, as decided on
2026-11-06. What changed instead is that hiding now holds everywhere for
visitors: `/event/{id}`, `/img/...` and `/identity/{id}` return 404 for a
hidden sighting or person, `/tag/{name}` leaves hidden people, plates and
pictures out, and a hidden plate's page shows no sightings or tags.
Signed-in accounts see hidden things as before. Whether contact details
on an identity should need a sign-in is still the owner's call. Failed
sign-ins are counted in memory (`api/throttle.py`), 10 per username and
30 per address in a sliding 15 minutes, and refused before the password is
checked; the API runs as one process, and a restart forgetting the counts
is acceptable. The username limit lets anyone lock an account for 15
minutes, the price of stopping a guesser spread over many addresses. The
confirm prompts that embedded names or plate text in inline JavaScript now
use `tojson`, and the agent API drops characters from a plate read that
a plate cannot carry.

## 2026-11-06 Accounts: anyone views, admins change

The owner asked for three roles: admin, signed-in user, and visitors who
are not signed in, with only admins allowed to write and anyone allowed to
view. The UI router carries one dependency that lets GET through and
requires an admin for every other method, so a new form cannot ship
without the check; a test walks every non-GET route in the OpenAPI schema
and posts to it anonymously and as a `user`. Account management sits on
its own admin-only router. Passwords are Argon2id (argon2-cffi was already
a dependency); sessions are random tokens in an HttpOnly, SameSite=Lax
cookie with only their SHA-256 stored, so a database copy cannot be
replayed. Writes whose Origin header names another site are refused. The
first admin is created from `LECHUZA_ADMIN_PASSWORD` when missing and never
overwritten, so a password changed in the UI survives restarts. The
`user` role is view-only until the owner decides what it may do. Viewing
without an account includes faces and identity contact details; in AWS
the ALB's Cognito login still sits in front of the whole UI.

## 2026-11-06 Google Nest cameras through the SDM API, onboarded in the UI

The owner asked for Nest cameras to be onboardable in the UI, with the
Google credentials saved to Secrets Manager rather than added to any
`.env`. Cameras managed in the Google Home app expose no RTSP and nothing
on the LAN; the only supported path is WebRTC negotiated through Google's
Smart Device Management API.

Code: the working parts of https://github.com/mwollenweber/nest-rtc are
ported rather than added as a git dependency, so lint, typing and tests
cover them. The standard-library pieces (OAuth through Partner
Connections, the quota-aware SDM client, the SDP repairs Nest answers
need) are in `common/nest/`, because both the API image and the edge use
them. The WebRTC session and keepalive are in `edge/nest/`. A
`NestCapture` runs the session on a private event loop and offers the
same `isOpened/read/release` interface as an OpenCV capture, so the
existing `StreamReader` reconnect loop, stall detection and metrics apply
unchanged. Adapters that open their own sessions implement
`CaptureSource.open_capture`. Nest has one stream, so the runner opens one
reader and serves both profiles from it, which also saves a second
session against Google's per-device command quota.

Credentials: an admin enters the Device Access project ID, OAuth client
ID and client secret at `/cameras/nest`. The API writes them to the
`lechuza/nest` secret, then exchanges the code from Google's consent
redirect (pasted back on the same page) for a refresh token stored in that
secret. Nothing Nest-related is in the database except each camera's
device ID, which is not a secret. Only the API reads the secret. An edge
asked `POST /v1/agent/nest/token` for an access token that expired within
the hour; since 2026-11-10 it gets no token at all (see that entry). The consent step
uses a pasted redirect rather than a callback route so it works behind
any hostname, including `https://www.google.com` as the registered
redirect.

Video for Nest cameras comes from Google rather than the LAN, a departure
from "raw video never leaves the LAN". Only events leave the edge, as
before.

Verified 2026-11-06 against the owner's Backyard camera (1920x1080): the
account was saved through the UI, and the API listed three shared cameras
from Google. Backyard was onboarded through the form, and an edge holding
no Nest variables streamed it for 90 s on one session. It decoded 352
frames, with car and person detections. Google's consent step was not
repeated in that test; the refresh token came from the existing nest-rtc
authorization. The first session in an earlier run timed out before ICE
finished, so a session's first frame now gets 45 s. The frame rate
averaged about 4 fps against about 10 fps in nest-rtc's recording. The
log shows retransmissions (RTX payload type 102) dropped by aiortc, the
likely cause; see docs/STATUS.md.

## 2026-11-06 Cheap AWS shape: one host and RDS, no ALB or Fargate

The owner asked to move the database and the web front end to AWS and keep
it cheap. The design's Fargate, ALB and Cognito plan came to about $100 a
month; the ALB and two always-on Fargate tasks were most of it, and
Cognito is no longer needed for logins now that the app has its own
accounts. The owner chose one t4g.small host running Caddy, the API and
the face worker under Docker Compose, with RDS db.t4g.micro (pgvector,
private, 7-day backups) kept for the database: about $33 a month. Real
S3, SQS and Secrets Manager replace versitygw and LocalStack through the
same code paths. The host has its own public IP, so there is no NAT
gateway; deploys and shell access go through Session Manager, so there is
no SSH. Images are built for arm64 on the Mac and pulled from ECR.

Because visitors who are not signed in can see faces and contact details,
443 is open only to the home IP for now, and the crops bucket refuses
object access from anywhere but the home IP and the VPC. The owner
intends to open the UI publicly later; that waits on the accounts
questions in `docs/STATUS.md`. DNS (`lechuza.perdidoinstitute.com`, in
Cloudflare) comes later; until then Caddy serves the Elastic IP with its
own CA and the edge trusts that root through `SSL_CERT_FILE`. Crops use
SSE-S3 instead of SSE-KMS to avoid KMS charges, and there is no S3 expiry
on crops because retention is per camera and done by the nightly job (a
systemd timer on the host). `docs/DEPLOY.md` has the runbook.

## 2026-11-07 ONNX Runtime threads capped per model

Moving the edge into a container on the Mac (Colima VM) and analysing
every second frame instead of every fifth exposed CPU oversubscription:
each camera runs three ONNX Runtime sessions (objects, plates, faces) and
each started one spinning thread per core. On 12 cores the edge used 1195%
CPU and object detection took 254 ms, against 72 ms on 2 cores. Each
session now gets `onnx_threads` intra-op threads (default 2, per model in
the edge config) with spinning off (`vision/onnx.py`). Measured on the
front gate with every second frame: about 270% CPU, 5.9 frames a second of
object detection and 6.3 of plates and faces. The front gate's stream is
12.5 fps, not the 25 the example config assumed, so `every_nth_frame: 5`
had meant 2.5 frames a second of analysis all along.

## 2026-11-09 Hot lists and hidden lists need a sign-in

The owner asked that visitors who are not signed in no longer see hot lists
or the lists of hidden things. Any signed-in account (`admin` or `user`)
still sees them. `users.require_user` sends a visitor to the login page and
back: `/hits`, `/plates`, and `show=hidden` on the timeline and camera
pages. Pages that stay public drop the same information for visitors: the
nav links and landing tiles, the landing page's latest hits, the hidden
tab, the hidden / error / hot list badges on plate and sighting pages, the
hidden badge on identity pages, and hidden people on `/identities`. The
direct page of a hidden plate, person or sighting, and tag pages, still
open for anyone with the link; whether those should also need a sign-in
is left to the owner.

## 2026-11-09 Faces: padded crops, a quality floor, and a periodic merge

The owner saw the same people listed as several unknown faces and asked
for a periodic job that merges unknown and unmatched faces that are highly
similar. The production list on that day had 101 auto identities (77 with
one sighting) and 60 unclaimed faces, every one of them `no_face`. The
crops were replayed through the worker's models on the Mac:

- The edge uploads the face cut tight to its box, and InsightFace runs
  its detector before embedding. The detector misses a face that fills the
  picture, so the worker recorded `no_face` and the sighting could only be
  grouped by hand. With a black border of the crop's longer side (then
  half of it), 44 of 59 such crops embed. `FaceEmbedder` now retries with
  those borders when the crop as given yields nothing. A crop that already
  works is embedded as before, so stored exemplars stay comparable.
- ArcFace gives short vectors (before normalising) to faces it can make
  little of. The two shortest in the sample (12.4 and 14.9; the median is
  21) scored 0.63 against each other and 0.4 to 0.54 against several
  different people. Faces below `FACE_MIN_QUALITY` (16) are recorded as
  `low_quality` and neither matched nor kept, like `no_face`. That cut-off
  rests on about 140 crops from one camera; it is a setting for that
  reason, and 0 turns it off.
- Every `FACE_MERGE_INTERVAL_S` (600) the worker runs
  `FaceJobs.consolidate`. It matches again the recent `no_face` sightings
  (once per worker process, within `UNKNOWN_RETENTION_DAYS`), which is
  what brings the backlog through the padded embedder, and then merges
  identities whose mean embeddings reach `FACE_MERGE_THRESHOLD` (0.5),
  closest pair first. At least one of a pair must be an unnamed auto
  identity, and the named or enrolled one survives; two people an
  operator named are never merged automatically.

What this does not do. Sightings marked `unknown` (grouping off for the
camera), `unlinked` (identity deleted) or `expired` are not revisited:
their embeddings were discarded on purpose and an operator's delete or
detach would be undone. In the sample, pairs of the same person seen in
profile score 0.35 to 0.45, and so do pairs of different people, so no
threshold separates them; the merge is set above that band and leaves
those to the operator. Replaying the sample: of the 59 `no_face`
sightings, 10 join an existing or recovered identity, 32 become unknown
identities of their own, 2 are `low_quality` and 15 still show no face.

`merge_identities` deleted the folded identity's exemplars (the delete
cascaded to the loaded collection after a bulk update), so merging by
hand on the identities page lost them too. They now move with the
sightings.

## 2026-11-10 Faces: a quality filter ahead of matching, set by an admin

The owner found the timeline full of faces that could never be identified:
blurred, too small to make out, or obstructed. They asked for a filter
that is not overly ambitious, that an admin can configure, and whose
exclusions can be reviewed. The 73 face crops the front gate's edge has on
disk were measured and looked at before choosing anything.

- The worker now measures each crop before embedding it
  (`vision/facequality.py`): the shorter side of the picture, and the
  variance of the Laplacian over the middle 60% of it (the face; the rest
  is the padding the edge adds) scaled to 64 pixels. Measured over the
  whole crop the score did not separate: foliage and paving behind a
  smeared face count as detail. Over the middle, the seven smeared or
  turned-away faces in the sample score 45 to 123 and every other face 206
  or more. The limit is 140.
- Obstruction is not measured from the pixels. The two signals the
  embedder already gives are used: it finds no face (hands, hair, the back
  of a head), or the embedding is short (the 2026-11-09 floor of 16). Edge
  detector confidence was looked at and dropped: clear faces behind
  sunglasses score as low as 0.53.
- The limits are one row (`face_filter`), edited at `/faces/excluded` by
  an admin and read by the worker for every job: smallest picture (64 px,
  below anything the edge sends at its default `min_size` of 40, so it only
  bites on other cameras), least sharpness (140), least embedding length
  (16), whether to exclude pictures with no face (yes), and a switch for
  the whole filter. 0 turns a limit off. `FACE_MIN_QUALITY` is gone; its
  value lives in the row.
- A face that fails carries a `quality_reason` on its `face_match`
  (`small`, `blurry`, `unclear`, `no_face`) with what was measured. Such a
  face is not on the timelines, the landing page, the identities page or
  the stats, is never compared with the gallery, and makes no identity.
  `/faces/excluded` lists them with the measurement that failed beside the
  limit, so a limit can be judged against what it catches. "Show on
  timeline" puts one back as an unknown face for good; it is not matched,
  since a match from such a picture is what the filter exists to prevent.
  Attaching an excluded face to a person by hand also brings it back.
- Saving the limits applies them at once to faces attached to nobody, from
  the stored measurements: those that now fail leave the timeline, those
  that now pass return, and those the worker had refused before matching
  go back to it. Faces attached to an identity are never revisited.
- Faces seen before the filter have no measurements. The migration marks
  the existing `low_quality` and `no_face` ones excluded. The rest of the
  unattached ones (`unknown`, `unlinked`, `expired`) are measured by the
  worker's periodic pass, 200 crops at a time, size and sharpness only
  since their embeddings were discarded.

Replaying the 73 crops through the worker with the default limits: 56 stay
on the timeline and 17 are excluded (7 blurred, 5 unclear, 5 with no
face). The limits rest on one camera in daylight and a few infrared
pictures; that is why they are settings and why the exclusions can be
reviewed.

## 2026-11-10 No Google token leaves the API; agent API by address; same-origin writes

Ahead of opening the UI to the public, a review flagged three things.

- **Nest token.** `POST /v1/agent/nest/token` gave any holder of an agent
  key an hour-long SDM access token, and the agent API was open to every
  address. That token is not limited to cameras: the SDM scope commands
  every device the account shares. The endpoint is gone. The API now makes
  the SDM calls itself (`GET /v1/agent/nest/{camera_id}/device`, `POST
  .../webrtc/generate|extend|stop`) and returns only the SDP answer, the
  media session ID and expiry. It serves a camera only if an admin
  onboarded it in the UI (`source = 'ui'` with a `device_id`), and only to
  the agent it is assigned to, or any agent while it is unassigned. The
  device ID comes from the registry, so an agent key cannot name another
  device on the account; a Nest camera listed only in an edge config file
  is refused. Video still flows from Google to the edge directly. The API's
  SDM client does not retry throttled commands (the edge's request would
  time out first); it answers 429 and the edge retries on its own schedule.
  Each call is logged with the agent, camera and client address.
- **Agent API by address.** Caddy answers `/v1/agent/*` only for
  `agent_cidrs` (Terraform; defaults to `allowed_cidrs`), so a leaked key
  is useless from elsewhere. Every edge site's public IP must be listed.
  mTLS would survive an IP change better but needs a client certificate on
  every edge; it can come later.
- **Origin checks.** Only admin routes checked the `Origin` header, and a
  request without one passed. Every non-GET request outside the agent API
  now needs `Origin` (or, without it, `Referer`) naming this host, sign-in,
  sign-out and the password change included (`api/csrf.py`). SameSite=Lax
  does not cover a form on a sibling subdomain such as the WordPress site.
- **Cost of public images.** Each image request signed a new URL, so
  browsers could never cache an image. `Storage.image_url` reuses a URL for
  half its life, asks S3 to return `Cache-Control: private`, and the
  redirect itself is cacheable. `/search` and full-size frames now have
  tighter per-address buckets than pages, and full frames one bucket shared
  by every address, which bounds S3 egress. Smaller public frames were
  considered and left for later; they need an image library in the API
  image or a new event file from the edge.

Rolling out needs the API first, then the edges: an edge from before this
change asks for a token the API no longer gives, so its Nest cameras stop
until it is updated. Dahua cameras are unaffected.

## 2026-11-12 Opening to the public: visitors only read, and never touch the bucket

A second review, of the site as a visitor would reach it, found three
things to settle before `allowed_cidrs` is widened.

- **Visitors only read.** Opening the UI used to mean widening
  `allowed_cidrs`, which would have put sign-in and all 32 write routes on
  the internet. The checks on those routes held, but ten wrong passwords
  lock an account for fifteen minutes, so anyone could keep the admin out
  for as long as they liked, and FastAPI reads a form body before the
  admin check runs (24 MB went to `/label` unauthenticated before the
  redirect). `allowed_cidrs` now means full use and stays the home IP. A
  new `public_cidrs` (empty by default) may view: Caddy answers those
  addresses GET and HEAD only and never `/login`, `/account` or `/users`.
  The rule is in the Caddyfile and not in the API because the API cannot
  refuse a body it has not been asked to read yet, and a refusal there
  still costs a lane slot. A session counts only at home: Caddy drops the
  cookies of every request from outside `allowed_cidrs` and marks it
  `X-Lechuza-View-Only`, whatever the client sent, and the API treats a
  marked request as a visitor's. An account that opened the site elsewhere
  was otherwise shown sign-out and every admin form, all of which Caddy
  refused, so it could not even end its session there. Marked requests are
  offered no sign-in link and are not redirected to `/login`, which Caddy
  would answer with a bare 403; a page that needs an account answers 403
  itself.
  `infra/aws/host/test-caddy.sh` runs the real Caddyfile and checks each
  case, in CI.
- **Visitors' images come from the API.** The per-address and shared
  limits on full frames counted redirects to presigned URLs. S3 serves a
  presigned URL as often as it is asked until it expires, to anyone it is
  passed to, so those limits did not bound transfer, and transfer out of
  S3 is billed. A shorter expiry narrows that and does not close it.
  Visitors are now sent the bytes by the API (`api/images.py`), which
  reads the bucket through the VPC endpoint and stops for the rest of the
  UTC day after `PUBLIC_IMAGE_GB_PER_DAY` (20, about $1.80 a day at list
  price; the Terraform variable `public_image_gb_per_day`, which
  `deploy.sh` writes to the host). One address is sent at most a twentieth
  of that, so a single reader cannot spend everyone's day; many addresses
  together still can. Images carry S3's ETag: after the 15 minutes a
  browser may keep one, it asks again, the API asks S3 the same, and an
  unchanged image costs a 304 and none of the allowance, and is answered
  even after the allowance is spent, so pictures a browser already holds
  do not break. An image is counted by the size S3 reports, in one step
  with the check and before its bytes are read, so reads in flight
  together cannot all pass on the same last bytes; at most the one image
  that crosses a limit runs over it. Away from home, or without a session
  cookie, a request for an image is refused as soon as the allowance is
  spent, before it takes a lane slot or a database connection, unless it
  asks about a copy it holds. `restrict_bucket_to_allowed_cidrs` stays on,
  so the bucket answers only home and the VPC, and no visitor's page
  carries the bucket's name, a key or a signature. Accounts at home keep
  the presigned redirect. The cost is that visitors' images use the host's
  CPU and connection. The S3 read happens after the request has given back
  its page-lane slot and database connection, in a lane of its own (8 at
  once, 100 waiting), so a slow bucket delays images and not pages. One
  address may have 60 reads in that lane, a wait for a slot ends after
  15 s, and `fetch` tries once and gives up after 2 s to connect and 8 s
  to read. CloudFront with a WAF rule
  would take that load off the host and is still the better answer to a
  flood from many addresses (docs/DEPLOY.md); it needs Terraform changes
  and a monthly cost, so it was not done here. Smaller frames for visitors
  would stretch the allowance; that still needs an image library in the
  API image or a new file from the edge.
- **Camera pages.** A visitor could read a UI-onboarded camera's LAN
  address, ports, credentials variable prefix and Nest device ID from its
  configuration form, shown disabled, and the agents' names. A visitor now
  gets the same summary for every camera (adapter, hidden location,
  analytics, retention), `/cameras` drops the address and the agent
  column, and the routes hand a visitor's page no form values or agents.

## 2026-11-14 The edge exits when it stops working, and Docker restarts it

On 2026-11-14 the site's edge ran for seven hours without decoding a frame.
A burst of wedged readers ended with a reader stuck inside the open call
(a camera that accepted the connection and never answered); the
supervisor only treated a *connected* reader as wedged, so it never
replaced it, and the once-a-minute `camera health` probe, which asks the
camera's management channel and not the video, kept logging `"ok": true`.
`docker compose restart edge` fixed it at once.

- **A reader stuck opening counts as wedged** after `stale_after_s`
  (30 s), like one stuck reading; a Nest reader gets `nest_connect_after_s`
  (180 s) to open and to deliver a session's first frame. *Amended
  2026-11-16:* before, Nest readers had the 30 s limit too, and a
  reconnecting reader's silence was measured from the previous session's
  last frame. Both replaced healthy Nest readers mid-reconnect (backyard2,
  12:50 UTC): a Nest open may take 150 s and its first frame 45 s. The
  Nest capture gives up by itself at those limits and the reader
  reconnects, so the 180 s check only catches a capture that hangs past
  them; the config refuses a value of 150 s or less. Gaps between frames
  keep `stale_after_s` on every camera, and so do opening and the first
  frame on cameras other than Nest, whose opens take seconds.
- **A watchdog thread decides when to give up** (`edge/watchdog.py`). Every
  10 s it checks: each kept-open stream's time since its last frame,
  counted across reader replacements (5 min, after a 3 min start-up
  grace; 7.5 min for a Nest stream, the extra being its longer connect
  allowance); readers replaced per camera in 10 min (6); ERROR log records in
  10 min (30), which covers Nest session and WebRTC failures; a camera's
  supervision loop not ticking (2 min); and any of the agent's threads
  (camera runners, detection/ALPR/face workers, uplink, alerts) having
  exited. A worker exits when its model fails to load, so that restarts too.
- **The remedy is to exit, not to repair.** In-process recovery (replacing
  readers) was already there and was what failed. The agent stops, and
  if the stop has not finished in 30 s (a wedged thread can block it) the
  process exits outright; either way the code is 3. `restart: unless-stopped`
  starts it fresh. Events not yet sent are files under `var/edge` and are
  resent on start, so nothing is lost; detection is down for the restart
  (about 15 s of model loading).
- **The HEALTHCHECK is for looking at.** Docker does not restart a
  container for being unhealthy (only Swarm and orchestrators act on it),
  so health status alone could not have fixed this. The watchdog writes
  `var/edge/health.json` on every check; `edge health` reads it and the
  image's HEALTHCHECK runs that, so `docker compose ps` shows the state, and
  a watchdog that has itself hung reads as unhealthy because the file goes
  stale.
- **Cost:** a cause that persists (a camera unplugged, a model file
  missing) restarts the whole edge every few minutes, interrupting the
  other cameras for about 15 s each time. Docker's restart backoff and the
  start-up grace keep that from becoming a tight loop. A clean restart
  every few minutes is better than an agent that looks alive and records
  nothing. The thresholds are in `agent.watchdog`.

## 2026-11-16 Nest cameras get a sharpness limit of their own

The face filter's sharpness limit (140) was set on the Dahua, whose clear
faces score over 200. Faces from the Backyard Nest arrive through WebRTC at
about 4 fps with lost packets not recovered, and score far lower: two
daylight test walks on 2026-11-16 measured 65 and 34, night pictures 8 to
15. Every Nest person sighting was excluded as blurred, so it showed on the
timeline for a second or two and then vanished when the worker judged it.

- `face_filter.nest_min_sharpness` (migration 0016, default 60) replaces
  `min_sharpness` for faces from cameras whose adapter is `nest`. The other
  limits are shared. It is edited beside the general limit at
  `/faces/excluded`, where each row shows the limit that applied to it.
- 60 is the owner's choice: it lets through a fairly clear daylight face
  (65) and keeps out softer ones (34) and night smears.
- Nest faces already excluded as blurred are judged again under the new
  limit by the worker's periodic rescreen; those that now pass are matched.

## 2026-12-04 Police appearance: a zero-shot TinyCLIP head now, a trained head when labels exist

The entry below deferred a learned appearance signal on the assumption of
a 350 MB CLIP, a tokenizer dependency and about 100 ms per crop. Measured
on this machine (Apple M5 Pro, ONNX Runtime CPU, 2 intra-op threads as the
edge runs its sessions), none of the three held: the text tower and
tokenizer stay offline (the prompts are embedded once and the difference
of the two class vectors ships as a 6 KB file), and even OpenAI's ViT-B/32
image tower takes 11 ms. What was compared:

- **Data.** 227 Wikimedia Commons photos of US police vehicles (marked and
  unmarked Explorers, Tahoes, Chargers, Crown Victorias, Impalas; CC or
  public domain), 264 Commons photos of civilian look-alikes (the same
  models unmarked, plus Crown Victoria taxis, Camrys, CR-Vs, F-150s), and
  561 crops of the vehicles RF-DETR found in 165 frames the front-gate
  camera saved (a handful of distinct parked cars, repeated). Every image
  was cut to the detector's vehicle box with 10% padding, as the pipeline
  does. Caveats: the police set includes genuinely unmarked European units
  that look civilian and a few oddities, the civilian set a few lit cars,
  and Commons photos are not this camera's view; the figures rank the
  options, they are not the accuracy to expect on the street.
- **Zero-shot.** Six police prompts ("a photo of a police car", "... a
  police SUV with a light bar on the roof", "... a sheriff's patrol car",
  "... an unmarked police car with a push bar and a spotlight", ...) against
  seven private-vehicle prompts, mean class vectors, CLIP's logit scale of
  100. A richer second prompt set (black SUV, white SUV, state trooper,
  ...) changed nothing or hurt slightly. Centre-cropping the shorter side,
  as the models were trained, equalled or beat letterboxing onto a square.
- **Trained head.** Logistic regression on the image embeddings, 5-fold,
  balanced subsets of 20 to 320 of the Commons crops, held-out AUC.

| Encoder | Licence | Image tower | ms per crop | AUC police vs look-alikes / vs this camera's cars | Recall at 5% look-alike false positives | Trained head AUC, 20 / 320 labels |
|---|---|---|---|---|---|---|
| MobileCLIP-S0 fp32 | Apple ML Research Model terms, research only | 45.5 MB | 19.8 | 0.76 / 0.89 | 0.23 | 0.89 / 0.92 |
| MobileCLIP-S0 uint8 | same | 11.8 MB | 44.8 | 0.49 (quantisation broke it) | | |
| TinyCLIP-ViT-8M-16 fp32 | MIT | 33.3 MB | 7.4 | 0.82 / 0.92 | 0.38 | 0.77 / 0.86 |
| TinyCLIP-ViT-8M-16 uint8 | MIT | 9.0 MB | 9.0 | 0.81 / 0.91 | 0.42 | 0.76 / 0.85 |
| **TinyCLIP-ViT-39M-16 fp32** | MIT | 154.6 MB | 19.9 | 0.89 / 0.93 | 0.59 | 0.89 / 0.93 |
| TinyCLIP-ViT-39M-16 uint8 | MIT | 39.8 MB | 27.8 | 0.89 / 0.93 | 0.60 | 0.89 / 0.92 |
| CLIP ViT-B/32 fp32 | MIT | 351.7 MB | 10.6 | 0.88 / 0.94 | 0.48 | 0.90 / 0.92 |
| CLIP ViT-B/32 uint8 | MIT | 89.1 MB | 14.4 | 0.89 / 0.93 | 0.49 | 0.89 / 0.92 |

What was decided:

- **A trained head is the goal; zero-shot is what can ship today.** On
  every encoder a logistic head on 20 labelled crops of each kind already
  beat that encoder's zero-shot prompts, and 320 labels were better again.
  There are no labelled crops yet (the Police / Not police buttons arrived
  this morning), so the shipped head is zero-shot. Both are the same file:
  a 512-vector, a bias and a scale (``vision/heads/police-<model>.npz``);
  ``scripts/police_head.py prompts`` makes the zero-shot one,
  ``scripts/police_head.py train`` the learned one from two directories of
  crops, and ``police.appearance.head`` points at it. Exporting the labelled
  crops from the API into those directories is the follow-up.
- **TinyCLIP-ViT-39M-16, fp32.** It separates police vehicles from
  civilian Explorers and Tahoes best at a strict operating point (0.59
  recall at 5% false positives against 0.48 for ViT-B/32 and 0.38 for the
  8M model), its embeddings train as good a head as any, it costs 20 ms per
  crop next to the 90 ms the text reader already spends, and it is MIT.
  ViT-B/32 is faster but 352 MB, or 89 MB quantised with the weaker
  operating point; the 8M model is tiny but confuses exactly the look-alike
  SUVs the signal is for. MobileCLIP-S0 was the strongest base for a
  trained head but its weights are licensed for research only and its
  zero-shot scores are the weakest; it is not in the registry.
- **Thresholds.** At the default median of 0.9 over at least two scored
  crops, the zero-shot head flagged 83% of the police photos, 16% of the
  look-alike civilian photos and 1.2% of this camera's own crops. Looks
  alone yield a verdict scored 0.5, below flashing lights (0.7) and any
  read word, with reason ``appearance``, so the timeline and alerts rank it
  last; below the threshold the score is only recorded as evidence.
- **Never downloaded by the agent.** ``edge fetch-models`` downloads the
  combined export (333 MB), checks its SHA-256, keeps the image branch with
  ``onnx.utils.extract_model`` (deterministic, 155 MB, hashed again) and
  writes it under ``models/``; the loader verifies the hash before every
  session. A missing encoder with the signal enabled fails the police
  worker loudly rather than running without it. ``police.appearance`` is
  off by default.

## 2026-12-04 Police vehicles: lettering read by RapidOCR, lights by a colour heuristic

The owner wants marked police vehicles (NOPD, POLICE, SHERIFF, OPSO) and
vehicles that look like police units (American sedans and SUVs running blue
lights) picked out. Two signals, both explainable, on the vehicle boxes the
sub-stream detector already finds:

- **Lettering.** The plate OCR (`cct-xs-v2`) reads fixed-length plate
  crops and cannot find or read words on a door, so a scene text reader
  was added: `rapidocr` 3.10 (Apache 2.0), chosen because it runs PP-OCRv6
  through the ONNX Runtime already in use, bundles its models in the wheel
  (no run-time download, hashes in `docs/MODELS.md`), and installs on
  Python 3.14 (`pyclipper` and `shapely` ship cp314 wheels). The words are
  compared with the configured markings after folding 0/O, 1/I, 5/S, 8/B,
  2/Z and 6/G, whole word or word prefix for words of five letters and
  more; no edit distance, so POLICY is not POLICE. Only lines centred on
  the vehicle box count (the crop's padding is context for the reader, and
  a sign or a parked unit beside the vehicle is not its lettering), and a
  marking decides only once it was read in `min_marking_frames` (2) frames
  of the pass, so one misread or one frame of background is not enough.
- **Lights.** The top 40% of the vehicle box (without the padding the
  reader gets, which is sky or background) is measured for bright,
  saturated blue and red in HSV, on vehicles large enough to read only.
  Each sample is "off" when its blue share is at most `1 - flash_ratio` of
  the pass's peak and "on" when it is above that and at least
  `min_fraction`. A strobe changes between the two again and again, so a
  track counts as "lights" only with `min_swings` (3) changes over at least
  `min_samples` frames. A blue car driving from shade into sun changes
  once, and a crop that grows as the car comes closer or dips once behind
  a pole changes twice; neither is flashing. Steady blue (paint, a roof
  rack, sky in a windscreen) is recorded but is not a verdict on its own.
- **What is not done.** Make and model are not recognised. A learned
  appearance classifier (for example zero-shot CLIP prompted with "a police
  car") would catch unmarked units with no lights running, at the cost of a
  350 MB model, a tokenizer dependency and about 100 ms of CPU per crop on
  an edge that already runs near 400% CPU; it is left for a later decision
  (taken the same day, above: the costs measured far lower). The card shows
  the detector's label (car, truck) as context only.
- **Cost.** Reading runs only on vehicle boxes at least `min_vehicle_px`
  tall on the main stream, one frame in `every_nth_frame`, with the crop
  shrunk to `max_crop_width`; parked vehicles leave the detector's active
  list after `parked_after_s` and stop being read. `analytics.police` was
  off by default (on since 2026-12-07, below). Only a vehicle judged police
  produces an event (`var/edge/police/<camera>/`), with the crop as `vehicle.jpg`; the API
  stores the verdict in `police_match` (migration 0017) and tags the event
  `police` plus each word read, so search and the tag pages find it with no
  new query paths. Admins label a card Correct or Not police (the `wrong`
  verdict), so the "police" timeline view's accuracy figure measures the
  detector.

## 2026-12-04 Police vehicle alerts leave from the edge, at most one per cooldown

A police vehicle event was visible only on the timeline; nothing told the
owner. The alert channels (Slack, webhook, email) and their background
dispatcher live on the edge, where hot list hits use them, and the API has
no alert path, so the police alert leaves from the edge too, from the
worker that writes the event, rather than from the API when it stores it.
That keeps one `alerts:` block and one set of credentials, and works when
the edge runs disconnected (the alert then carries the event id, no link).
The cost is that the link in an alert points at an event the uplink may
not have sent yet; it is live within seconds.

- `police.alert` is per camera and off by default: an owner who turned the
  detector on to see what it finds is not paged until they ask to be.
- The channels format a `Notification` protocol (summary, detail lines,
  subject, payload, image) so a new kind of alert is one dataclass; the
  hot list `Alert` and the new `PoliceAlert` both satisfy it, and the
  webhook's `X-Lechuza-Event` header names the kind.
- A unit parked in view with its lights on makes the tracker start a new
  track, and so a new event, every time it loses and finds the vehicle.
  The worker keeps a per-camera cooldown (`alert_cooldown_s`, 600 s):
  events inside it are held, not sent. When the cooldown ends, the newest
  held event is sent, marked as delayed and saying how many more were
  held, and so is one still held when the edge stops: a second unit seen
  minutes after the first is late, never lost. Suppression is per camera,
  not per vehicle, because the edge cannot tell one marked unit from
  another. The agent keeps each camera's cooldown, so a camera turned off
  and on in the registry does not page again for a unit still in view; an
  agent restart does start it over.
- On stop the agent waits, within 20 s for all cameras, for each camera's
  workers as well as its runner, and only then stops the dispatcher, so a
  held alert or a last hot list hit queued by a stopping worker is
  delivered; one queued after the dispatcher stopped is logged, not lost
  silently. The edge container's `stop_grace_period` is 45 s to fit that
  and the dispatcher's 15 s; Docker's default of 10 s would kill it first.
- `api.public_url` names where the owner opens the pages, for the link;
  it defaults to `api.url`, which is right on AWS where the same host
  serves the UI and the agent API, and wrong only for a local Compose
  stack reached from another machine.

## 2026-11-16 Nest retransmissions are accepted; the soft picture is the bitrate

The owner asked why Nest pictures look poor. Every saved backyard2 frame is
1920x1080 and nothing in the pipeline shrinks it. Live sessions measured
from the development Mac (17:17 to 17:34, dusk, nothing moving) showed:

- about 0.6 Mbps of H264 at about 15 fps once settled, with no packets
  lost, while the bandwidth the receiver reported to Google rose to 1.7
  Mbps. The camera or Google chooses that rate; the receiver does not hold
  it down. That bitrate, the 1080p sensor and low light are what make the
  picture soft, not the capture code.
- the first 5 to 15 s of a session run at about 5 fps and 0.4 Mbps.
- Nest sends padding as RTX payload type 100 and retransmissions as 102,
  both for H264 on 101. aiortc discarded every 102 packet even though
  `align_video_payload_types` declares it in the answer.

The cause of the last: `setCodecPreferences` keeps other codecs out of the
offer, but aiortc also filters the answer with the preferences and keeps
one RTX payload type per codec, the first listed. `build_offer` now clears
the video preferences once the offer is made, so both are negotiated. With
the change, two 60 s sessions accepted every 102 packet with no keyframe
requests and the same frame rate. Those packets were all copies of the
newest packet (bandwidth probes); a retransmission that fills a real gap
has not been observed yet.

Some sessions from the Mac never connected: Google answered with a
different media address and the connectivity checks to it went
unanswered. Those checks are sent before any media, so the change cannot
affect them; the Mac's firewall is the likely cause. One of the two
sessions logged a single H264 decode error, in a minute that also had
packets arrive out of order; the other logged none.

## 2026-12-07 Police vehicle detection is on by default

At the owner's direction, `analytics.police` now defaults to true, as
`analytics.face` does, so every camera looks for police vehicles unless
its config says `police: false`. Alerts stay off by default
(`police.alert`), and so does the appearance signal, which needs a model
download.

A default must not stop an edge from starting, so the check that police
needs detection on and the main stream always open now applies only when
the config sets `police: true`. Left unset on a camera that cannot run
it, police detection turns itself off for that camera. An explicit
`police: true` there is still refused, as before. The cost is the reading
of every vehicle box at least `min_vehicle_px` tall, one frame in
`every_nth_frame`; on an edge already near its CPU limit, set
`every_nth_frame` higher or turn police off for the busiest camera.

## 2026-12-07 Police vehicles: only a word, flashing blue or a tagged plate; false positives leave the visitor's timeline

Hours after police detection went on by default, the live timeline had two
police vehicles, both wrong and both "lights only, flashing blue": a blue
Tesla and a white Nissan, each followed up the street for a long pass (74
and 119 analysed frames) with the camera's timestamp overlay and other
traffic in the roof band. On the saved crops the lit blue was 0 and 55
pixels, the 55 in ten scattered specks barely over the brightness and
saturation limits. Three things let that through: every lit blue pixel in
the band counted, wherever it was; "on" needed only 0.4% of a band that is
a few thousand pixels on a distant car; and three on/off changes anywhere
in a pass of any length made a strobe. The owner's rule: a vehicle is
police only with blue police lights, a plate that is itself labeled
police, or the word POLICE, NOPD, OPSO or SHERIFF.

- **Lights.** A sample is now the largest connected patch of lit blue as
  a share of the band, not the sum of every such pixel: a lamp is one
  solid patch, noise is specks. A lit pixel must be brighter (`min_value`
  200, was 170): a lamp, not paint in daylight. The `min_swings` changes
  must fall within `flash_window` (12) consecutive analysed frames, two to
  four seconds: a strobe changes every few frames, a long pass through
  shade and past traffic a few times a minute. The event records `burst`,
  the most changes in one window, beside `swings`. Not measured against
  real light bars on this camera, because no such pass has been recorded
  yet; a unit whose only lamps are small ones behind the windscreen or
  grille may now be missed, which is the side the owner chose.
- **Looks never decide.** `police.appearance` still scores crops when it
  is on, and the score is recorded on a vehicle the lettering or the
  lights made police, but a look-alike with neither is no longer an event.
  The zero-shot head flags one civilian Explorer in six. The API still
  shows `appearance` events an older edge sends.
- **Words.** Unchanged: `police.markings` defaults to exactly the four
  words, read in at least two frames, whole word or prefix, no edit
  distance.
- **Plates.** The edge's police worker does not read plates and the labels
  on plates live in the API, so this ground is applied there: a plate an
  admin tags `police` makes each of its sightings a police vehicle
  sighting with reason `plate` (`api/police.py`), those already stored when the tag is added
  and each later one as it arrives; taking the tag off undoes it. Such a
  sighting is still a plate read and takes the plate verdicts. It raises no
  edge alert: put the plate on a hot list for that. The verdict records
  whether it put the `police` tag on the sighting (`tag_added`, migration
  0020), so taking the plate's tag off leaves one an admin had put on the
  picture by hand. A sighting arriving and the plate being tagged or
  untagged take the same per-plate Postgres advisory lock, so whichever
  comes second sees the other; without it a sighting stored while its
  plate was being tagged could miss both and stay a plain plate read.
- **False positives.** A police sighting an admin labels "not police"
  stays on the admin's timelines, where the accuracy figure needs it, and
  leaves every timeline view of visitors and the `user` role, and the home
  page's latest events. Its own page still opens from a direct link and
  says "not police"; search and the tag page are unchanged.
- **Accuracy.** On the police view the header counts Police and Not police
  labels on the sightings the edge judged police, as "police" and "not
  police", so its accuracy measures the detector. Before, it counted only
  plate verdicts, so it read n/a there whatever was labeled, and with
  tagged plates in the view it would have measured their plate reads.

## 2026-12-07 Workflow actions are pinned to commits

The repository is going public, and the Deploy job's role can run
commands on the production host, so a moved tag on any action it uses
would reach production. Every `uses:` in `ci.yml` and `deploy.yml` now
names a full commit SHA, with the release it was in a comment beside it.
To update one, replace the SHA and the comment together.

## 2026-12-07 Police lights: the blue of a lamp, not of the sky in a windscreen

The same morning's stricter flashing rule (largest patch, brighter pixels,
changes within twelve frames) still called 47 vehicles police in under
five hours on one camera, every one "lights only, flashing blue" and none
of them police: cars parked under trees, flagged again each time the
tracker started a new pass on them, and cars driving close by. Their
saved crops were measured where they are stored, with the limits then in
force (hue 95 to 135, saturation 110, value 200):

- What counted as lit blue was the sky, mirrored in windscreens, side
  glass and silver or grey paint, plus sun through leaves on a pale roof.
  It comes and goes as a car moves or as the leaves over a parked one do,
  which is on and off again within a few frames.
- Its colour is narrow and is not a lamp's. Over the 47 crops the bright
  bluish pixels had hue 99 at the median, 105 at the 99th percentile and
  107 at the 99.9th (OpenCV scale: 198, 210 and 214 degrees), and
  saturation 137 at the median and 182 at the 99th percentile. A blue
  emergency LED is deep blue, about 225 to 240 degrees (hue 112 to 120),
  and close to a pure colour.

So the colour test is now a lamp's: `police.lights.min_blue_hue` 108 and
`max_blue_hue` 135 (216 to 270 degrees; was 95 to 135, fixed in code) and
`min_saturation` 150 (was 110). With those limits no pixel in any of the
47 crops counts, against a largest patch of up to a fifth of the roof
band before. The temporal rule is unchanged: with nothing lit there is
nothing to flash. Each event records the four colour limits in
`thresholds`, so a later false positive shows which limits made it.

- Not measured against a real light bar on this camera: none has passed
  it yet, as before. The limits come from what a blue LED looks like and
  from what the sky's reflection measurably is. A lamp so overexposed that
  it washes out to pale cyan across its whole patch, with no deep blue
  rim, would be missed; a miss is the side the owner chose.
- The crops hold one frame of each pass, the sharpest, not the frames in
  which the blue was counted. The conclusion rests on the colour being
  the sky's in all 47, not on replaying the passes.
- A site whose `edge.yaml` sets `police.lights.min_saturation` keeps its
  own value; take the line out, or set 150, to get the new limit. That is
  every site set up from `edge.example.yaml` before this change
  (`infra/edge/edge.sh setup`, or the copy the README describes): the
  example set `min_saturation: 110`, and setup never overwrites a site's
  file. Such a site runs hue 108 to 135 at saturation 110, which the 47
  crops were not measured against. The worker now logs a warning when it
  starts with `min_saturation` or `min_blue_hue` below the default, naming
  each and both values.

Added in review of the same change:

- Each light sample also measures bright blue of any shade, with the test
  this replaced (hue 95 to 135, saturation 110, or the configured limits
  where they are wider), and a pass's summary carries `any_blue_peak` and
  `any_blue_flashing` beside the lamp's figures. They decide nothing. When
  the wider blue went on and off like a strobe and the lamp's blue did
  not, the worker logs one line at info, "blue went on and off on a
  vehicle, outside a lamp's colour: not lights", with the figures. That
  line is every sky reflection the limits turned away, and also where a
  real light bar would show if the camera rendered it as cyan: a blue LED
  that clips the sensor shifts toward cyan as green rises under a clipped
  blue. Modelled, not measured: a 470 nm lamp reads hue 115 exposed
  correctly and 105 at eight times that, and with a tenth of the blue's
  response in the green channel it is below 108 at four times. The two
  figures stay in the edge's `event.json` and its logs; the API does not
  store them.
- `scripts/blue_pixels.py` measures the same quantities on a directory of
  saved crops: hue and saturation of the bright blue pixels at the median,
  the 99th and 99.9th percentiles and the highest, how many a lamp's limits
  count, and the saturation of those at hue 108 and above. The figures
  above were taken before it existed and have not been taken again with
  it; the highest hue in the 47 crops, and the saturation of what sat at
  108 and above, are not on record.
- Still open: the limits were fitted and checked on the same 47 crops,
  with one step of hue between the 99.9th percentile (107) and the limit
  (108), and the on and off rule a moving reflection passes is unchanged.
  A deeper sky than that morning's could cross the limit. The info line
  and the script are the means to check on another day, in afternoon light
  and on the other cameras; no rule was added without that footage.

## 2026-12-08 Police personnel: lettering decides, looks are evidence until measured

The owner asked for police and ICE personnel to be detected by badge,
uniform, lettering (NOPD, police, FBI, agent, ICE, sheriff) and SWAT-style
kit, and for the people and faces judged police to be tagged.

- Lettering is the signal that decides, as on vehicles: a configured word
  read on the person crop in at least two analysed frames. Words under
  `police.personnel.unless` read in the same frame cancel it, because the
  shortest markings appear on protest signs and shirts ("ABOLISH ICE")
  far more often than on agents. Revised after review the same day; see
  the end of this entry.
- Uniform, tactical gear and badge are three zero-shot CLIP heads over the
  person crop (the torso for the badge). They ship, and are off by
  default, and when on they are evidence only unless `looks.decide` is
  set. No labelled photographs of people were available to measure them,
  and the only check made went against them: with the real encoder and
  heads, random noise scored under 0.02 on all three, a flat grey image
  0.37 for uniform, and a flat navy image 0.89 for uniform, a hair under
  the 0.9 threshold. That is the same failure the vehicle head showed on
  civilian Explorers (2026-12-04), with less evidence in its favour.
  A badge is a few pixels at these distances; the badge head is the least
  likely of the three to work.
- A person judged police is a new event kind, `officer`, with the body
  crop. It is not a face sighting and is matched to nobody.
- A face is tagged through the person it was on, never by its own
  appearance. The edge holds a finished face until the person track ends
  (at most 60 s) and attaches the verdict. Once an admin confirms it, the
  API tags the sighting and the identity the face worker matched it to.
  The identity's `police` tag is derived: it exists while at least one
  kept sighting of that person is labelled Police, and goes when the last
  one is relabelled, detached, deleted or expires. Tags a verdict
  put on are marked `auto` so one added by hand is left alone.
- A face labelled Not police stays on every timeline it was on. Hiding it,
  as is done for vehicles and officer events, would let a wrong verdict
  remove a person's sightings from view.

What this collects that was not collected before: a body crop, the text
read on the person and the look scores, for people judged police only.
What it changes for faces: a `police` tag on sightings and identities,
shown wherever tags are, including to visitors.

- Not verified on real footage: no camera footage of an officer was
  available. The unit and API tests drive the workers with scripted
  detections, text reads and look scores.
- A wrong verdict reaches the admin's police view, the alert channels,
  and visitors' pages as an officer event with the body crop and the
  `police` tag, until an admin labels it Not police. Faces and identities
  are no longer tagged on it without an admin; see below.
- Personnel alerts were added the same day at the owner's request:
  `police.personnel.alert`, off by default at first, with a cooldown of its own
  per camera so vehicles and people do not hold each other's alerts
  back. The webhook event is `police.officer`. `police.alert` still means
  vehicles only, so turning on one does not turn on the other.

Revised after review, 2026-12-08. Run through the shipped rules, "ICE
OUT", "ICE OUT OF NOLA", "RESIST / ICE" and "NOT MY POLICE" each made a
marking; "REAL ESTATE AGENT" matched AGENT and "SECURITY POLICE" matched
POLICE; and "BADGE NO 4521" on a POLICE vest cancelled the marking,
because NO was a negating word anywhere on the person. A shirt reads the
same in every frame, so the two-frame rule did not help. Labelling an
officer event Not police also left the tags on the faces found on that
person and on their identities.

- Words split in two lists. `markings` (NOPD, POLICE, SHERIFF, OPSO,
  FBI, ERO, HSI, DEA, ATF, CBP, TROOPER) decide alone. `paired` (ICE,
  AGENT, SWAT, MARSHAL, FEDERAL, DEPUTY) count only when a second
  distinct marking is read on the person in the same frame: POLICE ICE
  and FEDERAL AGENT count, ICE OUT does not. MARSHAL is paired because it
  matches MARSHALL as a prefix. POLICE was paired at first and was moved
  back to decide alone at the owner's request, so a vest that reads only
  POLICE counts. "SECURITY POLICE" and "NOT MY POLICE" count with it; the
  owner accepted that.
- NO, NOT and ANTI moved to `unless_before`: they cancel only the marking
  they stand right before in the same line.
- Nothing about police is published on the edge's word alone for a face.
  A face's verdict, its tags, its person's `police` tag, and its place on
  visitors' police view wait for an admin to label the face, or the
  officer event it links to, Police. Officer and vehicle events are
  tagged on arrival as before; they carry no face.
- A label on an officer event is copied to the faces linked to it as
  their own label, so a false positive is undone in one place. When an
  officer event is deleted or expires, the faces linked to it that no
  admin confirmed lose the copied verdict.
- A face is matched to the person whose head it is at: it must lie in
  the top band of the person's box, and among those the nearest head
  wins. The earlier rule took the smallest box that held the face grown
  by a quarter on every side, which favoured the person further away
  and let a face on someone's body count as theirs.
- Personnel alerts were turned on by default at the owner's request.
  Nothing is sent while `alerts:` lists no channels. Once channels are
  set, each officer event, with its body crop, goes out before an admin
  can label it.

## 2026-12-09 Police vehicles: the picture is ranked by the vehicle, and a pass keeps up to four

- The owner reported that the picture on police vehicle alerts was
  blurred. The tracker chose it with `vision.crops.crop_quality`: the
  variance of the Laplacian over the whole padded crop, at the crop's own
  size, times the square root of its area. Three things in that let a
  blurred vehicle win. The padding (`vehicle_padding`, 10% a side) is
  background, and a still background around a vehicle smeared by its own
  motion scores as detail. Sensor grain and compression blocks score as
  detail at full size. The area term favours the frames in which the
  vehicle is nearest, where it also moves most pixels per frame.
- `vision.crops.subject_quality` measures only the pixels inside the
  detection's box, scaled so its longer side is 256 px, with a gain for
  size capped at 2. A view whose box touches the frame's edge keeps half
  its score: part of the vehicle is not in it. A frame the lettering was
  read in still counts double. The officer tracker shares the code and is
  ranked the same way.
- This is reasoned from the code and checked on synthetic crops
  (`tests/unit/test_vision_crops.py`), not measured on the site's
  recordings. If pictures stay blurred after it, the stream itself is
  the next thing to look at: the camera's shutter time and bitrate.
- A pass now keeps up to four pictures, at least a second apart, the best
  among them (`vision.police.MAX_SHOTS`, `SHOT_GAP_S`). The best is
  `vehicle.jpg` as before and is what the alert attaches; the others are
  `vehicle-2.jpg` to `vehicle-4.jpg`. The API stores their keys in
  `event.more_s3_keys` (migration 0022), the event page shows them in a
  strip under the crop, and deleting the event or its retention removes
  them with it. Visitors are sent images through the API under a daily
  byte limit, so a visitor's strip is numbered links that load a picture
  only on a click; signed-in accounts see the pictures inline.
- Retention: a police vehicle event stores up to three more crops than
  before, for the same time. Officer events keep one picture.
- An edge that runs this against an API from before migration 0022 has
  the extra names refused (422) by `/v1/agent/uploads`; it then sends the
  event with the best picture alone, so nothing waits in the spool.

## 2026-12-09 Government plates: the legend on a State Police or a public plate makes a police sighting

The owner asked for Louisiana police and government plates to be
researched and for plate sightings that match to be tagged police: State
Police units carry a "state police" plate and many police vehicles a
"public" one.

What the research found. The source pages could not be opened from the
development container (its network allows no such hosts), so every item
rests on the search engine's excerpt of the page, and none was checked
against a photograph or a real plate.

- State law requires vehicles of the state and its political subdivisions
  to bear a public plate and the owning body's name on the vehicle
  ([R.S. 49:121](https://legis.la.gov/Legis/Law.aspx?d=103503); the
  Legislative Auditor's
  [FAQ](https://app.lla.state.la.us/llala.nsf/vwFAQsGovernmentFAQNew/6EC345424967F7F38625884D00587B3C)
  says the name goes on the front doors). The excerpt says the statute
  exempts some vehicles and names the governor's and statewide elected
  officials'. Whether it exempts unmarked law enforcement vehicles was not
  confirmed.
- State agencies, political subdivisions and volunteer fire departments
  may be issued a public plate or a private one for a car, truck, school
  bus or trailer; public plates issued since 1975 stay valid; there is no
  public motorcycle plate
  ([OMV policy 22.00](https://public.powerdms.com/ladpsc/documents/370988)).
  So a government vehicle, a police one included, may carry an ordinary
  plate, and a police motorcycle always does.
- The public plate's serial is six digits
  ([SCS Software forum](https://forum.scssoft.com/viewtopic.php?t=286519&start=10),
  user-written). PUBLIC is stacked vertically to the left of the serial;
  plates numbered below 100000 had it stacked diagonally
  ([licenseplates.cc](https://licenseplates.cc/LA), a hobbyist site).
- A State Police plate is the troop letter and the car number, "A-12"
  (the same forum post). The 2026 plate has a badge at the left, the troop
  letter and number embossed in dark blue, and "1936 90th ANNIVERSARY
  2026" over STATE POLICE along the bottom
  ([trooperplates.com](https://trooperplates.com/), a hobbyist site). No
  State Police or OMV document describing the plate was found.
- Nothing was found on a separate plate series for sheriffs or city
  police. They are political subdivisions, so their marked vehicles fall
  under the public plate rule.

What was built on it.

- The plate OCR reads the serial and nothing else, so the edge reads the
  plate crop of each finished plate track with the scene text reader
  already used for vehicle lettering, enlarged to 480 px wide
  (`vision/govplates.py`, `alpr.government`). STATE and POLICE read on the
  plate make a State Police plate. PUBLIC read as a word makes a public
  plate; so do three or more of its letters read singly, top to bottom,
  beside a six-digit serial, because the text reader finds lines and
  returns a stacked word as a few single letters. On drawn plates it read
  STATE POLICE at every size tried down to a 120 px crop, never read the
  stacked PUBLIC as a word, and returned at most three of its letters
  (P, U, B) from crops 260 px wide or more. Real plates under street
  lighting will do worse. No camera footage of either plate was available.
- A six-digit serial alone does not decide. Other states issue all-digit
  plates and the serial is compared as read, before O, I and B are folded
  onto digits. `public_serial_alone` turns it on for an owner who finds
  the letters are never read.
- A State Police serial is two to five characters and `plate_rules`
  rejects anything under four. A read of a letter and one to four digits
  that fails only for length has its legend read in that frame and is kept
  when the plate reads STATE POLICE.
- The edge sends `plate_class` on the plate event. The API tags the
  sighting `state police plate` or `public plate` and, when the camera's
  `alpr.government.police` lists the kind, makes it a police vehicle
  sighting with reason `lsp_plate` or `public_plate`. Both kinds are
  listed by default, as the owner asked.
- A public plate does not mean police: the same series is on public works
  trucks, school buses and fire engines. That half of the default will
  call those police. It is recorded as its own reason so it can be told
  apart and counted, the badge's title says so, a plate tagged
  `not police` stops making police sightings, and a camera can drop
  `public` from the list.
- Like a sighting of a plate tagged `police`, these are plate reads and
  take the plate verdicts, so they stay out of the police view's accuracy
  figure, which measures the lettering and lights detector.
- Revised after review the same day. The legend match has no position
  check and the crop is padded by 15%, so STATE POLICE on a dealer's
  frame or a sticker beside an ordinary plate would match: such a plate
  is named and tagged but is police only when its serial is a letter and
  one to four digits. Whether Louisiana issues a specialty plate that
  reads STATE POLICE (a retired trooper or supporter plate) was not
  checked; one with a serial of that format would be called a marked
  unit. A lone digit no longer counts as a letter of the stacked PUBLIC.
  The event keeps only the text lines the kind rests on, not everything
  read on the crop. Too-short reads outside the zones are not read, the
  legend's answer for a too-short text is reused while it stays in view
  (a no after two frames), and a too-short track whose best crop does
  not read STATE POLICE is dropped instead of stored as a plain plate.
  The plate workers share one text reader per process behind a lock. A
  plate tagged both `police` and `not police` keeps its stored sightings
  police for the tag, as a new sighting would be.
- Not done: no police alert is sent for these sightings (hot lists still
  alert on the plate), and sightings stored before this change are not
  reclassified, since their legends were never read.

## 2026-12-09 EarthCam webcams: fresh token per session, paced HLS, faces off by default

The `earthcam` adapter reads EarthCam's public webcams. Their HLS
playlists carry a short-lived token and answer 403 without the camera's
page as Referer, so the adapter fetches the page each time a reader opens,
takes `json_base.cam[<cam>].stream` from it, and opens that URL with the
page as Referer. A reconnect therefore always gets a fresh token, and
`stream_url` returns a label, `earthcam://<cam>`, so no token is logged.
The stream URL must be HTTPS on an `earthcam.com` host; the page is not
trusted to send the edge anywhere else.

- OpenCV takes FFmpeg options only from `OPENCV_FFMPEG_CAPTURE_OPTIONS`,
  read when a capture opens. `open_ffmpeg_capture` now accepts extra
  options for one open: it sets the variable for that open, puts it back,
  and holds a lock while it does, so two such opens do not mix options.
  Plain opens (every RTSP camera) do not take the lock. Revised after
  review the same day: the first version locked every open, so one open
  that hung, as one did on 2026-11-14, would have stopped every camera's
  reconnect until the watchdog exited the agent. The cost of not locking
  is that an RTSP open made during an EarthCam open can send EarthCam's
  Referer and User-Agent to its camera. EarthCam opens still wait on each
  other, up to 15 s each.
- HLS hands out a segment's frames at once, faster than real time, and the
  reader keeps only the newest frame, so the workers would see about one
  frame per segment. `PacedCapture` releases frames at the pace of their
  timestamps (or the nominal frame rate when there are none), and
  re-anchors instead of racing when the stream stalls or jumps by more
  than 3 s, backward as well as forward (a backward jump was first taken
  for missing timestamps, which would have paced the rest of the session
  at the nominal rate).
- Face recognition defaults to off on EarthCam cameras, unlike every other
  adapter: they watch public places full of passers-by, and the owner
  turned face recognition off for the four New Orleans cameras. Faces are
  big enough there to match: in 10 minutes of the Bourbon Street view, 41
  of 254 faces passed the worker's size and sharpness limits. A config
  that sets `analytics.face` explicitly is honoured.
- EarthCam cameras are configured in the edge config file only; the UI's
  onboarding form does not offer them yet. They register through the
  heartbeat like any edge camera.
- EarthCam owns the feeds. The owner says Lechuza has its permission for
  non-commercial use.
- The README's two indoor Cat's Meow cameras run no plate, police or
  face analytics. Police detection there could only read lettering on
  people, a costume reading POLICE would send a bar patron's body crop
  as an officer event, and no police were seen indoors in the test.

## 2026-12-09 Edge sites update themselves from each production deploy

The owner asked for edge boxes to take each update pushed to production
on their own, within a day at most.

- A deploy that succeeds starts `.github/workflows/release-edge.yml`
  for the commit it rolled out. Once a reviewer approves it, it builds
  the edge image, tags it with the commit in ECR and moves `:stable` to
  it. An edge therefore never runs code newer than the API it posts to,
  and a failed rollout leaves `:stable` where it was.
- The approval is enforced in AWS, not only in the workflow file. The
  release job runs in the `edge-release` GitHub environment (a required
  reviewer, `main` only), and the one GitHub role that may write the
  edge repository trusts that environment's OIDC subject alone. The
  deploy role cannot write there. A merge to `main`, an edited workflow
  or a workflow on another branch cannot move `:stable` unapproved. The
  owner chose this over signing the image, which needs cosign on every
  box. It costs one click per release; updates are no longer fully
  automatic.
- The release is its own workflow because a job waiting for approval
  inside Deploy would hold Deploy's concurrency group and block the next
  API deploy. Deploy names its run after the commit it deploys and the
  release reads the commit from that name, checks it is 40 hex digits
  and a commit of `main`, and builds it.
- Each site pulls; nothing pushes to a site. A cron line on the box runs
  `update.sh --auto` hourly, at a minute derived from the site's path so
  sites spread out. Cron over launchd or systemd timers: it exists on
  macOS and Linux alike and needs no root. A sleeping laptop misses runs
  and catches up within the hour after waking, inside the daily bound.
- The container is not given the Docker socket to update itself: that
  would let the agent take over its host.
- A run never starts an edge that is stopped. A box stopped by hand or
  retired by `MOVING.md` would otherwise come back and post the same
  cameras twice.
- A new image is watched for 9 minutes and must stay up with no
  watchdog restart and be healthy at the end, or the run restores the
  previous image and holds the new one back until a newer one is
  released. The first healthy report is not enough: the agent reports
  healthy within seconds, and its watchdog exits for a silent stream
  only after `startup_grace_s` plus `no_frames_s` (5 to 8 minutes). The
  check is the image's own `edge health`, so an image that starts but
  misbehaves (drops events, sends wrong alerts) is not caught.
- The hourly job handles the ECR pull key, so `update.sh` passes it to
  the AWS CLI through the environment, off the command line, and runs
  the CLI image by digest.
- `:stable` is not signed. An AWS administrator can still write the
  edge repository; the approval gate covers everything that comes
  through GitHub.
- The heartbeat's `agent.version` now carries the commit
  (`0.1.0+564c992`), so `python -m api.agents list` shows which build
  each site runs. No new data leaves the site.

What this changes: an approved release reaches the cameras with no one
at the site, including changes of behaviour such as a new default
(personnel alerts were turned on by default on 2026-12-08). Whoever
approves a release puts that commit onto every box on the camera
networks, with the camera credentials in its `.env`; a repository admin
can change the environment's reviewers. ECR scans each image on push.

Not yet in place: the ECR edge repository and its pull user
(`infra/aws/terraform/edge.tf`) were never applied, and neither the
`edge-release` environment nor its role exists. Until they do
("Releasing to edge sites" in `docs/DEPLOY.md`), the release workflow
warns and changes nothing.
The front gate builds its own image and does not update itself until it
moves to `:stable`.

## 2026-12-09 YouTube live streams: HLS through yt-dlp, one paced rendition

The owner asked for an adapter that ingests live video from YouTube, with
https://www.youtube.com/watch?v=xqdukYhcGEU as the example feed.

- **Resolver.** A live stream has no fixed video URL: the watch page
  leads to an HLS manifest whose URLs are signed, bound to the requesting
  address and short-lived. The edge resolves it with yt-dlp, a new
  dependency in the `edge` extra that the owner approved over a
  hand-written parser of the watch page. YouTube changes its player and
  bot checks often, and with yt-dlp the fix is a version bump.
- **Own capture.** The adapter is a `CaptureSource` like Nest. Every
  (re)connect resolves afresh, so an expired URL heals through the
  reader's normal reconnect. `stream_url` returns `youtube://<video id>`,
  a log label. The signed URL is never logged by lechuza; FFmpeg itself
  prints it to stderr when a segment fails to load.
- **One rendition.** YouTube offers 144p to 1080p, which would map onto
  sub and main. Two HLS sessions are not frame-aligned, though, so a box
  found on one could not be cropped from the other. The runner opens one
  stream, picked by `max_height` (default 1080), H.264 preferred.
- **Pacing.** HLS delivers a segment at a time. Measured against a local
  30 fps HLS stream with 5 s segments, OpenCV returned each segment's
  frames within milliseconds and then waited up to 4.9 s; the detector
  samples the latest frame and would have seen a few frames per segment.
  The EarthCam adapter, merged the same day, already paces HLS by frame
  timestamps, so YouTube reuses its `PacedCapture`: the same stream then
  read at a steady 30 fps.
- **Faces off by default** in the config file, as for EarthCam: a public
  stream usually watches passers-by. On the onboarding form, choosing
  YouTube unticks the face checkbox unless the operator has already set
  it. The server cannot tell an unticked box from an untouched one, so
  this is done in the page script; without JavaScript the box keeps its
  usual default, in plain view.
- **Timeouts.** HLS reads get 20 s and opens 15 s (RTSP: 5 s each), and a
  YouTube reader gets 90 s to open and deliver a first frame before the
  supervisor calls it wedged.
- **Live only.** A video that is not live now is refused; a finished
  broadcast would replay old footage as current events.
- **Bot check.** In testing from a data centre address, YouTube answered
  three resolves and then refused every later one with "Sign in to
  confirm you're not a bot". Health reports the last resolve's outcome
  without a request of its own, and a refused resolve is not repeated for
  30 s, doubling to 15 min. No cookies or account are used.
- **Onboarding.** The camera form offers the adapter. It takes the
  stream's link or its bare video ID and stores the ID, with the tallest
  rendition to read, in two new `camera` columns (migration 0023). The
  form refuses URLs everywhere else because they can carry a password; a
  YouTube link is public, and only the 11-character ID is kept.
- **Event times.** They are decode times, some tens of seconds after the
  scene (HLS lag, not measured).
- **Verified.** yt-dlp 2026.12.6 resolved the example feed (live, eight
  renditions, 5 s segments) without a JavaScript runtime. Decoding the
  feed's own video was not verified: the sandbox could not reach the
  segment hosts before the bot check set in.

## 2026-12-09 Cameras are configured in the UI and stored by the API; the edge pulls them

The owner asked that camera configuration be made in the web UI, saved in
AWS, and fetched and run by the edge, rather than written into each site's
`edge.yaml`. The registry already carried UI-onboarded cameras to the edge
(`GET /v1/agent/cameras`, polled after each heartbeat, rows in RDS). This
change closes the gaps that still sent cameras to the config file:

- **EarthCam in the form.** The onboarding form takes the camera's public
  EarthCam link and stores its page path and `cam` name (`camera.page`,
  `camera.cam`, migration 0024). The link is parsed only when its host is
  `earthcam.com` or `www.earthcam.com` and it has a `?cam=` part; both
  values are checked against the edge's own patterns before they are
  stored. Face recognition starts unticked, as on the edge.
- **Police detection set in the UI.** UI cameras sent no police setting,
  so the edge ran it by default and the row's `analytics_police` stayed
  false. The form now has the box, ticked by default. When ticked, the
  registry leaves the setting out, so the edge's default applies (on, off
  by itself on a camera that cannot run it). When unticked, it sends
  `police: false`. Migration 0024 sets `analytics_police` on existing UI
  rows, so they keep the detection they already ran.
- **Edits apply live.** The edge used to read a UI camera's settings once
  and keep them until it restarted. It now compares each registry entry
  with what it runs, and restarts a camera whose settings changed. An
  entry that fails validation is logged and the camera keeps its last
  good settings. The same refused entry is an error in the log once and a
  warning at each later poll: the watchdog restarts the agent on a burst
  of errors, and a few standing bad edits must not add up to one. A new
  name or location is handed to the running camera and to its workers,
  which hold their own copy for alerts. The replacement runner starts
  only once the old one and its workers have ended; if they have not
  within the wait, the camera starts at a later poll, so two runners
  never read one camera and write the same event directories.
- **Reassignment stops the camera.** A UI camera the registry no longer
  lists for this agent (moved to another agent in the UI) is stopped and
  forgotten. Before, it kept running on both sites. A registry fetch that
  fails changes nothing; only a successful, shorter list stops cameras.
- **No cameras in the file.** `cameras` may be empty when `api` is set, so
  a site's `edge.yaml` can hold only the agent and API settings. Without
  `api` the list is still required.
- **The edge keeps the registry it last read.** It is written to
  `registry.json` in the data directory (settings and the names of
  environment variables, never a secret) and applied at start, before the
  first poll. An edge that restarts while the API is out of reach runs
  the cameras it ran before, where it used to run only those in its file.
  The file can be out of date by then (a camera moved or disabled since);
  the first poll that succeeds corrects it. An edge with no cameras in
  its file that has read no registry at all, from the API or the file, is
  reported unhealthy by the watchdog once the startup grace has passed:
  a wrong agent key otherwise left it idle with a health file that said
  all was well.

Cameras listed in `edge.yaml` still work as before, and a file entry wins
over a UI camera of the same id on that edge. Not done: moving an existing
config-file camera into the UI (its full settings are not in the
heartbeat), and editing zones and per-camera thresholds in the form (the
`settings` column carries them, but the form has no fields for them yet).

## 2026-12-09 EarthCam faces get a sharpness limit of their own

EarthCam faces were judged against the general sharpness limit, set for a
local camera whose clear faces score over 200. EarthCam's compressed public
streams are much softer: the faces kept from one EarthCam view measured a
median of about 26, and nine in ten scored under 65. Under the general limit
nearly every EarthCam face sighting was excluded as blurred, so it showed on
the timeline and then vanished once the worker measured it.

- `face_filter.earthcam_min_sharpness` (migration 0025, default 40) replaces
  `min_sharpness` for faces from cameras whose adapter is `earthcam`, as
  `nest_min_sharpness` does for Nest. The other limits are shared. It is
  edited at `/faces/excluded`, where each row shows the limit that applied
  to it (`facefilter.sharpness_limit`, now used by the page too).
- 40 is the owner's choice, below the Nest limit of 60. Nine in ten of the
  EarthCam faces kept so far scored under 65 and the median was about 26,
  so 60 would still have hidden most of them; 40 lets the clearer ones
  through and keeps the smears out. The owner can tune it on the page.
- EarthCam faces already excluded as blurred are judged again under the new
  limit by the worker's periodic rescreen; those that now pass are matched.
- Face recognition still defaults to off on EarthCam cameras (see the
  EarthCam entry above); this limit only matters where it is turned on.

## 2026-12-10 Every page opens on a license banner

The license bars law enforcement and anyone working for it (sections 1.8 to
1.11 and 3), but until now nothing on the site said so: a visitor could read
every page without being told the terms. Every page now opens on a banner,
and shows nothing else until the reader ticks two boxes and agrees: that
they accept the Lechuza Community License, and that they are not NOPD, LSP,
OPSO, ICE or any other law enforcement agency, nor using the site for one.

- **The banner is in the page, not in front of it.** `base.html` carries
  the banner on every page and its stylesheet hides the header and the
  page's content until `<html>` has the class `agreed`, which
  `api/static/consent.js` adds. The proxy drops visitors' cookies and
  refuses every request of theirs that is not a GET (`infra/aws/host/Caddyfile`),
  so the server cannot remember a visitor's answer without opening a
  write route and a cookie to the public. The agreement is kept in the
  browser's `localStorage` instead and nothing is sent.
- **What this does not do.** It is a notice and a declaration, not an
  access control. The page's content is still in the HTML a browser is
  sent, so a script, or a reader who edits the page, gets it without
  agreeing, and the pictures a hidden page names are still fetched. Under
  section 2.4 using the output accepts the license either way; the banner
  makes sure a person reading the site has seen the terms and said who
  they are not. Search engines and link previews read the pages as before.
- **Asked once per browser and per license version.** The stored value is
  the license's version (`api.terms.VERSION`, held to the `LICENSE` file by
  a test), so a new version asks again. A browser that blocks storage is
  asked on every page. Without JavaScript the banner stays and says why.
- **Accounts are asked too**, the owner's included, on the same terms.
- **The text is at `/license`**, served as plain text from the `LICENSE`
  file in the image, so it can be read before agreeing and a copy of the
  site run by someone else shows the license it was distributed with.
- **The banner's one-line summary names news reporting** beside
  noncommercial use, since section 1.7 lets a news organization that is
  run for profit report with it, and a summary that said only
  "noncommercial" would read as barring one.
- After **I agree** the script moves keyboard focus to the page's content,
  since the button that had it is hidden.
- The script is loaded in `<head>` without `defer`: a reader who has
  agreed would otherwise see the banner flash before each page.

Not done: recording agreements on the server (who agreed, when, from which
address), and refusing to send a page until its reader has agreed. Both
need the proxy to let a visitor's answer through.

## 2026-12-10 Police officers' prestige plates: FOP, commissioned, retired, fallen and K9

The owner asked for the Louisiana Fraternal Order of Police plate to be
researched and added to police detection, then for every other
police-related plate as well.

What the research found. The Office of Motor Vehicles'
[special plates viewer](https://expresslane.dps.louisiana.gov/SpecialPlatesPublic/SpecialPlatesViewer.aspx)
shows a sample of each plate and, in its list, the plate's two-letter
prefix. It was read in a browser on 2026-12-10; its footer says 2011, so
designs since then may differ. Five plates are about police:

- Fraternal Order of Police (`FP`, four digits; motorcycle `FB`, three).
  The FOP star at left, the prefix stacked F over P, FRATERNAL ORDER OF
  POLICE along the bottom. R.S. 47:463.81 makes it available to members
  who show a certificate of good standing, on passenger cars, pickups,
  vans, recreational vehicles and motorcycles; $25 every two years goes to
  the Louisiana FOP Foundation.
- Commissioned Police Officer (`LO`): the Louisiana outline with a star,
  LAW ENFORCEMENT OFFICER on a dark band.
- Retired Law Officer (`RL`; motorcycle `RO`, three digits): RETIRED
  stacked down the left edge, LAW OFFICER along the bottom, badges at right.
- Family of Officer Killed (`PD`): GONE BUT NOT FORGOTTEN.
- K9s4COPS (`CK`): SUPPORTING LAW ENFORCEMENT K9 UNITS. Open to anyone who
  pays the fee.

What was built on it.

- `vision.govplates.OFFICER_PLATES` lists them; pairs of legend words name
  a series (FRATERNAL with ORDER or POLICE, ENFORCEMENT with OFFICER, LAW
  or RETIRED with OFFICER, GONE or NOT with FORGOTTEN, K9, UNITS or
  SUPPORTING in pairs). One word never decides: POLICE, OFFICER or LAW
  alone are on too many stickers. K9s4COPS is tried before the officer
  plates because its legend says LAW ENFORCEMENT, and the commissioned
  plate before the retired one because both say LAW and OFFICER.
- The serial fits when it is the prefix and the series' digits. The two
  prefix characters are compared in normalized form, because the plate OCR
  may read O as 0; the digits are compared as read, since normalizing them
  makes a vanity plate such as `BOB1` four digits. When the plate OCR drops
  the stacked letters, the digits fit only if the text reader found the
  prefix on the crop, as one line or as two letters one above the other:
  four digits alone are every series' number. A read without its prefix is
  still stored as the digits, so `FP1234` and `LO1234` read that way are
  one plate to tags and search. LAW with OFFICER is on the commissioned
  and the retired plate, so those words name the commissioned plate when
  the serial is `LO` and the retired plate otherwise (review of PR 20).
  Like a State Police plate, these make a
  police sighting only when the serial fits: FOP and police plate frames
  are common on ordinary plates. Such a plate is still named and tagged.
- `alpr.government.police` now lists `fop`, `law_officer` and
  `retired_law_officer` by default: an officer's own car, active or
  retired. `fallen_officer` and `k9s4cops` are named and tagged only, since
  the driver is a family member or a donor; a camera can add them. Reasons
  are `fop_plate`, `officer_plate`, `retired_plate`, `fallen_plate` and
  `k9_plate`; `not police` on a plate works as for public plates.
- An edge with this change sends kinds an older API rejects, so the API
  goes first.
- Not done: tested on the viewer's sample images' legends as text, not on
  camera footage or real plates. A motorcycle plate read without its
  prefix is three digits, which `plate_rules` drops as too short before
  the legend is read; only State Police serials get that second look.

## 2026-12-10 Faces that look like children's are kept out

The owner does not want children's faces in identities or on the timeline.
The worker now runs the age model in the InsightFace pack it already ships
(`genderage.onnx`, previously never loaded) on every face it embeds, and
the face filter excludes a face whose estimated age is under a limit.

- `face_filter.min_age` (migration 0026, default 18) is edited at
  `/faces/excluded` as "Youngest age"; 0 turns it off. Excluded faces carry
  `quality_reason = 'child'`, so the existing exclusion keeps them off the
  timelines and the identities page, and the worker neither matches,
  groups nor keeps their embeddings. Enrollment photos that look like a
  child's are refused.
- Unlike the quality limits, this check holds with the quality filter
  switched off, and it reaches faces already attached to an identity: such
  a face is detached, the exemplars made from its crop are deleted, and an
  unnamed auto identity left with no sightings is deleted with it.
- Faces seen before this change are read again from their crops by the
  worker's periodic pass (`FaceJobs.screen_ages`, 200 a pass, newest
  first), and uploaded enrollment photos likewise
  (`FaceJobs.screen_enrollments`, `embedding.age_checked`), so no child's
  exemplar stays behind. A face found without an age is not marked done.
- The age check ignores `quality_override`, which attaching by hand also
  sets: that choice was not made about age. It has its own override,
  `face_match.age_override`, set when an admin puts back a face the age
  check caught ("Show on timeline"); such a face stays, and can be used as
  an exemplar. Excluding a child's face clears `quality_override`, so a
  lower limit can bring it back.
- A refused enrollment (a child's face, or none found) is explained on the
  identity's page (`identity.enroll_note`) until more photos are sent. An
  uploaded photo refused or dropped as a child's is deleted from storage
  too: no exemplar points at it, so nothing else would ever remove it.
- A face excluded as a child's cannot be attached to an identity by hand
  (a 400 that says so). Attaching says who it is, not that the age check
  was wrong, and the next rescreen would detach it again without a word;
  "Show on timeline" comes first.
- The worker refuses to start if `genderage.onnx` did not load: insightface
  skips a missing model file silently, which would turn this check off.
- The estimate is rough (several years either way, worse in poor light),
  so a teenager may pass and a young adult may be caught. 18 errs on the
  side of keeping children out; an admin can put a wrongly caught adult
  back from the review page. The excluded crops stay in storage until
  their camera's retention runs out. A child's sighting and its pictures
  open for admins only (`/faces/excluded`, `/event/<id>`); any excluded
  face is a 404 for signed-out visitors, as a hidden one is.

## 2026-12-10 Louisiana State Police markings on vehicles; markings may be phrases

The owner asked for the vehicle lettering check to look for LSP, State
trooper and State police. The default `police.markings` now adds `LSP`,
`STATE POLICE` and `STATE TROOPER` to NOPD, POLICE, SHERIFF and OPSO.

- A marking used to be one word, so `STATE POLICE` could never match.
  `find_markings` now takes a marking of several words to mean those words
  read in order, next to each other, on one text line; each word matches as
  a one-word marking does (whole word, or the start of a longer word from
  five letters, so STATE TROOPERS matches). A phrase split across two lines
  of the reader's output does not match: lines are what the reader returns,
  and joining them would let STATE on one sign and POLICE on another make a
  phrase.
- POLICE alone already caught a car lettered STATE POLICE. The phrase
  names it more precisely, and STATE TROOPER and LSP catch units and
  vehicles that do not say POLICE.
- LSP is three letters and matches only as a whole word.
- The personnel check uses the same matcher, so its markings may be phrases
  too; its defaults are unchanged (TROOPER is already one).

## 2026-12-11 License 1.1 bars Project NOLA, Flock, LA-SAFE and DHS by name

The owner asked for Project NOLA, LA-SAFE, DHS and Flock to be banned
explicitly, together with all of their employees, agents and contractors.
People who act for Project NOLA are barred as its agents, so they are not
named one by one.

- **A new class, "Named Party" (section 1.10).** LA-SAFE and DHS were
  already Law Enforcement Agencies (section 1.9), but Project NOLA and
  Flock Safety are not, so the 1.0 text did not reach them.
  Each is now a Named Party, whether or not it is also law enforcement, so
  the oversight carve-out in section 3.4 can never be read to let one in.
  Successors and renamed forms are covered, as for agencies.
- **Their people are barred outright.** For law enforcement, a person is a
  Prohibited Party only while Acting For the agency. For a Named Party,
  every individual employee, agent and contractor is a Prohibited Party
  at all times (section 1.12), as asked. Acting For (now 1.11) also
  covers anyone working for, or passing Output to, a Named Party.
- **Contractor companies only while they act for one.** DHS contracts
  with nearly every large technology company, including AWS, Microsoft
  (GitHub) and Google, which host, publish and measure this project. Had
  every contractor organization been barred at all times, section 3.2
  would forbid running Lechuza on AWS or publishing it on GitHub. An
  organization that contracts with a Named Party is therefore barred only
  while Acting For it (section 1.11(b)); individual contractors are barred
  at all times.
- **The banner asks again.** `api.terms.VERSION` is now 1.1, so every
  reader who agreed to 1.0 sees the banner once more. Its second box now
  names the four Named Parties and their employees, contractors and agents.
- Sections 1.11 and 1.12 of 1.0 are now 1.12 and 1.13.
- **The license is now revocable.** The owner wants to be able to revoke it
  at any time. Section 2.1 no longer calls it perpetual or says it cannot
  be revoked, and the new section 6.6 lets the Licensor revoke it, for any
  reason or none, as to one licensee, a group, or everyone, by notice or
  by publishing the revocation at the repository's address. Section 6.5
  no longer keeps a downstream recipient's license alive if the
  revocation covers them too. Copies taken under 1.0, which said the
  license could not be revoked, carry 1.0's terms; 1.1 governs copies
  taken from now on.

## 2026-12-14 Police lights: a light bar, not the Uber or Lyft sign on a dashboard

Three changes, the first from the labels and the other two asked for by
the owner by name: a size test, a narrower lamp colour, and a list of
words.

The owner reported too many false police vehicles, notably the lit signs of
Uber and Lyft cars, and asked for the rule to be tuned on the sightings
labeled "police" and "not police". From 2026-12-08 to 2026-12-14 the two
cameras made 281 police vehicle sightings: 107 by lettering and 174 by
"lights only, flashing blue". Of the 40 labeled, all 13 by lettering were
police. The 27 by lights were 9 police and 18 not, and every "not police"
label was on a lights-only sighting. The lights rule is what was wrong.

What the recorded figures and the saved pictures of the 174 show:

- **The false ones are small.** A ride-hail sign behind the windscreen
  (Uber's blue, Lyft's violet) is a lamp's colour, so the colour limits of
  2026-12-07 pass it. On a compressed night stream it flickers, and it is
  hidden each time someone walks in front of the car, so it goes on and
  off within a few frames. Its largest patch peaked at 0.009 to 0.043 of
  the roof band in the 16 such sightings labeled "not police", and up to
  about 0.09 in the unlabeled ones looked at by eye. Blue paint in direct
  sun (three passes) and wet paint mirroring neon sit in the same range.
- **A light bar is large.** With the glow it throws over its own roof at
  night, 7 of the 9 labeled police sightings peaked at 0.24 to 0.71.
- **A marked unit with little blue has red.** NOPD units seen small or
  from the side peaked at 0.03 to 0.17 blue, inside the signs' range, but
  with 0.06 to 0.34 of the band lit red in the same pass. No sign had
  more than 0.02, and nothing else under 0.2 blue had more than 0.024
  (a taxi's roof lamp).
- **How often it flashed says nothing.** Swings ran 3 to 11 on the signs
  and 3 to 12 on the police; the most within twelve frames, 3 to 7 against
  3 to 6.

So flashing blue now makes a police vehicle only when it is a light bar's:
the blue reached `police.lights.min_bar_fraction` (0.2) of the band at its
peak, or red reached `min_red_fraction` (0.05). Otherwise the summary says
`beacon`, the vehicle is not police, and the worker logs one line at info,
"small blue went on and off on a vehicle, with no red: a beacon, not
lights", with the figures. Both limits are in each event's `thresholds`.
Lettering decides as before, whatever the lights. `min_bar_fraction: 0`
takes every strobe, as before this change.

Applied to the 174 recorded sightings, the rule keeps 62 and drops 112:

| Label | Kept | Dropped |
|---|---|---|
| not police (18) | 2 | 16 |
| police (9) | 7 | 2 |
| unlabeled (147) | 53 | 94 |

- **The two "not police" kept** peaked at 0.61 and 0.70: cars beside a
  unit with its lights on, washed in its blue. That glow is as large and
  as blue as the unit's own, and the figures kept per pass cannot tell
  whose lamp it is. Still a false positive.
- **The two police dropped** had one small lamp and no red: a utility cart
  with a lamp on a pole (0.039) and a car passing the front gate at night
  (0.035). Of the unlabeled dropped, the pictures show about six more
  units like them (motorcycles, a cart, an SUV with dash lights) among
  some ninety ride-hail cars and reflections. A unit is missed when its
  lamp is as small as a sign, it shows no red, and its lettering is not
  read; a miss is the side the owner chose on 2026-12-07.
- The limits were set and checked on the same week of sightings, nearly
  all from one camera at night. Between the largest sign seen (0.09) and
  the smallest labeled light bar (0.24) lie a dozen unlabeled sightings
  of both kinds; 0.2 drops the four of them that show no lamp at all.
  The red limit sits between 0.024 and 0.06. More labels, and the info
  line on another camera, are the means to move either.
- The saved pictures are the sharpest frames of a pass, not the frames
  the blue was counted in, so where the patch sits (behind the glass or
  on the roof) could not be measured and is not part of the rule.

**Lyft's colour is not a lamp's.** The owner asked that the colour of a
Lyft sign never count as police lights. In the saved pictures of the 174
sightings, the lit, saturated pixels of the roof band were pooled by hue
(OpenCV scale, of those at hue 100 and above):

| Sightings | 100 to 117 | 118 to 122 | 123 to 135 | 136 to 165 |
|---|---|---|---|---|
| labeled police (9) | 97% | 1.5% | 0.6% | 0.3% |
| unlabeled, blue peak 0.3 and above (33) | 93% | 2% | 0.4% | 0.5% |
| labeled not police (18) | 62% | 26% | 5% | 6% |
| unlabeled, blue peak under 0.09 (95) | 58% | 19% | 14% | 2% |

A light bar's blue ends at about hue 122. The signs that glow violet sit
at 123 and above: in some thirty of the small sightings more than a third
of the lamp-coloured pixels were there, in none of the police ones that
had more than a trace of pixels to count. `police.lights.max_blue_hue` is
now 122 (244 degrees; was 135), in code, in the config default and in
`edge.example.yaml`.

- Uber's sign is a lamp's blue (hue 113 to 122) and is not touched by
  this; the size test is what turns it away.
- The figures the table above them rests on (kept 62, dropped 112) were
  recorded with the limit at 135. The new limit can only lower a pass's
  blue, so it drops nothing less; how many more it drops needs the
  frames, which are not kept.
- A site whose `edge.yaml` sets `max_blue_hue: 135` keeps it, as with
  `min_saturation` on 2026-12-07: that is every site set up from the
  example before this change. The worker's start-up warning now names
  `max_blue_hue` too when it is above the default. Take the line out, or
  set 122.
- Violet that strobes is still measured by `any_blue` (hue up to 135) and
  logged as "outside a lamp's colour: not lights".

**A vehicle that reads UBER or LYFT.** The owner asked that such vehicles
never be police. `police.lights.unless` (UBER and LYFT by default) is
matched as markings are against every line read on the vehicle; with a
match, flashing blue does not make it police however large, and the
worker logs "blue went on and off on a vehicle that names a ride-hail
service: not lights". Lettering still decides, since no vehicle carries
both. It is a backstop, not the main defence: the text reader made out
"Uber" on 2 of the 174 sightings and "Lyft" on none, because the sign is
a few pixels of glare at night. Both of those two were also small. The
words are looked for among the first 40 distinct lines kept of a pass.

**After review, three tightenings.**

- **Red must strobe.** Red counted beside a small blue by its peak alone,
  so a red car in the sun behind a flickering ride-hail sign would pass.
  Red now counts only when it passes blue's own on and off test: at least
  `min_swings` changes within `flash_window` frames (`red_flashing`).
  Steady red changes never, red leaving shade changes once, and red that a
  pedestrian or a pole dims once changes twice: none of them is a strobe.
  A first version of this fix asked for two changes anywhere in the pass,
  which that one pedestrian passed. Only the red peak was recorded for the
  week's sightings, so this could not be replayed on them; a marked unit's
  bar strobes its red with its blue, so it should keep the units the red
  limit kept. Each event's lights now carry `red_swings` and `red_flashing`.
- **UBER and LYFT need two frames, as lettering does.** One read was enough
  to turn away a light bar, while lettering needs `min_marking_frames` (2).
  A single misread, or a ride-hail car passing in front of a unit, could
  clear a real unit's lights. The words are now counted per frame and held
  to the same number; the info line carries `sign_frames`. They are kept
  apart from the vehicle's other reads, as lettering is, so a sign read
  after the first 40 lines of a long pass still counts.
- **A refresh does not undo a label.** A timeline refresh asked for just
  before a label was posted could answer after it with the page as it was,
  putting a card just labeled out of the view back for five seconds. The
  script drops a refresh while a post is in flight and one asked for before
  the last post was answered.

## 2026-12-14 Police sightings tagged `vehicle` or `human`

The owner asked for a tag that tells police vehicles from police people,
named `vehicle` and `human`. A police verdict now puts one of them beside
`police`, from its subject: `vehicle` for a vehicle, `human` for an officer
sighting or a face found on one (`api.police.SUBJECT_TAGS`). They come and
go with the `police` tag: on arrival for vehicles and officers, when an
admin confirms a face, and off again with the verdict's other tags. A
plate's police sighting (a plate tagged `police`, or a government plate)
is tagged `vehicle` as the verdict's own (`auto`), and loses it when the
plate's verdict comes off; a `vehicle` tag an admin added stays.

Migration 0028 tags the stored police sightings that carry `police`, so an
unconfirmed face, which carries none, gets none. Its downgrade takes off
only the tags a verdict put on.

## 2026-12-21 The map is always drawn, and visitors get it with approximate places

The owner reported that the map did not work. In production it was an
empty box: the page started MapLibre only once a camera with coordinates
came back, and no camera had any, so nothing was ever drawn and the only
explanation was a line under the form. The map now starts with the page
and opens on `Settings.map_center` (`LECHUZA_MAP_CENTER`, New Orleans by
default, as the owner asked), and says across its top when no camera has
coordinates. Cameras still need a latitude and longitude to get a pin;
that is set in the UI and is not something a deploy can do.

The owner also asked for the map to be open to visitors. Until now a
visitor was never told where a camera is, and a map does little else, so
the owner was asked how: exact pins, a choice for each camera, or
approximate ones. The owner chose approximate.

- **A grid, not jitter.** A visitor's camera is drawn at the nearest point
  of a grid 0.01 degrees apart (`api.mapview.grid_point`), about 1.1 km by
  1 km at New Orleans, and the page draws that square. The point depends
  on the camera's coordinates alone, so no number of requests narrows it;
  random offsets would average out. The server does the rounding and
  leaves the location text out: the exact place never reaches a visitor's
  browser. Cameras in one square share a pin, since their points are the
  same.
- **What a visitor now learns.** Which square of about a kilometre each
  camera with coordinates is in, and which cameras have none. That is
  more than the city, which was all `HIDDEN_LOCATION` gave away, and the
  published frames show the street: someone who compares them with street
  imagery has a square to search where they had a city. A larger
  `VISITOR_GRID` widens the square.
- **As far back as a search.** The map answers where a plate was seen, as
  the search does, so a visitor's reaches back `VISITOR_SEARCH_DAYS` and
  is offered no longer preset. A longer period is cut, not refused.
- **A bucket of its own.** `/map/sightings` counts a period's sightings at
  every camera for anyone who asks, so it spends from a per-address bucket
  apart from the page rate, as `/search` does (`api.admission`).
- **No analytics on the map.** Its URL carries the plate in `q`, which
  Google's site-search measurement reads on its own, so the page loads no
  tag, like the search page.
- **Two more hosts see visitors.** MapLibre comes from cdnjs and the
  basemap from OpenFreeMap. Only accounts' browsers asked them before;
  now any visitor's does when it opens the map. The about page names both
  and says what each learns.

Accounts see what they saw before, except that cameras at one point now
share a pin there too. The page's script is tested under Node against a
stand-in for MapLibre (`tests/unit/test_map_js.py`), the empty-box case
first. A real browser drawing a real basemap is not part of CI; that was
checked by hand in headless Chromium, as an admin and as a visitor, with
MapLibre 5.6.0 from npm and a stand-in basemap, since the sandbox could
reach neither cdnjs nor OpenFreeMap.

## 2026-12-21 A street address in place of typed coordinates

The owner set the front gate's latitude and longitude from a street
address looked up elsewhere, and asked that the camera forms take the
address: coordinates are not everyday data.

lechuza has no geocoder, so an address has to be sent to one, and the
owner asks to be asked before a third-party call is added. Offered the US
Census geocoder, Amazon Location Service, Nominatim, or no geocoder and a
click on the map, the owner chose Nominatim, off until it is turned on.

- **Off by default, one variable.** `LECHUZA_GEOCODER_URL`
  (`Settings.geocoder_url`, the Terraform variable `geocoder_url`) names a
  Nominatim search endpoint. Unset, nothing is sent and the forms show no
  address box. It must be `https://` with no query, since camera addresses
  travel in it. A server of one's own takes the same variable.
- **The public server's policy.**
  https://operations.osmfoundation.org/policies/nominatim/ allows one
  request a second for a whole application, wants a User-Agent that names
  it, forbids autocomplete, and wants the service removable without a new
  release. `api.geocode.Geocoder` books lookups a second apart and refuses
  one that would wait more than three; it sends `lechuza` and the
  repository's address as the User-Agent, which says nothing of the
  deployment; a lookup happens only when an admin submits a form with an
  address in it; and unsetting the variable stops it. The policy also asks
  for no personal data. Whether a camera's address is that depends on the
  camera, so the README and the Terraform variable say so and leave it to
  whoever runs the site.
- **What is sent, and what is kept.** The address, the box of one degree
  around `Settings.map_center` as a preference (`viewbox`, not `bounded`,
  so an address in another city is still found), and the User-Agent. The
  address is not stored, and `api.geocode` logs the service's host and
  the outcome only: the exception that carries the request's URL is not
  chained or logged, since the address is in its query. Redirects are not
  followed, so the address goes to the configured host and no other.
- **Shown before it is saved.** A geocoder can match the wrong place, and
  a pin saved from a wrong match would sit on the map unnoticed. Saving a
  form with an address therefore saves nothing: the form comes back with
  the place the service named, its coordinates filled in and the address
  box empty, and the next save stores them. The empty box also means that
  second save asks the service nothing, so no result is cached.
- **No new dependency and no script.** The call is `urllib`, as
  `common/nest/http.py` is, run in the thread pool. The page needs no
  script, so the Content-Security-Policy is unchanged, and a visitor's
  browser is never involved: only admins can post the forms.

Not done: the address is not offered in the edge config file, a plain
`http://` endpoint for a server on a private network is refused, and
nothing was asked of the public server while this was written. The tests
use a stand-in, over a real connection on the loopback for the request
itself.

## 2026-12-22 Stored police sightings are held to the lights limits in force now

The light-bar rule of 2026-12-14 reached the edge on 2026-12-18. The owner
still saw the lit signs of Uber cars at night among the police sightings.
None had been made since: the six lights-only sightings after the 18th were
all labeled "police". What was left were the sightings made before, under
the rule that took any strobe. Of 162 unlabeled ones, 106 failed the
limits (blue under 0.2 of the roof band and red under 0.05), 92 of them at
night. The owner had them taken off by hand that day and asked for the
same to run on the server.

Replayed over the 81 labeled lights-only sightings, twice the labels the
limits were set on, they drop 37 of the 41 "not police" and keep 36 of the
40 "police". The four units missed have one small lamp (blue 0.018 to
0.074), inside the signs' range (up to 0.081), so no limit was moved.

- **Hourly, in the worker** (`api/police_recheck.py`, `recheck`): an
  unlabeled lights-only vehicle sighting that was judged under looser
  limits than its camera's newest police sighting records, and fails
  those, loses its police verdict and the tags the verdict put there. The
  sighting stays as a plain vehicle sighting. `python -m
  api.police_recheck` runs it once.
- **A camera's limits now** are read from the `thresholds` of its newest
  police vehicle sighting that records them. The API holds no copy of the
  edge's configuration, and this needs none. A camera whose edge has not
  yet sent such a sighting is left alone.
- **Labels outrank the rule.** A labeled sighting is never touched,
  whichever way it was labeled.
- **Same limits, no second opinion.** A sighting judged under the limits
  in force is kept whatever its peaks: the edge saw the frames, the API
  has two numbers.
- **Red.** Whether the red strobed is recorded since 2026-12-14. An older
  sighting with red at 0.05 or more is kept.
- **The verdict is deleted, not hidden.** One line per sighting goes to
  the log at info with its lights and both sets of limits, the only record
  left. A marker column would keep it in the table; it was not worth a
  migration for evidence that already failed the rule.
- **Limits that are loosened bring nothing back:** what the edge turned
  away was never stored.
- **The health page** shows the limits replayed over the labeled
  sightings (`score`): kept and dropped for each label. It reports and
  changes nothing. Moving a limit trades missed units against signs, and
  stays with the owner.

## 2026-12-22 Four pages for everyone, a police-only map for visitors, and one way to onboard a camera

The owner asked for a set of changes with one aim behind most of them:
onboarding simple enough that other people could one day add their own
cameras.

- **Navigation.** Everyone's top level is about, timeline, map and stats.
  The plates and faces links are gone from it: the timeline narrows to
  vehicles, faces or police by itself. An account's other pages follow
  those four.
- **A visitor's map shows the police only.** Where one plate or one person
  was seen, place by place, is now an account's to look up. The server
  decides (`api/routes/sightmap.py`): a visitor who asks for plates or
  faces is answered with the police, no plate or name is looked up for
  them, and no person is listed on their page. The page shows the two
  buttons switched off, and a plate's and a person's "on the map" links
  are shown to accounts only.
- **The police timeline narrows.** `who=vehicles` or `who=people` (officers
  and the faces found on them, by `PoliceMatch.subject`), and `cam=` for
  each camera to keep. Both are links and a plain form, so the page needs
  no script for them, and neither is sent to Google Analytics, which
  keeps only the query values `api/analytics.py` lists.
- **Police plates are apart from police vehicles.** `who=plates` is the
  sightings judged police by the license plate (a State Police, public or
  officer's plate, or one an admin tagged `police`), and `who=vehicles`
  now only those judged by lettering or flashing lights seen on the
  vehicle, with the look-alike verdicts of edges older than 2026-12-07.
  The split is `PoliceMatch.reason`, so it is by sighting, not by car: the
  edge stores a plate read and a police vehicle as two sightings, and a
  marked car whose plate is also police can have one under each.
- **The prohibition is repeated on every page**, under the header, after
  the license banner that states it first: law enforcement agencies, ICE
  and DHS, and surveillance companies, Project NOLA and Flock Safety among
  them.
- **License 1.2 bars surveillance companies as a class.** 1.1 barred two
  of them by name and no others, and the owner asked for the class. A
  "Surveillance Company" (new section 1.11) is a business that makes,
  sells or runs systems for watching, identifying or tracking people or
  vehicles; that trades in what such systems collect; that supplies law
  enforcement with surveillance software, data or services; or that
  shares its cameras' footage with law enforcement. It is treated as a
  Law Enforcement Agency is: the company is a Prohibited Party, and so is
  anyone while Acting For it. The rule that every employee is barred at
  all times stays with the Named Parties alone, since a class this wide
  has people in it who have nothing to do with the surveillance. Four
  limits keep the class from reaching what was not meant: a unit of a
  larger organization is the company, not the whole organization; a
  household or business that only watches its own premises is not one,
  nor is a general retailer, a provider of general-purpose services, or
  anyone who studies, reports on or opposes surveillance. New section 3.6
  says that running the software on general-purpose hosting is not
  handing it to the host, since the largest hosts have surveillance arms.
  Sections 1.11 to 1.13 of 1.1 are now 1.12 to 1.14. `api.terms.VERSION`
  is 1.2, so every reader is asked to agree again, and the banner names
  the class. The text has not been reviewed by a lawyer.
- **One onboarding workflow.** `/cameras/new` first asks what kind of
  camera it is, then shows one form in numbered steps with only that
  kind's fields: connect it, say where it is, choose what it looks for.
  The separate Google Nest button is gone; the Google account page is the
  Nest kind's first step and links back. The camera id is made from the
  name unless one is typed under the advanced settings. Credentials are
  still named by environment variable on the edge and never typed here,
  which is the one step that is not yet simple enough for a stranger.
- **A location and a street address are required, and a camera has an
  owner** (migration 0029: `camera.address`, `camera.owner_id`). This
  reverses part of the 2026-12-21 decision above: the address is now
  stored. It is shown to admins only, never to visitors or to the
  view-only role, and it is not sent to the edge. With a geocoder named, an
  address is looked up once, when it is new: the form comes back with the
  place found and a hidden mark of the address it was looked up from, and
  the next save stores it without asking again. The owner is the account
  that onboards the camera unless an admin picks another; deleting the
  account leaves the camera without one. Cameras from an edge config file,
  and those that existed before, have neither until an admin saves their
  configuration page, which then asks for both.
- **Existing cameras without a place get the centre of New Orleans.** The
  owner asked for it, so that every camera is on the map. Migration 0029
  gives each live camera with no latitude and longitude the default of
  `Settings.map_center`, and "New Orleans, LA" where it has no
  description. No camera had coordinates when this was written, so they
  all start on one pin until an admin places them. Each is marked
  `camera.place_is_default`, because that pin is not where the camera is
  and the visitor map is public: a visitor's map leaves such a camera off
  and names it among the cameras not yet placed, rather than show police
  sightings at a place they did not happen. An account's map draws it at
  the pin and its popup says the place is the default, as does the
  configuration page. Any new latitude or longitude, from a form or a
  config file, clears the mark (`Camera._placed`). A heartbeat whose
  config file gives no place keeps the default one, or the next heartbeat
  would undo it; a config file that does give one still decides. A real
  place the file then leaves out is cleared, so leaving the coordinates out
  still takes a camera off the map.
- **An id made from a name is never one a camera has had.** Onboarding a
  typed id that was deleted brings that camera and its sightings back, on
  purpose. An id nobody typed gets `-2`, `-3`… instead
  (`queries.free_camera_id`), so a new "Front gate" does not inherit a
  deleted one's sightings, and a second camera of the same name is not
  refused over a field hidden under the advanced settings.

Not done: an owner has no rights of their own yet. Only admins can
onboard or change a camera, so self-onboarding still needs a decision on
what an owner may do, and a way to give an edge its camera credentials
without a shell on the edge host.

## 2026-12-22 Edge workers store no configuration

The owner asked that no edge system store configuration: every setting on
the server or in a secret manager, the workers generic, and workers added
or removed as the video needs.

- **A worker is given two things**, in its environment: the API's address
  and its key. It asks for its settings once (`GET /v1/agent/config`) and
  for its cameras at every heartbeat, as it already did for cameras
  onboarded in the UI. `edge run` takes no config file; the image's
  command and health check name none, and the site bundle mounts none.
- **Settings are one document for every worker** (`edge_settings`,
  migration 0030): the `agent`, `hotlist`, `alerts` and `api` parts of the
  old file, edited as JSON on `/edge`. The API image has no edge code, so
  it checks only the document's shape; the edge checks each setting, and
  one it cannot use is logged as an error and the defaults are used, so a
  wrong setting does not stop every camera. Per-worker settings were left
  out: a worker that needs its own would not be generic.
- **A change of settings restarts the workers.** Each heartbeat's answer
  carries a fingerprint of the settings; a worker that started on another
  exits and Docker starts it again. Settings reach every part of the agent,
  and applying them in place would be a second way to start one.
- **Secrets are in Secrets Manager**, in one secret (`lechuza/edge`) of
  names and values, as the Nest account is in its own. The database holds
  names only, as the config file held the names of environment variables.
  The camera forms now take a camera's user name and password, or its
  stream addresses, and keep them under names made from its id; before,
  they refused them and told the admin to edit `.env` on the edge. A value
  is sent only with what names it: a camera's with that camera, to the
  worker that runs it; an alert channel's with the settings. The edge puts
  them in its process environment, where the adapters and alert senders
  already look by name, so nothing downstream changed; they are redacted
  from its log and written nowhere. A new sign-in restarts that camera.
- **The API now holds camera passwords and hands them to workers.** That is
  the cost of this change: before, a camera's password never left its
  site. Anyone with a worker's key can read the sign-ins of the cameras
  that worker is given, and an admin of the API can set them (not read
  them back). `agent_cidrs` still limits where a worker's key works from.
- **Cameras any worker may run are shared out by the server**
  (`queries.cameras_for`, `camera.runner_id`). Before, a camera with no
  agent was offered to every agent, and two would both have run it. Each
  poll, a worker takes cameras no running worker has, up to an even share,
  and gives back what it holds above that share. A worker counts as
  running for three minutes after its last heartbeat. `agent_id` remains
  as the pin for a camera only one worker can reach. Moving a camera costs
  up to a heartbeat without it; nothing rebalances by load, only by count.
- **No registry file.** A worker used to keep the cameras it last read and
  start from them when the API was out of reach. It now waits for the API.
  The owner's rule and the secrets both point that way: the file would
  have to hold sign-ins to be of use.
- **Workers are added on `/edge`**, which shows the key once, and removed
  there. Each still has its own key: a shared key would make two workers
  one to the API.
- **Taking over a file.** `edge export` prints an old site's settings,
  cameras and the values its `.env` holds for them, and `/edge` imports
  it: the cameras become cameras kept by the API. A site with no
  `LECHUZA_API_URL` whose bundle still mounts `edge.yaml` runs from it and
  says so, so an image update does not stop it before it is moved over.
  `--config` stays for development.
- **A camera's sign-in goes only to a camera onboarded here**, and only
  while it is enabled. A row a heartbeat made names the default `DAHUA`
  prefix, so a worker that reported a made-up camera would otherwise be
  sent whatever another site keeps under it.
- **A cut-off worker stops its shared cameras before another is given
  them.** Each camera row says whether it is `shared`: any worker may run
  it and others are running. A worker that has read no registry for so
  long that its next heartbeat would come after the API gives up on it
  (`LIVE_S`, 180 s) stops those, and one whose key is refused (removed on
  `/edge`) stops every camera the API gave it. A worker alone keeps its
  cameras through an outage: no other could take them.
- **Importing a second site never replaces the first's values.** Every
  site set up from the example calls its sign-in `DAHUA_USER` and
  `DAHUA_PASS`. A camera whose value names are already kept with other
  values is pointed at copies under its own prefix (`CAM_<ID>_…`); any
  other clash, such as an alert's, is refused. A value the database cannot
  keep (a port that is not a number) is refused as a form error.
- **A worker keeps only values with a secret's name.** Names that steer the
  process or its connections (`HTTPS_PROXY`, `PATH`, `PYTHON…`,
  `LECHUZA_…` and the like), and anything its own environment already
  set, are refused and logged. A password is also masked as a URL carries
  it; a user name such as `admin` is not masked everywhere.
- **An old site keeps mounting its edge.yaml.** `compose.yml` mounts no
  file; `compose.legacy.yml` does, and `edge.sh` and `update.sh` add it to
  `COMPOSE_FILE` in `.env` while `edge.yaml` is there and take it out once
  it is gone, so re-running `setup` on an old site does not leave it with
  neither a file nor the API's address.
- Not done: per-worker settings, hot lists from a `hotlist.yaml` (they are
  kept in the UI), a form for the settings instead of JSON, and letting an
  owner who is not an admin onboard a camera.

## 2026-12-22 Ring cameras: the app's sign-in, a ticket for the edge, a live view kept open

The owner asked that Ring cameras could be added.

- **Ring has no API for this.** It gives a camera's owner no RTSP feed and
  no developer programme like Google's Device Access. What exists is what
  Ring's own apps use, as worked out by two open-source projects:
  python-ring-doorbell (behind Home Assistant's Ring integration) and
  ring-client-api (behind Homebridge's). lechuza speaks the same protocol,
  and names itself as Ring's Android app as they do, because Ring issues
  an OAuth client to nobody else. Ring does not support this and can
  change or block it without notice; the Ring page and the README say so.
- **Its own small client, not those libraries.** `common/ring/client.py`
  makes four HTTPS calls with the standard library, like the Nest client,
  so the API image gains no dependency. The edge needs only the
  signalling (`edge/ring/webrtc.py`); it already has aiortc for Nest, and
  gains `websockets`, which was in the lock file already.
- **The password is used once.** An admin types the account's email,
  password and verification code at `/cameras/ring`. They go to Ring in
  one request; the refresh token that comes back is what is kept. Every
  Ring account has two-step verification, so the first request, without a
  code, only makes Ring send one. Nothing is kept between the two steps:
  the page asks for the password again with the code, rather than hold a
  password on the server for a minute. The UUID that names this client to
  Ring is made from the secret's name and the email, so both requests
  carry the same one and connecting again adds no second entry to the
  account's authorized devices.
- **One secret, written by the API only**, `lechuza/ring`, as the Nest
  account is. Ring replaces the refresh token each time an access token is
  made from it (about hourly), so the API saves every new one. If a save
  fails the API logs it and goes on with the token in memory; a restart
  before the next save would then need the account connected again. When
  Ring refuses a grant the API reads the secret once more, in case another
  process saved a newer one, and after that does not ask Ring again until
  an admin signs in: every Ring camera's health check comes through the
  same grant, and Ring throttles a client whose sign-ins keep failing.
  This assumes one API process, as production runs; two would each rotate
  the token under the other.
- **The edge gets a ticket, not a token.** A Ring token can do whatever
  the app can: read recordings, change settings, and on an account with a
  Ring Alarm more than cameras. It stays in the API. For each live view
  the edge asks `POST /v1/agent/ring/{camera_id}/live`. The API applies
  the checks it applies for Nest (onboarded in the UI, this worker's,
  enabled), takes the camera's number from the registry, and returns that
  number and a ticket for Ring's signalling socket. The edge opens the
  socket, offers WebRTC, and the video comes to it from Ring.
- **What the ticket leaves open.** Ring issues it for the account, not
  for one camera. Whoever holds a worker's key can get a ticket by naming
  a camera that worker runs, and could then ask the socket for a live view
  of another camera on the same Ring account, if they know its number. The
  API tells a worker only the numbers of its own cameras. This is weaker
  than Nest, where the API makes every call and names the device itself.
  As far as the open-source clients show, a ticket opens nothing but that
  socket. Closing the gap means the API carrying the signalling socket for
  the edge and filling in the camera's number: one long-lived WebSocket
  per Ring camera through a single API process, each dropped by every
  deploy. Not done; it is the next step if Ring cameras of several owners
  ever share one account.
- **A live view kept open.** Ring has no continuous stream to subscribe
  to. lechuza opens a live view, tells Ring to keep it (`activate_session`,
  then a ping every five seconds), and reads it until Ring ends it, which
  it does after a while (about ten minutes). The capture then ends and the
  reader's usual backoff opens the next, as with a Nest camera on battery.
  The cost is the camera's: one on battery wakes for each live view and a
  constant one drains it in days, and the Ring app may list every live
  view in the camera's history. The page says so beside the list, and
  lists wired cameras first.
- **Nest and Ring share the capture.** The thread, event loop and frame
  queue that turn a WebRTC session into something `StreamReader` can read
  moved from `edge/nest/capture.py` to `edge/webrtc_capture.py`; each
  maker supplies only how its session is negotiated.
- **H264 only.** aiortc decodes H264 and VP8. A camera that sends only
  H265 will not connect; the edge logs the codecs Ring's answer offered.
- **No migration.** `camera.device_id`, added for Nest, holds Ring's
  number for the camera.
- **On AWS the host's role needs the new secret** (`RingSecret` in
  `infra/aws/terraform/compute.tf`), which takes a `terraform apply`.
- **Not verified against Ring.** The tests run the sign-in, the rotation,
  the agent endpoints and the whole live view against local stand-ins: a
  fake of Ring's HTTP endpoints, and a fake signalling server whose camera
  is an aiortc peer, answering the way the open-source clients say Ring
  does (`sendrecv` to a receive-only offer, candidates in their own
  messages). Nobody has signed in to a Ring account with it yet. The
  shape of Ring's messages is the part most likely to need a fix.

## 2026-12-22 Every timeline narrows the way the police one does

The owner asked for camera, face, police and license plate filters on the
main timeline, like the ones the police timeline had.

- **One card on every timeline.** The card that narrowed the police view
  is now on the main timeline and on a camera's page: a Show toggle
  (Everything, License plates, Faces, Police) and the camera checkboxes.
  Choosing Police adds the police toggle (All, Vehicles, Plates, People)
  under it. The header keeps all, unlabeled and hidden; its everything,
  vehicles, faces and police links moved into the card, so there is one
  place to narrow from. Still links and a plain form, no script. Where
  there are no cameras to pick (a camera's own page, or a site with one
  camera) nothing is submitted and the card is not a form, so a
  visitor's camera page still has none.
- **`cam=` narrows any view**, not only the police one, and is kept by
  the toggles, the view links, the older page and an admin's forms. A
  camera's own page has no cameras to pick, as before.
- **License plates is `kind=plate`**: the sightings with a plate read.
  `kind=vehicle` is those and the police vehicles seen without a plate,
  which belong under Police; no page links to it now, and an old link
  still works. The about page's Plates tile goes to `kind=plate`.
- **Analytics** is sent `kind=plate` like the other kinds, since it is a
  value `api/analytics.py` lists; `cam=` and `who=` are still not sent.

## 2026-12-22 Person looks: heads trained on labelled press photographs

The owner gathered 1,812 photographs of police and immigration agents at
work and asked for them to become a training set and for the models to be
updated. The uniform, tactical and badge heads shipped since 2026-12-08
were made from text prompts and had never been measured on people.

**The set.** `scripts/person_set.py cut` runs the person detector over each
photograph and keeps every box at least 64 px wide: 8,155 crops from 1,793
photographs. `sheets` puts the largest four clear boxes of each photograph
(at least 80 px wide, 1.2 times taller than wide, detector confidence 0.6)
on contact sheets of 60: 5,032 crops on 84 sheets. Each cell gets one
letter:

- `T` tactical kit: a plate carrier or vest with gear, a helmet, a long gun.
- `U` a uniform without that kit.
- `J` plain clothes marked as law enforcement: a badge on the belt or on a
  chain, an agency polo, a raid jacket.
- `C` a civilian.
- `X` unusable: blurred, cut off, two people, or not possible to tell.

**Who labelled.** Claude did, in seven runs of twelve or thirteen sheets,
each sharing a sheet with the next. No person has reviewed the labels.
420 crops were labelled twice and 390 (92.9%) got the same letter. Every
disagreement was whether a crop was usable (`X` against another letter);
none was officer against civilian. A crop with two different letters is
`X`. Rules that were settled along the way:

- Honour guards with ceremonial rifles and mounted officers in riding
  helmets are `U`. The labellers split on them; 22 cells were changed from
  `T` after looking at each.
- Soldiers and the National Guard are labelled by what they wear.
- Protesters and reporters in helmets or respirators are `C`.
- Plain clothes with only a holstered gun visible are `X`.

**An audit after the first training** set 73 more crops to `X`
(`labels --unusable`):

- 65 riders of the Police Unity Tour, a charity bicycle ride, labelled `J`
  by some labellers and `C` or `X` by others. They were one in seven of the
  `J` crops, and the first badge head gave its highest scores to blue
  cycling jerseys. Riders labelled `C` were left as they were.
- 8 crops labelled `C`, found by looking at the 45 civilians the first
  heads scored highest: two men with a badge on the belt, one in a
  military dress uniform, one with only a gun on the belt, and four where
  it is not possible to tell. The 45 officers scored lowest were looked at
  too and nothing was changed. Taking wrong labels out of the civilians
  the heads score highest makes the false positive figures below a little
  kinder than an audit of every crop would.

The set the heads are trained on is T 1,937, U 792, J 383, C 1,291, with
629 crops `X`.

**Training.** `scripts/police_head.py train --set <set> --look <look> --l2
0.1` fits one logistic head per look on the pinned TinyCLIP embedding: `T`
against `C` and `U` against `C` on the whole crop, `J` against `C` on the
torso. Each crop is also learned from shrunk to 128 and to 64 px wide and
compressed, as a distant camera gives it. The photographs are split five
ways and each fifth is scored by a head fitted to the rest, so the people
of one photograph are never on both sides. Those held-out scores also set
the head's scale and bias (Platt scaling, the two classes weighted alike),
and the head that ships is fitted to everything.

**Results, on photographs held out.** "Text" is the head shipped before,
which was not trained, scored on the same crops. The last two columns are
the share of officers and of civilians at or above 0.9, the threshold the
edge applies.

| look | head | AUC | recall at 1% false positives | officers at 0.9 | civilians at 0.9 |
| --- | --- | --- | --- | --- | --- |
| tactical | text | 0.973 | 0.67 | 0.94 | 0.126 |
| tactical | trained | 0.990 | 0.83 | 0.85 | 0.011 |
| uniform | text | 0.923 | 0.45 | 0.88 | 0.232 |
| uniform | trained | 0.981 | 0.81 | 0.78 | 0.007 |
| badge (`J`, torso) | text | 0.783 | 0.03 | 0.43 | 0.111 |
| badge (`J`, torso) | trained | 0.980 | 0.82 | 0.79 | 0.005 |

Taking the three looks together, 86.4% of the 3,112 officer crops reach
0.9 on at least one look and 2.0% of the 1,291 civilian crops do (26). The
text heads reached it for 93.7% and 29.8% (385). The trained heads give up
seven points of officers to remove more than nine in ten of the wrong
matches. (An officer crop is held out for its own look; the other two
heads were not trained on it, though they may have been trained on a
civilian in the same photograph.)

The 26 civilians are mostly of three kinds: reporters and photographers in
helmets, respirators, PRESS vests or with large camera rigs; people whose
box takes in part of an officer, such as someone being arrested; and
officials in suits or agency jackets standing among officers.

On small crops, as AUC and recall at 1% false positives:

| look | head | 128 px wide | 64 px wide |
| --- | --- | --- | --- |
| tactical | text | 0.960, 0.65 | 0.900, 0.40 |
| tactical | trained | 0.984, 0.77 | 0.957, 0.58 |
| uniform | text | 0.898, 0.32 | 0.763, 0.14 |
| uniform | trained | 0.972, 0.70 | 0.919, 0.43 |
| badge | text | 0.787, 0.02 | 0.726, 0.07 |
| badge | trained | 0.965, 0.75 | 0.924, 0.55 |

**Tried and dropped**, on the labels as they were before the audit.

- Other looks as negatives. A tactical head trained against civilians,
  uniforms and plain clothes together told `T` from `C` worse (AUC 0.985,
  recall at 1% 0.74) than one trained against civilians alone (0.990,
  0.83); for uniform, 0.958 and 0.56 against 0.979 and 0.79. So each head
  is trained against civilians only, and the looks overlap: 46% of the
  tactical crops reach 0.9 as a uniform and 17% of the uniforms as
  tactical. A look says a person is dressed as law enforcement, roughly of
  this kind. It does not say which kind.
- Ridge strength from 0.01 to 1. 0.1 had the best AUC for both looks.
- Training without the small copies. At 64 px the AUC fell to 0.941
  (tactical) and 0.881 (uniform), from 0.956 and 0.906 with them, for no
  gain at full size.
- Holding out near-duplicate photographs together (whole-photo embeddings
  with cosine 0.9 or more) instead of single photographs. The AUC was the
  same to three places, so the script holds out by photograph.
- One head for every officer against civilians: AUC 0.965, recall at 1%
  0.70, worse than each of the three.
- Adding the camera's people (below) as civilians changed nothing on the
  held-out photographs. They were left out so that they stay a check the
  heads have not seen.

**Checks outside the photographs.**

- 126 people cut from 238 saved frames of one front-gate camera, all
  civilians when looked at one by one. None reaches 0.9 on any look. The
  highest scores are 0.33 (uniform), 0.79 (tactical) and 0.80 (badge).
  None reached it with the text heads either (0.89, 0.89 and 0.77).
- Flat images, the check of 2026-12-08. Olive scores 0.89 as a uniform and
  0.90 as tactical gear; navy 0.72 as a uniform (0.84 with the text head);
  white 0.63; noise 0.38 at most. The trained heads have only ever seen
  people, and olive is what they learned to connect with kit.

**Lettering on the same crops**, with the shipped word lists: a marking is
read on 943 of the 3,112 officers (30%: `T` 39%, `U` 3%, `J` 41%) and on
18 of the 1,291 civilians (1.4%: seven Unity Tour riders whose jerseys
read POLICE, and eleven people beside an officer whose lettering falls
inside their box). Lettering misses two officers in three even in sharp
photographs, which is what the looks could add. On officers with no
marking the reader most often found ICE alone (83, and on 11 civilians,
which is why it is paired), BORDER PATROL (22), FEDERALAGENT as one word
(22) and SRT (22), the last three on no civilian. The word lists were
changed after this count; see the next entry.

**Not done, and why.**

- The vehicle head is unchanged. The photographs hold 754 vehicle crops,
  mostly unmarked SUVs, armoured trucks and vehicles with agents standing
  in front: not marked police cars against civilian cars. The right data
  for that head is an admin's labels on a site's own crops.
- `looks.decide` stays false. One civilian crop in fifty reaching the
  threshold is many wrong officer events on a street where nearly everyone
  is a civilian. The edge takes the median over at least three crops of a
  person, which should help, but the photographs are stills and that was
  not measured.
- No footage of an officer on a camera has been scored, and the civilians
  of the set are the protesters, reporters and bystanders of news
  photographs, not people walking past a house.
- The photographs, the crops and the labels are not in the repository.
  About 1,560 of the photographs are from Wikimedia Commons (public domain
  or CC BY) and about 250 are news photographs. A head is 512 weights, a
  scale and a bias.

## 2026-12-22 Person lettering: ERO removed; BORDER PATROL, FEDERALAGENT and SRT added

The owner reported many false officer sightings on the live cameras that
rested on the word ERO alone. ERO (Enforcement and Removal Operations, an
arm of ICE) was one of the words that decide alone since the lists were
split. On a street the reader returns those three letters as a word from
lettering that has nothing to do with ICE; what it was on was not looked
at here.

The labelled photographs of the entry above did not show this, which is
the point to keep. In them ERO was read on 57 officers and one civilian,
as clean as any word on the list. They are press photographs of
operations; a camera on a street sees other lettering.

- **ERO is no longer a default marking**, alone or paired. On the
  photographs that costs 42 of the 943 officers a marking was read on
  (most are a vest patch that reads only ERO; seven are "ICE-ERO" or "ERO
  TRAINING" on a polo). Pairing it instead would have kept four of them
  and still counted a stray ERO beside a stray ICE. A site that wants the
  word lists it under `police.personnel.paired`; listed under `markings`,
  what it makes is labeled "not police" by the API (below).
- **BORDER PATROL decides alone**, as a marking of two words: both must be
  read together on one line. 17 more officers, no civilian. Listing BORDER
  and PATROL as paired words would also catch the two words stacked on two
  lines (29 officers), but each would then count beside any other paired
  word, a stray ICE included; not done.
- **FEDERALAGENT decides alone.** The reader returned FEDERAL AGENT as one
  word 27 times in 77. FEDERAL matches the start of it and AGENT does not,
  so the pair never formed. 22 more officers, no civilian.
- **SRT is paired**, not alone. Alone it would add 22 officers and no
  civilian in the photographs, which is what ERO looked like there. Paired
  it adds two: on most of those vests SRT is the only line read.
- A word that cancels a marking it stands right before (`unless_before`)
  now also cancels a marking of several words: "NO BORDER PATROL" gives no
  marking. Before, only one-word markings were looked for there.

Each count above is that word by itself against the lists as they were;
many of the same vests read two of them, and together the three add 27
officers. On the photographs, with the lists as they are now: a marking on
928 of the 3,112 officers (943 before: 42 lost with ERO, 27 gained) and on
17 of the 1,291 civilians (18). The loss is taken for the false sightings
it ends on the street, which the photographs cannot count.

**Stored sightings.** The sightings ERO already made stay stored as
police, and an edge that has not been updated goes on sending them.
`api/police_recheck.py` (`recheck_words`) runs hourly in the worker,
beside the lights recheck, and once with `python -m api.police_recheck`:

- It labels "not police" every unlabeled officer sighting whose only
  markings are retired words (`RETIRED_MARKINGS`, which holds ERO). That
  is what an admin's click on the sighting does: the label passes to the
  faces found on that person, and their people lose the `police` tag.
- A face with such a verdict whose officer sighting is not stored, or is
  labeled "not police", takes the label by itself. That covers a face
  stored after its officer sighting was labeled.
- It leaves any sighting that has a label, and an officer sighting with a
  face an admin confirmed as police. An admin who labels one "police"
  again is not overruled an hour later.
- It locks each sighting and reads its labels again before labeling it, and
  commits one at a time; an admin's label takes the same lock. A label an
  admin gives while the job runs is therefore never covered by the rule's.
- It leaves a sighting on which BORDER PATROL or FEDERALAGENT was read
  (`NEW_MARKINGS`). An older edge kept those among the lines read, not the
  markings, so the sighting looks like ERO alone and is an officer by the
  lists now. Those stay for an admin.
- It leaves a sighting with ERO beside another marking (ERO and ICE).
  The API does not know the edge's lists, so it cannot say whether the
  rest would still count; under the defaults now, ICE alone would not.
  Those stay for an admin.
- It deletes nothing. The lights recheck takes the verdict off a vehicle,
  which is then a plain vehicle sighting. An officer sighting without a
  verdict is a stored picture of a passer-by with no reason on it, and
  deleting it cannot be undone. Labeled, it is treated as every sighting
  labeled "not police" is: off the map, the stats and every timeline but
  an admin's, where it shows as a false positive and counts as one in the
  police view's tally. It can still be looked at, and the label changed.
- The label is the rule's, not an admin's, and nothing stored tells the
  two apart. Each one is written to the worker's log with the sighting's
  id, camera, time and markings.

Not done: alerts. An edge that still lists ERO goes on alerting until it
runs this version; the API cannot hold those back. The other three-letter
words that decide alone (FBI, HSI, DEA, ATF, CBP) were not looked at;
nothing was reported against them.

## 2026-12-22 The health page answers "are the edge workers healthy?" and offers a new one

The owner asked that the health page make it clear whether the edge
workers are healthy; if so, how many are running, which cameras each is
processing and at what percent load; if not, a button to provision a
worker to take some of the load.

- **One verdict, at the top** (`api.health.fleet`). The workers are
  healthy when at least one is running, none has stopped, fails its
  watchdog self-check or is overloaded, and no enabled camera waits for a
  worker. Running is the rule that shares the cameras out
  (`edgeconf.LIVE_S`, three minutes), not the page's five-minute "late".
- **Percent load is the host's 5-minute load average over its CPUs**,
  from the report each heartbeat already carries, so no edge change or
  migration. 100% is every CPU busy. Overloaded is 90% or more, or under a
  tenth of memory free; 70% is shown as busy and is still healthy. The
  5-minute average rather than the 1-minute so that the verdict, and the
  button, do not come and go with one busy minute. A report older than
  five minutes is not held against a worker.
- **The cameras listed are the API's own record** of who holds what
  (`camera.agent_id`, else `camera.runner_id` while that worker runs),
  the same rows the sharing works on. A shared camera nobody holds is
  "being given to a worker" for three minutes after it was last read or
  changed (`last_seen_at`, `updated_at`) while any worker runs, since
  workers ask for cameras once a minute: a new camera, or a new worker
  taking its share, does not turn the page red. After that, or at once
  when no worker is running, it is waiting and is a problem.
- **The button adds a worker; it does not start a computer.** Nothing in
  AWS reaches a worker: each is a box that calls in with its key. So the
  button posts the next free id (`worker-N`) to `/edge/workers`, which
  shows the key once and the three commands that start it. The id is
  chosen when the page is drawn, so pressing twice or reloading the answer
  adds one worker, not two. The page sends the form once (`data-once`), as
  a browser that sent a double-click twice may show "already exists" in
  place of the key. Starting cloud machines from the API was not done: it
  would give the API's role the right to launch them and add a cost per
  press.
- **A new worker takes only cameras any worker may run.** The page says
  how many those are and how many are pinned, since a worker overloaded
  by pinned cameras is not helped by another worker.
- **A worker added and never started** is shown as "not started" and is
  not a problem of its own, or the page would stay red until the box is
  up. It is one when enabled cameras are pinned to it: nothing reads
  them. The `default` agent an API given `LECHUZA_AGENT_KEY` makes at
  startup is one such until an edge uses that key.
- **Workers are shown by id**, as on `/edge`, not by the name they report:
  that comes from the settings document they all share, so every worker
  would be "edge".
- The "Edge agents" table is gone: its columns are in the workers table.

## 2026-12-23 A camera's priority decides whose inference goes first

The owner saw a police vehicle pass the front gate that was not detected.
The worker was running two cameras, ten analysis threads, at 9 to 10 of 12
CPUs. The front gate's vehicle detection took about a second a frame and ran
0.9 to 1.0 times a second, where its settings ask for 2.5. Every other
analysis cuts its crops from those boxes. Why that vehicle was missed is not
known: the edge keeps no record of a vehicle it judged not police. The owner
asked that the front gate go first and that this be a setting.

- **Turns** (`edge/turns.py`). A fixed number of analyses run at once, over
  all cameras. A turn that frees up goes to the waiting camera with the
  highest `priority` (`high`, `normal`, `low`), and within one priority to
  vehicle and person detection first.
- **A turn is one model pass over a frame or one crop**, not a whole frame's
  crops, so a street full of people does not hold a turn for seconds. It is
  never cut short: a high-priority camera can still wait for one to end.
- **Nobody starves.** A waiter passed over for five seconds is owed a turn,
  and every other turn that frees up goes to the one owed the longest; the
  rest still go by priority. Were everybody owed a turn to go first, a queue
  longer than five seconds would be served in the order it formed, and on a
  host that far behind the priority would count for nothing.
- **A stopping camera does not wait.** Its analyses go on without a turn, as
  before there were turns: a worker ends after the frame it is on, and a wait
  for each crop of that frame would hold a restart or the agent's shutdown
  past their deadlines.
- **`agent.inference_slots`** sets the number; 0, the default, is half the
  CPUs less one and at least two (five on 12 CPUs). This limit applies with
  every camera at `normal` too.
- **Detection analyses the newest frame when its turn comes**, not the one
  it queued with.
- **The detector's boxes are kept as long as it takes.** The analyses that
  cut crops from them took boxes up to a second old. A detector that waits
  for its turn gives them further apart, and those analyses would stop in
  between. Boxes are now kept for twice what the slower of the last two
  frames took, wait included, and ten seconds at most. Older boxes show
  where things were, so a crop of something moving can miss it.
- **A box over a second old is used for lettering only.** Another vehicle or
  person may be in it by then. Lights and looks are judged over a track's
  frames, and a blue car, a dark one and another blue one passing through one
  old box came out as flashing blue lights. Those frames give no light or
  looks sample, and they count towards the flash window as a gap. Lettering
  read in one makes an event but tags no face as police, and a face found in
  one is linked to nobody: it may be a bystander's who took the person's place.
- **Parked cars are remembered for at least two detections.** The filter
  forgot a box after three seconds unseen, so with detection five seconds
  apart no car was ever parked, and each took turns from the camera that was
  already short of them.
- **The default is not sent to the edge.** An older edge refuses a camera
  with a key it does not know, so update the worker before setting `high`
  or `low`.
- **`inference_ms`** now includes the wait for a turn;
  `lechuza_inference_wait_ms` on the metrics endpoint shows the wait alone.

Not done: dating the detector's boxes by when their frame was captured and
dropping old ones. With detection slower than the one-second limit that
would leave the crops with no boxes at all.

Measured with the real detection and plate models on an 18-core Mac, one
front camera against seven busy ones, 12 seconds each: the front camera's
detection ran 4.4 times a second with no turns, 7.4 with five turns and
every camera at `normal`, and 10.2 with it at `high`. The others together
fell from 89 analyses a second to 53 and 42. A synthetic load on another
machine: it shows the direction, not what the front gate will get.

Priority moves work between cameras on one worker; it adds no capacity.

## 2026-12-27 The pages track law enforcement: who is shown what

The owner's direction: lechuza is to track police, ICE and other law
enforcement first. The public view shows only them. ALPR stays on in the
background so that a law enforcement plate identified later can be searched
for among the sightings already stored. Faces of passers-by are no longer
shown: only police faces and hot list hits.

One condition decides what a viewer is shown, `api.audience.shown_to`, and
every page that lists or opens a sighting applies it: the timelines, the
search, a plate's page, a camera's plates, a person's page, the gallery,
the tag pages, a sighting's own page and each of its pictures. A new page
has to ask for it to show anything to anyone but an admin.

- **A visitor is shown the police at work.** A vehicle the edge read police
  lettering on or saw flashing blue lights on, a State Police or public
  plate the edge counts as police, a plate an admin tagged `police`, an
  officer in uniform, and the face found on one once an admin confirmed it
  (as before). Everything else is a 404 by direct link.
- **An officer's own vehicle and an officer out of uniform are police
  sightings for accounts only.** The owner asked that the prestige plates
  (FOP, law enforcement officer, retired law officer, fallen officer, K9
  supporter) and a face matched to a person tagged `police` with no uniform
  in the sighting all be treated as police. They are, for every signed-in
  account: on the police view, the map and the search. They are not on any
  page a visitor can open. Those plates are on private cars, some a
  retiree's, a fallen officer's family's or a supporter's
  (`vision.govplates`), and a face out of uniform is a person off duty, so
  a public log of either shows where one person lives and when they come
  and go. That is not tracking police work, and it was left out of the
  public view on purpose; it is the one place this change does less than
  was asked. `api.police.PERSONAL_PLATE_REASONS` names the plate reasons,
  and a test holds it to `vision.govplates.OFFICER_PLATES`.
- **A prestige plate tagged `police` by hand stays off the public pages**
  when the edge counts its series as police: the verdict rests on the
  legend (`mark_government_plate` runs first), and the legend says the car
  is someone's own. A plate whose series the edge only tags, never counts
  as police, becomes a `plate` verdict when an admin tags it and is shown
  like any other tagged plate: the admin said this particular car is police.
- **A `user` account is also shown the plate hot list hits**, as before.
  It is no longer shown any other plate or face, so adding accounts for
  people who host a camera does not hand each of them a plate reader's
  search. `/plates` (the rules, which name plates that are not police
  plates) is an admin's page now.
- **Every plate and face is still collected and kept as before.** The owner
  chose to keep storing faces that match no one rather than drop them at
  ingest. Retention is unchanged: the camera's days for a sighting, the
  worker's for an unnamed face. Nothing was purged by this change. The
  about page says so to visitors.
- **A face hot list is a field on the person** (`identity.hotlist`,
  migration 0031), any person, with hits for admins only. A hit is a face
  sighting attached to someone on a list, read when the page is opened:
  no hit rows, so taking the person off the list takes their sightings off
  the page, and a sighting attached by hand counts like one the worker
  matched. Nobody else is shown the list's name, even on the page of a
  person they may open.
- **The profile of a person is an admin's.** Job, phone, email, consent
  note and notes were for any account; they are now left out for a `user`
  as they are for a visitor.
- **A sighting labeled Not police opens for admins only.** It used to stay
  reachable by its link. It is not a police sighting, so it is a 404 for
  everyone else like any other vehicle.
- **`/stats` and `/about` keep the counts of faces and plates.** They say
  how much the cameras collect and name nobody. The tables of the plates
  and faces seen most often do name them and are listed for admins only;
  the about page no longer names the most-seen plate and face. The police
  counts leave out the prestige plates, so they match what a visitor's
  police timeline lists.
- **The map shows anyone but an admin the police**, a visitor's without the
  sightings kept off the public pages.

Not done:

- A sighting's full frame is still shown with it. A police sighting's frame
  can have a bystander's face or another car's plate in it; cropping or
  blurring those is not in this change.
- Detection is unchanged. On a person the edge reads POLICE, SHERIFF, FBI,
  HSI, DEA, ATF, CBP, BORDER PATROL and the rest of
  `DEFAULT_PERSON_MARKINGS`, and ICE only beside another marking. On a
  vehicle it reads the local markings alone (`DEFAULT_MARKINGS`: NOPD,
  POLICE, SHERIFF, OPSO, LSP, STATE POLICE, STATE TROOPER), so an unmarked
  federal vehicle is a police sighting only once an admin tags its plate.
  A sighting is not yet filed under the agency it names.
- Faces that match no one are still stored. Dropping them at ingest and
  purging the ones on file would cut what is held about passers-by to
  what the hot lists and the police gallery need.

## 2026-12-28 Face hot list alerts are owed by the worker and sent by the edge

The owner asked for alerts on face hot list hits. A plate hit is found on
the edge, which holds the alert channels and alerts at once. A face is
matched minutes later by the worker in the cloud, which has no channels.

- **The edge sends it.** The worker records that an alert is owed
  (`face_alert`, migration 0032, `api.facealerts.record`). The edge that
  runs the sighting's camera asks at each heartbeat
  (`GET /v1/agent/face-hits`), queues a `FaceAlert` on its dispatcher and
  acknowledges it (`POST /v1/agent/face-hits/ack`). Every alert leaves by
  the channels already configured, with the same retries, and no webhook
  address or SMTP password moves to the worker. The other way round, the
  worker would need the alert channels and their secrets, would make
  outbound calls the cloud side does not make today, and would send
  nothing for an edge that keeps its channels in a config file.
- **Owed only for a fresh match.** A sighting the worker itself matched,
  not older than an hour, whose person has had no alert in the last ten
  minutes on any camera. A face attached by hand, a person listed after
  they were seen, and identities merged later owe nothing. An alert not
  collected within the hour is never sent.
- **Offered until acknowledged.** A lost acknowledgement means the alert is
  offered again; the edge remembers what it queued while it runs, so it is
  not sent twice. An edge that restarts in between sends it twice. That
  was preferred to marking it sent when handed over, which loses the alert
  if the answer never arrives.
- **A camera any agent may run** (`camera.agent_id` empty) has its alerts
  offered to the agent running it now (`camera.runner_id`), and to every
  agent only while none is. An agent that takes the camera over takes the
  alerts still owed with it.
- **The alert names the person.** Face hot list hits are for admins only
  on the pages. The alert is sent to the edge that runs the camera and
  leaves by that edge's channels, so whoever runs that edge and reads
  those channels learns the name and the list. That holds today, when the
  admin runs every edge, and has to be decided again before an edge is
  handed to anyone else. The edge's log records the list and the sighting,
  not the person.
- **No picture.** The crop was uploaded with the sighting and the edge does
  not look it up again; the link opens the sighting, for an admin.

Not done: an alert carries no count of the sightings the cooldown held
back, and an old API or an old edge sends none. An edge keeps asking an API
that answers 404, so the alerts start at the first heartbeat after the API
is updated, whichever of the two was updated first.

## 2026-12-29 An unnamed person on a face hot list is kept while they are listed

Review of the two changes above found that a person the worker had labeled
and nobody had named dropped off their list. The hourly purge deletes an
unnamed face `UNKNOWN_RETENTION_DAYS` (7) after its last sighting, and a
name was the only thing that stopped it. Someone listed to be caught the
next time they came by was forgotten if that took more than a week, and no
alert was owed when they came back. The owner chose to keep them.

- **The purge leaves anyone on a list alone**
  (`worker.face.purge_expired_identities`). The person's date is not
  cleared. It keeps counting from the last sighting, as for every unnamed
  face.
- **Off the list, the usual rule holds again.** Someone taken off a list
  more than `UNKNOWN_RETENTION_DAYS` after they were last seen is deleted
  at the next hourly purge. Clearing the date when a person is listed was
  the other way; it would have kept them for good after they came off the
  list, which is more than the about page promises.
- **The about page says so**, where it says how long an unnamed face is
  kept. To an admin the person's page says "kept while on a hot list" in
  place of the date. Anyone else who may open the page is shown no date:
  the list is not theirs to know of.

## 2026-12-29 A running edge deletes its expired events itself

`edge purge` was the only thing that deleted local events past their
`retention_days`, and no site ran it. The front gate box had kept every
event since 2026-11-09; its Docker disk filled (37 GB of face and plate
events, most of them from one busy street camera), the agent could no
longer write events, thumbnails or its health file, and it restarted itself
over the write errors while events were lost.

- **The agent purges at start and every hour** (`edge.retention.Purger`),
  with the same rule as `edge purge`: an event whose `expires_at` has
  passed is deleted, whether or not it reached the API. A record that
  cannot be read is kept.
- **A purged event leaves the send queue** (`EventSpool.forget`). Left
  there, the uplink would retry the missing directory for ever, and its
  backoff would hold back every other event.
- **An `expires_at` without a time zone is read as UTC.** `edge purge`
  stopped with a TypeError on one before.

`infra/edge/edge.sh setup --build` now builds under `lechuza-edge:building`
and moves `lechuza-edge:local` and `lechuza-edge:previous` only once the
build has succeeded. Before, it tagged the running image as `previous`
first, so a failed build followed by a retry left `previous` the same as
`local` and the way back was lost. A rebuild of the same image no longer
moves `previous` either.

Not done: nothing watches free disk space. A camera busy enough to fill the
disk inside its `retention_days` still fills it.

## 2026-12-30 A low disk makes the edge delete events the API already has

The front gate box was low on disk again a day after it began deleting its
expired events: 3.6 GB free of 59. Every event is kept `retention_days` (30)
with two full frames, sent or not. The 37 GB found on 2026-12-29 was about
1 MB an event, and its two cameras now make some 2,400 events a day, so 30
days of them is an estimated 75 GB. No amount of expiry fits that on the disk.

- **The agent makes room** (`edge.retention.make_room`), checking every five
  minutes. Under about 12.75% free it deletes the oldest sent events until
  15% is (at least 3 GB, at most 25 GB). Both marks sit above the 10% at
  which `/health` calls a worker low on disk.
- **Only events with a `.sent` marker go.** All of a sent event's pictures
  are in S3, so the site loses nothing. One not yet sent is never deleted
  for room, so a long enough API outage can still fill the disk.
- **Retention is unchanged** in the API, and is now the most, not the least,
  that a sent event is kept on the box. Lowering a camera's `retention_days`
  was the other way; it would have deleted the site's own copy sooner too.
- **The event's record is deleted before its marker.** An agent killed
  between the two would otherwise send the remains again as a new event.

Not done: the agent cannot see or clear Docker's images and build cache,
which share its disk. If they grow, it keeps fewer events to make up for it.

## 2027-01-01 Five camera priorities

The owner asked for `very_low`, `low`, `medium` (the default), `high` and
`very_high`, where a `very_high` camera gets every resource first and a
`very_low` one only what is spare. This replaces `high`, `normal` and `low`.

- **The two ends leave the "nobody starves" rule of 2026-12-23.** While a
  `very_high` camera waits, every turn that frees up goes to it. A `very_low`
  one is never owed a turn, so on a busy worker it may not be analysed at all.
  From `low` to `high` a camera that has waited five seconds is still owed one.
- **Cameras that share one of the two ends still owe each other turns.**
  Detection goes first within a priority, so without that rule three
  `very_high` cameras on two turns would run detection only, and no plates,
  faces or police.
- **An alert held by the cooldown does not wait for a turn.** The camera's
  supervision loop sends it. A plate, face or vehicle still being tracked is
  saved, and alerted on, only when its analysis next runs: until then the
  worker cannot tell that it has left.
- **A turn in progress is still never cut short**, so a `very_high` camera can
  wait for one to end.
- **`normal` is now `medium`**, and an edge config file may still say
  `normal`. Nothing stored changes: the default was never stored.
- **An older worker is sent `high` or `low`** for the two new levels. It would
  refuse a camera with a priority it does not know, and lose it at its next
  start. A worker that knows all five says so when it asks for its cameras
  (`priorities=5`).

## 2027-01-01 An edge config file's camera takes its priority from the registry

The owner cannot edit the config file on the edge host, and a camera listed
there had no priority setting on its page. An admin now sets one there, and
the worker takes it from the registry.

- **Priority is the one setting a file's camera takes from the registry.** The
  file still decides the connection, analytics, zones and thresholds.
- **The registry's goes ahead of the file's**; "as the edge config file says"
  on the page goes back to the file's. `medium` is stored for these cameras,
  since it has to go ahead of a file that says otherwise.
- **The camera is not restarted.** Its analyses queue at the new priority from
  the next one on.
- **It holds across a restart without the API**, from the saved registry.
- **A worker older than this keeps the file's priority.** The health page
  shows the priority each camera runs at.

## 2027-01-01 Every edge setting is kept by the API and set in the UI

The owner asked that no setting live only on an edge host. Two did: a worker
set up before workers took their settings from the API still ran from its
config file, and the plate, face and police settings of a camera had no form.

- **A worker that runs from a file offers it to the API** after every
  heartbeat (`POST /v1/agent/offer`): its settings, its cameras and the names
  of the secret values they refer to. No value is sent.
- **An admin takes it over on the edge workers page**, with one button.
  Nothing has to be done on the edge host, which `./edge.sh export` and a
  paste needed. The worker's key alone cannot do it: the cameras become rows
  with hosts an admin has not seen, and the settings reach every worker.
- **The cameras become cameras kept here, pinned to that worker.** The file's
  settings fill in what the settings document does not say; what it says
  stays, since it is every worker's. The worker's name stays its own.
- **Taking an offer gives the worker nothing of another's.** The offer is the
  worker's word, checked by its key alone. A camera it lists that is kept
  here already, or is another worker's, is refused. A camera that names a
  value already kept here is given names of its own, and alert channels that
  name one are left out, so the worker is never sent that value. A name counts
  as kept from when a camera or alert channel here refers to it: two workers
  may be taken over before either has sent its values.
- **Only the offer the page showed is taken.** The button carries its
  fingerprint: a worker may offer another at any heartbeat.
- **What an admin set here goes ahead of the file.** A priority, and a name
  and place saved on the camera's page, are kept through the take-over. A
  camera deleted here stays deleted and is left out, as is one already kept
  here for that worker; the rest of the file is still taken.
- **Only the file that was taken over counts as taken over.** A worker that
  later offers another stays on it until an admin takes that one over too. The
  note in its data dir (below) holds the file's fingerprint, so a file put in
  place of the one taken over is run from, and offered, again.
- **Only then does the worker send the values the file named**
  (`POST /v1/agent/values`). The API keeps a name that a camera or alert
  channel taken from the offer refers to and that it does not keep yet, and never replaces a value: another site's under the
  same name stays, and the worker goes on using its own for that name.
- **The worker then restarts without the file.** A note in its data dir
  (`taken-over.json`) says so; from then on the file only says where the API
  is and which variable holds the key. For the values the API keeps, the
  API's goes ahead of the worker's environment, so a password changed on a
  camera's page reaches it.
- **A camera's `alpr`, `face`, `police` and detector settings are typed as
  JSON on its page**, as the settings document is. The API checks the shape
  only: it does not carry the edge's code. The edge checks every value, and a
  camera it refuses keeps its last good settings.

What stays on an edge host: the API's address, the worker's key, where it
keeps its data, the image it runs (`infra/edge/env.example`), and a hot list
file of its own if it has one (`LECHUZA_HOTLIST_FILE`; a taken-over worker
goes on reading the one its file named). Hot lists made in the UI reach
every worker. A worker
cannot ask the API for its settings without the first two.
