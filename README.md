# lechuza

Multi-camera video analytics: an edge agent pulls RTSP from cameras on the
LAN, runs detection and tracking locally, and ships only event crops and
metadata to a FastAPI service with recognition workers. Raw video never
leaves the edge host. The design is in `docs/DESIGN.md`; choices made along
the way are in `docs/DECISIONS.md`.

## Status

Phases 1 and 2 are on the edge and verified against the camera: RTSP
ingest with reconnect, RF-DETR vehicle and person detection, fast-alpr
plate detection and OCR on the main stream, police vehicle detection from
lettering and lights, Norfair tracking, per-camera
zones, hot lists with an ignore list, Slack/webhook/email alerts, plate
format rules, parked-car suppression, and thumbnails only while something
is moving in frame. Models and hashes are in `docs/MODELS.md`.

Phase 3 is the cloud skeleton: a FastAPI service backed by Postgres
(pgvector/pg16 locally, RDS on AWS) and S3 (versitygw locally). The
edge posts events with an API key, uploads crops to S3 with presigned
URLs, spools to disk when the API is unreachable, and the pages (landing,
timeline, search, per-plate, per-camera, hot list hits) are served by the
API at http://127.0.0.1:8001/.

## Setup

```
brew install uv ffmpeg git-lfs docker   # macOS
git lfs install
export UV_PROJECT_ENVIRONMENT=.venv.nosync   # keeps the venv out of iCloud sync; see docs/DECISIONS.md
uv sync --extra edge --extra api
cp .env.example .env && chmod 600 .env     # LECHUZA_AGENT_KEY, LECHUZA_ADMIN_PASSWORD
```

## Run

```
docker compose up -d --build               # Postgres, S3, LocalStack, API on 127.0.0.1:8001
set -a; source .env; set +a
LECHUZA_API_URL=http://127.0.0.1:8001 uv run edge run --text-logs
```

The edge keeps no configuration. It is given the API's address and its key
and is sent the rest: its settings (edited at `/edge`), its cameras
(onboarded at `/cameras/new`) and the passwords they need, which the API
keeps in Secrets Manager and the edge holds in memory only. Any number of
edge workers can run; cameras that any worker may run are shared out among
those running, and a worker that stops has its cameras taken over
(`infra/edge/README.md`). `edge run --config edge.local.yaml` still runs
from a file (`edge.example.yaml`), for development and for trying a camera
without an API.

lechuza tracks the police and other law enforcement. Anyone can open the
pages without signing in, and who is asking decides what they list
(`api/audience.py`):

- **A visitor** is shown the police at work and nothing else: vehicles with
  police lettering or flashing blue lights, State Police and public plates
  the edge counts as police, plates an admin tagged `police`, officers in
  uniform, and an officer's face once an admin confirmed the sighting. Every
  other plate and face is a 404 by direct link, pictures included, and the
  search, the plate pages and the map find none of them.
- **An account** (`user` role) is also shown the police sightings kept off
  the public pages, and the license plate hot list hits (`/hits`). Those
  police sightings are a vehicle with an officer's prestige plate (FOP, law
  enforcement officer, retired law officer, fallen officer, K9 supporter:
  private cars) and a face attached to a person tagged `police` who was
  seen out of uniform. Both say where one person's own car, or one person
  off duty, was seen, so no visitor is shown them.
- **An admin** is shown everything. The cameras still read every plate and
  face, so that a vehicle or a person later identified as law enforcement
  can be looked up among the sightings already made; only an admin can
  list, search, map or open them, read the plate rules (`/plates`), or see
  the plates and faces that came back most on `/stats`.

A person in the gallery can be put on a **face hot list** from their page
(`identity.hotlist`). Every sighting attached to them is then listed under
`/hits` for admins only. An unnamed person on a list is not forgotten after
`UNKNOWN_RETENTION_DAYS` like other unnamed faces: the worker keeps them
until they are taken off the list, and `/about` says so.

When the face worker matches a new sighting to someone on a list, an alert
goes out on the same channels as plate hot list hits and police alerts.
The worker has no channels of its own: it records that an alert is owed
(`api/facealerts.py`), and the edge that runs the camera collects it at its
next heartbeat (`GET /v1/agent/face-hits`), sends it, and acknowledges it.
So the alert arrives within about a heartbeat (60 s by default) of the
match. It names the list, the person, the camera and the time, links the
sighting, and carries no picture. One alert is sent per person every ten
minutes however often they are seen, none for a sighting more than an hour
old, and none for a face an admin attached by hand. The alert names a
person the pages show to admins only, so it goes wherever that edge's
alert channels lead: keep those channels to people who may know. An edge
older than this change sends none until it is updated.

Anything hidden (the timelines' hidden view, hidden people on
`/identities`) needs an account, and a hidden sighting, picture or person
is a 404 for visitors by direct link too. Failed sign-ins
are limited to 10 per username and 30 per address in 15 minutes. Every change
(labels, plate rules, cameras, identities, deletes) needs an admin. Set
`LECHUZA_ADMIN_PASSWORD` in `.env` before the first start and sign in as
`admin` (or `LECHUZA_ADMIN_USER`); admins add accounts at `/users` with
the `admin` or `user` role (users are view-only for now). From a shell:
`docker compose exec api python -m api.users add <name> --role admin`
(also `passwd`, `role`, `delete`, `list`).

The map (`/map`) shows where a license plate, a person or the police were
seen over a period you choose (the last 24 hours, 7, 30 or 90 days, or any
From and To): one pin for each camera, sized by how many matching sightings
it logged, with the newest of them listed in the pin's popup. A camera
needs a latitude and longitude (its configuration page, or the edge config
file) to be drawn; sightings at one without them are counted and named
beside the map. The map opens on New Orleans and frames the cameras once
there are some to draw; set `LECHUZA_MAP_CENTER` to another
`latitude,longitude` to open it elsewhere.

Anyone may open the map. An admin may map plates, faces or the police.
Anyone else's map shows the police only: the server answers their request
for a plate or a person with the police sightings, a visitor's without the
ones kept off the public pages. A signed-in account sees each camera at its
coordinates. A visitor is not told where a camera is: the server sends
them each camera at the nearest point of a grid 0.01 degrees apart, and
the page draws the square of about a kilometre the camera is somewhere
inside. Cameras in one square share a pin. A visitor's map looks back 30
days, as a visitor's search does, and the lookup behind it is limited to
30 requests at once and then one every two seconds from an address.

The map is drawn by MapLibre GL JS, loaded from cdnjs, over OpenFreeMap's
basemap, the stack the Retina camera map uses; set `LECHUZA_MAP_STYLE` to
another MapLibre style URL to change the basemap. Both hosts see the
address of whoever opens the map, and the basemap's host sees which area
they looked at; neither is told anything about the sightings. The about
page says so.

A camera's latitude and longitude can be typed, or looked up from a street
address. The lookup is off until `LECHUZA_GEOCODER_URL` names the search
endpoint of a [Nominatim](https://nominatim.org) server, such as
`https://nominatim.openstreetmap.org/search`. Every camera form asks for
the camera's street address, which is kept with the camera and shown to
admins only. With a server named, an admin who saves a new address is shown
the form again with the place the server found and its latitude and
longitude filled in; nothing is stored until they save that. The address
goes to the server and is not logged by lechuza. With it go the
area the map opens on, so that a match near the site is preferred, and a
User-Agent that names lechuza. Before pointing it at the public server,
read its [usage policy](https://operations.osmfoundation.org/policies/nominatim/):
at most one request a second across the whole site, which the API keeps to;
an application that can stop using the server without a new release, which
unsetting the variable does; and no personal data, which is yours to weigh
for a camera at someone's home. A Nominatim server of your own takes the
same variable, and coordinates can always be typed instead.

Open http://127.0.0.1:8001/. A visitor gets the explanation page (also at
`/about`): what the site is, what it has collected and what it keeps. A
signed-in account gets the navigation page, with the timeline, search,
per-plate and per-camera pages, hot list hits and the camera registry
one click away. Cameras are onboarded at `/cameras/new`, one workflow for
every kind: pick the kind of camera, connect it (secrets are named by
environment variable on the edge host, never typed in), say where it is,
and choose what it looks for. A camera must have a location and a street
address, and belongs to the account that onboards it unless an admin names
another. Cameras are enabled or disabled at `/cameras`. Their settings are stored in the API's
database (RDS on AWS); the edge polls the registry with each heartbeat,
starts or stops streams accordingly, and restarts a camera whose settings
were edited at `/camera/<id>/config` or whose sign-in changed. A camera
given to another worker stops on the old one. An edge that starts while the
API is out of reach waits for it: it has nothing of its own to run from. On a plate's page you
can hide it, add it to a hot list, or mark it as an OCR error; the edge
picks those rules up with the next heartbeat too, and `/plates` lists
them with undo.
The edge keeps every event under `var/edge/<alpr|faces|police>/<camera>/<event>/` as
well; `uv run edge backfill` sends anything the API has not received
(for example events recorded before the API existed). A running edge
deletes local files past each camera's `retention_days` at start and every
hour after; `uv run edge purge` does it once by hand. When its disk runs
low it also deletes the oldest events the API already has, before their
retention has passed; an event still waiting to be sent is never deleted
for room. The API's retention job is `python -m api.retention` (the nightly task on AWS).

### Onboarding a Google Nest camera

Nest cameras set up in the Google Home app have no RTSP and nothing to
reach on the LAN. Google sends their video from its own servers over
WebRTC, set up through its Smart Device Management (SDM) API. The edge
handles this with code ported from
[nest-rtc](https://github.com/mwollenweber/nest-rtc). Everything is done in
the UI, as an admin: **Cameras → + onboard a camera → Google Nest camera**,
whose first step links to the Google account page (`/cameras/nest`).
Nothing is added to `.env` on either host.

1. **Device Access project and OAuth client** (once per Google account).
   Register at https://console.nest.google.com/device-access (one-time
   US$5, a personal Google account). In Google Cloud, enable the *Smart
   Device Management API* and create a *Web application* OAuth client
   with `https://www.google.com` as an authorized redirect URI. Then
   create a Device Access project with that client ID. Enter the project
   ID, client ID and client secret on the page and save. The API writes
   them to Secrets Manager (`lechuza/nest`) and never shows the secret
   again.
2. **Authorize** (once, and again to share more cameras). Follow the
   page's link to Google, sign in as the account that owns the cameras,
   tick the cameras, and paste back the address Google redirects to. The
   API exchanges the code for a refresh token and adds it to the same
   secret.
3. **Onboard.** The page lists the cameras Google shares. *Onboard* opens
   the usual onboarding steps with the camera picked and named, and the
   camera starts on the edge within one heartbeat.

The edge holds no Nest credentials and never sees a Google token: an SDM
access token can command every device on the account, thermostats and
locks included. The edge asks the API, with its agent key, to start,
extend and stop a WebRTC session for one camera
(`/v1/agent/nest/{camera_id}/...`); the API makes the call to Google and
returns only the SDP answer and session ID. The API serves only cameras
onboarded in the UI and assigned to that agent (or to no agent), and it
takes the device ID from the registry, never from the edge. A Nest camera
listed only in edge.local.yaml is refused (`NOT_ONBOARDED`); onboard it in
the UI instead.

Things to know:

- The edge needs outbound internet access, including UDP, for the video.
- Nest has one stream, so detection, plates and faces all read it.
- Sessions last five minutes and the edge renews them. Battery cameras
  cannot be renewed, so they reconnect every five minutes.
- Google allows 10 stream commands a minute per project and 5 per camera.
  The edge waits rather than exceed them.
- If the OAuth consent screen stays in *Testing*, Google expires the
  refresh token after 7 days. Publish the screen to avoid that, or repeat
  step 2 when the camera's health check starts failing.
- Locally the secret lives in LocalStack, whose free edition keeps
  nothing across a container recreate (`docker compose down`, or a
  changed localstack service). The page then shows *not connected*;
  repeat steps 1 and 2. Onboarded cameras keep their rows and resume once
  the account is connected again.

### Onboarding a Ring camera

Ring cameras and video doorbells offer no RTSP feed and nothing to reach on
the LAN. Their video comes from Ring's servers over WebRTC, as a *live
view* like the one the Ring app shows. Everything is done in the UI, as an
admin: **Cameras → + onboard a camera → Ring camera**, whose first step
links to the Ring account page (`/cameras/ring`). Nothing is added to
`.env` on either host.

1. **Sign in** (once per Ring account). Type the account's email and
   password. Ring then sends a verification code by text or email, or the
   account's authenticator app shows one; type the password again with the
   code. The password goes to Ring with that request and is kept nowhere.
   What Ring returns, a refresh token, is saved to Secrets Manager
   (`lechuza/ring`).
2. **Onboard.** The page lists the account's cameras and doorbells, wired
   ones first, including those another account shares with it. *Onboard*
   opens the usual onboarding steps with the camera picked and named, and
   the camera starts on the edge within one heartbeat.

The edge holds no Ring credentials. A Ring token can do whatever the Ring
app can, so it stays in the API. For each live view the edge asks the API
with its agent key (`POST /v1/agent/ring/{camera_id}/live`). The API serves
only cameras onboarded in the UI and assigned to that agent (or to no
agent), takes the camera's number from the registry, and answers with that
number and a ticket for Ring's signalling socket. The edge opens the socket
and sets the live view up itself, and the video comes to it from Ring. A
Ring camera listed only in edge.local.yaml is refused (`NOT_ONBOARDED`);
onboard it in the UI instead.

Things to know:

- Ring publishes no API for a camera owner's video. lechuza signs in and
  asks for a live view the way Ring's own apps do, as the open-source
  projects [python-ring-doorbell](https://github.com/python-ring-doorbell/python-ring-doorbell)
  and [ring-client-api](https://github.com/dgreif/ring) worked out. Ring
  does not support this and can change or block it without notice.
- It has been tested against a local stand-in for Ring's servers, not yet
  against a Ring account. See `docs/STATUS.md`.
- lechuza watches a camera by keeping a live view open. A camera on
  battery wakes for every live view and a constant one drains it within
  days, so this suits wired cameras. The Ring app may list each live view
  in the camera's history.
- Ring ends a live view after a while (about ten minutes). The edge opens
  the next one; expect a gap of a few seconds each time.
- Ring has one stream, so detection, plates and faces all read it. The
  edge asks for H264; a camera that sends only another codec will not
  connect, and the edge's log then names the codecs Ring offered.
- The edge needs outbound internet access, including UDP, for the video.
- The ticket Ring issues is for the whole account, not one camera. See
  `docs/DECISIONS.md` for what that leaves a worker's key able to do.
- *Disconnect* on the page forgets the sign-in here. Ring keeps it valid
  until lechuza's entry is also removed under *Control Center → Authorized
  Client Devices* in the Ring app.
- On AWS the host's role must be allowed the new secret: apply
  `infra/aws/terraform` once before connecting an account (`docs/DEPLOY.md`).
- Locally the secret lives in LocalStack, which forgets it when its
  container is recreated. The page then shows *not connected*; sign in
  again. Onboarded cameras keep their rows and resume.

### Adding an EarthCam webcam

EarthCam's public webcams stream HLS from `videos-N.earthcam.com`. The
playlist URL carries a token that expires, and the server answers 403
unless the request carries the camera's page as Referer. The `earthcam`
adapter fetches the camera's page each time a reader opens, takes the
current playlist URL from it, and opens that URL with the page as Referer.
Nothing secret is involved and nothing goes in `.env`. EarthCam owns these
feeds; use them only as its terms or its permission allow.

Onboard it at `/cameras/new`: choose **EarthCam webcam**, paste
the camera's link (with its `?cam=` part, for example
`https://www.earthcam.com/usa/louisiana/neworleans/bourbonstreet/?cam=bourbonstreet`),
and pick the agent that should run it. The edge starts it within one
heartbeat; nothing changes on the edge box. Face recognition starts
unticked, police detection ticked.

It can also be listed in `edge.local.yaml` with the path of its page under
`www.earthcam.com` and its `cam` name (the `?cam=` in its link). EarthCam's
own Louisiana listing has four New Orleans cameras, all at the Cat's Meow,
Bourbon St and St Peter St:

```yaml
  - id: nola-bourbon
    name: Bourbon St at St Peter (EarthCam)
    adapter: earthcam
    page: usa/louisiana/neworleans/bourbonstreet
    cam: bourbonstreet            # street view across the intersection
    analytics: {alpr: true, police: true, face: false}
  - id: nola-catsmeow-balcony
    name: Cat's Meow balcony (EarthCam)
    adapter: earthcam
    page: usa/louisiana/neworleans/bourbonstreet
    cam: catsmeow2                # the same corner from the bar's balcony
    analytics: {alpr: true, police: true, face: false}
  - id: nola-catsmeow-karaoke
    name: Cat's Meow karaoke (EarthCam)
    adapter: earthcam
    page: usa/louisiana/neworleans/bourbonstreet
    cam: catsmeowkaraoke          # indoors, the stage: no vehicles
    analytics: {alpr: false, police: false, face: false}
  - id: nola-catsmeow-stage
    name: Cat's Meow stage cam (EarthCam)
    adapter: earthcam
    page: usa/louisiana/neworleans/bourbonstreet
    cam: catsmeow                 # indoors, the bar floor: no vehicles
    analytics: {alpr: false, police: false, face: false}
```

Things to know:

- EarthCam has one stream per camera, so detection, plates, police and
  faces all read it. These four are 1920x1080 at 20 or 30 fps.
- HLS delivers a segment at a time, faster than real time. The adapter
  hands frames out at the pace of their timestamps, so the workers see
  the stream as they would a camera's. The video runs several seconds
  behind real time.
- Face recognition is off on EarthCam cameras unless `analytics.face` is
  set, because they watch public places full of passers-by.
- Measured on 10 minutes of each camera in daylight on 2026-12-09:
  vehicles on the street cameras were a median 311 to 392 px tall, and the
  police text reader read their lettering (phone numbers, company names).
  There were no police markings or lights on 37 to 88 vehicle tracks per
  camera. One plate was partly readable. Faces on `bourbonstreet` reached
  104 px for people walking close under it; faces on `catsmeow2` stayed
  under 23 px.
- The two indoor cameras run no plate, police or face analytics. There
  are no vehicles, and the stage decor gives false plate and person
  detections. Police detection indoors could look only for lettering on
  people (`police.personnel`), and a bar patron in a POLICE or SECURITY
  costume would be stored and sent as an officer, with a crop of their
  body. No police were seen indoors in the test, so only object
  detection and its thumbnails run.
- The page metadata titles `catsmeow` "Las Vegas Karaoke Cam", while
  EarthCam's listing places it in New Orleans; check its view before
  relying on its location.

### Reading a YouTube live stream

A public YouTube live stream can be a camera. Onboard it at
`/cameras/new`: choose **YouTube live stream** and paste the stream's
link, or its video ID. It can also be listed in the edge config file
(`edge.local.yaml`):

```yaml
cameras:
  - id: street-view
    name: Street view (YouTube live)
    adapter: youtube
    video_id: xqdukYhcGEU   # the v= part of the watch URL
    max_height: 1080        # tallest rendition to read
```

Things to know:

- There are no credentials. The stream must be public and live; a
  finished broadcast or an ordinary video is refused.
- The edge asks `www.youtube.com` for the stream with
  [yt-dlp](https://github.com/yt-dlp/yt-dlp) and reads HLS video from
  `*.googlevideo.com`, so it needs outbound HTTPS and Google sees the
  edge's address.
- Face recognition is off unless asked for: set `analytics.face: true`
  in the config file, or tick the box on the form, which starts unticked
  for a YouTube stream.
- One rendition is read, so detection, plates and faces all use it.
- Face recognition is off unless `analytics.face: true` is set in the
  config file, as for EarthCam. The onboarding form has its own
  checkbox, which is ticked by default.
- Frames trail the scene by tens of seconds (not measured), as HLS
  does, and event times are the time a
  frame was decoded.
- YouTube refuses addresses it takes for a bot ("Sign in to confirm
  you're not a bot"), data centre addresses above all. The camera's
  health then reports the refusal and the edge asks again after 30 s,
  doubling up to 15 min.
- YouTube changes its player often. If streams stop resolving, raise the
  `yt-dlp` version in `pyproject.toml` and rebuild the edge image.

### Metrics, hot lists and ports

Metrics are at http://127.0.0.1:9100/metrics. Logs are JSON lines on
stderr; `--text-logs` gives a readable format and `--run-for 60` exits
after a test run.

Hot lists live in `hotlist.yaml`; the agent reloads it on change. The
same file's `ignore:` list names plates to drop before tracking. A hot
list hit is sent to the channels under `alerts:` in the config: Slack
incoming webhook, a generic JSON webhook, or email. URLs and SMTP
passwords come from the environment variables named in the config. The
same channels carry police vehicle alerts from cameras that opt in; see
below.

Host ports default to 8001 (API), 5433 (Postgres), 9000 (S3) and 4566
(LocalStack) so they do not collide with other projects; set
`LECHUZA_API_PORT`, `LECHUZA_DB_PORT`, `LECHUZA_S3_PORT` or
`LECHUZA_LOCALSTACK_PORT` in `.env` to change them, and keep `api.url` in
edge.local.yaml in step. Crops are stored in the `s3data` volume, so they
survive restarts; `docker compose down -v` deletes them with the database.

## Faces

Turn on `analytics: {face: true}` for a camera (detection must stay on;
faces are found inside person boxes). The edge writes one person event per
face track; the worker (`docker compose` service `worker`, or
`python -m worker.face`) embeds the crop and matches it against the
identities on `/identities`. Enroll people there from JPEG photos, attach
names and notes, merge duplicates, or reassign a sighting. Unknown faces
are not kept unless a camera's configuration page has "group unknown
faces" on; see docs/DESIGN.md for what that means.

Face pictures too small, too blurred or too obstructed to identify are
kept off the timeline and are never matched. Faces that look like a
child's (estimated under 18 by default) are kept out too: off the
timeline, out of every identity, and never matched or enrolled. An admin
sees what was excluded, with the measurements, and sets the limits at
`/faces/excluded`.

## Police vehicles

Police vehicle detection is on by default; `analytics: {police: false}`
turns it off for a camera. It needs detection on and the main stream open:
a camera without them leaves it off unless the config asks for it, which
is then refused. For every vehicle the detector finds, the
edge cuts the vehicle out of the main stream, reads the lettering on it
with RapidOCR's PP-OCRv6 models and compares the words with
`police.markings` (NOPD, POLICE, SHERIFF, OPSO, LSP, STATE POLICE and
STATE TROOPER by default; a phrase matches its words read together on one
line), and
measures the largest solid patch of bright blue in a lamp's colour along
the roof of the crop: deep, saturated blue, not the paler blue of the sky
mirrored in a windscreen or in silver paint. (Blue of any shade is measured
beside it as evidence: a pass whose paler blue went on and off is logged,
"outside a lamp's colour: not lights", and is not an event.) When the
vehicle leaves frame the pass is judged: lettering
on the vehicle read in at least two frames decides, and without it only a
blue patch that went on and off at least three times within twelve
analysed frames (a strobe, not paint or a reflection) does, and only when
it is a light bar's: at its peak the blue covered a fifth of the roof band
(`police.lights.min_bar_fraction`), or red flashing by the same test
covered a twentieth of it beside a smaller blue (`min_red_fraction`); red
that stays lit, or is dimmed once by someone walking past, is paint. A small blue dot going on and
off with no red is the lit Uber or Lyft sign on a dashboard; it is logged,
"a beacon, not lights", and is not an event. Two more things keep those
signs out: a lamp's blue stops at hue 122 (`police.lights.max_blue_hue`),
below the violet of a Lyft sign, and flashing blue never makes police a
vehicle that UBER or LYFT (`police.lights.unless`) was read on in as many
frames as lettering needs (`police.min_marking_frames`). Nothing else
makes a police vehicle. A police vehicle becomes a vehicle
event with the crop, tagged `police`, `vehicle` and with each word read,
shown with its evidence on the timeline's "police" view and found by searching for
`police` or `nopd`. Other vehicles leave no record. Make and model are not
recognised: the card shows the detector's label (car, truck) as context.
Admins mark a card Police or Not police, so the view's accuracy figure
measures the detector. A card marked Not police stays on the admin's
timelines only; visitors and view-only accounts no longer see it there, and
its own page is a 404 for them.

A plate can be labeled too: tag a plate `police` on its page and every
sighting of it, stored or still to come, is a police vehicle sighting
("plate tagged police"), with no lettering or lights needed. Take the tag
off and they are plain plate reads again.

The plate itself can say it too. With plate recognition on, the edge reads
what is printed on the crop of every plate it reports
(`alpr.government`, on by default) and names two Louisiana series that only
government vehicles carry: a State Police plate, which reads STATE POLICE
under a troop letter and a car number, and a public plate, six digits with
PUBLIC stacked to the left. A sighting of either is tagged
`state police plate` or `public plate` and, by default, is a police vehicle
sighting ("State Police plate", "public plate"). A State Police serial is
shorter than `plate_rules.min_chars` allows; it is kept when the plate
reads STATE POLICE. The crop is padded, so a dealer's frame or a sticker
can read STATE POLICE beside an ordinary plate: that sighting is tagged
`state police plate` but is police only when the serial is a letter and a
car number. Of the text on the crop, the event keeps only the lines the
kind rests on.

A public plate is on every government vehicle, a water board truck or a
school bus as well as a patrol car, so two things undo that half: take
`public` out of `alpr.government.police` and public plates are tagged but
never police, or tag one plate `not police` on its page and its sightings,
stored and later, stop being police sightings. The stacked PUBLIC is hard
for the text reader, which finds lines: three of its letters read in order
beside six digits count. `public_serial_alone: true` lets six digits
decide with nothing read; other states' plates are six digits too. This
was tested on drawn plates, not yet on camera footage.

The same reading names Louisiana's prestige plates for police officers and
their supporters. Each has a two-letter prefix stacked beside the number
and a legend along the bottom:

| Plate | Prefix | Legend | Tag | Police by default |
| --- | --- | --- | --- | --- |
| Fraternal Order of Police | `FP` (`FB` motorcycle) | FRATERNAL ORDER OF POLICE | `fop plate` | yes |
| Commissioned Police Officer | `LO` | LAW ENFORCEMENT OFFICER | `law officer plate` | yes |
| Retired Law Officer | `RL` (`RO` motorcycle) | RETIRED / LAW OFFICER | `retired officer plate` | yes |
| Family of Officer Killed | `PD` | GONE BUT NOT FORGOTTEN | `fallen officer plate` | no |
| K9s4COPS | `CK` | SUPPORTING LAW ENFORCEMENT K9 UNITS | `k9s4cops plate` | no |

These are on officers' own vehicles, not marked units. The family and K9
plates are not an officer's, so they are tagged but not police unless the
camera lists `fallen_officer` or `k9s4cops` under `alpr.government.police`.
Members' plate frames carry the same words, so like STATE POLICE a legend
makes a police sighting only when the serial is the prefix and the series'
four digits, three on a motorcycle. When the plate reader drops the stacked
prefix, the digits count only if the prefix was read on the plate crop.

Nothing is sent about a police vehicle unless the camera has
`police: {alert: true}`. Then each police vehicle event goes to the
channels under `alerts:`, the ones hot list hits use, with the camera, the
words read (or "flashing blue lights"), the score and a link to its event
page at `<api.public_url or api.url>/event/<id>`; the webhook's
`X-Lechuza-Event` header is `police.vehicle`. The link works once the edge
has uploaded the event, usually within seconds. A unit parked in view with
its lights on would otherwise page on every pass of the tracker, so after
an alert the camera stays quiet for `police.alert_cooldown_s` (10 minutes
by default): the events in between are stored and shown as usual, and
when the cooldown ends the newest of them is sent, saying how many more
were held back (also when the edge stops). Set the cooldown to 0 to alert
on every event. The edge still logs every police vehicle at WARNING, and
`lechuza_police_alerts_total` counts what was sent and
`lechuza_police_alerts_suppressed_total` the held events dropped for a
newer one, so the two add up to the police events (bar one still held).

A third signal, off by default, is evidence only: `police.appearance` runs
a small CLIP image encoder (TinyCLIP-ViT-39M-16, MIT, 155 MB, about 20 ms
per crop) over each vehicle crop and a linear head says how much it looks
like a police unit. Run `edge fetch-models --config edge.yaml` once first;
the agent itself never downloads anything and refuses an encoder whose
hash is not the pinned one. The score is recorded on a vehicle the
lettering or the lights made police, with a "look-alike" badge when its
median reaches `threshold` (0.9). Looks alone never make a police vehicle
(since 2026-12-07): the shipped head is zero-shot, made from text prompts,
and on public photos it flagged about 83% of police vehicles while also
flagging about one in six civilian Explorers, Tahoes and Chargers. It
cannot read a badge, tell an agency, or know a plain Camry is an
unmarked unit. A head trained on the crops you label Police / Not police
(`scripts/police_head.py train`) measured markedly better with as few as
20 labels of each kind; see `docs/DECISIONS.md`.

## Police personnel

With `analytics.police` on, the edge also looks at every person the
detector finds (`police.personnel`, on by default; `enabled: false` keeps
police detection to vehicles). It cuts the person out of the main stream
and reads the lettering on them with the same text reader, comparing the
words with two lists. Words under `police.personnel.markings` (NOPD,
POLICE, SHERIFF, OPSO, FBI, HSI, DEA, ATF, CBP, TROOPER, BORDER PATROL and
FEDERALAGENT by default) count alone, so a vest that reads only "POLICE"
counts. BORDER PATROL counts when the two words are read together on one
line, and FEDERALAGENT is "FEDERAL AGENT" as the reader often returns it,
joined. Words under `paired` (ICE, AGENT, SWAT, MARSHAL, FEDERAL, DEPUTY
and SRT) count only beside a second marking read on the person in the same
frame, so "POLICE ICE" on a vest counts and "ICE OUT" on a shirt does not.
ERO, an arm of ICE, is on neither list: on street cameras those three
letters were read off things that are not police. The worker labels "not
police" the stored officer sightings that rest on it alone, hourly
(`api/police_recheck.py`). A marking read in at least two frames makes the person
police when they leave frame. A marking read beside one of the words
under `unless` (ABOLISH, DEFUND, MELT, STOP and two more) is a slogan and
counts for nothing, so a shirt that reads "ABOLISH ICE" is not an agent.
A word under `unless_before` (NO, NOT, ANTI) cancels only the marking it
stands right before: "NO ICE".

A person judged police becomes an `officer` event with the body crop,
tagged `police`, `human` and with each word read, shown on the timeline's
"police" view beside police vehicles; `/tag/vehicle` and `/tag/human` list
each kind. The crop is not matched to anyone. People who
are not judged police leave no record from this worker. A face seen on
that person is stored as the face sighting it would have been anyway, now
carrying the verdict and linking to the officer event as its evidence.
Admins see the verdict at once. Nothing else changes until an admin
labels the face, or the officer event, Police: then the face is tagged
`police`, `human` and the words read, visitors are shown it, and the person the
face worker matches it to is tagged `police` for as long as one confirmed
sighting of theirs is kept. The verdict is on the clothing, not the face. To carry it, a face
event waits until its person leaves frame, at most
`police.personnel.face_hold_s` (60 s).

Admins mark an officer or a face Police or Not police. A label on an
officer event is copied to the faces found on that person. An officer
event marked Not police leaves visitors' timelines, as a vehicle does.
Deleted or expired, it takes the verdict off the faces linked to it that
no admin confirmed. A face
marked Not police stays where it was and loses the badge and the tags the
verdict put on it, and its person loses the `police` tag unless another
sighting still carries it. A tag an admin added by hand is never removed.

Uniforms, tactical gear and marked plain clothes are a second signal, off
by default: `police.personnel.looks` scores each person crop (and its
torso, for the look named `badge`) with the CLIP encoder
`police.appearance` uses and one linear head per look, shipped in
`vision/heads/`. Run `edge fetch-models --config edge.yaml` once first.
Since 2026-12-22 the heads are trained on labelled crops cut from 1,812
press and agency photographs: 3,112 of officers and 1,291 of civilians
(`scripts/person_set.py`, then `scripts/police_head.py train --set`). On
photographs held out, 86% of the officers reach the 0.9 threshold for at
least one look and 2.0% of the civilians do. The heads made from text
prompts that shipped before reached it for 94% and 30%. `badge` now means
plain clothes marked as law enforcement: a badge on the belt or on a
chain, an agency polo, a raid jacket.

These numbers come from photographs, which are sharper and closer than a
camera's view, and the labels were made by Claude and not reviewed by a
person. The one check on camera footage is that none of 126 people seen by
a front-gate camera, all civilians, reached the threshold. No footage of
an officer has been scored. A flat olive image scores 0.89 as a uniform
and 0.90 as tactical gear, so olive or camouflage clothing may match. A
camera also sees far more civilians than officers, so even 2% is many
wrong matches, and reporters in helmets, respirators or PRESS vests are
among them. For those reasons looks stay evidence only by default,
recorded on a person the lettering made police. `looks: {decide: true}`
lets a look whose median reaches `threshold` over at least `min_samples`
crops make an officer event with no lettering ("looks only" on the card);
expect false positives. The method and every measurement are in
`docs/DECISIONS.md` (2026-12-22).

Known limits. Lettering is whatever the reader can read at that distance:
a word on a costume, a security guard's "AGENT" or "SECURITY POLICE"
jacket, or a sign held in front of a person counts the same as a duty
vest. A plain-clothes officer with no visible lettering is not found.

Each officer event goes to the channels under `alerts:` by default
(`police.personnel.alert: true`; nothing is sent while `alerts:` lists no
channels, and `alert: false` turns it off per camera). An alert carries
the camera, the words read (or the look
that decided, "no lettering"), the score, the body crop and the link to
its event page; the webhook's `X-Lechuza-Event` header is
`police.officer`. `police.personnel.alert_cooldown_s` (10 minutes by
default) works as it does for vehicles and is counted separately, so a
unit parked in view does not hold back an alert about agents on foot.
`lechuza_personnel_alerts_total` and
`lechuza_personnel_alerts_suppressed_total` count what was sent and what
the cooldown dropped. An alert carries the same false positive risk as
the event behind it, sooner: it goes out before an admin can label it.

## Deploying

See `docs/DEPLOY.md`: the database, API and workers go to AWS (one small
EC2 host and RDS, Terraform and scripts in `infra/aws/`) while the edge
stays on the camera's LAN, and every secret lives in Secrets Manager
(LocalStack locally).

## Checks

```
make check                       # ruff, ruff format, pylint, mypy, pytest
uv run pytest                    # unit tests; API tests need Docker for a throwaway Postgres
uv run pytest --live tests/live  # read-only tests against the camera
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same `make lint`,
`make typecheck` and `make test` on every pull request and push to `main`,
and also checks the infrastructure files (Terraform fmt and validate,
shellcheck, the Caddyfile in both TLS modes, the Compose files) and builds
the api, worker and edge images. Only the live camera tests are left out.

## License

Lechuza is under the [Lechuza Community License 1.2](LICENSE). It is
source-available, not open source: you may use, change and share it for
free for noncommercial purposes, as long as you credit it and keep the
same terms. The author may revoke the license at any time, for anyone
or for everyone (section 6.6). No law enforcement agency may use it (including police
departments, sheriff's offices, fusion centers such as LA-SAFE, DHS and
ICE), nor anyone working for one or knowingly passing it or its output
to one. No surveillance company may use it either (section 1.11): a
business that makes, sells or runs systems for watching, identifying or
tracking people or vehicles, that trades in what such systems collect,
or that supplies law enforcement with surveillance tools or footage;
nor anyone working for one or passing it or its output to one. Project
NOLA, Flock Safety, LA-SAFE and DHS are barred by name (section 1.10),
and so is every person who is one of their employees, agents or
contractors (section 1.13). Running it as a site
open to the general public is allowed, and so is news reporting by any
news organization. For commercial use, ask
the author.

The site asks for the same: every page opens on a banner, and shows
nothing else until its reader accepts the license and confirms they are
not law enforcement or a surveillance company, nor working for either or
for any of the parties named above (`docs/DECISIONS.md`, 2026-12-10,
2026-12-11 and 2026-12-22).
The full text is served at `/license`.

The models it downloads at run time keep their own licenses, listed in
`docs/MODELS.md`; some are for non-commercial use only.
