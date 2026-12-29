# Multi-Camera Video Analytics Platform: Design Document

Nov 4, 2026 · Matthew Wollenweber

## Purpose and scope

The platform pulls RTSP video from multiple IP cameras, runs automatic license
plate recognition (ALPR) and face recognition on the frames, and presents the
results in a Python web app hosted on AWS. The first camera is the Dahua
DH-SD3C405DB-GNY-AW-PV at 192.168.86.52 (H.265
main stream 2560x1440 at 25 fps, sub stream 704x576 at 25 fps, RTSP on 554
with Digest auth, CGI and ONVIF enabled). Everything runs locally first with
Docker Compose; the same images deploy to AWS unchanged.

The controlling design decision is that raw video never leaves the edge. An
edge agent on the camera's LAN decodes the stream, runs detection, and ships
only event crops and metadata to AWS. This is forced by the network (the
camera sits on home Wi-Fi behind NAT, so AWS cannot pull RTSP from it) and it
is also the data-minimizing choice: the cloud holds a few kilobytes per event
instead of 5 GB per camera per day.

### Goals for v1

- Ingest from N cameras over RTSP, with Dahua CGI/ONVIF used for discovery and
  health only.
- Detect vehicles, localize plates, and OCR them into plate reads with
  confidence scores.
- Detect faces, compute embeddings, and match them against an enrolled
  gallery of consenting subjects.
- Web UI to manage cameras, watch the latest frame per camera, browse an
  event timeline, and search events by plate text or by face.
- One `docker compose up` brings up the full stack on a laptop against the
  real camera; Terraform deploys the same containers to AWS.

### Non-goals for v1

- Continuous cloud recording (NVR). Clips are stored only around events, and
  only at the edge unless explicitly uploaded.
- PTZ auto-tracking or any camera control beyond health checks.
- Identifying unknown faces. Faces that do not match the enrolled gallery are
  logged as "unknown" with no persistent embedding.
- Multi-tenant access or a public-facing deployment.
- Audio.

## Requirements

The system must run one camera at 5 to 10 analyzed frames per second on a
laptop CPU, and scale to a handful of cameras by adding edge hosts, without
changing the cloud side.

### Functional

| ID | Requirement | Acceptance test |
|----|-------------|-----------------|
| F1 | Register a camera by RTSP URL, with optional Dahua CGI credentials for health and snapshot | Camera appears in the UI with model, firmware, and last-seen time pulled from magicBox.cgi |
| F2 | Pull the sub stream (704x576) for detection and the main stream (2560x1440) only for event crops | Edge agent logs two RTSP sessions per camera; crops are from the main stream |
| F3 | Detect vehicles and read plates | A known plate in the test clip is read correctly in 9 of 10 passes |
| F4 | Detect faces and match against an enrolled gallery | An enrolled face in the test clip matches above the threshold; a non-enrolled face is labeled unknown |
| F5 | Deduplicate: one event per track, not one per frame | A car passing through the frame produces one plate event, not 25 |
| F6 | Event timeline with filters by camera, time, type, plate text, and enrolled subject | Query returns within 1 s for 100k events |
| F7 | Enroll a subject from uploaded photos; delete a subject and all derived embeddings | Deletion removes the gallery entry, its embeddings, and marks past matches as unlinked |
| F8 | Retention jobs delete crops and events past the configured window | A crop older than the window is absent from S3 and the database |

### Non-functional

- Edge agent restarts cleanly after Wi-Fi drops and camera reboots; no manual
  intervention.
- Cloud side is stateless except for Postgres and S3, so any task can be
  replaced.
- All inference runs on CPU with ONNX Runtime by default; GPU is an optional
  capacity add, not a dependency.
- Python 3.14 across edge and cloud. onnxruntime 1.31 ships cp314 wheels and
  opencv-python ships abi3 wheels that cover 3.14; fast-alpr requires 3.10 or
  newer. insightface builds from source, so if it fails to build on 3.14, pin
  3.12 for the worker image only.
- Infrastructure is Terraform; application config is environment variables;
  secrets are in AWS Secrets Manager, never in images or repo.

### Data-handling constraints

- Raw video stays on the edge host. Only event crops (JPEG, a few hundred KB)
  and JSON metadata go to AWS.
- Face embeddings are stored only for enrolled subjects. Unknown faces produce
  an event with a crop and a transient embedding used for matching, then the
  embedding is discarded.
- Default retention is 7 days for crops and 30 days for event metadata,
  configurable per camera.
- Every event records which camera, model version, and threshold produced it,
  so a false match can be traced.
- InsightFace pretrained models (buffalo_l) are licensed for non-commercial
  research only; fast-alpr and its models are MIT. This platform is a research
  build, so that fits, but it rules out any commercial use without swapping
  the face models.

## Architecture overview

An edge agent on the camera's LAN does all the video work and pushes small
artifacts outbound to AWS; the cloud side is a conventional FastAPI service, a
queue, workers, Postgres, and S3. Nothing in AWS holds a video stream or
connects back to the camera.

The edge agent pulls RTSP from the camera, posts events to the API through the
ALB with an API key, and PUTs crops straight to S3 with presigned URLs. The
API enqueues recognition jobs; the worker reads the crop from S3, runs ALPR or
face matching, and writes results to Postgres, where the HTMX UI reads them.
Operators reach the same ALB through Cognito with MFA.

### Alternatives considered

- Cloud-pull over a VPN (WireGuard or Tailscale from a VPC host to the LAN)
  would let Fargate decode RTSP directly. Rejected for v1: it moves 5 GB per
  camera per day across home Wi-Fi and the internet, needs a GPU or large CPU
  task running 24x7, and puts raw video in the cloud for no gain.
- Kinesis Video Streams with the GStreamer kvssink producer on the edge.
  Workable, and worth revisiting if continuous cloud recording becomes a goal,
  but the producer SDK is C++/Java with a thin Python story, and KVS adds cost
  and a second ingest path without helping the ALPR or face pipeline.
- Amazon Rekognition for faces and text. Rejected: it would ship every face
  crop to a third-party model, offers no plate-specific recognition, and gives
  no control over model version or threshold. Self-hosted ONNX models keep the
  pipeline inspectable.

## Components

Five deployable units share one Python package (`vision/`) so the edge and the
cloud run the same detection and recognition code. The edge does detection,
tracking, and cropping; the cloud does recognition, storage, and the UI.

| Component | Runs where | Stack | Responsibility |
|-----------|-----------|-------|----------------|
| Edge agent | Host on the camera LAN (laptop for testing, a small x86 mini PC for production) | Python 3.14, OpenCV/FFmpeg, ONNX Runtime, Norfair | Pull RTSP, sample frames, detect vehicles/plates/faces, track, pick the best crop per track, upload crop, post event |
| API | ECS Fargate | FastAPI, Pydantic v2, SQLAlchemy 2, Alembic | Camera and agent registry, event ingest, presigned S3 uploads, subject enrollment, search, auth |
| Workers | ECS Fargate (CPU), optional GPU capacity | fast-alpr, InsightFace buffalo_l, ONNX Runtime | Consume SQS jobs: plate OCR, face embedding and gallery match, write results |
| Web UI | Served by the API | Jinja2 + HTMX | Camera list, latest thumbnail per camera, event timeline, search, enrollment |
| Storage | RDS Postgres 16 + pgvector, S3 | | Events, tracks, subjects, embeddings; crops and optional clips |

### Edge agent

One process per host, one thread per camera. Per camera it opens the sub
stream (704x576) over RTSP/TCP and decodes with OpenCV's FFmpeg backend,
sampling every 3rd to 5th frame for roughly 5 to 8 fps of analysis. A single
YOLO ONNX detector finds vehicles and people; fast-alpr's
yolo-v9-t-384-license-plate-end2end localizes plates inside vehicle boxes;
InsightFace's SCRFD detector finds faces inside person boxes. Norfair tracks
each object across frames so a car crossing the frame becomes one track, not
25 detections. When a track ends, or after a configurable dwell time, the
agent picks the sharpest, largest crop, re-grabs that region from the main
stream (2560x1440) if the stream is open, and emits one event. The crop goes
to S3 through a presigned PUT; the event JSON goes to the API. The agent also
writes a 320px thumbnail of the latest sub-stream frame, by default only
while a vehicle or a person is in frame and at most every 10 seconds
(`thumbnails: on_detection` with `thumbnail_triggers`; `always` restores
the periodic live-ish view, `off` disables it), so the UI can show the
latest sighting without any video crossing the internet. (Changed
2026-11-04 from an unconditional 10-second thumbnail at the owner's
direction.)

Camera adapters sit behind one interface: dahua (CGI for getSystemInfo,
snapshot, and health; RTSP for video), onvif (python-onvif-zeep for
GetStreamUri and discovery), and generic (a bare RTSP URL). The agent pulls
its camera list from the API on start and every 60 seconds, so adding a
camera in the UI needs no edge redeploy.

The edge keeps a 60-second ring buffer of the sub stream on local disk. A
clip is written only when an event fires and the camera's save_clips flag is
on, and it stays on the edge host unless an operator requests it from the UI.

### Workers

Two SQS queues, one per job type, each drained by the same worker image with
a `--job` flag. `alpr.read` runs fast-plate-ocr (cct-xs-v2-global-model) on
the plate crop and writes the text, per-character confidence, and a
normalized form for search. `face.match` runs ArcFace (buffalo_l w600k_r50)
on the aligned face crop, queries pgvector for the nearest enrolled embedding
by cosine distance, and writes a match if it clears the threshold (start at
0.45 cosine similarity; tune on the local test set). The transient embedding
is not stored. Jobs are idempotent on event_id, so a redelivered message is
harmless.

### API and UI

FastAPI serves both JSON and HTML. Humans authenticate through the ALB's OIDC
integration with a Cognito user pool in AWS. Inside the app there are three
roles (2026-11-06, owner's direction): visitors who have not signed in may
view every page; signed-in `user` accounts may view (more to come); `admin`
accounts may change anything, and every non-GET UI request needs one.
Since 2026-12-27 what a page lists depends on the role: a visitor is shown
police and other law enforcement only, a `user` also the police sightings
kept off the public pages and the plate hot list hits, and an `admin`
everything (`api/audience.py`; `docs/DECISIONS.md`, 2026-12-27).
Accounts live in `app_user` with Argon2id hashes and server-side sessions;
the first admin comes from `LECHUZA_ADMIN_PASSWORD`. Edge agents authenticate with
a per-agent API key, stored hashed, scoped to the cameras assigned to that
agent. HTMX polling refreshes the thumbnail grid and timeline; no WebSocket or
video proxying is needed for v1.

The existing proof-of-concept pipeline (InsightFace buffalo_l, OpenCV,
Norfair, FAISS) carries over almost directly: FAISS becomes pgvector so the
gallery survives restarts and is shared across workers, and the tracker moves
into the edge agent.

## Data model and retention

Postgres holds seven tables; S3 holds the bytes. Every row that derives from a
person's image carries a retention deadline, and a nightly job enforces it.

Each camera carries a name and a location (text plus optional coordinates)
that every event inherits. Hot lists and an ignore list (`hotlist.yaml` on
the edge) and alert channels (Slack, webhook, email) were added 2026-11-04
at the owner's direction; a hit is stored in `hotlist_hit` and sent from
the edge asynchronously. Each event records its motion class (passing,
parked, departing) and a `label` table holds operator verdicts on plate
reads. (A SQLite index on the edge was used for one day and removed on
2026-11-05 when the Postgres API landed.)

| Table | Key columns | Retention |
|-------|-------------|-----------|
| camera | id, name, adapter (dahua/onvif/generic), rtsp_url (secret ref), cgi_base_url, agent_id, zones (JSON), analytics flags (alpr, face), retention_days | Until deleted |
| agent | id, name, api_key_hash, last_seen_at, version | Until deleted |
| event | id (ULID), camera_id, track_id, kind (vehicle/person), started_at, ended_at, crop_s3_key, thumb_s3_key, model_versions (JSON), expires_at | retention_days from camera, default 30 |
| plate_read | event_id, text, normalized, confidence, per_char_conf (JSON), region_hint | Follows its event |
| face_match | event_id, subject_id (nullable), similarity, threshold_used, bbox | Follows its event; subject_id set null when the subject is deleted |
| subject | id, name, created_by, created_at, consent_note | Until deleted by an operator |
| embedding | subject_id, vector(512) via pgvector, source_image_s3_key, model_version | Deleted with its subject |

### Keys and indexes

- `event` is partitioned monthly by started_at; indexes on
  (camera_id, started_at desc) and expires_at.
- `plate_read.normalized` strips spaces and maps common OCR confusions (O/0,
  I/1, B/8) into one form; a trigram index on it serves fuzzy search.
- `embedding.vector` uses an HNSW index with cosine distance. At gallery sizes
  under 10k this is instant; FAISS is not needed server-side.
- RTSP credentials never sit in the camera row. The row stores a Secrets
  Manager ARN (AWS) or an environment-variable name (local), and only the
  edge agent resolves it.

### S3 layout and lifecycle

- `crops/{camera_id}/{yyyy}/{mm}/{dd}/{event_id}.jpg`, lifecycle expiry at 7
  days by default. The nightly job also deletes crops explicitly when it
  expires the event, so the two mechanisms back each other up.
- `thumbs/{camera_id}/latest.jpg`, overwritten every 10 seconds, no history
  kept.
- `clips/` exists only if an operator pulls a clip from the edge; 7-day
  expiry, versioning off.
- `enroll/{subject_id}/{n}.jpg`, the source photos for a subject, deleted
  with the subject.

### Retention job

A scheduled ECS task runs daily: delete event rows past expires_at (cascading
to plate_read and face_match), delete their S3 objects, and write a one-line
audit record with counts. Reducing retention_days on a camera takes effect at
the next run. There is no soft delete and no archive tier; if something needs
to be kept, an operator exports it deliberately.

## AWS deployment

The first deployment uses a cheaper shape (one EC2 host with Caddy, the
API and the worker, plus RDS; about $33 a month): see `docs/DEPLOY.md`
and `docs/DECISIONS.md` (2026-11-06). The plan below remains the target
if load or a public UI calls for it.

The cloud side is two Fargate services, one small RDS instance, two S3
buckets, two SQS queues, and an ALB, all in one region (us-east-1 assumed) and
defined in Terraform. Nothing in AWS can reach the camera; the edge agent
initiates every connection outbound over HTTPS.

| Service | Use | Sizing |
|---------|-----|--------|
| ECS on Fargate | api service (ALB target) and worker service (SQS consumer) | api 0.5 vCPU / 1 GB, 1 task; worker 1 vCPU / 2 GB, 1 task, autoscale on queue depth |
| ECR | Three images: api, worker, edge | Built by GitHub Actions on tag |
| RDS Postgres 16 | pgvector, pg_trgm | db.t4g.micro, 20 GB gp3, 7-day automated backups |
| S3 | crops bucket (lifecycle 7 d), enroll bucket; SSE-KMS, public access blocked, versioning off | |
| SQS | alpr-read, face-match, each with a dead-letter queue after 3 receives | Standard queues |
| ALB + ACM + Route 53 | TLS termination, OIDC auth for the UI, HTTPS endpoint the edge agents post to | One subdomain |
| Cognito user pool | Operator logins for the UI | A handful of users |
| Secrets Manager | DB password, Cognito client secret, per-agent API key seeds | |
| EventBridge Scheduler | Nightly retention task (ECS RunTask) | |
| CloudWatch | Logs, SQS depth alarms, agent last-seen alarm | |

### Networking

- One VPC, two AZs. Fargate tasks run in public subnets with public IPs and
  egress through the internet gateway, which avoids a NAT gateway (roughly
  $32/month plus data). RDS sits in private subnets with no route out.
- Security groups: ALB accepts 443 from the internet; api accepts only from
  the ALB; RDS accepts 5432 only from api and worker. Workers have no inbound
  rules.
- An S3 gateway endpoint keeps crop traffic off the public path at no cost.
- Edge agents post to `https://<subdomain>/v1/agent/...` with their API key.
  The ALB listener rule routes `/v1/agent/*` past the OIDC auth action so
  agents are not bounced to Cognito.

### Optional GPU

If CPU inference falls behind at more than three or four cameras, add an ECS
capacity provider backed by a g4dn.xlarge Spot instance and pin the worker
service to it with the onnxruntime-gpu image variant. This is a config
change, not a code change, because every model runs through ONNX Runtime.

### Infrastructure as code and delivery

- Terraform modules: network, data (RDS, S3, SQS, Secrets), compute (ECS
  cluster, task definitions, services, scaling), ingress (ALB, ACM, Route 53,
  Cognito), ops (scheduler, alarms). State in S3 with DynamoDB locking.
- GitHub Actions on a version tag: ruff check, ruff format --check, pytest,
  then build and push the three images to ECR, then terraform apply through
  an OIDC-assumed role. No long-lived AWS keys anywhere.
- Database migrations run as a one-shot ECS task before the api service
  updates.

### Cost estimate

Approximate, us-east-1 on-demand, one camera, idle most of the day. These are
order-of-magnitude figures from list pricing I have not re-verified this
month; check the AWS pricing calculator before committing.

| Item | Monthly |
|------|---------|
| Fargate api (0.5 vCPU / 1 GB, 24x7) | ~$18 |
| Fargate worker (1 vCPU / 2 GB, 24x7) | ~$36 |
| RDS db.t4g.micro + 20 GB | ~$15 |
| ALB | ~$18 |
| S3, SQS, Secrets Manager, CloudWatch, Route 53 | ~$10 |
| Total | ~$95 to $110 |

Scaling the worker to zero overnight with a scheduled action, or running it
only while the queue is non-empty, cuts the worker line by half or more. A
GPU Spot instance adds roughly $0.15 to $0.25 per hour only while running.

## Local development and testing

`docker compose up` runs the whole stack on a laptop against the real camera
at 192.168.86.52, with versitygw standing in for S3 and LocalStack for SQS and Secrets
Manager. The edge agent runs on the host rather than in a container so it
reaches the camera's LAN without network-mode tricks.

### Compose services

| Service | Image | Notes |
|---------|-------|-------|
| db | pgvector/pgvector:pg16 | Alembic migrations run on api start in dev |
| s3 | versity/versitygw | S3 on a named volume so crops survive restarts; buckets are directories created at start |
| localstack | localstack/localstack | SQS, Secrets Manager; queues and secrets created by an init script |
| api | built from api/ | Port 8000; local admin login; AWS_ENDPOINT_URL pointed at LocalStack, S3_ENDPOINT_URL at s3 |
| worker | built from worker/ | Same image as production; CPU ONNX; models cached in a named volume |
| edge | run on the host with `uv run edge --config edge.local.yaml` | Reads DAHUA_USER / DAHUA_PASS from the environment, never from the config file |

### Repository layout

```
repo/
  vision/        shared detection, tracking, crop, and model-loading code
  edge/          agent entrypoint, camera adapters, ring buffer
  api/           FastAPI app, models, migrations, templates
  worker/        SQS consumers for alpr.read and face.match
  infra/         Terraform
  tests/         pytest; fixtures include recorded clips from the Dahua
  docker-compose.yml
```

### Test strategy

- Unit tests on `vision/` with fixed frames: detector returns boxes, tracker
  merges frames into one track, best-crop picker chooses the sharpest frame.
  No camera needed.
- Recorded-clip tests. Record 30 to 60 seconds from the sub stream with
  `ffmpeg -rtsp_transport tcp -i <url> -c copy clip.mkv` under known
  conditions (a car with a readable plate, a known person walking the gate),
  commit the clips under `tests/fixtures/` with git LFS, and assert plate text
  and subject match. This is the regression suite; it runs in CI without
  network access.
- Live test. A pytest marker `@pytest.mark.live` gates tests that talk to the
  camera: magicBox.cgi returns the expected model string, both RTSP subtypes
  open within 5 seconds, and a snapshot decodes. Run locally, skipped in CI.
- API tests with httpx.AsyncClient against the app and a throwaway Postgres
  (testcontainers).
- Worker tests feed a crop straight to the job handler and assert the row it
  writes; SQS is not involved.

### Tuning on the Dahua

- The camera is on Wi-Fi. Pull the sub stream for detection and open the main
  stream only when a track is about to emit, so a Wi-Fi hiccup drops a crop
  upgrade, not detection.
- Set `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp|stimeout;5000000`
  before opening the capture; UDP produces corrupted HEVC frames on this link.
- Drop frames rather than queue them: read every frame from the capture to
  keep the decoder current, but only hand every Nth to the detector.
- Define a detection zone per camera (the street and gate, not the porch) so
  the pipeline ignores the owner's own property and cuts false tracks.
- Night performance will differ: the camera switches to IR, plates go
  high-contrast and faces lose detail. Record night fixtures separately and
  expect a lower face-match rate after dark.

### Tooling

uv for environments and lockfiles, ruff for lint and format, pytest with
pytest-asyncio, pre-commit running ruff and a secrets scanner, pylint on the
Python packages, and mypy --strict on `vision/` and `api/`.

## Security and privacy controls

The system collects biometric data from people on a public street, so the
controls below are part of the design, not a later hardening pass. Each one
maps to a specific threat: credential theft, a leaked bucket, an
over-collecting pipeline, or a false match that cannot be explained.

### Credentials and transport

- Camera credentials live only on the edge host (environment or a local
  secrets file with 0600 permissions) and in Secrets Manager in AWS. The
  camera row stores a reference, never the value. The mjw account on the
  Dahua should be a dedicated least-privilege user with Live and Snapshot
  rights only; the admin account stays out of the pipeline.
- Edge-to-cloud traffic is HTTPS to the ALB with a per-agent API key sent in
  a header. Keys are 32 random bytes, stored as SHA-256, rotatable from the
  UI, and scoped to the agent's cameras. Add an IP allowlist on the
  `/v1/agent/*` listener rule once the edge host's egress IP is stable.
- RTSP stays on the LAN. Nothing exposes port 554, 80, or 37777 on the camera
  to the internet, and the Dahua's UPnP and P2P (Platform Access) features
  stay off.
- Operator login is Cognito behind the ALB with MFA required. The app's own
  accounts (admin, user; Argon2id, HttpOnly SameSite=Lax session cookies,
  Secure behind TLS via `LECHUZA_COOKIE_SECURE=1`, cross-origin writes
  refused) decide who may change data; viewing needs no account.

### Storage

- S3 buckets: SSE-KMS with a customer-managed key, public access blocked,
  bucket policy denying unencrypted puts, object ownership enforced, no
  versioning (versioning would defeat deletion).
- RDS: encrypted at rest, no public endpoint, IAM database authentication for
  the app roles, automated backups capped at 7 days so deleted data does not
  persist in snapshots for long.
- ECR images scanned on push; task roles are per-service with least privilege
  (api: S3 presign and SQS send; worker: S3 get and SQS receive; neither can
  delete except the retention task).

### Data minimization

- Raw video never leaves the edge. The default pipeline uploads one crop per
  track and one thumbnail per camera; it does not upload full frames.
- ALPR is per-camera opt-in (analytics.alpr=false by default). Face
  recognition is on by default per camera (analytics.face=true; changed
  2026-11-05 at the owner's direction from opt-in) and can be turned off per
  camera. Grouping of unknown faces stays opt-in; see the data-minimization
  note above.
- Unknown faces are not enrolled automatically and their embeddings are
  discarded after matching, by default. (Changed 2026-11-05 at the owner's
  direction: a per-camera switch, `face_cluster_unknowns`, off by default,
  keeps the embedding of an unmatched face as a new "auto" identity so a
  repeat visitor groups under one profile. Auto identities and their
  embeddings expire after `UNKNOWN_RETENTION_DAYS` (7) without a new
  sighting unless an operator attaches a name, which converts the record
  into something an operator chose to keep. Since 2026-12-29 one an
  operator put on a face hot list is kept too, for as long as it is on
  the list. The consent and legal review
  the original text called for still applies before this is enabled on a
  camera that sees the public street.)
- Detection zones exclude the owner's property so the pipeline does not build
  a record of household comings and goings.
- Every stored match records model version, threshold, and similarity, and
  the UI shows the crop next to the enrolled photo, so a false positive is
  visible and explainable.

### Things this design deliberately does not collect

- Audio (the camera has a mic; the agent never opens the audio track).
- Full-resolution frames or continuous clips in the cloud.
- Any vehicle or person data outside the configured zone.
- Agent host telemetry beyond last-seen time, version, and per-camera frame
  rate.

### Legal note (verify with counsel)

Louisiana's data breach notification law treats biometric data as personal
information, which makes the embeddings and face crops breach-notifiable data
in that state. I am not aware of a Louisiana consent statute for private
biometric collection comparable to Illinois BIPA, and did not verify that for
this document. The enrolled-only matching, short retention, and street-only
zones are the design's answer either way: the platform never builds a
database of unenrolled people.

## Observability

Five signals tell you whether the pipeline is alive and honest: agent
heartbeat, decode rate, queue depth, job latency, and match-rate drift.
Everything is structured JSON logs to CloudWatch plus a handful of custom
metrics; no third-party APM.

| Signal | Source | Alarm |
|--------|--------|-------|
| Agent last-seen | api updates agent.last_seen_at on every heartbeat (30 s) | No heartbeat for 5 min |
| Decoded fps per camera | Edge agent metric, sent with the heartbeat | Below 3 fps for 10 min (Wi-Fi or camera trouble) |
| RTSP reconnects per hour | Edge agent counter | More than 6 per hour |
| SQS depth and age of oldest message | CloudWatch built-in | Oldest message over 5 min |
| Job latency p95 | Worker metric per job type | ALPR over 2 s, face over 3 s on CPU |
| Events per camera per hour | Postgres query by the API | Zero for 6 h on a camera that is online (detector silently broken) |
| Face match rate | Matches / face events, daily | Jumps above the trailing 7-day mean by 3x (threshold too loose or a model swap) |

### Logging

- One JSON line per event lifecycle step, keyed by event_id, so a single
  query reconstructs crop upload, job dispatch, and result write.
- Logs never contain subject names or image bytes. Edge logs carry plate
  text so an operator can watch reads arrive (per camera,
  `alpr.log_plate_text`, on by default; set false to log only character
  counts). Cloud logs carry ids; the database carries the content.
  (Changed 2026-11-04 from "logs never contain plate text" at the owner's
  direction.)
- Edge agent logs rotate locally and ship only warnings and errors to
  CloudWatch, to keep the Wi-Fi uplink for crops.

### Health endpoints

`GET /healthz` (process up), `GET /readyz` (DB and SQS reachable) on the API;
the ALB targets `/readyz`. The edge agent exposes `GET :9100/metrics` in
Prometheus format on the LAN for local debugging; nothing scrapes it from
AWS.

## Milestones and open questions

Six phases, each gated on something you can see working against the real
camera before the next starts. No dates are assigned here; the order is the
commitment.

1. **Edge ingest.** The agent pulls both Dahua streams over TCP, survives a
   camera reboot and a Wi-Fi drop, and writes a thumbnail every 10 seconds.
   Gate: 24 hours unattended with no manual restart.
2. **Detection and tracking at the edge.** Vehicle, person, plate, and face
   detection on the sub stream; Norfair tracks; one crop per track written to
   local disk. Gate: a recorded clip of one car yields one vehicle event with
   a legible plate crop.
3. **Cloud skeleton.** Compose stack with API, Postgres, LocalStack; agent
   posts events and PUTs crops; timeline page lists them. Gate: an event from
   the live camera appears in the UI within 5 seconds.
4. **Recognition workers.** fast-alpr OCR and InsightFace matching behind
   SQS; enrollment UI; search by plate and subject. Gate: the recorded-clip
   suite passes F3 and F4 in CI.
5. **AWS deployment.** Terraform applies from CI; agent on the LAN points at
   the ALB; retention task runs nightly. Gate: one week of production
   operation under the cost estimate, with alarms quiet.
6. **Second camera.** Add a non-Dahua camera through the ONVIF adapter to
   prove the multi-camera path. Gate: both cameras produce events through one
   agent with no code change.

### Open questions

- [ ] Edge hardware for production: keep running on the desktop, or buy a
      small x86 box (an Intel N100 class machine is enough for one or two
      cameras on CPU)?
- [ ] Which plate region profile to start with: fast-plate-ocr's global
      model, or a US-specific model if one proves more accurate on Louisiana
      plates?
- [ ] Face-match threshold: 0.45 cosine is a starting point; the recorded day
      and night fixtures should set the final value.
- [ ] Does the gallery ever need more than a handful of enrolled subjects? If
      not, the pgvector index and the HNSW tuning can be skipped in v1.
- [ ] Is a dedicated least-privilege Dahua user acceptable, or does the mjw
      account need to stay for PTZ control from the web UI?
- [ ] Counsel check on Louisiana biometric handling before any camera other
      than the owner's is onboarded.

## Sources

- Dahua SD3C405DB-GNY-AW-PV product page
- Dahua API of HTTP Protocol Specification V3.26
- fast-alpr on PyPI (v0.4.0, MIT, Python 3.10+)
- insightface on PyPI (v2.1, MIT code, non-commercial research models)
- Louisiana data breach law summary, Mintz
- Camera settings read from the device web UI at 192.168.86.52 on 2026-11-04
