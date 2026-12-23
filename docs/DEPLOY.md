# Deploying: database and UI in AWS, video processing at home

The edge agent runs on the camera's LAN and does every byte of video work.
The API (which serves the UI), the face worker, Postgres and S3 run in AWS
on the cheapest shape that keeps the database on RDS: one small Graviton
host and one micro RDS instance, about $33 a month. Everything is in
`infra/aws/`; `docs/DECISIONS.md` (2026-11-06, cheap AWS shape) records why
this replaced the Fargate and ALB plan in `docs/DESIGN.md`.

## Status (2026-11-09): what is live and what is only committed

Live in AWS: the host, RDS (migrated from local on 2026-11-07), S3, SQS
and secrets, served at `https://lechuza.perdidoinstitute.com` with a
Let's Encrypt certificate. 443 is open to the home IP only, and 80 to all
for the ACME challenge. Production deploys from the private repository
`mwollenweber/lechuza-prod`, not from this one: pushes to its `main` deploy
themselves ("Deploying from GitHub Actions" below), and a release reaches
it when lechuza `main` is merged in (`/update-production`). The host runs
lechuza-prod `main`'s api and worker images and its `compose.yml` and
`Caddyfile`, including the `X-Agent-Key`
log filter and the rule that answers the UI only for `allowed_cidrs`.

Committed but **not applied**, by the owner's choice: the rest of the
Terraform for edge sites on any network (443 open to all, the ECR edge
repo and pull-only user, S3 uploads from anywhere, the budget's `Project`
tag filter). Only targeted applies have run since 2026-11-07 (port 80 for
the domain, and the GitHub deploy role), so a full plan shows these.
"Rolling out the committed changes" below is the order to do it in.

The front gate's edge is stopped until it moves to the second MacBook Pro
(`infra/edge/MOVING.md`).

## Rolling out the committed changes

Do these in order. Steps 1 to 3 close a known exposure and can go before the
rest.

1. **Rotate the agent key.** Done on 2026-11-07; the leaked key is refused.
   The Caddy log filter for `X-Agent-Key` went live alone the same evening
   (added to the deployed Caddyfile and hot-reloaded; the host keeps
   `Caddyfile.bak-before-log-filter`), and the new key never reached the
   logs. To rotate again: put a new key
   (`python -c "import secrets; print(secrets.token_hex(32))"`) in
   `LECHUZA_AGENT_KEY` in the repo `.env` and every site's `.env`, then
   `infra/aws/put-secrets.sh`. The API reloads it on restart (step 3).
2. **Apply Terraform** (`terraform -chdir=infra/aws/terraform apply`):
   ECR `lechuza/edge`, IAM user `lechuza-edge-pull`, the 443 rule for all
   addresses, the S3 policy that allows uploads from anywhere, and the
   budget's `Project` tag filter. Read the plan: it should change nothing
   else.
3. **Deploy:** done; merges to lechuza-prod `main` deploy the pool fix, the Caddy log
   filter and the per-path UI rule. Restart each site's edge so it uses the
   new key (`docker compose up -d` in its directory).
4. **Delete the leaked log stream:** `aws logs delete-log-stream
   --log-group-name /lechuza/app --log-stream-name lechuza-caddy-1`. It is
   recreated, filtered, by the next log line.
5. **DNS:** done on 2026-11-09 (see "DNS" below). Sites use
   `https://lechuza.perdidoinstitute.com` and need no CA bundle: drop
   `SSL_CERT_FILE` from each site's `.env`.
6. **Edge image in ECR:** `infra/edge/build.sh` (amd64 and arm64), then
   `aws iam create-access-key --user-name lechuza-edge-pull` for the sites'
   `pull.env`, and switch each site's `EDGE_IMAGE` from the local build to
   ECR and run `./update.sh` (`infra/edge/README.md`).
7. **Each new site:** `python -m api.agents add <site-id>` on the host and
   the steps in `infra/edge/README.md`.

## Topology

```
home LAN                                  AWS us-east-1, one VPC
+---------------------------+             +---------------------------------------------+
| Dahua camera --RTSP/TCP-->|             | public subnet: t4g.small, Elastic IP         |
|   edge agent (uv run edge)|--HTTPS 443->|   SG: 443 from home IP only (80 open only    |
|   - decode, detect, track |  X-Agent-Key|       for Let's Encrypt once a domain is set)|
|   - crops + event JSON    |             |   Docker Compose:                            |
|   - spool when offline    |             |     caddy  TLS, -> api:8000                  |
| browser ------------------|--HTTPS 443->|     api    FastAPI UI + agent API, migrations|
|                           |             |     worker face matching, SQS consumer       |
|                           |--presigned->| S3 crops bucket (SSE-S3; objects only from   |
+---------------------------+  PUT / GET  |   home IP or the VPC's gateway endpoint)     |
                                          | SQS face-match (+DLQ)                        |
                                          | private subnets: RDS Postgres 16 + pgvector  |
                                          |   db.t4g.micro, 5432 from the host only, TLS |
                                          | Secrets Manager: lechuza/api, lechuza/worker |
                                          | ECR lechuza/api, lechuza/worker; CloudWatch  |
                                          +---------------------------------------------+
```

- The edge initiates every connection outbound: HTTPS to the host and
  presigned PUTs to S3. Nothing in AWS can reach the camera or the edge
  host, and the edge never opens a database connection.
- No NAT gateway and no load balancer: the host has its own public IP and
  Caddy terminates TLS. RDS has no route out and accepts 5432 only from
  the host's security group; `rds.force_ssl` is on and `DATABASE_URL`
  carries `?sslmode=require`.
- No SSH. Shell access and every deploy step go through Session Manager
  (`aws ssm start-session --target <instance_id>`).
- The UI is reachable only from `allowed_cidrs` (the home IP) because
  visitors who are not signed in can see faces and names (an identity's
  contact details need a sign-in). Open it
  to the public only after that is settled, by setting `public_cidrs`
  (`["0.0.0.0/0"]` for everyone), then `terraform apply` and a deploy. `public_cidrs` may only view:
  Caddy answers them GET and HEAD and nothing else (`@visitor_write`), and
  never `/login`, `/account` or `/users` (`@visitor_signin`), so signing in
  and every change stay at `allowed_cidrs`. Leave
  `restrict_bucket_to_allowed_cidrs` on: the API sends visitors their images
  itself (`api/images.py`), reading the bucket through the VPC endpoint, so
  the bucket never answers the public and no presigned URL reaches a
  visitor. `infra/aws/host/test-caddy.sh` checks these rules against the
  real Caddyfile, and CI runs it.
- Live today the security group enforces that. Once the committed changes
  roll out, 443 opens to all and Caddy decides by path and address:
  `/v1/agent/*` answers only `agent_cidrs` (`@outside_agents`), everything
  else only `allowed_cidrs` and `public_cidrs` (`@outside_ui`), and the rest get 403. Agents
  still need their keys. `agent_cidrs` defaults to `allowed_cidrs`; list
  every edge site's public IP there when a site is not at home.
  Terraform keeps the three lists in Parameter Store (`/lechuza/deploy/cidrs`,
  the `cidrs_parameter` output) and the host reads them there during a
  deploy, so the home and site IPs are in no Terraform output, repository
  variable or Actions log. A deploy stops before it changes the live files
  if the parameter is missing, names no allowed or agent address, or does
  not set each list exactly once with addresses only; it takes nothing else
  from the parameter. Compose and Caddy check the staged lists before
  promotion, and what a failed check prints stays on the host, in
  `/opt/lechuza/.deploy-check.log` (root only), since it may quote an
  address; the deploy's log only says which check failed. To see
  what is set: `aws ssm get-parameter --name /lechuza/deploy/cidrs --query Parameter.Value --output text`.
- Writes from another origin are refused for every UI route, sign-in
  included (`api/csrf.py`): a sibling subdomain such as the WordPress site
  is the same site to the browser, so SameSite cookies alone do not stop it.
- Per address, `/search` gets 20 requests at once then one every three
  seconds, and full-size frames 150 then one a second; full frames also
  share one bucket of 600 then ten a second across all addresses
  (`api/admission.py`). Those limits count requests. What bounds the bytes
  is `public_image_gb_per_day` in `terraform.tfvars` (20; `deploy.sh`
  writes it to the host as `PUBLIC_IMAGE_GB_PER_DAY`, so change it there,
  then `terraform apply`, `infra/aws/github-vars.sh` and a deploy): the API
  sends visitors' images itself and stops for the rest of the UTC day once
  that much has gone out, at about $1.80 a day of transfer at $0.09 a
  gigabyte. One address is sent at most a twentieth of it. A presigned URL would
  not be bounded by any of this, since S3 serves one as often as it is
  asked until it expires; only signed-in accounts, at home, get those now.
  Their redirects reuse the URL for half its life and are cacheable, so
  repeat views cost no S3 transfer. A flood spread over many addresses
  still needs a limit in front of the app.
- Google Analytics uses `ga_measurement_id`, which defaults to lechuza's own
  GA4 stream, `G-7PREXY6S71` (property "lechuza" in the Perdido Institute
  account). Set it to `""` in `terraform.tfvars` to load nothing from
  Google, or to another `G-...` ID. A change needs `terraform apply`,
  `infra/aws/github-vars.sh` and a deploy (`deploy.sh` writes it to the host
  as `LECHUZA_GA_ID`). Local Compose leaves it empty, so testing sends
  nothing to the production property. Only visitors load the tag: addresses outside
  `allowed_cidrs`, which the proxy marks view-only. Browsing at home is not
  counted, signed in or not, and without the proxy (local Compose) nothing
  is. The tag is `api/static/analytics.js`, since the CSP allows no inline
  script, and only those pages' CSP opens to Google's hosts; accounts'
  pages keep `script-src 'self'`. Search pages load no tag. What a page
  view sends is chosen from allowlists in `api/analytics.py`: every page is
  reported under its route (`/plate/:plate`, not the plate) and a title
  listed for that route, never its own; the query keeps `kind`, `show` and
  a shared link's campaign tags (`utm_*`, `gclid`), never `q`, the sign-in
  page's `next` or a sighting's `after`. A referrer from this site is sent
  as its origin only, Google signals and ads personalization are off in
  the tag, and the about page says the site uses it.
- A street address on the camera forms is looked up at `geocoder_url`,
  which is empty by default: addresses are sent nowhere and the forms take
  a latitude and longitude only. Set it in `terraform.tfvars` to the
  search endpoint of a Nominatim server
  (`https://nominatim.openstreetmap.org/search` is the public one) to turn
  the lookup on, and to `""` to turn it off again. A change needs
  `terraform apply`, `infra/aws/github-vars.sh` and a deploy (`deploy.sh`
  writes it to the host as `LECHUZA_GEOCODER_URL`); a deploy from outputs
  that have no `geocoder_url` leaves it off. Only an admin's save of a
  camera form with an address in it asks the server, from the API host,
  no more than once a second. The address is not stored or logged
  (`api/geocode.py`). The public server's usage policy,
  https://operations.osmfoundation.org/policies/nominatim/, asks that no
  personal data be sent; type the coordinates for a place that should not
  be.
- `/stats` is meant to be public (it reads only aggregates and loads no
  images) but is home-only like the rest of the UI. To publish it alone,
  add `not path /stats /static/*` to `@outside_ui`.
- `/health` is for admins only. It opens with whether the edge workers
  are healthy: how many are running, each one's load (its host's 5-minute
  load average as a share of its CPUs) and memory, and the cameras it is
  processing. A worker that stopped, fails its self-check, is at 90% load
  or more, or has under a tenth of its memory free makes them not
  healthy, as does a camera that has waited three minutes for a worker or
  is pinned to one that never started; the page then offers
  "Provision a new worker", which adds one on `/edge` and shows its key
  and how to start it (`infra/edge/README.md`). Below that: response
  times by route over the last five minutes, how full each lane and the connection pool are, database and
  table sizes, each agent's and camera's last heartbeat, how long
  sightings take to arrive, and the faces and expired sightings still
  waiting for the worker. Its request timings are kept in the API
  process's memory (`api/health.py`), so a restart or a deploy starts
  them again. `/healthz` and `/readyz` are still what the host checks.
- The edge keeps every event on local disk and spools unsent ones, so a
  WAN outage or a deploy delays sightings instead of losing them.

## Monthly cost (us-east-1 list prices, one camera)

| Item | Monthly |
|------|---------|
Checked against the AWS Pricing API and the live stack on 2026-11-07:

| Item | Rate | Monthly |
|------|------|---------|
| EC2 t4g.small, standard credits | $0.0168/hr | $12.26 |
| EBS gp3, 30 GB | $0.08/GB | $2.40 |
| RDS db.t4g.micro Postgres single-AZ | $0.016/hr | $11.68 |
| RDS gp3, 20 GB | $0.115/GB | $2.30 |
| RDS backups, 7 days | free up to 20 GB | $0 |
| Public IPv4 (Elastic IP) | $0.005/hr | $3.65 |
| Secrets Manager, 2 secrets | $0.40 each | $0.80 |
| ECR, about 3.6 GB of images | $0.10/GB | $0.36 |
| S3 crops, SQS, CloudWatch Logs (14 days), S3 gateway endpoint | | ~$0.10 |
| Total | | ~$33.50 |

Edge sites that ship their log (`edge_log_sites`) add well under a cent a
month each at the default level, and at most about $2 if one loops
(`infra/edge/README.md`, "Logs in AWS").

Growth to watch: the crops bucket, the log group, old ECR images and RDS
backups beyond 20 GB. A one-year RDS reserved instance or an EC2 Savings
Plan cuts the two big lines by about a third once the shape has settled.

### Checking the spend

`infra/aws/costs.sh` prints the month-to-date spend tagged
`Project=lechuza` by service, the last three days' run rate projected
to a month against the estimate above, last month's total, and what the
`lechuza-monthly` budget sees. Pass `YYYY-MM` for a past month. Run it
every week or two; a run rate more than 10 to 20% over the estimate means
something above has grown or a resource was added. Cost Explorer lags by
up to a day and charges $0.01 per request (four per run).

The numbers depend on `Project` being an active cost allocation tag,
which is a one-time account setting (it takes up to a day to apply and
does not reach back to earlier costs):

    aws ce update-cost-allocation-tags-status \
      --cost-allocation-tags-status TagKey=Project,Status=Active

The budget (`budget_email`, default $50) is filtered to
`Project=lechuza` so it ignores other projects in the account. It emails
at 80% spent and when the forecast passes the limit. Things that are not
tagged, such as the Terraform state bucket and the Cost Explorer
requests themselves, fall outside it; they are cents a month.

## Secrets

All secrets live in AWS Secrets Manager as JSON objects keyed by the
environment-variable name each component already reads. Each container
is told one secret id through `LECHUZA_SECRETS_ID` and loads it at
startup (`common/secrets.py`); the rest of the code only ever sees
environment variables. Values are never logged.

| Secret | Written by | Read by | Keys |
|--------|------------|---------|------|
| `lechuza/api` | `infra/aws/put-secrets.sh` from `.env` plus Terraform's database URL | api | `DATABASE_URL`, `LECHUZA_AGENT_KEY`, `LECHUZA_ADMIN_PASSWORD` (first admin), `SLACK_WEBHOOK_URL`, `ALERT_WEBHOOK_URL`, `SMTP_USER`, `SMTP_PASS` as set |
| `lechuza/worker` | Terraform | worker | `DATABASE_URL` |
| `lechuza/nest` | the UI at `/cameras/nest`, never by hand (`NEST_SECRET_ID` renames it) | api (read and write) | `project_id`, `client_id`, `client_secret`, `refresh_token`, `redirect_uri` of the Google Nest account |
| `lechuza/ring` | the UI at `/cameras/ring`, never by hand (`RING_SECRET_ID` renames it) | api (read and write; rewritten about hourly while a Ring camera runs) | `email`, `hardware_id`, `refresh_token` of the Ring account |
| `lechuza/edge` (optional) | by hand | edge agent | `DAHUA_PASS` (and `DAHUA_USER`), `LECHUZA_AGENT_KEY`, alert URLs and SMTP credentials |

The RDS password is generated by Terraform and so sits in its state, which
is in a private, versioned, encrypted S3 bucket. The agent key and the
admin password never enter Terraform. The containers share the host's
instance role: it may read `lechuza/api` and `lechuza/worker`, read and
write `lechuza/nest` and `lechuza/ring` (`CreateSecret` for the first
save), use the crops bucket, send to and receive from the face queue, pull
from ECR and write logs. Terraform does not create `lechuza/nest` or
`lechuza/ring`; the API does when an admin first saves that account, so
each costs nothing until it is used. Edge agents never read them and never
get a Google or a Ring token: the API makes every SDM call for them
(`/v1/agent/nest/{camera_id}/...`) and hands a Ring camera's worker one
live-view ticket at a time (`/v1/agent/ring/{camera_id}/live`).

The statement for `lechuza/ring` was added to the host's role with Ring
support. On a site deployed before that, run `terraform apply` in
`infra/aws/terraform` once before connecting a Ring account; until then
the Ring page reports that it could not read the secret.

The edge host keeps its variables in its `0600` `.env` file as before;
the camera password has to exist on the LAN host either way because only
the edge talks to the camera.

Locally, Docker Compose creates `lechuza/api` and `lechuza/worker` in
LocalStack from `.env` and the API and worker read them through the
identical code path. `lechuza/nest` and `lechuza/ring` are created by the
API on first save there too, and LocalStack forgets them when its container
is recreated.

## First deployment

Needs the AWS CLI signed in (`aws login`), Terraform 1.10 or later, and
Docker (Colima builds arm64 natively on Apple silicon).

```sh
infra/aws/bootstrap.sh                      # state bucket + terraform init
cp infra/aws/terraform/terraform.tfvars.example infra/aws/terraform/terraform.tfvars
$EDITOR infra/aws/terraform/terraform.tfvars    # home IP, budget email
terraform -chdir=infra/aws/terraform apply
infra/aws/put-secrets.sh                    # lechuza/api from .env
infra/aws/deploy.sh                         # build, push, start; api migrates
```

Then move the data:

1. `docker compose stop api worker` locally. The edge keeps running and
   spools; keep the local `db` and `s3` services up.
2. `infra/aws/migrate-data.sh` dumps local Postgres, restores it into RDS
   from the host (inside the VPC), and copies the crops bucket to S3. It
   refuses if RDS already holds events unless `FORCE=1`.
3. Point the edge at AWS: `api.url: https://<site>` in `edge.local.yaml`
   (`terraform output site`). Until DNS exists Caddy serves the Elastic IP
   with its own CA: run `infra/aws/fetch-ca.sh` and start the edge with
   `SSL_CERT_FILE=var/aws-ca.pem`. Restart the edge; the spool drains.
4. If Nest cameras are onboarded, reconnect the Google account at
   `https://<site>/cameras/nest`: the migration copies their device IDs but
   not the LocalStack `lechuza/nest` secret.
5. Check the UI at `https://<site>/`, then `docker compose down` locally
   when satisfied. Keep the `pgdata` volume until RDS has a few nights of
   backups.

## DNS

`lechuza.perdidoinstitute.com` is managed in Cloudflare. Add an A record to
`terraform output host_ip` with the proxy **off** (DNS only): Caddy must
see each client's real IP to keep the UI home-only. Then set `domain` in
`terraform.tfvars`, `terraform apply` (opens port 80 for the HTTP-01
challenge), and `SKIP_BUILD=1 IMAGE_TAG=<release> infra/aws/deploy.sh`. Caddy gets a Let's
Encrypt certificate (no contact email); drop `SSL_CERT_FILE` and the CA
bundle from the edges and change their `api.url` to the domain.

## Day to day

| Task | Command |
|------|---------|
| Ship code | merge a PR into lechuza `main` (this deploys nothing), then `/update-production` in Claude Code (`.claude/skills/update-production/SKILL.md`): it merges lechuza `main` into lechuza-prod, whose Deploy workflow ships it, and lists migrations, edge rebuilds and other manual steps |
| Ship from the Mac | `infra/aws/deploy.sh` (uses a unique tag including the commit) |
| Roll out config with a complete image set | `SKIP_BUILD=1 IMAGE_TAG=<release> infra/aws/deploy.sh` |
| Home IP changed | edit `allowed_cidrs` (and `agent_cidrs` if set), `terraform apply`, deploy (rerun the Deploy workflow from lechuza-prod's Actions tab) |
| Logs | `aws logs tail /lechuza/app --follow` |
| Edge site logs | `aws logs tail /lechuza/edge --follow` (sites that ship them; `infra/edge/README.md`, "Logs in AWS") |
| Spend against the estimate | `infra/aws/costs.sh` |
| Shell on the host | `aws ssm start-session --target $(terraform -chdir=infra/aws/terraform output -raw instance_id)` |
| Users | on the host: `cd /opt/lechuza && docker compose exec api python -m api.users ...` |
| Edge sites (after rollout) | on the host: `docker compose exec api python -m api.agents add\|rotate\|delete\|list` |
| Retention | nightly at 09:15 UTC by the `lechuza-retention.timer` systemd timer on the host |

## Deploying from GitHub Actions

`.github/workflows/deploy.yml` deploys every push to `main` of
lechuza-prod: when the CI workflow finishes green there, it builds the api, worker and caddy images for
arm64 (under QEMU, cached between runs), pushes them to ECR tagged with the
short commit, and runs `SKIP_BUILD=1 IMAGE_TAG=<commit> infra/aws/deploy.sh`,
which copies the repo's `compose.yml` and `Caddyfile` to the host and
restarts it; the api migrates on start. Deploys run one at a time and are
never cancelled midway. "Run workflow" on the Deploy workflow in
lechuza-prod's Actions tab redeploys its main by hand. The same workflow is
in this repository, but the deploy role trusts only the repository named in
`github_repo`, which is lechuza-prod, so it does not deploy from here. The worker image compiles insightface,
so a run with a cold cache takes much longer than one with a warm cache.

Without `IMAGE_TAG`, `SKIP_BUILD=1` succeeds only if all complete tags in the
three ECR repositories resolve to the same image set. If multiple different
sets exist, specify `IMAGE_TAG` to avoid silently choosing an older release.
Even a single set need not be the one currently running: check the host's
`.env` if retaining the exact running images matters. Local builds get a unique
tag even when the worktree is dirty, so they do not replace the clean commit
tag. ECR tags remain mutable and each repository retains images independently,
so an older set can expire.

Before rollout the script checks the three images, pins their digests, stages
host configuration, and pulls all the images. A failed pull leaves the live
files unchanged. Promotion and `compose up` are not transactional: a failure
there can leave a partial rollout, and database migrations are not undone.

AWS access is the `lechuza-github-deploy` role (`infra/aws/terraform/github.tf`)
through GitHub's OIDC provider; no AWS keys are stored in GitHub. Only runs on
lechuza-prod's `main` may assume it. It may push the api, worker and caddy images and run
commands on the host through Session Manager (root on the host), nothing
else; it cannot read the Terraform state. The runner gets the
non-sensitive Terraform outputs from the repository variable
`LECHUZA_TF_OUTPUTS` instead. Actions prints that variable in its logs, so
nothing private belongs in an output: the address lists are in Parameter
Store, and the variable carries only that parameter's name.

Set up on 2026-11-09 as below; repeat it only for a new account or role.
The trust policy names the repository by its immutable OIDC subject
(`github_repo`, from `gh api repos/OWNER/NAME/actions/oidc/customization/sub`).

1. Create the role without rolling out anything else that is committed:

   ```sh
   terraform -chdir=infra/aws/terraform apply \
     -target=aws_iam_openid_connect_provider.github \
     -target=aws_iam_role.github_deploy \
     -target=aws_iam_role_policy.github_deploy
   terraform -chdir=infra/aws/terraform apply -refresh-only   # records every output
   ```

   Read the first plan: it should only create those three resources.
2. `infra/aws/github-vars.sh` stores `AWS_DEPLOY_ROLE_ARN`, `AWS_REGION`
   and `LECHUZA_TF_OUTPUTS` as repository variables. Run it again after any
   apply that changes an output (the domain, a new repository). It refuses,
   naming them, while the state lacks an output the configuration
   declares, since a deploy would then fail on it. After a targeted apply
   like step 1's, `ALLOW_MISSING="name ..." infra/aws/github-vars.sh`
   publishes without the outputs named.

### Releasing to edge sites

A deploy that succeeds starts `.github/workflows/release-edge.yml` for
the commit it rolled out. A Deploy run whose `Deploy to AWS` job did not
succeed, such as one started by CI run by hand, where every job is
skipped, offers nothing. The run waits in the Actions tab for a reviewer
("Review deployments"); approved, it builds the edge image and moves
`:stable`, which sites with `./edge.sh autoupdate on` pull within the hour
(`infra/edge/README.md`). Rejected or left alone, it changes nothing, and
the next deploy's run replaces it. To release a particular commit of
`main`, for instance after rolling the API back, run the workflow by hand
with that commit.

The approval is enforced in AWS. Only the `lechuza-github-edge-release`
role may write the edge repository from GitHub, and it trusts only jobs
in the `edge-release` environment, which requires a reviewer and allows
only `main`. The deploy role above cannot write there. The build cache is
the `:buildcache` tag in the same repository, which only that role can
write; a GitHub Actions cache would let any job on `main` change what the
release builds from. It is one of the ten tagged images the lifecycle
policy keeps.

Not set up yet. In this order, since GitHub creates an environment a job
names when it does not exist, without protection:

1. `infra/aws/github-environment.sh` creates `edge-release` with you as
   the required reviewer and `main` as its only branch. Check it under
   Settings, Environments.
2. Create the repository, the pull user and the role:

   ```sh
   terraform -chdir=infra/aws/terraform apply \
     -target=aws_ecr_repository.edge \
     -target=aws_ecr_lifecycle_policy.edge \
     -target=aws_iam_user_policy.edge_pull \
     -target=aws_iam_role_policy.github_edge_release
   terraform -chdir=infra/aws/terraform apply -refresh-only   # records the outputs
   infra/aws/github-vars.sh
   ```

   Read the first plan: it should create only the edge repository, its
   lifecycle policy, the pull user and the release role, each with its
   policy.

Until then the release workflow warns that the edge release is not set
up and changes nothing. It also refuses to run if `edge-release` exists
without a required reviewer.

Without `LECHUZA_TF_OUTPUTS`, or with an output missing from it, the
Deploy workflow fails before it signs in to AWS, with an annotation
naming what is missing; without the other two it fails at the sign-in.
Either way it changes nothing. Each deploy copies `main`'s `Caddyfile` and `compose.yml`
and rewrites the host's `.env`, so a hand edit on the host lasts only
until the next release.

## What changes between local and AWS

Only environment variables and the secret contents:

| Variable | Local (Compose) | AWS |
|----------|-----------------|-----|
| `AWS_ENDPOINT_URL` | `http://localstack:4566` | unset |
| `S3_ENDPOINT_URL` | `http://s3:7070` | unset |
| `S3_PUBLIC_ENDPOINT_URL` | `http://127.0.0.1:9000` | unset |
| `S3_BUCKET` | `lechuza-crops` | `lechuza-crops-<account-id>` |
| `LECHUZA_SECRETS_ID` | `lechuza/api`, `lechuza/worker` | same names |
| `LECHUZA_COOKIE_SECURE` | unset | `1` |
| `DATABASE_URL` (in the secret) | `postgresql+psycopg://lechuza:lechuza@db:5432/lechuza` | `postgresql+psycopg://lechuza:<pw>@<rds-host>:5432/lechuza?sslmode=require` |
| edge `api.url` | `http://127.0.0.1:8001` | `https://<site>` |

## Request limits

The API works on 20 requests at once (`api/db.py` `max_in_flight`). So that
page loads cannot stop the edge storing sightings, `api/admission.py`
splits and guards them:

- 5 slots are kept for `/v1/agent/*` and 15 for everything else; neither
  borrows from the other. Each lane queues a few requests (40 and 60) and
  answers 503 with `Retry-After` beyond that. The edge keeps unsent events
  and retries.
- Each address gets 300 page requests at once and 15 a second after that,
  then 429. An address whose agent requests keep failing on the key (20,
  then one every ten seconds) gets 429 before it reaches the database.
- Postgres cancels any API statement after 15 seconds.
- Timelines and search show 25 cards a page; a signed-in account may
  choose 50 or 100.

These are per address as Caddy reports it, and counted in the one API
process. Caddy has limits of its own in front of them (`infra/aws/host/Caddyfile`),
which refuse with a 429 before a request costs the API anything:

- 450 page requests in 10 seconds per address, and 500 agent requests in
  10 seconds per address. The page limit allows the API's 300-request burst
  and 15-per-second refill, including large signed-in timeline pages.
- 1000 page requests in 10 seconds from all addresses together, counted after
  the per-address limit. Requests already refused by that limit do not spend
  this shared quota. The limit keeps the API's one process free to answer the
  edges; people get 429s while it lasts.
- A coarse first limit of 3000 page attempts in 10 seconds bounds how many
  per-address rate-limit entries a flood can allocate. It counts attempts that
  the per-address limit would reject, so a sufficiently intense single source
  can exhaust it and temporarily deny pages to others. Expired limiter entries
  are swept every 10 seconds; this is not protection against host exhaustion.
- A request the Caddyfile refuses (an address outside `allowed_cidrs` and
  `public_cidrs`, a visitor's write or sign-in, the agent API from outside
  `agent_cidrs`) gets its 403 first and counts toward none of these. Agent
  requests do not count toward either shared page limit. Caddy suppresses the
  limiter's per-429 info logs, but retains its warnings and errors.

Stock Caddy has no rate-limit module, so the host runs an image built from
`infra/aws/host/caddy/Dockerfile` (Caddy 2.8.4 with `caddy-ratelimit`
pinned to a commit), kept in the ECR repository `lechuza/caddy` and built
and pushed by the deploy workflow beside the api and worker images.

**Before merging the change that adds it**, create the repository and tell
GitHub where it is, or the Deploy workflow fails at "Push caddy" and
changes nothing:

```sh
terraform -chdir=infra/aws/terraform apply \
  -target='aws_ecr_repository.app["caddy"]' \
  -target='aws_ecr_lifecycle_policy.app["caddy"]' \
  -target=aws_iam_role_policy.host \
  -target=aws_iam_role_policy.github_deploy
terraform -chdir=infra/aws/terraform apply -refresh-only   # records ecr_caddy
infra/aws/github-vars.sh
```

Read the first plan: it should create the repository and its lifecycle
policy and add the repository to the two roles' policies, nothing else.
A tag from before this change has no caddy image, so
`SKIP_BUILD=1 IMAGE_TAG=<older commit> infra/aws/deploy.sh` cannot roll
back past it.

What is still not covered is a flood large enough to exhaust the host
itself (TLS handshakes, bandwidth). CloudFront with a WAF rate-based rule
would absorb that, for about $8 a month plus traffic; the host's security
group would then admit only CloudFront, and the edge's uploads would go
through it too.

## Not yet done

Alarms on queue depth and agent last-seen, and Cognito or another login in
front of the UI before it opens to the public.
