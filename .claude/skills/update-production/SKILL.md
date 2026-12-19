---
name: update-production
description: Update lechuza production. Merge lechuza main into the private lechuza-prod repository, let its Deploy workflow ship the api, worker and caddy images to AWS, handle database migrations and edge image rebuilds, verify production is up, and report every problem and manual step to Matthew. Use when asked to update, release, ship or deploy lechuza to production, or to merge lechuza into lechuza-prod.
---

# Update lechuza production

Production runs from `mwollenweber/lechuza-prod` (private). Development
happens in `mwollenweber/lechuza` (public). A push to lechuza-prod `main`
runs CI there, and when CI passes, `.github/workflows/deploy.yml` builds the
arm64 api, worker and caddy images, pushes them to ECR tagged with the short
commit, and runs `infra/aws/deploy.sh` on the host through Session Manager.
The api runs `alembic upgrade head` when it starts (`RUN_MIGRATIONS=1` in
`infra/aws/host/compose.yml`). Only lechuza-prod may assume the deploy role;
lechuza's own Deploy workflow never deploys.

The deploy does not touch edge sites, Terraform, secrets or the host's
`user_data.sh`. This skill finds out which of those a release needs and
either does them or hands them to Matthew as manual steps.

The helper scripts sit next to this file, in
`.claude/skills/update-production/` of the lechuza repository. Below,
`$SKILL` means that directory's absolute path. Shell variables do not
survive between separate commands, so carry `$SKILL`, `$work`, `$up`,
`$old`, `$new` and `$tag` forward yourself.

## Ground rules

- Pushing to lechuza-prod `main` is a production deploy. Show the release
  plan and get Matthew's go-ahead before the push, unless his request
  already said to ship without asking.
- Never force-push lechuza-prod, never rewrite its history, and never push
  any branch there other than `main`.
- Never apply Terraform, rotate secrets, roll back, or run `alembic
  downgrade` on your own. Report them as manual steps or ask.
- Never print the host's `.env` whole or the Parameter Store address lists.
  The scripts read only what they need.
- Keep going after a non-fatal problem so the final report is complete,
  but stop before the push if anything in step 1 to 4 fails.

## Step 0: what this session can do

Run these and note which capabilities are present. Missing ones turn their
steps into manual steps; they do not stop the release.

```bash
gh api repos/mwollenweber/lechuza-prod --jq .permissions.push   # must print true
aws sts get-caller-identity --query Arn --output text           # AWS signed in?
docker buildx version                                           # edge image build
```

Without push access to lechuza-prod, stop and tell Matthew. In a cloud
session, add the repository with `add_repo` (`access: push`) first.

## Step 1: check lechuza main is releasable

```bash
up=$(gh api repos/mwollenweber/lechuza/commits/main --jq .sha)
gh api "repos/mwollenweber/lechuza/actions/runs?head_sha=$up&event=push" \
  --jq '.workflow_runs[] | select(.name=="CI") | "\(.status) \(.conclusion) \(.html_url)"'
```

Release `$up` only if its CI run is `completed success`. If CI is still
running, rerun the query every few minutes until it completes. If it
failed, or no CI run exists for `$up`, stop and report it.

Pin `$up` for the rest of the run. A later merge to lechuza waits for the
next release.

## Step 2: merge in a fresh clone

Work in a new clone in the scratchpad (or a new temporary directory), never
in a working tree another agent may use.

```bash
work="$(mktemp -d)/lechuza-prod"
git clone https://github.com/mwollenweber/lechuza-prod "$work"
cd "$work"
git fetch https://github.com/mwollenweber/lechuza "$up"
old=$(git rev-parse origin/main)
git merge-base --is-ancestor "$up" "$old" && echo "already released"
```

If `$up` is already in lechuza-prod, there is nothing to merge: skip to
step 7 and verify production as it stands.

Otherwise merge:

```bash
git merge --no-ff --no-edit -m "Merge lechuza ${up:0:7} into lechuza-prod" "$up"
```

Conflicts:

- `LICENSE`, `README.md` and `pyproject.toml` take lechuza's side. Matthew
  decided on 2026-12-09 that lechuza-prod follows lechuza's license, which
  replaces lechuza-prod's own MIT commit (d290ab2). Resolve each with
  `git checkout --theirs -- <file> && git add <file>`. Only the first merge
  should hit these.
- Any other conflict means someone committed to lechuza-prod directly.
  Run `git merge --abort`, list the conflicting files and the prod-only
  commits (`git log --oneline "$up..$old"`), and stop. Matthew decides.

After resolving, the merged tree must equal lechuza's exactly, since prod
carries no changes of its own:

```bash
git diff --stat "$up" HEAD    # must print nothing
```

If it prints anything, stop and report the difference.

## Step 3: build the release plan

```bash
new=$(git rev-parse HEAD)
tag=${new:0:7}        # the image tag the Deploy workflow will push
"$SKILL/release-plan.sh" "$work" "$old" "$new"
```

The script lists the commits and every area the release touches, and ends
with `RISK: low` or `RISK: high`. Read the migration files it lists in
full, not just the flagged lines. For each new migration decide:

- Does it drop, rename or retype anything, or rewrite rows? That loses data
  or locks a table on the `db.t4g.micro` RDS instance while the api waits.
- Does the code in this release still work against the old schema during
  the minute between the new api starting and the migration finishing? The
  deploy restarts api and worker together, so the old code never runs
  against the new schema, but a failed migration leaves the new code on
  the old schema.
- Does it have a working `downgrade()`?

Write up the plan for Matthew: commits, migrations with your assessment,
whether edge sites need a rebuild, and every manual step found so far.

## Step 4: snapshot the database when there are migrations

RDS keeps 7 days of automated backups, so point-in-time restore exists for
every release. Add a manual snapshot when the release has migrations and
AWS is signed in:

```bash
snap="lechuza-pre-${tag}-$(date -u +%Y%m%dT%H%M%SZ)"
aws rds create-db-snapshot --db-instance-identifier lechuza --db-snapshot-identifier "$snap"
aws rds wait db-snapshot-available --db-snapshot-identifier "$snap"
```

A snapshot of the 20 GB volume costs up to about $1.90 a month while kept.
Tell Matthew its name and that he can delete it once the release has run
for a few days.

Without AWS access: if `release-plan.sh` flagged a migration line, stop and
ask Matthew whether to ship on automated backups alone. Otherwise go ahead
and note the missing snapshot in the report.

## Step 5: confirm and push

Show the plan and ask for the go-ahead (see Ground rules). Then:

```bash
git push origin HEAD:main
```

If the push is rejected because lechuza-prod `main` moved, fetch it, start
again at step 2 with the new `origin/main`, and tell Matthew it moved.

Record `$old`, `$new` and `$tag` for the report and for any rollback.

## Step 6: follow CI and Deploy

```bash
"$SKILL/wait-runs.sh" mwollenweber/lechuza-prod "$new"
```

It can take well over an hour when the worker's build cache is cold. Run it
in the background (`run_in_background`) and wait for it to exit; do not
poll with `sleep`. Exit codes:

- `0`: CI and Deploy passed. Continue to step 7.
- `1`: CI failed on the merge. Production is unchanged. Report the failing
  jobs and steps it printed and stop.
- `2`: Deploy failed. Production may be partly rolled out: promotion and
  `compose up` are not transactional, and migrations are not undone. Report
  the failing job and step, then still run step 7 to see what state the
  host is in.
- `3`: CI passed but no Deploy run started. Trigger it by hand:

  ```bash
  gh api -X POST repos/mwollenweber/lechuza-prod/actions/workflows/deploy.yml/dispatches -f ref=main
  ```

  then run `wait-runs.sh` again. If the API refuses the dispatch, make it a
  manual step: "Run workflow" on the Deploy workflow in lechuza-prod's
  Actions tab, or from the Mac in a lechuza-prod checkout at `$new`,
  `infra/aws/deploy.sh`.
- `4`: timed out. Report the run URL; the run may still finish.

### Edge image (only when the plan says edge needs a rebuild)

The deploy never builds the edge image. In parallel with the wait:

- If `terraform -chdir="$work/infra/aws/terraform" output ecr_edge` works
  (or the ECR repo `lechuza/edge` exists) and Docker buildx is present, run
  `"$work/infra/edge/build.sh"`. It pushes `:<commit>` and `:latest` for
  amd64 and arm64. Then add a manual step: on each ECR site, `./update.sh`
  in its site directory.
- Otherwise the sites build locally (`infra/edge/README.md`, "Running from
  a local build"). Add a manual step for each such site: update the box's
  checkout to `$new`, run `infra/edge/edge.sh setup ~/lechuza-site --build`,
  then `./edge.sh restart` in `~/lechuza-site`.
- If the plan lists edge site files, add a manual step to compare each
  site's `edge.yaml` and `.env` with the changed examples before restarting.

This session cannot reach the edge boxes, so restarting them is always
Matthew's step.

## Step 7: verify production

With AWS signed in, from the clone:

```bash
"$SKILL/verify-host.sh" "$work" "$tag"
```

It checks through Session Manager that the running digests are the
release's, every container is running and healthy, `/readyz` reaches the
database and S3, alembic is at its single head, the api and worker logged
no errors in the last 15 minutes, the retention timer is active and the
disk has room, and it lists each edge agent's last check-in. Any `FAIL`
line is a problem for the report. Read each `WARN` and the error lines and
decide whether they are new with this release. An agent last seen before
the deploy started may simply be stopped; compare with what Matthew
expects to be running and mention it either way.

Also try the public endpoint:

```bash
curl -sS -o /dev/null -w '%{http_code}\n' --max-time 10 https://lechuza.perdidoinstitute.com/healthz
```

Port 443 answers only `allowed_cidrs` (home), so a timeout from anywhere
else is expected and not a failure. A 5xx is a failure.

Without AWS access, the Deploy run's success is the only evidence. Its
"Roll out" step ends with `docker compose ps`; say so in the report, and
add a manual step for Matthew to run, from a lechuza-prod checkout on the
Mac:

```bash
.claude/skills/update-production/verify-host.sh . <tag>
```

## Step 8: report to Matthew

End with a report in this shape, and leave out any section that would be
empty:

```markdown
## lechuza production update: <shipped | failed | partly shipped | nothing to ship>

Released lechuza <up:0:7> as lechuza-prod <new:0:7> (image tag <tag>), replacing <old:0:7>.
CI: <url>. Deploy: <url>.

### Problems
- One bullet per FAIL, failed run, refused step or WARN judged new, with what you saw.

### Manual steps for you
- One bullet per step, in the order to do them, with the exact command and where to run it.

### Verified
- What was checked and passed, including the migration head and the snapshot name.

### Not verified
- Anything you could not check, and why.

### Rollback, if needed
- Code: on the Mac, in a lechuza-prod checkout at <old:0:7> (deploy.sh ships that checkout's compose.yml and Caddyfile), SKIP_BUILD=1 IMAGE_TAG=<old:0:7> infra/aws/deploy.sh
- Database: <snapshot name>, or point-in-time restore from before <deploy start, UTC>.
```

Use UTC ISO 8601 for every time. Rolling the images back does not undo
migrations; say so whenever the release had any.

Items that always become manual steps when the plan lists them:

- Terraform changes: `terraform -chdir=infra/aws/terraform plan`, read it,
  `apply`, then `infra/aws/github-vars.sh` if an output changed. docs/DEPLOY.md
  "Rolling out the committed changes" records what is deliberately unapplied.
- `user_data.sh` changes: apply the changed part on the host by hand over
  Session Manager; Terraform does not replace the instance.
- Secrets changes: add the new keys to `.env`, run
  `infra/aws/put-secrets.sh`, then rerun the Deploy workflow so the api
  restarts and reads them.
- Edge rebuilds and restarts (step 6).

If the `PushNotification` tool is available, send Matthew a one-line
summary (status, problem count, manual step count) as well, since a deploy
can outlast his attention.
