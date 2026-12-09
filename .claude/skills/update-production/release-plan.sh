#!/usr/bin/env bash
# Classify what a production update changes, so the update-production skill
# knows which steps it needs: migrations to review, an edge image to rebuild,
# Terraform or secrets the deploy does not apply. Read-only.
#
#   release-plan.sh REPO_DIR OLD NEW
#
# REPO_DIR is a lechuza-prod checkout holding both commits. OLD is what
# production runs now (lechuza-prod main before the merge), NEW the merge.
# Prints sections; a section is left out when nothing in it changed. The last
# line is RISK: low, medium (new migrations) or high (a migration drops or
# rewrites data, an old migration changed, Terraform or the deploy pipeline
# changed), which says how closely a person should look before it ships.
set -euo pipefail

[ $# -eq 3 ] || { echo "usage: $0 REPO_DIR OLD NEW" >&2; exit 2; }
repo="$1" old="$2" new="$3"
g() { git -C "$repo" "$@"; }
g rev-parse --verify -q "$old^{commit}" >/dev/null || { echo "error: no commit $old" >&2; exit 2; }
g rev-parse --verify -q "$new^{commit}" >/dev/null || { echo "error: no commit $new" >&2; exit 2; }

changed="$(g diff --name-only "$old" "$new")"
match() { printf '%s\n' "$changed" | grep -E "$1" || true; }
section() {
  [ -n "$2" ] || return 0
  printf '\n## %s\n' "$1"
  printf '%s\n' "$2" | sed 's/^/  /'
}
risk=low

printf '## Commits (%s..%s)\n' "$(g rev-parse --short "$old")" "$(g rev-parse --short "$new")"
g log --oneline --no-merges "$old..$new" | sed 's/^/  /'

migrations_added="$(g diff --name-only --diff-filter=A "$old" "$new" -- api/migrations/versions)"
# A migration that already ran in production is never run again, so editing
# or deleting one changes nothing there and usually means a mistake.
migrations_edited="$(g diff --name-only --diff-filter=MDR "$old" "$new" -- api/migrations/versions)"
section "Migrations: new (the api runs alembic upgrade head on start)" "$migrations_added"
[ -z "$migrations_added" ] || risk=medium
if [ -n "$migrations_edited" ]; then
  section "Migrations: EDITED or DELETED after release" "$migrations_edited"
  risk=high
fi

# Operations that drop or rewrite data, or lock a table while they rewrite it.
# Only upgrade() runs on deploy; downgrade() drops things by design.
destructive=""
while IFS= read -r f; do
  [ -n "$f" ] || continue
  hits="$(g show "$new:$f" | awk '
    /^def upgrade/ { on = 1 }
    /^def downgrade/ { on = 0 }
    on && /drop_table|drop_column|drop_constraint|drop_index|rename_table|alter_column|op\.execute|DELETE |UPDATE |TRUNCATE/ {
      print NR ":" $0
    }')"
  [ -z "$hits" ] || destructive+="$f"$'\n'"$(printf '%s\n' "$hits" | sed 's/^/  /')"$'\n'
done <<< "$migrations_added"
if [ -n "$destructive" ]; then
  section "Migrations: upgrade() lines to review (drops, renames, type changes, raw SQL)" "${destructive%$'\n'}"
  risk=high
fi

section "Edge image: rebuild needed (edge code, shared code or dependencies)" \
  "$(match '^(edge/|common/|vision/|pyproject\.toml$|uv\.lock$|infra/edge/(Dockerfile|build\.sh|edge\.sh|update\.sh)$)')"
section "Edge site files: check each site's edge.yaml, .env and Compose files" \
  "$(match '^(edge\.example\.yaml|hotlist\.example\.yaml|infra/edge/(compose[^/]*\.yml|env\.example|pull\.env\.example|logs[^/]*))$')"
section "Host files: rolled out by the deploy" "$(match '^infra/aws/host/')"
section "Dependencies: a cold worker build can take most of an hour" "$(match '^(pyproject\.toml|uv\.lock)$')"

terraform="$(match '^infra/aws/terraform/')"
section "Terraform: NOT applied by the deploy" "$terraform"
# user_data_replace_on_change is false, so a change reaches the host only by hand.
section "Host bootstrap (user_data.sh): NOT applied to the running host" \
  "$(match '^infra/aws/terraform/user_data\.sh$')"
section "Secrets: a new key may need infra/aws/put-secrets.sh" \
  "$(match '^(\.env\.example|common/secrets\.py|infra/aws/put-secrets\.sh)$')"

pipeline="$(match '^(\.github/workflows/|infra/aws/(deploy|lib)\.sh$)')"
if [ -n "$pipeline" ]; then
  section "Deploy pipeline changed: this release deploys with the new pipeline" "$pipeline"
  risk=high
fi
[ -z "$terraform" ] || risk=high

printf '\nRISK: %s\n' "$risk"
