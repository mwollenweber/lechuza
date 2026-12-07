#!/usr/bin/env bash
# Delete everything Lechuza has recorded, keeping the camera configuration.
#
# Purged: events (plate reads, labels, face matches, hot list hits),
# identities and their embeddings, plate rules (hidden plates, hot lists,
# errors), crop and enrollment images in S3, pending face jobs in SQS, and
# the edge agent's local event files under var/edge (so `edge backfill`
# cannot resend them).
# Kept: cameras, agents and their keys, the schema, and edge config files.
#
# Usage: ./purge-lechuza.sh [--yes]
set -euo pipefail

cd "$(dirname "$0")"

EDGE_DATA_DIR="${EDGE_DATA_DIR:-var/edge}"
BUCKETS=(lechuza-crops lechuza-enroll)
QUEUES=(face-match alpr-read)

if [[ "${1:-}" != "--yes" ]]; then
  read -r -p "Purge all events, identities, plate rules and images? Cameras are kept. [y/N] " reply
  [[ "$reply" =~ ^[Yy]$ ]] || { echo "aborted"; exit 1; }
fi

psql() { docker compose exec -T db psql -U lechuza -d lechuza -v ON_ERROR_STOP=1 "$@"; }
aws_s3() {
  docker compose exec -T -e AWS_ACCESS_KEY_ID=test -e AWS_SECRET_ACCESS_KEY=test \
    -e AWS_DEFAULT_REGION=us-east-1 localstack aws --endpoint-url http://s3:7070 "$@"
}

echo "== database"
# Every table is named, so a new table that references these stops the
# purge instead of being emptied by CASCADE.
psql -c "TRUNCATE event, plate_read, hotlist_hit, label, face_match,
                  embedding, identity, plate_rule, tag"

echo "== s3"
for bucket in "${BUCKETS[@]}"; do
  aws_s3 s3 rm "s3://$bucket" --recursive --only-show-errors
done

echo "== sqs"
for queue in "${QUEUES[@]}"; do
  url=$(docker compose exec -T localstack awslocal sqs get-queue-url \
    --queue-name "$queue" --query QueueUrl --output text)
  docker compose exec -T localstack awslocal sqs purge-queue --queue-url "$url"
done

echo "== edge files"
if pgrep -f "edge run" >/dev/null; then
  echo "edge agent is running; stop it and rerun to delete $EDGE_DATA_DIR/{alpr,faces}" >&2
else
  rm -rf "${EDGE_DATA_DIR:?}/alpr" "${EDGE_DATA_DIR:?}/faces"
fi

echo "== remaining"
psql -c "SELECT (SELECT count(*) FROM event) AS events,
                (SELECT count(*) FROM identity) AS identities,
                (SELECT count(*) FROM plate_rule) AS plate_rules,
                (SELECT count(*) FROM camera) AS cameras"
