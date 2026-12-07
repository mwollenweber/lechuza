#!/bin/sh
# Runs inside LocalStack once it is ready: creates the queues and secrets the
# stack expects, the same names Terraform creates in AWS. Buckets live in the
# s3 service (see docker-compose.yml).
set -e
awslocal sqs create-queue --queue-name alpr-read >/dev/null || true
awslocal sqs create-queue --queue-name face-match >/dev/null || true
# Dev secrets, one JSON object per component keyed by variable name. In AWS
# Terraform creates the same three secrets and the task roles may read only
# their own.
DB_URL='postgresql+psycopg://lechuza:lechuza@db:5432/lechuza'
awslocal secretsmanager create-secret --name lechuza/api \
  --secret-string "{\"DATABASE_URL\": \"$DB_URL\", \"LECHUZA_AGENT_KEY\": \"$LECHUZA_AGENT_KEY\", \"SLACK_WEBHOOK_URL\": \"$SLACK_WEBHOOK_URL\", \"SMTP_USER\": \"$SMTP_USER\", \"SMTP_PASS\": \"$SMTP_PASS\", \"LECHUZA_ADMIN_PASSWORD\": \"$LECHUZA_ADMIN_PASSWORD\"}" >/dev/null 2>&1 \
  || awslocal secretsmanager put-secret-value --secret-id lechuza/api \
  --secret-string "{\"DATABASE_URL\": \"$DB_URL\", \"LECHUZA_AGENT_KEY\": \"$LECHUZA_AGENT_KEY\", \"SLACK_WEBHOOK_URL\": \"$SLACK_WEBHOOK_URL\", \"SMTP_USER\": \"$SMTP_USER\", \"SMTP_PASS\": \"$SMTP_PASS\", \"LECHUZA_ADMIN_PASSWORD\": \"$LECHUZA_ADMIN_PASSWORD\"}" >/dev/null
awslocal secretsmanager create-secret --name lechuza/worker \
  --secret-string "{\"DATABASE_URL\": \"$DB_URL\"}" >/dev/null 2>&1 \
  || awslocal secretsmanager put-secret-value --secret-id lechuza/worker --secret-string "{\"DATABASE_URL\": \"$DB_URL\"}" >/dev/null
echo "lechuza localstack init done"
