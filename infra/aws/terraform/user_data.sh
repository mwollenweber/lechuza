#!/bin/bash
# First boot of the lechuza host (Amazon Linux 2023, arm64): Docker with the
# Compose plugin, a swap file, and the nightly retention timer. The Compose
# files and their environment arrive later from infra/aws/deploy.sh.
set -euxo pipefail

dnf install -y docker
systemctl enable --now docker

COMPOSE_VERSION=v2.29.7
mkdir -p /usr/libexec/docker/cli-plugins
curl -fsSL -o /usr/libexec/docker/cli-plugins/docker-compose \
  "https://github.com/docker/compose/releases/download/${COMPOSE_VERSION}/docker-compose-linux-aarch64"
chmod 0755 /usr/libexec/docker/cli-plugins/docker-compose

# 2 GB of RAM is tight once the face models load; swap absorbs the peaks.
if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 0600 /swapfile
  mkswap /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
swapon -a

install -d -m 0750 /opt/lechuza

cat > /etc/systemd/system/lechuza-retention.service <<'UNIT'
[Unit]
Description=lechuza retention: delete expired events and their S3 objects
After=docker.service
Requires=docker.service
ConditionPathExists=/opt/lechuza/compose.yml

[Service]
Type=oneshot
WorkingDirectory=/opt/lechuza
ExecStart=/usr/bin/docker compose run --rm --no-deps api python -m api.retention
UNIT

cat > /etc/systemd/system/lechuza-retention.timer <<'UNIT'
[Unit]
Description=Nightly lechuza retention

[Timer]
OnCalendar=*-*-* 09:15:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now lechuza-retention.timer
