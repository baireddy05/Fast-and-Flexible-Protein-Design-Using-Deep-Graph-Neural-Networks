#!/bin/sh
# Run on the dedicated Ubuntu VM after extracting the release.
set -eu
cd "$(dirname "$0")"
if ! sudo docker compose version >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y docker.io docker-compose-v2
fi
sudo systemctl enable --now docker
sudo docker compose config --quiet
sudo docker compose up --build --detach --wait --wait-timeout 240
sudo docker compose ps
