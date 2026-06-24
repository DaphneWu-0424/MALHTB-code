#!/usr/bin/env bash
# Pre-pull MARBLE database scenario Docker images (best-effort).
set -euo pipefail

if [[ "${SKIP_DOCKER_PULL:-0}" == "1" ]]; then
  echo "SKIP_DOCKER_PULL=1 — skipping Docker image pre-pull."
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "WARN: docker not found; database scenario may fail at runtime."
  exit 0
fi

IMAGES=(
  "postgres:16"
  "quay.io/prometheuscommunity/postgres-exporter:v0.15.0"
  "prom/prometheus:v2.54.1"
  "prom/node-exporter:v1.8.2"
)

echo "Pre-pulling MARBLE DB stack images (best-effort) ..."
for image in "${IMAGES[@]}"; do
  echo "  -> ${image}"
  if ! docker pull "${image}"; then
    echo "WARN: failed to pull ${image}; DB env may fall back to postgres-only."
  fi
done
