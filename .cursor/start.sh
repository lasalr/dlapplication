#!/usr/bin/env bash
# Start the RabbitMQ broker used for coordinator <-> worker communication.
# Idempotent: does nothing if the broker is already up.
set -euo pipefail

if sudo rabbitmqctl status >/dev/null 2>&1; then
  echo "RabbitMQ already running."
  exit 0
fi

echo "Starting RabbitMQ server..."
sudo rabbitmq-server -detached

# Wait until the broker is reachable (up to ~60s).
for _ in $(seq 1 30); do
  if sudo rabbitmqctl status >/dev/null 2>&1; then
    echo "RabbitMQ is up and listening on localhost:5672."
    exit 0
  fi
  sleep 2
done

echo "RabbitMQ did not become ready in time." >&2
exit 1
