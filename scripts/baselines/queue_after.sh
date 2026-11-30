#!/usr/bin/env bash
# Wait until no other baseline batch is running, then run one batch. Usage: bash queue_after.sh "<methods>" "<shapes>"
while pgrep -f "run_batch.sh" >/dev/null; do sleep 30; done
exec bash "$(dirname "$0")/run_batch.sh" "$1" "$2"
