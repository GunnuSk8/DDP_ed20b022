#!/usr/bin/env bash
# Runs after everything queued with queue_after.sh and queue_last.sh (and any running batch) has finished.
while pgrep -f "queue_after.sh|queue_last.sh|run_batch.sh" >/dev/null; do sleep 30; done
exec bash "$(dirname "$0")/run_batch.sh" "$1" "$2"
