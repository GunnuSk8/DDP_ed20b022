#!/usr/bin/env bash
# Like queue_after.sh, but also waits for any queue_after.sh waiter, so it always runs after the batches queued
# before it (queue_after.sh exec's into run_batch.sh, so at least one of the two is always visible while queued work remains).
while pgrep -f "queue_after.sh|run_batch.sh" >/dev/null; do sleep 30; done
exec bash "$(dirname "$0")/run_batch.sh" "$1" "$2"
