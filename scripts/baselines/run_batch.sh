#!/usr/bin/env bash
# Run several neural baselines sequentially (WSL) and append status lines to results/summary.txt.
# Usage: bash run_batch.sh "method1 method2" "shape1 shape2"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# Copy the runner first so editing run_neural.sh during a batch cannot corrupt the running copy.
RUNNER="/tmp/run_neural_$$.sh"; cp "$REPO/scripts/baselines/run_neural.sh" "$RUNNER"
sed -i "s#^REPO=.*#REPO='$REPO'#" "$RUNNER"
for m in $1; do
  for s in $2; do
    line=$(bash "$RUNNER" "$m" "$s" 2>&1)
    echo "$(date '+%F %T')  $line" | tee -a "$REPO/results/summary.txt"
  done
done
rm -f "$RUNNER"
