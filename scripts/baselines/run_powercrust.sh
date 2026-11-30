#!/usr/bin/env bash
# Run Power Crust (Amenta et al.) on normalised test shapes. Run inside WSL.
# Usage: bash run_powercrust.sh [shape ...]   (default: fandisk cup34 bunny)
# Output: results/powercrust/<shape>.off
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PC="$REPO/other_approaches/reconstruction/classical/PowerCrust/powercrust"
OUT="$REPO/results/powercrust"
mkdir -p "$OUT"

for s in "${@:-fandisk cup34 bunny}"; do
  for shape in $s; do
    W="/tmp/powercrust_$shape"
    rm -rf "$W" && mkdir -p "$W" && cd "$W" || exit 1
    # powercrust reads plain "x y z" points (no normals)
    cut -d' ' -f1-3 "$REPO/test_data/normalized/${shape}_pts.xyz" > in.pts
    t0=$(date +%s.%N)
    timeout 900 "$PC" -i in.pts > log.txt 2>&1
    rc=$?
    t1=$(date +%s.%N)
    if [ -f pc.off ]; then
      cp pc.off "$OUT/$shape.off"
      echo "OK   powercrust $shape rc=$rc time=$(python3 -c "print(round($t1-$t0,2))")s  V F E = $(sed -n 2p pc.off)"
    else
      echo "FAIL powercrust $shape rc=$rc"; tail -3 log.txt
    fi
  done
done
