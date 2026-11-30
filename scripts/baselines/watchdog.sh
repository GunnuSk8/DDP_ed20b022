#!/usr/bin/env bash
# Watchdog for baseline batches (run inside WSL). Prints a line only when something needs attention:
#   RESULT <summary line>      every new OK/FAIL line appended to results/summary.txt
#   STALL  <method shape ...>  the running job used <5% CPU (all its processes) and <5% GPU for STALL_MIN minutes
#   IDLE                       no run_batch.sh/queue_after.sh left (all batches finished or died); then exits
# Usage: bash watchdog.sh [check_interval_s=120] [stall_min=10]
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
SUM="$REPO/results/summary.txt"
INT="${1:-120}"; STALL_MIN="${2:-10}"
seen=$(wc -l < "$SUM"); quiet=0
while true; do
  n=$(wc -l < "$SUM")
  [ "$n" -gt "$seen" ] && sed -n "$((seen+1)),${n}p" "$SUM" | sed 's/^/RESULT /' && seen=$n
  if ! pgrep -f "run_batch.sh|queue_after.sh|queue_last.sh|queue_final.sh" >/dev/null; then echo "IDLE no batch running"; exit 0; fi
  job=$(pgrep -af "^bash /tmp/run_neural_[0-9]+\.sh" | head -1 | awk '{print $4, $5}')
  if [ -n "$job" ]; then
    # CPU% over the LAST interval (ps pcpu is a lifetime average and would hide a hang): delta of summed
    # utime+stime clock ticks of all python processes since the previous check. GPU utilisation is instantaneous.
    ticks=$(cat /proc/[0-9]*/stat 2>/dev/null | awk '$2 ~ /python/ {s+=$14+$15} END {printf "%d", s}')
    d=$(( ticks - ${prev_ticks:-0} )); prev_ticks=$ticks   # first check: whole history counts -> never "quiet"
    [ "$d" -lt 0 ] && d=10000   # a process exited/started -> count as activity
    cpu=$(( d * 100 / (INT * $(getconf CLK_TCK)) ))
    gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ "${cpu:-0}" -lt 5 ] && [ "${gpu:-0}" -lt 5 ]; then quiet=$((quiet + INT)); else quiet=0; fi
    [ "$quiet" -ge $((STALL_MIN * 60)) ] && echo "STALL $job cpu=${cpu}% gpu=${gpu}% idle_for=$((quiet/60))min" && quiet=0
    # swap thrash: GPU can still read 100% while workers crawl through swap (seen with Point2CAD, 4 CUDA workers)
    swap=$(free -m | awk '/^Swap/ {print $3}')
    if [ "${swap:-0}" -gt 4096 ]; then [ -z "$swapwarn" ] && echo "MEMORY $job swap_used=${swap}MB (thrashing risk)"; swapwarn=1; else swapwarn=""; fi
    # no log output for 20 min (logs are unbuffered; some phases are legitimately quiet, so this is a warning)
    lf="$REPO/results/${job% *}/${job#* }.log"
    if [ -f "$lf" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$lf") ))
      if [ "$age" -gt 1200 ]; then [ "$lastwarn" != "$job" ] && echo "NOPROGRESS $job log unchanged for $((age/60))min"; lastwarn=$job; fi
    fi
  fi
  sleep "$INT"
done
