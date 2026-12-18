#!/bin/bash
# Run one model process on this 32 GB Mac under the MAC_GPU rules, with a memory watchdog.
# Usage: gpu_run.sh <owner-name> <command> [args...]   (runs only when $OPS/MAC_GPU_OWNER holds <owner-name>)
# Why: on 2026-12-17 ~04:40 an upstream llama-server (BF16, 103 GiB mmap, Metal) and a
# millie-serve-flash started by a benchmark ran at the same time; the Mac hung and
# rebooted with "watchdog timeout: no checkins from watchdogd in 94 seconds".
set -u
OPS=${OPS:-$HOME/ops/millie-perf}   # folder that holds MAC_GPU_OWNER
me=${1:?operator name}; shift
[ $# -gt 0 ] || { echo "gpu_run: no command given" >&2; exit 2; }
owner=$(tr -d '[:space:]' < "$OPS/MAC_GPU_OWNER")
[ "$owner" = "$me" ] || { echo "gpu_run: REFUSED, MAC_GPU_OWNER is '$owner', not '$me'" >&2; exit 3; }
others=$(pgrep -lx 'millie-serve-flash|llama-server|llama-cli|llama-bench|millie-chat')
[ -z "$others" ] || { echo "gpu_run: REFUSED, another model process is running:" >&2; echo "$others" >&2; exit 4; }
running=$(curl -s -m 3 http://127.0.0.1:11434/running)
case "$running" in *'"running":[]'*) ;; *) echo "gpu_run: REFUSED, llama-swap has a model loaded: $running" >&2; exit 5;; esac
MIN_FREE=${GPU_RUN_MIN_FREE:-12}          # kern.memorystatus_level, percent of memory free
MAX_WIRED_GIB=${GPU_RUN_MAX_WIRED_GIB:-22} # wired memory ceiling
"$@" &
child=$!
# bash makes a script's & child ignore SIGINT, so Ctrl+C on the guard alone left an
# unwatched server behind (2026-12-17 07:08). Pass every stop signal on to the child.
stop_child() { echo "gpu_run: stopping pid $child on signal at $(date +%H:%M:%S)" >&2
  pkill -TERM -P "$child"; kill -TERM "$child" 2>/dev/null; sleep 3
  pkill -KILL -P "$child" 2>/dev/null; kill -KILL "$child" 2>/dev/null; exit 130; }
trap stop_child INT TERM HUP
page=$(sysctl -n hw.pagesize)
while kill -0 "$child" 2>/dev/null; do
  free=$(sysctl -n kern.memorystatus_level)
  wired=$(vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); print $4}')
  wired_gib=$(( wired * page / 1073741824 ))
  if [ "$free" -lt "$MIN_FREE" ] || [ "$wired_gib" -gt "$MAX_WIRED_GIB" ]; then
    echo "gpu_run: KILLED pid $child and its children: free ${free}% (min $MIN_FREE), wired ${wired_gib} GiB (max $MAX_WIRED_GIB) at $(date +%H:%M:%S)" >&2
    pkill -TERM -P "$child"; kill -TERM "$child"; sleep 3
    pkill -KILL -P "$child" 2>/dev/null; kill -KILL "$child" 2>/dev/null
    wait "$child" 2>/dev/null
    exit 137
  fi
  sleep 1
done
wait "$child"
