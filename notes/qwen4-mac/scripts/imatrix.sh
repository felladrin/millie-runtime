#!/bin/bash
# Collect an importance matrix with upstream llama-imatrix on CPU, from our RTN Q4 work file.
# Usage: imatrix.sh [chunks, default all]   Output: $HOME/models/ours-q4-work/imatrix-fr8.gguf (saved every 10 chunks)
set -u
S=$(cd "$(dirname "$0")" && pwd)   # this scripts folder
export OPS=${OPS:-$HOME/ops/millie-perf}   # work folder: worktrees, builds, results, MAC_GPU_OWNER
OWNER=${OWNER:-bench}   # must match the name in $OPS/MAC_GPU_OWNER (see gpu_run.sh)
D=${D:-$OPS/runs}   # log folder ($D/logs)
mkdir -p "$D/logs"
W=${W:-$HOME/models/ours-q4-work}
CALIB=${CALIB:-$D/calib-fr8.txt}   # not in the repo, see README section 6
chunks=${1:--1}
echo "=== imatrix $(date +%H:%M:%S) free=$(sysctl -n kern.memorystatus_level)% chunks=$chunks"
$S/gpu_run.sh "$OWNER" $OPS/upstream-llama/build-cpu/bin/llama-imatrix \
  -m $W/ours-q4-base.gguf -f "$CALIB" \
  -o $W/imatrix-fr8.gguf -ofreq 10 --chunks "$chunks" \
  -c 512 -b 2048 -ub 2048 -t 8 -ngl 0 --no-ppl > $D/logs/imatrix-fr8.log 2>&1
echo "rc=$? $(date +%H:%M:%S) free=$(sysctl -n kern.memorystatus_level)%"
grep -aE "tokenizing|tokens|chunks|KILLED|REFUSED|error|saving|stored" $D/logs/imatrix-fr8.log | tail -8
