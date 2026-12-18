#!/usr/bin/env bash
# BF16 long-prompt prefill on Millie, 40 slots, default bias (no PHONE_BIAS override), no draft.
# Runs tools/millie2/apple/flash/bench_op4.py (unmodified) under gpu_run.sh, so the prompt matches the Q4 runs.
# Usage: prefill-bf16.sh <label> <chars> [runs, default 2]. Env MODEL_DIR + PROFILE run another model (e.g. the Q4 release, stock profile).
set -u
label=$1; chars=$2; runs=${3:-2}
S=$(cd "$(dirname "$0")" && pwd)   # this scripts folder
export OPS=${OPS:-$HOME/ops/millie-perf}   # work folder: worktrees, builds, results, MAC_GPU_OWNER
OWNER=${OWNER:-bench}   # must match the name in $OPS/MAC_GPU_OWNER (see gpu_run.sh)
D=${D:-$OPS/runs}; mkdir -p "$D/logs"; out=$D/results-prefill-$label.json
PROFILE=${PROFILE:-$D/prof-prefill.json}; MODEL_DIR=${MODEL_DIR:-$D/bf16-model}
[ "$PROFILE" = $D/prof-prefill.json ] && { python3 $S/mkprofile.py $D/prof-prefill.json 40 >/dev/null || exit 2; }
mkdir -p $D/caches/prefill-$label
page=$(sysctl -n hw.pagesize); mem=$D/logs/prefill-$label.mem.csv
( echo "time,free_pct,wired_gib"; while sleep 1; do
    w=$(vm_stat | awk '/Pages wired down/{gsub("\\.","",$4); print $4}')
    echo "$(date +%H:%M:%S),$(sysctl -n kern.memorystatus_level),$(awk -v w="$w" -v p="$page" 'BEGIN{printf "%.2f",w*p/1073741824}')"
  done ) > "$mem" &
sampler=$!
echo "=== $label ($chars chars, $runs runs) $(date +%H:%M:%S) free=$(sysctl -n kern.memorystatus_level)% disk: $(iostat -d -c 2 -w 1 disk0 | tail -1)"
$S/gpu_run.sh "$OWNER" env BENCH_MODEL_ID=${BENCH_MODEL_ID:-millie-2-flash-preview} python3 $S/bench_alias.py \
  --server $OPS/wt-fullprec/build-flash/millie-serve-flash --model "$MODEL_DIR" --profile "$PROFILE" \
  --cache $D/caches/prefill-$label --port 5931 --digest "${DIGEST_LABEL:-qwen4-35b-a3b-bf16}" --runs "$runs" --tag "bf16-$label-$(date +%H%M%S)" \
  --mode bench --only "${ONLY:-prefill-long}" --long-chars "$chars" --out "$out" 2>&1 \
  | grep -E "wall=|long prompt|server ready|KILLED|REFUSED|exited|stopping the"
rc=${PIPESTATUS[0]}
kill $sampler 2>/dev/null; wait $sampler 2>/dev/null
awk -F, 'NR>1{if($3>w)w=$3; if(m==""||$2<m)m=$2} END{print "peak wired",w,"GiB, min free",m"%"}' "$mem"
echo "prefill batch rows: $(grep -so '"prefillBatchRows":[0-9]*' "$out.server.log" | sort | uniq -c | tr '\n' ' ')"
echo "rc=$rc $(date +%H:%M:%S)"
