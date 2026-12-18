#!/usr/bin/env bash
# Quality eval: one quality.py server run under gpu_run.sh, with a per-second memory sampler.
# Usage: fr8.sh <label> <q4|bf16|bf16-b05|other> [part i/n, default 0/1] [limit, default 0]
# "other" (a third model file, e.g. a round-to-nearest Q4) needs env MODEL_DIR, DIGEST and PROFILE.
set -u
label=$1; kind=$2; part=${3:-0/1}; limit=${4:-0}
S=$(cd "$(dirname "$0")" && pwd)   # this scripts folder
export OPS=${OPS:-$HOME/ops/millie-perf}   # work folder: worktrees, builds, results, MAC_GPU_OWNER
OWNER=${OWNER:-bench}   # must match the name in $OPS/MAC_GPU_OWNER (see gpu_run.sh)
REL=${REL:-$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4}   # official Q4 release folder
R=${R:-$OPS/results/fr8}
BIN=$OPS/wt-fullprec/build-flash/millie-serve-flash   # fullprec build (bdb129f in the measured runs)
case $kind in
  q4) MODEL=$REL
      DIGEST=a1755b8aadb44e9fae408b5b79308707ee9ee8a7d56d9370fe9471640d9395d5; PROF=$R/prof-q4.json;;
  bf16) MODEL=$OPS/runs/bf16-model; DIGEST=qwen4-35b-a3b-bf16; PROF=$R/prof-bf16.json;;
  bf16-b05) MODEL=$OPS/runs/bf16-model; DIGEST=qwen4-35b-a3b-bf16; PROF=$R/prof-bf16-b05.json;;
  other) MODEL=$MODEL_DIR; PROF=$PROFILE;;
  *) echo "unknown kind $kind" >&2; exit 2;;
esac
out=$R/$label-p${part%/*}.json; mem=$out.mem; : > "$mem"
( pg=$(sysctl -n hw.pagesize); while :; do
    w=$(vm_stat | awk '/Pages wired down/ {gsub("\\.","",$4); print $4}')
    echo "$(sysctl -n kern.memorystatus_level) $((w*pg))" >> "$mem"; sleep 1; done ) &
sampler=$!
echo "--- $label $kind part $part limit $limit -> $out $(date '+%H:%M:%S') free=$(sysctl -n kern.memorystatus_level)%"
"$S/gpu_run.sh" "$OWNER" python3 "$S/quality.py" --server "$BIN" --model "$MODEL" --profile "$PROF" \
  --cache "$OPS/wt-perf/build/flash-cache-fr8-$label" --digest "$DIGEST" --out "$out" --part "$part" --limit "$limit" --min-free "${MIN_FREE:-20}" 2>&1 \
  | grep -vE "^\s*$" | tail -20
rc=${PIPESTATUS[0]}
kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
echo "    memory: $(awk 'NR==1{m=$1;w=$2} {if($1<m)m=$1; if($2>w)w=$2} END{printf "min free %d%%, peak wired %.2f GiB (%d samples)", m, w/1073741824, NR}' "$mem") rc=$rc $(date '+%H:%M:%S')"
grep -saE "KILLED|WARN|GGML_ASSERT" "$out.server.log" | head -3
exit "$rc"
