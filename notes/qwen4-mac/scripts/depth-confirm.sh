#!/usr/bin/env bash
# Paired draft depth 4 vs depth 2, decode-256 on the 4161-token prompt.
# Every server start goes through gpu_run.sh, one bench invocation at a time, so the
# guard's child is the Python bench and its pkill -P reaches the server.
# Arm order alternates per round; both arms of a round share one prompt tag, so their
# 256-token greedy outputs must match. Stops at the first non-zero exit, never retries.
# Usage: depth-confirm.sh <rounds> <outdir>
set -u
ROUNDS=$1; OUTDIR=$2
S=$(cd "$(dirname "$0")" && pwd)   # this scripts folder
export OPS=${OPS:-$HOME/ops/millie-perf}   # work folder: worktrees, builds, results, MAC_GPU_OWNER
OWNER=${OWNER:-bench}   # must match the name in $OPS/MAC_GPU_OWNER (see gpu_run.sh)
REL=${REL:-$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4}   # official Q4 release folder
WT=${WT:-$OPS/wt-perf}   # checkout of perf/qwen4-mac, built and installed in build/flash-mac-install
M=$REL
D=a1755b8aadb44e9fae408b5b79308707ee9ee8a7d56d9370fe9471640d9395d5
DF=${DF:-$HOME/Repositories/millie-runtime/build/millie-runtime-0.4.0-macos-arm64/share/millie2/flash/radix-q8.gguf}   # radix-q8 draft from the 0.4.0 package
mkdir -p "$OUTDIR"
run_arm() { # <label> <round> <tag> <extra args...>
  local label=$1 r=$2 tag=$3; shift 3
  echo "=== round $r arm $label $(date '+%H:%M:%S') free=$(sysctl -n kern.memorystatus_level)%"
  "$S/gpu_run.sh" "$OWNER" python3 "$WT/tools/millie2/apple/flash/bench_op4.py" \
    --server "$WT/build/flash-mac-install/bin/millie-serve-flash" --model "$M" \
    --profile "$WT/build/flash-mac-install/share/millie2/flash/metal-profile.json" \
    --cache "$WT/build/flash-cache-main" --port 5901 --digest "$D" --df-model "$DF" \
    --runs 1 --tag "$tag" --out "$OUTDIR/$label-$r.json" "$@" 2>&1 | grep -E "wall=|correctness|KILLED|REFUSED|exited|stopping the"
  local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] || { echo "STOP: rc=$rc on round $r arm $label"; exit "$rc"; }
}
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) = 1 ]; then order="d4 d2"; else order="d2 d4"; fi
  for arm in $order; do
    if [ "$arm" = d2 ]; then extra=(--env MILLIE_FLASH_DFLASH_DRAFT_TOKENS=2); else extra=(); fi
    run_arm "$arm" "$r" "cf$r" --mode bench --only decode-256 ${extra[@]+"${extra[@]}"}
  done
done
# Short-prompt greedy check, 3 prompts x 128 tokens, once per arm.
run_arm d4 correct x --mode correct
run_arm d2 correct x --mode correct --env MILLIE_FLASH_DFLASH_DRAFT_TOKENS=2
echo "done $(date '+%H:%M:%S')"
