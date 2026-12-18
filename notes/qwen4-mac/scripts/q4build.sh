#!/bin/bash
# Build a Q4 from the BF16 GGUF the way the release is laid out (run it inside your own MAC_GPU window).
# Steps (each under gpu_run.sh): dry-run, llama-quantize, PLE q2 table (best rule), PLE table copied from the release, compare.
# Usage: q4build.sh <step...>   steps: dry quant pleBest pleOfficial compare
set -u
S=$(cd "$(dirname "$0")" && pwd)   # this scripts folder
export OPS=${OPS:-$HOME/ops/millie-perf}   # work folder: worktrees, builds, results, MAC_GPU_OWNER
OWNER=${OWNER:-bench}   # must match the name in $OPS/MAC_GPU_OWNER (see gpu_run.sh)
D=${D:-$OPS/runs}   # log folder ($D/logs)
mkdir -p "$D/logs"
WT=${WT:-$OPS/wt-fullprec}   # checkout of fullprec/qwen4-bf16 with its .venv
PY=$WT/.venv/bin/python
M=${M:-$HOME/models}
BF16=${BF16:-$M/Qwen4-35B-A3B-BF16.gguf}
REL=${REL:-$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4}   # official Q4 release folder
W=$M/ours-q4-work; mkdir -p $W
QARGS=(--pure --token-embedding-type q4_0 --output-tensor-type q4_0
  --tensor-type hc_=q8_0 --tensor-type ffn_gate_inp_shexp=f32 --tensor-type ssm_alpha=f32
  --tensor-type ssm_beta=f32 --tensor-type ple_conv1d=f32 --tensor-type per_layer_token_embd=q4_0)
floor() { local f; f=$(df -g $M | awk 'NR==2{print $4}'); echo "disk free ${f} GiB"; [ "$f" -ge "$1" ] || { echo "REFUSED: under ${1} GiB free"; exit 3; }; }
for step in "$@"; do
  echo "=== $step $(date +%H:%M:%S) free=$(sysctl -n kern.memorystatus_level)%"
  case $step in
    dry)  $S/gpu_run.sh "$OWNER" $OPS/upstream-llama/build-cpu/bin/llama-quantize --dry-run "${QARGS[@]}" $BF16 Q4_0 8 > $D/logs/q4-dry.log 2>&1; echo rc=$?
          grep -oE "\(([a-z0-9_]+)\)$|size = [0-9.]+ MiB$" $D/logs/q4-dry.log | sed -E 's/size = .*/(kept)/' | sort | uniq -c ;;
    quant) floor 155; [ -e $W/ours-q4-base.gguf ] && { echo "exists"; exit 4; }
          $S/gpu_run.sh "$OWNER" $OPS/upstream-llama/build-cpu/bin/llama-quantize "${QARGS[@]}" $BF16 $W/ours-q4-base.gguf Q4_0 8 > $D/logs/q4-quant.log 2>&1; echo rc=$?; tail -3 $D/logs/q4-quant.log ;;
    pleBest) floor 156; mkdir -p $M/ours-pleBest
          $S/gpu_run.sh "$OWNER" $PY -I $WT/tools/millie2/apple/flash/ple_q2.py --in $W/ours-q4-base.gguf --out $M/ours-pleBest/ours-pleBest.gguf --bf16 $BF16 --cache $W/ple-best.q2 --workers 8 2>&1 | tail -4
          cp -n $REL/flash-router.bin $M/ours-pleBest/ ;;
    pleOfficial) floor 150; mkdir -p $M/ours-pleOfficial
          $S/gpu_run.sh "$OWNER" $PY -I $WT/tools/millie2/apple/flash/ple_q2.py --in $W/ours-q4-base.gguf --out $M/ours-pleOfficial/ours-pleOfficial.gguf --copy-from $REL 2>&1 | tail -2
          cp -n $REL/flash-router.bin $M/ours-pleOfficial/ ;;
    compare) for m in pleBest pleOfficial; do [ -e $M/ours-$m/ours-$m.gguf ] && \
          $S/gpu_run.sh "$OWNER" $PY -I $S/q4compare.py $M/ours-$m/ours-$m.gguf $REL | tee $D/logs/q4-compare-$m.log; done ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
  echo "=== $step done $(date +%H:%M:%S) free=$(sysctl -n kern.memorystatus_level)%"
done
