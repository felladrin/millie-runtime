# Q4 for Millie from a BF16 GGUF (Qwen4-35B-A3B and its fine-tunes)

The result runs on Millie at the official Q4 file's speed and memory. It is not a byte copy of the official file: the release used a quantizer we cannot reproduce (see "What is not reproduced, and why" below). Measured on 17 Dec 2026 (MacBook M1 Max, 32 GB, fullprec build at bdb129f, stock profile):

| File | Decode-256, tok/s | 4k prefill, tok/s | Peak wired | Proof vs official text | BF16 reference prompts fully matched (32 tokens) |
|---|---|---|---|---|---|
| Official Q4 release | 40.24 / 40.78 | 418.5 / 429.8 | 10.52 GiB | 10/10 | 3/10 |
| Ours, PLE by ple_q2 (`ours-pleBest`) | 41.49 / 41.28 | 417.0 / 428.9 | 10.53 GiB | 1/10 | 2/10 |
| Ours, official PLE copied (`ours-pleOfficial`) | 41.01 / 41.31 | 417.4 / 424.3 | 10.76 GiB | 1/10 | 1/10 |

On first-token top-5 (10 prompts), ours picks the same top-1 as the official file 9/10 and 8/10. On 3 prompts with BF16 probabilities, the official file is closer to BF16. That small sample says our plain Q4_0 is a little behind the release's quantizer; it does not size the gap. The PLE table is not the cause: both of our files are equally far from the official one.

## What you need

- The BF16 GGUF of the model (one file, 103 GiB for Qwen4-35B-A3B), in the qwen4exp layout: the same tensor names and shapes as the official release (1022 tensors).
- `llama-quantize` from upstream llama.cpp, a CPU-only build: `cmake --build upstream-llama/build-cpu --target llama-quantize -j 4` (built at upstream e2dd959).
- `tools/millie2/apple/flash/ple_q2.py` from branch `fullprec/qwen4-bf16` (commit 977a769), run with the worktree's venv (numpy; gguf-py is loaded from the checkout).
- `flash-router.bin` from the official release folder.
- Disk: 85 GiB for the work file (29.4 GiB), the PLE cache (6.0 GiB) and one or two finished files (24.6 GiB each).
- Time on the M1 Max: quantize 59 s, PLE table 20 min on 8 CPU workers, PLE copy 1.4 min.

On the shared Mac, every step runs under `gpu_run.sh` inside your own MAC_GPU window: each step streams the BF16 file through the page cache.

## Commands

The same steps are scripted in `scripts/q4build.sh` (`dry quant pleBest pleOfficial compare`).

```bash
OPS=$HOME/ops/millie-perf; WT=$OPS/wt-fullprec; PY=$WT/.venv/bin/python
QUANTIZE=$OPS/upstream-llama/build-cpu/bin/llama-quantize
BF16=$HOME/models/Qwen4-35B-A3B-BF16.gguf
REL=$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4
W=$HOME/models/ours-q4-work; mkdir -p $W
QARGS=(--pure --token-embedding-type q4_0 --output-tensor-type q4_0
  --tensor-type hc_=q8_0
  --tensor-type ffn_gate_inp_shexp=f32 --tensor-type ssm_alpha=f32
  --tensor-type ssm_beta=f32 --tensor-type ple_conv1d=f32
  --tensor-type per_layer_token_embd=q4_0)

# 1. Check the type map first (reads headers only): expect 375 q4_0, 242 q8_0, 405 kept (all f32).
$QUANTIZE --dry-run "${QARGS[@]}" $BF16 Q4_0 8

# 2. Quantize. per_layer_token_embd becomes Q4_0 here only as a placeholder.
$QUANTIZE "${QARGS[@]}" $BF16 $W/ours-q4-base.gguf Q4_0 8

# 3a. Replace the PLE table with one quantized from this model's BF16 table.
mkdir -p $HOME/models/ours-pleBest
$PY -I $WT/tools/millie2/apple/flash/ple_q2.py --in $W/ours-q4-base.gguf \
  --out $HOME/models/ours-pleBest/ours-pleBest.gguf --bf16 $BF16 --cache $W/ple-best.q2 --workers 8
# 3b. Or copy the official table (only when the PLE table is unchanged, see below).
mkdir -p $HOME/models/ours-pleOfficial
$PY -I $WT/tools/millie2/apple/flash/ple_q2.py --in $W/ours-q4-base.gguf \
  --out $HOME/models/ours-pleOfficial/ours-pleOfficial.gguf --copy-from $REL

# 4. Millie looks for flash-router.bin beside the GGUF.
cp $REL/flash-router.bin $HOME/models/ours-pleBest/

# 5. Optional: compare every tensor with the release (types, shapes, identical blocks).
$PY -I scripts/q4compare.py $HOME/models/ours-pleBest/ours-pleBest.gguf $REL
```

Check the tool before you trust it: `$PY -I $WT/tools/millie2/apple/flash/ple_q2.py --selftest` prints `ple_q2 selftest: ok`.

Serve the file like the release: `millie-serve-flash <dir>/ours-pleBest.gguf <profile> <cache dir> <port> <identity>`. A single file that is not named like the release answers to the model id `millie-2-flash-preview` (ChatRequest.hpp:5-10). The PHONE_BIAS default stays at the profile's 0.5, because the experts are quantized (ExpertBias.hpp).

## Why these settings

The official file keeps this layout (checked tensor by tensor):

- Q4_0: every other BF16 weight, including the experts, token_embd and output.
- Q8_0: the hyper-connection weights (`hc_*`, `output_hc_*`).
- F32, kept as in the BF16 file: norms, `ffn_gate_inp`, `ffn_gate_inp_shexp`, `indexer.*`, the small `ssm_*` tensors, and `ple_conv1d` with the PLE norms.
- A 2-bit table for `per_layer_token_embd`: I8 [40, rows]. Each row holds 32 bytes of 2-bit codes and four fp16 scales.

`--pure` stops llama-quantize's per-tensor type mixture. Its keep rules already cover norms, `ffn_gate_inp`, `ssm_conv1d` and `indexer.k/q_proj` (llama-quant.cpp:300-346). The four `=f32` overrides cover the other F32 tensors that are two-dimensional. llama-quantize cannot write the 2-bit PLE layout, so `ple_q2.py` replaces that one tensor and copies everything else unchanged.

llama-quantize writes 4 dimensions for every tensor ([8192, 1, 1, 1]). The release writes the minimal form ([8192]). The element counts are the same, and Millie loads both.

## Fine-tunes

Run the same commands on the fine-tune's BF16 GGUF. Requirements:

- Tensor names, shapes and F32 tensors as in the base BF16 file. Check with step 1: the counts must be 375 / 242 / 405.
- The expert count and layer count of the base model: `flash-router.bin` has a fixed size for 40 layers and 256 experts, and Millie refuses a file of the wrong size (Model.hpp:18-27).

### The PLE table

The 2-bit table is 6.4 GB and is the slowest step. When a fine-tune does not change `per_layer_token_embd`, copy the official table (step 3b) instead of recomputing it. Check first that the fine-tune's table is identical to the base model's, byte for byte (run it from the repository root, so `gguf-py` is the checkout's):

```bash
$PY -I - BASE-BF16.gguf FINETUNE-BF16.gguf <<'EOF'
import sys, hashlib
sys.path.insert(0, "gguf-py"); import gguf
for p in sys.argv[1:]:
    t = next(t for t in gguf.GGUFReader(p).tensors if t.name == "per_layer_token_embd.weight")
    h = hashlib.sha256()
    for i in range(0, t.data.shape[0], 1 << 22): h.update(t.data[i:i + (1 << 22)].tobytes())
    print(h.hexdigest(), t.tensor_type.name, list(map(int, t.shape)), p)
EOF
```

Equal hashes (and the same type and shape) mean the table is unchanged: copy it. Different hashes mean the fine-tune trained it: use step 3a. The hash reads 41 GB from each file, so run it in your own window too.

The copied table is the official one, byte for byte. The ple_q2 table matches 93.5% of the official bytes on 20,000 sample rows (codes 99.999%, scales 67%), and its values are within 0.19% RMS of the official values. Its error against BF16 is the same as the official table's (32.726%).

### flash-router.bin

`flash-router.bin` is a trained lookahead adapter: resident experts per layer and per-layer prediction matrices (Model.hpp:16-24). This repository does not have the trainer. A fine-tune reuses the base model's file. If the fine-tune changed its routing, the lookahead predicts experts less well. That affects which experts are cached ahead of time, so it can cost speed. This was not measured: the files above are the base model.

## What is not reproduced, and why

- Q4_0: 2.60% of the official blocks are identical to llama-quantize's. The official Q4_0 is not round-to-nearest. Its weight error against BF16 is higher than plain rounding (10.18% vs 10.08% on blk.3.attn_q), 2.7% of its codes are not the nearest level, and llama.cpp's imatrix weighting does not fit it. That points to a calibration-based (output-error) quantizer.
- Q8_0: 19.6% of blocks are identical. The official file uses the standard formula on slightly different source values. Its scales are within ±0.4% of ours in 99.3% of blocks, which suggests a higher-precision source. ggml's Q8_0 ignores an imatrix (ggml-quants.c:2305-2306), so no llama-quantize mode reproduces those bytes.
- F32: 375 of 405 are identical. The other 30 are `ssm_a` (= -exp(A_log)), at most 1 ulp apart.
- The release's method (tool, calibration data, source precision) would close these gaps. Only its maintainers can say.
