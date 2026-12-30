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
- `tools/millie2/apple/flash/ple_q2.py` from `main` (last changed in 977a769), run with the worktree's venv (numpy; gguf-py is loaded from the checkout).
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

The input is a fine-tune of Qwen/Qwen4-35B-A3B as published on Hugging Face: its BF16 safetensors checkpoint. Convert it with this repository's `convert_qwen4_hf_to_gguf.py` (as in [bf16-howto.md](bf16-howto.md), steps 1-3, with `--model` pointing at the fine-tune), then run the commands above on the BF16 GGUF it writes. Requirements:

- Tensor names, shapes and F32 tensors as in the base BF16 file. Check with step 1: the counts must be 375 / 242 / 405.
- The expert count and layer count of the base model: `flash-router.bin` has a fixed size for 40 layers and 256 experts, and Millie refuses a file of the wrong size (Model.hpp:18-27).

What the converter takes from the release, not from the fine-tune (read in `convert_qwen4_hf_to_gguf.py`):

- The tokenizer, the chat template and the sampling defaults are copied verbatim from the official Q4 (docstring, lines 9-11; sampling at lines 281-284). A fine-tune that changed its chat template or tokenizer does not get its own in the GGUF.
- The converter is text-only: it reads the `model.language_model` tensors and does not convert the 333 `model.visual.*` tensors (see "Vision" below).
- `--spot` compares each converted tensor with the dequantized official Q4 (correlation at least 0.9, relative error at most 0.2). For a fine-tune that measures how far it moved from the base, so a large fine-tune can fail it with a correct conversion.
- `--check-only` and `--spot` check names, shapes and types against `convert_qwen4_q4_census.txt`, the tensor list of the official Q4, which sits next to the converter. A fine-tune must pass that structure check as it is.

### What is not a valid input

An already-quantized GGUF (Q4_K_M and the like), for two reasons:

- Re-quantizing adds a second rounding error on top of the first. Upstream `llama-quantize` refuses a quantized source unless you pass `--allow-requantize` (src/llama-quant.cpp:3696-3697 at e2dd959), and `ple_q2.py --bf16` needs the BF16 PLE table.
- The steps above assume this repository's GGUF layout. Upstream llama.cpp (e2dd959) has its own Qwen4 converter (`conversion/qwen4exp.py`, registered for `Qwen4MoeForConditionalGeneration`), and it writes merged tensors (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`) where this converter writes the parts. The step 1 counts and the comparisons here were made on the split layout only.

What Millie's code does with such a file, if you load it directly (read, not run):

- Names: the loader takes either the merged tensor or its two parts (backend/src/models/qwen4exp.cpp:396-410).
- PLE table: it takes the 2-bit I8 [40, rows] table or a 128-wide table; any other shape stops the load with an error (qwen4exp.cpp:352-369).
- Experts: the expert cache keeps the file's type (backend/src/llama-graph.cpp:225-231; Q4_K and IQ4_XS are changed only with opt-in env variables), and some fast paths require Q4_0 (for example llama-graph.cpp:396), so Q4_K or Q6_K experts take the generic paths.
- Hyper-connection weights: the load-time conversion only touches F32 and BF16 weights (backend/src/llama-model.cpp:2370-2373); quantized ones stay in their file type.
- `flash-router.bin` is still needed beside the GGUF (Session.mm:632).

Not tested: loading or running any such file, and its speed.

### Not tested yet

- A score for a real fine-tune. ThinkingCap went through convert, quantize and serve (see "Example: ThinkingCap" below), but its quality and its KL to its own BF16 were not measured. Every file above is the base model.
- How often `flash-router.bin` predicts a fine-tune's experts correctly. With the base model's router, ThinkingCap's three decode runs overlapped the release's (35.2-38.78 vs 35.11-38.03 tok/s, below). Runs in one set differ by up to 3.58 tok/s, so a smaller speed loss would not show, and the router's predictions were not measured.

### Vision

- Images on Millie use a separate projector GGUF, `Millie-2-Flash-preview-vision-Q4_0.gguf`, shipped in the runtime package (`share/millie2/flash`, 268,380,288 B in 0.4.0) and loaded from beside the model shards or with `--mmproj` (tools/millie2/README.md). Its header: architecture `clip`, projector type `qwen3vl_merger`, 27 vision blocks, 334 tensors (224 F32, 110 Q4_0).
- This repository's converter does not convert vision weights, and nothing here writes a projector.
- Not checked: whether the release projector equals the base model's vision weights (the base safetensors are no longer on this Mac), and whether a given fine-tune changed its vision weights. A fine-tune that did not change `model.visual.*` can keep the release projector; one that did would need its own projector, which these notes do not cover.

### Example: ThinkingCap

[bottlecapai/ThinkingCap-Qwen4-35B-A3B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B) is a public fine-tune. Checked on 2026-12-18 through the Hugging Face API and its two small JSON files, before the download:

- Not gated, license apache-2.0, card `base_model: Qwen/Qwen4-35B-A3B`, `base_model_relation: finetune`, pipeline tag image-text-to-text.
- 33 safetensors shards, 56,823,261,808 BF16 parameters.
- `config.json`: no differences from the base's (40 layers, 256 experts, 8 per token, 1 MTP layer).
- `model.safetensors.index.json`: the same 1466 tensor names as the base (333 of them `model.visual.*`) and the same `total_size`, 113,646,523,896 B.
- Not checked: whether its vision or PLE weights differ from the base.

Run on 2026-12-18 on the M1 Max, with the commands below:

- Download: revision `debbacbf319359d7ba2ec924da7dce4d4ffe44cf`, 62 files, 105.84 GiB, 20 min. The shards hold the 1466 tensors and the `total_size` of the index.
- Tokenizer, chat template and configs: byte-identical to the base Hugging Face checkpoint's (`cmp` on every file except the weights), so ThinkingCap did not change them. Only `README.md` and `.gitattributes` differ, and 7 images exist only in ThinkingCap. Not checked: whether the tokenizer, chat template and sampling defaults that the converter takes from the official Q4 GGUF match these files.
- Convert: 86 s, 1022 tensors, 103.49 GiB. `--check-only` printed `structure check: 1022 tensors, 0 problems`.
- Step 1 dry run: quant size 30075.97 MiB, the same as the base model's. Its counts per type were not recorded.
- Quantize: 63 s. The work file is 31,547,970,176 B, the same size as the base model's.
- PLE table: the hash check did not run, because the base BF16 GGUF was already deleted. So the run wrote the fine-tune's own table with `--bf16` (25 min on 8 workers, a 5.96 GiB cache).
- Router: the release's `flash-router.bin`, sha256 `de62940aa972668f9b27f30477985e091908eaeb4eab469315c80bad2c86deb9` (as in `tools/millie2/flash/qwen4-release.json`).
- Result: `thinkingcap-q4.gguf`, 26,427,855,488 B (24.61 GiB), sha256 `378706bf0342a579f4b4c5b9446dace717850559330130a797a6481e1745ac64`.
- Serve check, the same script for both files, on a build of this repository at 56ed9f4: ThinkingCap on `millie-serve-flash` (radix-q8 draft, vision projector), the release on `millie-chat`.
- Decode of 256 tokens, greedy, thinking off, 3 runs each: ThinkingCap 35.2 / 38.78 / 36.38 tok/s, peak wired 10.73 GiB; the release 38.03 / 35.11 / 37.51 tok/s, 10.7 GiB. Three short prompts got correct answers from both.
- Tools: the converter at 628518e (unchanged on `main` since), `ple_q2.py` at 977a769 (the same file as on `main`), `llama-quantize` as in "What you need".
- At 977a769 the converter reads its census from a path outside this repository. So the run took the converter from `main`.

Disk: 105.84 GiB for the download, 103.49 GiB for the BF16 GGUF, then 29.38 GiB for the work file, 5.96 GiB for the PLE cache and 24.61 GiB for the final file. The run deleted the download after the structure check.

```bash
# variables as in "Commands" above (OPS, WT, PY, QUANTIZE, REL, W, QARGS); BF16 is the base BF16 GGUF
TC=$HOME/models/ThinkingCap-Qwen4-35B-A3B
TCBF16=$HOME/models/ThinkingCap-Qwen4-35B-A3B-BF16.gguf
OUT=$HOME/models/thinkingcap-q4; mkdir -p $OUT
hf download bottlecapai/ThinkingCap-Qwen4-35B-A3B --revision debbacbf319359d7ba2ec924da7dce4d4ffe44cf --local-dir $TC   # 105.84 GiB
cd $HOME/Repositories/millie-runtime   # this repository at main: the converter, its census and ple_q2.py
$PY -I convert_qwen4_hf_to_gguf.py --model $TC --q4-gguf $REL --out $TCBF16
$PY -I convert_qwen4_hf_to_gguf.py --model $TC --q4-gguf $REL --out $TCBF16 --check-only   # structure check: 1022 tensors, 0 problems
# PLE table: run the hash snippet from "The PLE table" below on $BF16 and $TCBF16 (from the repository root); not run for ThinkingCap
$QUANTIZE --dry-run "${QARGS[@]}" $TCBF16 Q4_0 8          # expect 375 q4_0, 242 q8_0, 405 kept (not recorded for ThinkingCap)
$QUANTIZE "${QARGS[@]}" $TCBF16 $W/thinkingcap-q4-base.gguf Q4_0 8
# equal PLE hashes: copy the official table
# $PY -I tools/millie2/apple/flash/ple_q2.py --in $W/thinkingcap-q4-base.gguf --out $OUT/thinkingcap-q4.gguf --copy-from $REL
# different hashes, or no hash check (the ThinkingCap run): quantize the fine-tune's own table
$PY -I tools/millie2/apple/flash/ple_q2.py --in $W/thinkingcap-q4-base.gguf --out $OUT/thinkingcap-q4.gguf --bf16 $TCBF16 --cache $W/thinkingcap-ple.q2 --workers 8
cp $REL/flash-router.bin $OUT/
```

### An importance matrix for a fine-tune

- Dropped for the base model on 2026-12-18. The rebuilt Q4 already matches the release's accuracy within noise (lenient 84.0% and 82.5% vs 83.5%, McNemar p=1.00 and 0.80); only the first-token KL to BF16 is higher (0.80 vs 0.47 nats). See README.md, sections 4 and 6.
- For a fine-tune, start with the plain Q4 above.
- An imatrix collected on the base (`imatrix-fr8.gguf`) does not describe the fine-tune's activations. Collect a new one on the fine-tune's own Q4 work file (`scripts/imatrix.sh` with `W` pointing at it).
- Not measured: whether an imatrix closes the KL gap at all.
- Cost on the M1 Max, from the base model run: 28.9 min of CPU for 160,768 tokens (314 chunks of 512), a 395.5 MB file, and macOS swap grew by about 10 GiB during that run. Quantizing with it has the same disk peak as without it (29.38 GiB work file plus 24.61 GiB final file).
- Do it when the file will be published for others, and measure it with `scripts/kl_paired.py` against the fine-tune's own BF16 run (README.md, "Rerun").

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

`flash-router.bin` is a trained lookahead adapter: resident experts per layer and per-layer prediction matrices (Model.hpp:16-24). This repository does not have the trainer. A fine-tune reuses the base model's file. If the fine-tune changed its routing, the lookahead predicts experts less well. That affects which experts are cached ahead of time, so it can cost speed. How well it predicts a fine-tune's experts was not measured. ThinkingCap's decode runs with this file overlapped the release's (see "Example: ThinkingCap"), but three runs per file would not show a small speed loss.

## What is not reproduced, and why

- Q4_0: 2.60% of the official blocks are identical to llama-quantize's. The official Q4_0 is not round-to-nearest. Its weight error against BF16 is higher than plain rounding (10.18% vs 10.08% on blk.3.attn_q), 2.7% of its codes are not the nearest level, and llama.cpp's imatrix weighting does not fit it. That points to a calibration-based (output-error) quantizer.
- Q8_0: 19.6% of blocks are identical. The official file uses the standard formula on slightly different source values. Its scales are within ±0.4% of ours in 99.3% of blocks, which suggests a higher-precision source. ggml's Q8_0 ignores an imatrix (ggml-quants.c:2305-2306), so no llama-quantize mode reproduces those bytes.
- F32: 375 of 405 are identical. The other 30 are `ssm_a` (= -exp(A_log)), at most 1 ulp apart.
- The release's method (tool, calibration data, source precision) would close these gaps. Only its maintainers can say.
