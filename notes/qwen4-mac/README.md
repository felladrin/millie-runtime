# Qwen4-35B-A3B on an M1 Max with Millie: results, guides and scripts

This folder keeps the results of the Qwen4 work on this fork in one place: the measured numbers, the guides and the scripts that produced them. AI coding agents (Claude Code) did the work on 17 and 18 Dec 2026. Every number below was copied from their run logs and result files (the logs and the raw JSON results are not in the repository).

Machine for every run: MacBook Pro, Apple M1 Max, 32 GiB unified memory, macOS 27.2.1, internal SSD. Model: Millie-Qwen4-35B-A3B-Q4 (the official 0.4.0 release, 8 GGUF shards plus `flash-router.bin`), the radix-q8 draft from the 0.4.0 package, and a BF16 GGUF converted from Qwen/Qwen4-35B-A3B.

## Index

| File | What it is |
|---|---|
| [bf16-howto.md](bf16-howto.md) | Run Qwen4-35B-A3B in BF16 on this Mac: download, convert, check, serve, measured speed and memory. |
| [q4-from-bf16-howto.md](q4-from-bf16-howto.md) | Make a Q4 for Millie from a BF16 GGUF and from a fine-tune's checkpoint: commands, why each setting, valid inputs, what is not reproduced. |
| [pr-depth2.md](pr-depth2.md) | Fact sheet for the per-GPU DFlash draft depth (the change, a line-by-line walkthrough, the numbers, the repo's AI policy). |
| [stbl-ideas.md](stbl-ideas.md) | STBLarge techniques ranked for Millie, written before the runs. Section 8 below says what happened to each. |
| [scripts/](scripts) | The scripts the results came from (list in "Rerun"). |

Branches on this fork:

- `perf/qwen4-mac` (c5ba0be): per-GPU draft depth (b81c96e) and bench changes, on top of upstream 1f9d19d.
- `fullprec/qwen4-bf16` (977a769): BF16 converter, BF16 expert reads, exact routing for full-precision experts (dba4119), diagnostics, the 2-bit PLE writer `ple_q2.py`.
- `notes/qwen4-mac`: this folder.
- `exp/*`: archives of experiments that were not kept (section 7). Not for merging.

## Findings

### 1. DFlash draft depth per Mac GPU: kept

Depth 2 instead of 4 on M1-family Macs, set by the profile key `MILLIE_FLASH_DFLASH_DRAFT_TOKENS_BY_GPU` (`{"Apple M1": 2}` in the bundled Metal profile). Env `MILLIE_FLASH_DFLASH_DRAFT_TOKENS` still wins; other chips keep 4.

Decode of 256 tokens after a 4161-token prompt, greedy, paired rounds with alternating arm order:

| Build | Rounds | Depth 4, tok/s median [range] | Depth 2, tok/s median [range] |
|---|---|---|---|
| b3ab175 (perf/qwen4-mac base) | 5 | 38.2 [34.5-39.5] | 41.4 [38.9-43.0] |
| upstream 1f9d19d | 4 | 33.0 [27.8-42.7] | 41.5 [40.2-49.0] |
| b81c96e on 1f9d19d, the profile key itself | 3 | 33.5 [27.3-34.4] (key removed) | 41.6 [40.6-42.0] (bundled profile) |

On 1f9d19d depth 2 is 25.8% faster (computed from the medians). Depth 2 was faster in 8 of 10 paired rounds overall. Plain decode without a draft: v0.4.0 build 40.3 tok/s. Details, the output check and the one near-tie divergence: [pr-depth2.md](pr-depth2.md).

### 2. BF16 on the Mac: works, as a reference tool, not a daily driver

From [bf16-howto.md](bf16-howto.md), 10 short prompts (30-45 tokens), greedy:

| Setting | Speed | Peak wired | Min free |
|---|---|---|---|
| BF16, 40 expert slots, bias 0.5 | 7.82 tok/s decode, 2.62 s to first token (128-token replies) | 18.49 GiB | 34% |
| BF16, 32 slots, bias 0 (today's default) | 5.84 tok/s decode (32-token replies) | 17.35 GiB | 35% |
| Q4 release, 64 slots | 30.00 tok/s with prefill | 9.31 GiB | 66% |

4k-token prompt, no draft, 2 runs each (first run on a fresh server):

| Build | Model | Time to first token | Prefill | Read from SSD | Peak wired | Min free |
|---|---|---|---|---|---|---|
| dba4119 on b3ab175 (1024-row batches) | BF16, 40 slots | 57.3 s, 39.5 s | 72.9, 105.7 tok/s | 182.5, 183.4 GB | 19.13 GiB | 16% |
| bdb129f, merges 1f9d19d (4096-row batches) | BF16, 40 slots | 37.6 s, 25.5 s | 111.0, 163.7 tok/s | 90.3, 89.8 GB | 18.97 GiB | 15% |
| bdb129f | Q4 release | 10.3 s, 9.8 s | 405, 426 tok/s | 24.4, 22.3 GB | 10.79 GiB | 48% |

- Upstream 1f9d19d's 4096-row batches halved the bytes BF16 reads and cut its time to first token by a third. The 64.4 GB of BF16 experts do not fit in 32 GiB, so every batch reads most of them again.
- 16k was skipped. The rule was: run 16k only if min free memory stays at 30% or more at 4k and the 4k time stays under 120 s. Min free was 15-16%.
- Verdict: BF16 is useful to check a quantized model against (it answers coherently, and with exact routing it matches a CPU reference more often, section 3), but at 6-8 tok/s decode and 25-38 s for a 4k prompt, with free memory near the guard's floor, it is not for daily use on a 32 GiB Mac. The Q4 release decodes at about 40 tok/s (section 5).

### 3. Cache bonus default for full-precision experts (dba4119)

`PHONE_BIAS` adds a bonus to the router score of experts already in the cache. It trades exact routing for cache hits. Since dba4119 the default is 0 (exact routing) for BF16, F16 and F32 experts, and stays at the profile's 0.5 for quantized experts. `--set PHONE_BIAS=<value>` (via `scripts/mkprofile.py`, as a `MILLIE_OVERRIDES` entry) still overrides it, and `GET /props` shows the value in use as `runtime.expert_bias`.

- Why: against a CPU-only upstream llama.cpp reference (BF16, 10 prompts, 32 tokens), stock Millie BF16 matched token for token on 1 of 10 replies; with `PHONE_BIAS=0`, on 4 of 10, with much longer common prefixes.
- Check: target `millie-flash-bias-check` (`tests/expert-bias-check.cpp`) prints `q4_0 experts, default PHONE_BIAS 0.5`, `bf16 experts, default PHONE_BIAS 0` and `expert bias check: ok`. A mutant that ignores the expert type fails it (4 failures). It needs no model run and no GPU (command in [bf16-howto.md](bf16-howto.md)).
- `/props` on BF16: old binary 0.5, new binary 0.0, new binary with a `PHONE_BIAS=0.5` override 0.5.
- Q4 output with dba4119 built in: identical to b3ab175 on 10/10 prompts (128 tokens, draft on). After the merge of 1f9d19d (bdb129f): identical to 1f9d19d's own output on 10/10.

### 4. Quality: official Q4 vs BF16 vs two rebuilt Q4 files

Suite: `scripts/quality.py` with `scripts/questions.json` (240 prompts: 200 checkable synthetic questions, 20 per category, plus 40 open prompts; fixed seed 8). Greedy, thinking off, no draft model, 32 tokens, the fullprec build bdb129f, stock profile (Q4 bias 0.5, BF16 bias 0 with 40 slots). Scored with `scripts/quality_score.py` and `scripts/kl_paired.py`. Run-to-run noise is zero: Q4 repeated 240/240 identical, BF16 repeated 60/60 identical.

| Model | Lenient accuracy (of 200) | Strict accuracy | First-token top-1 agreement with BF16 (of 240) | First-token KL(BF16 \|\| model), mean / median |
|---|---|---|---|---|
| BF16 (Millie, Q8 KV cache) | 87.0% | 74.0% | n/a | n/a |
| Official Q4 release | 83.5% | 73.5% | 176 | 0.47 / 0.12 nats |
| Rebuilt Q4, PLE by `ple_q2.py` (pleBest) | 84.0% | 77.5% | 164 | 0.80 / 0.26 nats |
| Rebuilt Q4, official PLE copied (pleOfficial) | 82.5% | 75.0% | 159 | 0.78 / 0.24 nats |

- Official Q4 vs BF16, lenient: -3.5 points, 95% bootstrap [-8.0, +1.0], McNemar p=0.19. Strict: -0.5 points [-7.5, +6.0], p=1.00. Not significant on 200 questions. The gap sits in remainder, letter count and word reversal (27 vs 35 of 60, post hoc).
- The three Q4 files do not differ in accuracy (vs official, lenient: pleBest +0.5, p=1.00; pleOfficial -1.0, p=0.80).
- KL separates them. Paired per prompt, KL to BF16 minus the official file's: pleBest +0.331 nats [+0.216, +0.454], higher on 151 of 240, sign test p=0.0001; pleOfficial +0.314 [+0.204, +0.430], higher on 152, p<0.0001.
- Conclusion: the quantizer causes the KL gap, not the PLE table. pleBest and pleOfficial share the same Q4_0/Q8_0 tensors and differ only in the PLE table, and they are equally far from BF16 (0.80 vs 0.78).
- Limits: KL is estimated from top-5 lists at the first reply token only. The questions are synthetic (no knowledge recall).

### 5. Q4 reproduced from BF16: same speed, not the same bytes

Recipe in [q4-from-bf16-howto.md](q4-from-bf16-howto.md): upstream `llama-quantize` (CPU build at e2dd959) with `--pure`, Q4_0 for the BF16 weights, Q8_0 for `hc_*`, F32 kept, then `ple_q2.py` writes the 2-bit PLE table.

Byte-exact failed. Compared tensor by tensor with the release (1022 tensors, all types and shapes match):

| Type | Tensors | Identical tensors | Identical blocks |
|---|---|---|---|
| F32 | 405 | 375 (the other 30 are `ssm_a`, at most 1 ulp apart) | n/a |
| Q4_0 | 374 | 0 | 2.5961% |
| Q8_0 | 242 | 0 | 19.6125% |
| I8 (2-bit PLE table), ple_q2 | 1 | 0 | 0.2586% of rows (93.46% of bytes on a 20,000-row sample) |
| I8, official table copied | 1 | 1 | 100% |

Why: the official Q4_0 is not round-to-nearest (its weight error against BF16 is higher than plain rounding, 10.18% vs 10.08% on `blk.3.attn_q`, and llama.cpp's imatrix weighting does not fit it). The official Q8_0 is the standard absmax/127 formula on slightly different source values (scales within ±0.4% in 99.26% of blocks), and ggml's Q8_0 ignores an imatrix. Only the release's maintainers know its method.

Speed and memory are the same (bdb129f, stock profile, no draft, 2 runs each):

| File | Decode-256, tok/s | 4k prefill, tok/s | Peak wired |
|---|---|---|---|
| Official Q4 | 40.24 / 40.78 | 418.5 / 429.8 | 10.52 GiB |
| ours-pleBest | 41.49 / 41.28 | 417.0 / 428.9 | 10.53 GiB |
| ours-pleOfficial | 41.01 / 41.31 | 417.4 / 424.3 | 10.76 GiB |

### 6. Importance matrix for the rebuilt Q4: collected, then dropped

Goal: get the rebuilt Q4's KL to BF16 close to the official 0.47 nats.

Dropped for the base model on 2026-12-18: the rebuilt Q4 already matches the release's accuracy within noise (section 4); only the first-token KL is higher (0.80 vs 0.47 nats). The plan for fine-tunes is in section 9. The record below stays for whoever picks it up.

Done:

- Collected with upstream `llama-imatrix` (CPU build at e2dd959) on the round-to-nearest Q4 work file `ours-q4-base.gguf` (29.4 GiB, the output of the `llama-quantize` step, PLE still Q4_0). BF16 on CPU would take 30-35 h for this text (1.46 tok/s); upstream cannot load the official file or the finished rebuilt files (it expects a `[128, rows]` PLE table, not the 2-bit `[40, rows]` one); and Metal would pass the 22 GiB wired cap.
- Command: `scripts/imatrix.sh` (`-c 512 -b 2048 -ub 2048 -t 8 -ngl 0 --no-ppl -ofreq 10`, mmap kept).
- Result: `imatrix-fr8.gguf`, 395,517,056 B, 3088 entries, 314 chunks of 512 tokens (160,768 tokens), 28.9 min, no guard kill, free memory 36-44% during the run. 27 of 30,720 expert slots got no data (0.09%); `llama-quantize` gives those weight 1.
- Risk seen: free disk went down by about 10 GiB during the run while the model files did not change, and macOS swap grew to 10 GiB (8.9 GiB used). Swap was not sampled during the run, so the cause is not proven (`-ub 2048` with 4 sequences is the likely one). Next CPU run: sample `vm.swapusage` and try `-ub 512`.

Not done, and the commands below have not run (they need about 54 GiB of free disk above the 125 GiB floor used on this Mac, so 179 GiB free, and a window on the Mac):

```bash
# same variables as q4-from-bf16-howto.md (OPS, WT, PY, QUANTIZE, BF16, REL, W, QARGS)
# 1. Quantize with the matrix (writes 29.38 GiB). Q4_0 uses it; Q8_0 ignores it.
$QUANTIZE --imatrix $W/imatrix-fr8.gguf "${QARGS[@]}" $BF16 $W/ours-q4-imatrix-base.gguf Q4_0 8
# 2. Copy the official PLE table in (writes 24.61 GiB), then the router file.
mkdir -p $HOME/models/ours-imatrix
$PY -I $WT/tools/millie2/apple/flash/ple_q2.py --in $W/ours-q4-imatrix-base.gguf \
  --out $HOME/models/ours-imatrix/ours-imatrix.gguf --copy-from $REL
cp $REL/flash-router.bin $HOME/models/ours-imatrix/
# 3. Score with the same suite and compare with the official file and pleBest.
MODEL_DIR=$HOME/models/ours-imatrix DIGEST=q4-ours-imatrix PROFILE=$OPS/results/fr8/prof-q4.json scripts/fr8.sh imatrix other
B=$OPS/results/fr8/bf16-p0.json+$OPS/results/fr8/bf16-p1.json+$OPS/results/fr8/bf16-p2.json+$OPS/results/fr8/bf16-p3.json
python3 scripts/quality_score.py "$B" $OPS/results/fr8/q4-p0.json $OPS/results/fr8/imatrix-p0.json
python3 scripts/kl_paired.py "$B" $OPS/results/fr8/imatrix-p0.json $OPS/results/fr8/q4-p0.json imatrix official
python3 scripts/kl_paired.py "$B" $OPS/results/fr8/imatrix-p0.json $OPS/results/fr8/pleBest-p0.json imatrix pleBest
```

Disk peak: 29.38 GiB (step 1) plus 24.61 GiB (step 2) = 53.99 GiB. The main number is the first-token KL to BF16, paired against the official file (0.47) and pleBest (0.80).

Calibration text (`calib-fr8.txt`, 638,184 B, sha256 `e1e2785cd2b5938ee73997843c8e84c139e09c8354458c54aa239a8596a35210`). It is not in the repository (third-party text, license unclear). Rebuild it by concatenating, in this order:

1. `calibration_data_v5_rc.txt` by tristandruyen (llama.cpp imatrix calibration set), [gist revision 571fda7](https://gist.githubusercontent.com/tristandruyen/9e207a95c7d75ddf37525d353e00659c/raw/571fda718462de863e5a0171078c175420c7649a/calibration_data_v5_rc.txt), 437,065 B, sha256 `2a0118c633250aad448cfc2d103e10a731af6974dab1738ca19261fce3587b80`. Code, biomedical papers, a little math (OEIS sequences).
2. `groups_merged.txt` by kalomaze (general text), the fallback calibration file in the [ggml-org/gguf-my-repo](https://huggingface.co/spaces/ggml-org/gguf-my-repo) Space, 201,119 B, sha256 `52062b7643edddbbc83435331ed1bc6ffc3eb463fae9df3551df52fb5638f0e8`.

```bash
cat calibration_data_v5_rc.txt groups_merged.txt > $OPS/runs/calib-fr8.txt
shasum -a 256 $OPS/runs/calib-fr8.txt   # e1e2785c...a35210
```

Math is underweight on purpose: the scored questions are synthetic arithmetic and character tasks, and calibrating on look-alikes would fit the test.

### 7. Experiments that were dropped

Bar for prefill changes: identical greedy output on 3 short prompts and a 15,871-token prompt, at least 4% lower time to first token at 16k over ABBA rounds, and no loss at 4k. Baseline on perf/qwen4-mac (25aa8a2, with the draft model, 3 runs each): 4170 tokens 8.7 s (479 tok/s), 15,875 tokens 37.0 s (429 tok/s), 31,685 tokens 84.6 s (374 tok/s). A per-op GPU profile at 16k put dense projections at 31.9% of GPU time, routed experts at 21.1% and flash attention at 21.0% (attention grows with the context).

| Experiment | Archive branch | Result |
|---|---|---|
| 16 queries per threadgroup in prefill flash attention (`OP_FLASH_ATTN_EXT_NQPSG` 8 to 16) | `exp/fa-q16` (fe08b7c) | Invalid. 6.2% faster at 16k, but the simdgroup kernel computes only 8 query rows, so rows 8-15 read stale scratch data and the long-prompt output changed. The host asserts accept 16 anyway. |
| Two 8-row query tiles per K/V tile (a real 16-query kernel, `PHONE_FA_NQ16=1`) | `exp/fa-2tile` (15edd6b) | Bit-identical output, but 16k median 42,220 vs 41,193 ms (+2.5%) and 4k slower (+2.3%). Likely register pressure (384 vs 512 threads per threadgroup). |
| 4096-row live prefill batches with the draft model (`MILLIE_FLASH_LIVE_PREFILL_ROWS`) | `exp/live-rows` (27d7981) | Identical output, but 16k median 38,955 vs 36,741 ms (+6.0%), 4k -0.2% (noise), about 1 GiB more wired memory. |
| Keep the decode banks during plain prefill (`MILLIE_FLASH_PREFILL_WITH_DECODE_BANKS_BY_GPU`) | `exp/prefill-banks` (9753984) | Identical output, about 30% fewer prefill reads, 16k -3.1% (35,630 vs 36,751 ms), but 4k only -2.5% over 8 runs per arm (9463 vs 9702 ms). Under the 4% bar. |
| Upstream adaptive draft depth (`MILLIE_FLASH_DFLASH_ADAPTIVE=1`, costs measured on this Mac, max 4) | none (env only, no code) | 41.2 vs fixed depth 2 40.7 tok/s, 2 of 4 paired wins each, same output. No reason to prefer it. |
| Global depth 2 default (before the per-GPU key) | `exp/adaptive-depth-mac` (cd527d6) | Replaced by the per-GPU key (section 1), because the best depth depends on the chip; reverted on perf/qwen4-mac by 3174298 and 12dde40. |

Decode settings also measured and dropped (b3ab175, decode tok/s medians): RBA threshold back to 65536 (37.7 vs 37.4, paired deltas flip sign), `PHONE_HISTORY_WINDOW` 8192 (37.3 vs 36.7), `PHONE_EXTRA_SLOTS=8` / `PHONE_PHYSICAL_SLOTS=96` (38.0 / 37.1 vs 38.5, same bytes), and disabling the b3ab175 draft seeding (35.1, neutral). The plain-decode step on 1f9d19d is within 1-3% of v0.4.0 (23.2 vs 22.9 ms per token).

### 8. STBLarge ideas: what was tried

[stbl-ideas.md](stbl-ideas.md) ranked seven STBLarge techniques (AGPL-3.0, so ideas only, no code) before any run.

- R2, the draft model and dynamic verification: tried in the form Millie already has. The DFlash draft (radix-q8) runs when the server gets a draft model, so the work tuned its depth (kept per GPU, section 1) and tested upstream's adaptive depth, the closest match to STBLarge's run-time choice of how many drafts to verify (no gain, section 7).
- R1 (async reads with a demand-first queue), R3 (lossless 11-bit BF16 packing), R4 (compute as pieces land), R5 (load-time SSD and memory self-test), R6 (certified output-head screen), R7 (stall-time lookahead): not tried. R1 is 1-2 weeks of work and R4 depends on it. R3 needs a new Metal kernel and comes after R1 and R2. R5 and R6 have medium gains, and R7 duplicates the trained lookahead Millie already has (`flash-router.bin`). The time went to measured changes on the existing paths and to the BF16 path, which works without them (section 2).

### 9. Fine-tunes: what to start from

- Start from the fine-tune's Hugging Face checkpoint (BF16 safetensors), convert it with `convert_qwen4_hf_to_gguf.py`, then run the Q4 steps. It must keep the base's tensors, 40 layers and 256 experts.
- An already-quantized GGUF (Q4_K_M and the like) is not a valid input: re-quantizing adds a second rounding error, `llama-quantize` refuses it without `--allow-requantize`, and upstream llama.cpp's converter writes merged tensors that the steps here were not checked with.
- The converter copies the tokenizer and chat template from the release, and it does not convert vision weights (images use the projector GGUF from the runtime package).
- Example, run on 2026-12-18: [bottlecapai/ThinkingCap-Qwen4-35B-A3B](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B) (apache-2.0, the same config, tokenizer and chat template files as the base checkpoint, the same 1466 tensor names). It went through convert, quantize and serve, and its three decode runs overlapped the release's (35.2-38.78 vs 35.11-38.03 tok/s).
- Not tested yet: a quality score for a real fine-tune, and how often the base `flash-router.bin` predicts a fine-tune's experts correctly.
- Importance matrix: start without one; collect a new one on the fine-tune's own Q4 only when the file will be published for others, and measure it with the KL script.

Details, the code references and the ThinkingCap commands: [q4-from-bf16-howto.md](q4-from-bf16-howto.md), section "Fine-tunes".

### 10. Tool calls on long prompts: fixed on the Mac

Since upstream 8360d8c, a Mac with 24 GB or more took the bootstrap prefill on prompts of 18,432 tokens or more (16,384 + 2,048), and the model stopped seeing the request's tools: it answered that it had none, or called tools that were not in the request. The Mac now skips that path, as in v0.4.0. On a public 18,492-token request (ThinkingCap Q4, fork profile, radix-q8 draft, 22 Dec 2026): 628518e called a tool from the request in 0/3 replies, the fix in 12/13, the v0.4.0 package in 10/10. Reported upstream in llmsforall/millie-runtime#23.

## Rerun

### Setup

The scripts keep the layout of the work folder they ran in. Set these first (the defaults are the paths used here):

```bash
export OPS=$HOME/ops/millie-perf     # work folder: worktrees, builds, results ($OPS/results), logs ($OPS/runs)
export OWNER=bench                   # any name; the guard runs a model only when $OPS/MAC_GPU_OWNER holds it
echo $OWNER > $OPS/MAC_GPU_OWNER
export REL=$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4   # official Q4 release folder
```

Every model process runs through `scripts/gpu_run.sh $OWNER <command>`. It refuses when another model process runs or when a llama-swap on 127.0.0.1:11434 has a model loaded, and it kills the run under 12% free memory or over 22 GiB wired. On 17 Dec 2026 the Mac hung and rebooted when two model processes ran at once (one of them BF16 through upstream llama.cpp with Metal), so keep it. Never run BF16 through upstream llama.cpp with Metal. The llama-swap check is specific to this Mac: without a llama-swap answering on that port the guard refuses, so remove that check if you do not run one.

Worktrees and builds the scripts expect under `$OPS` (override with the variables at the top of each script):

- `wt-fullprec`: checkout of `fullprec/qwen4-bf16`, with `.venv` and the build from [bf16-howto.md](bf16-howto.md) (`build-flash/millie-serve-flash`).
- `wt-perf`: checkout of `perf/qwen4-mac`, with `build/flash-mac` configured from `tools/millie2/apple/flash` (Release, Ninja), built with `ninja -C build/flash-mac` and installed with `cmake --install build/flash-mac --prefix build/flash-mac-install`.
- `upstream-llama`: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) at e2dd959, CPU-only build in `build-cpu` (configured as Release, Ninja, `GGML_METAL=OFF`, `GGML_BLAS=OFF`), targets `llama-quantize` and `llama-imatrix`.

The commands below run from this folder (`notes/qwen4-mac`). Changes from the scripts as they ran: paths became variables, the guard's owner became `$OWNER`, sibling scripts are called from this folder, and the scripts that write `$D/logs` create it. Nothing else.

### Quality eval and KL compare (section 4)

```bash
R=$OPS/results/fr8; mkdir -p $R
cp ../../tools/millie2/apple/flash/metal-profile.json $R/prof-q4.json   # stock profile
python3 scripts/mkprofile.py $R/prof-bf16.json 40                     # stock profile + 40 expert slots
scripts/fr8.sh q4 q4                                                  # about 6 min
for p in 0 1 2 3; do MIN_FREE=15 scripts/fr8.sh bf16 bf16 $p/4; done  # about 8 min each
MODEL_DIR=$HOME/models/ours-pleBest DIGEST=q4-ours-pleBest PROFILE=$R/prof-q4.json scripts/fr8.sh pleBest other
B=$R/bf16-p0.json+$R/bf16-p1.json+$R/bf16-p2.json+$R/bf16-p3.json
python3 scripts/quality_score.py "$B" $R/q4-p0.json $R/pleBest-p0.json
python3 scripts/kl_paired.py "$B" $R/pleBest-p0.json $R/q4-p0.json pleBest official
```

- The questions come from `quality.py` (seed 8 and `/usr/share/dict/words`). `scripts/questions.json` is the set that was scored; check that your machine generates the same one: `python3 -c "import sys,json; sys.path.insert(0,'scripts'); import quality; assert quality.prompts()==json.load(open('scripts/questions.json'))"` (macOS 27.2.1 words file: sha256 `be41ad97963bf8dabedd5871d5d691596175269d540956b0f9965a885c2bbab9`).
- `python3 scripts/kl_paired.py --selftest` prints `kl_paired selftest: ok`.
- After the merge of perf/qwen4-mac, the stock profile also has the draft-depth key. It only acts with a draft model, and this suite runs without one.

### Importance matrix (section 6)

```bash
scripts/imatrix.sh          # CALIB=<calib-fr8.txt>, W=<folder with ours-q4-base.gguf>; writes $W/imatrix-fr8.gguf
```

`ours-q4-base.gguf` comes from step 2 of [q4-from-bf16-howto.md](q4-from-bf16-howto.md) (`scripts/q4build.sh dry quant` runs steps 1-2).

### Draft depth A/B (section 1)

```bash
scripts/depth-confirm.sh 5 $OPS/results/depth-confirm   # 5 paired rounds of depth 4 vs depth 2, then 3 short prompts per arm
```

It runs `tools/millie2/apple/flash/bench_op4.py` from `$WT` (default `$OPS/wt-perf`) with the radix-q8 draft (`DF`, default the 0.4.0 package). It ran before the per-GPU key existed: its depth 2 arm sets `MILLIE_FLASH_DFLASH_DRAFT_TOKENS=2` and its depth 4 arm sets nothing. On a build with the key, an M1 Mac gets depth 2 in both arms, so give the depth 4 arm `--env MILLIE_FLASH_DFLASH_DRAFT_TOKENS=4` (the key's own check did that). Check `draftDepth` in each result JSON.

### BF16 and Q4 prefill (sections 2 and 5)

`scripts/prefill-bf16.sh <label> 20000` runs the 4k prefill on BF16 (40 slots). `MODEL_DIR`, `PROFILE`, `BENCH_MODEL_ID` and `ONLY` select another model or case, as in [bf16-howto.md](bf16-howto.md).

### Tool calls on long prompts (section 10)

With a server on port 8080 (or pass `--url`), `scripts/tool_visibility.py --runs 5` sends the 18,492-token request 5 times and exits 1 when fewer than 4 replies call a tool from the request.
