# Qwen4-35B-A3B in full precision (BF16) on this Mac with Millie

What works today, and the commands that ran on a MacBook Pro (Apple M1 Max, 32 GiB unified memory, macOS 27.2.1). Every number below was measured on this Mac on 17 Dec 2026. Branch `fullprec/qwen4-bf16` on `git@github.com:felladrin/millie-runtime.git`. The `$OPS` paths are the work folders used here.

```sh
OPS=$HOME/ops/millie-perf   # work folder (any path)
WT=$OPS/wt-fullprec        # worktree of fullprec/qwen4-bf16
```

## What you get

- The official BF16 weights (Qwen/Qwen4-35B-A3B, Apache-2.0), converted to one 103.5 GiB GGUF. Experts stay in BF16 and are read from the SSD into an expert cache in memory. The dense layers run on Metal.
- Coherent greedy answers on the 10 test prompts in `scripts/prompts.json`.
- Speed and memory: see "Measured" below.

## 1. Download the checkpoint (106 GiB)

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir $HOME/models/Qwen4-35B-A3B
```

33 safetensors shards, 113,675,734,170 B in all.

## 2. Converter environment (inside the worktree, nothing global)

```sh
cd $WT
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements-qwen4-conv.txt   # safetensors 0.8.0, numpy 2.5.5, pyyaml 6.0.5
```

The converter uses the repo's own `gguf-py`. It also needs the Millie Q4 release (`$HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4`). It copies the metadata and the router file from there, and checks every converted tensor against it.

## 3. Convert, with checks

```sh
cd $WT
.venv/bin/python convert_qwen4_hf_to_gguf.py --selftest-reader     # reader self-test, no model needed
.venv/bin/python convert_qwen4_hf_to_gguf.py \
  --model $HOME/models/Qwen4-35B-A3B \
  --q4-gguf $HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4 \
  --out $HOME/models/Qwen4-35B-A3B-BF16.gguf
.venv/bin/python convert_qwen4_hf_to_gguf.py \
  --model $HOME/models/Qwen4-35B-A3B \
  --q4-gguf $HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4 \
  --out $HOME/models/Qwen4-35B-A3B-BF16.gguf --check-only --spot
```

- Conversion: 76-89 s, peak RSS 3.7 GiB, output 111,126,765,504 B (1022 tensors). Needs about 104 GiB free on top of the download.
- The structure check compares names, shapes and types with `convert_qwen4_q4_census.txt` (the official Q4's tensor list, next to the converter).
- Expected check output: `structure check: 1022 tensors, 0 problems`, `spot check: 0 failures`, `q4 correlation check: 113 tensors, 0 failures`. The Q4 check compares each tensor with the dequantized Q4 release: correlation at least 0.9 and relative error at most 0.2. It covers layers 0-3, the global tensors and the per-layer embedding table. On a broken file it fails.
- A first try at a larger slice: `--limit-layers 4 --out <scratch>.gguf --spot` (24 s, 8.5 GiB).

Converter commits: 25efa21 and 3f07303. They fix four bugs in the first version: the safetensors read offset, the +1 on the q/k and indexer norms, the linear-attention V-head order, and the +1 on the hyper-connection norms. A file made before 3f07303 gives garbage.

## 4. Build the server

```sh
cd $WT
cmake -S tools/millie2/apple/flash -B build-flash -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C build-flash -j 6
```

Runtime commit 40396ec lets the expert reads copy BF16, not only Q4_0. The Q4 output stays byte-identical to `origin/main` b3ab175: 10/10 prompts, checked three times.

Runtime commit dba4119 makes exact routing (`PHONE_BIAS` 0) the default for BF16, F16 and F32 experts; see "Serve". Its check runs without a model or the GPU:

```sh
ninja -C build-flash millie-flash-bias-check
build-flash/millie-flash-bias-check \
  $HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4/Millie-Qwen4-35B-A3B-Q4-00001-of-00008.gguf q4_0 \
  $HOME/models/Qwen4-35B-A3B-BF16.gguf bf16
# q4_0 experts, default PHONE_BIAS 0.5
# bf16 experts, default PHONE_BIAS 0
# expert bias check: ok
```

The Q4 output stayed identical to b3ab175 on 10/10 prompts with dba4119 built in. After the merge of upstream 1f9d19d (bdb129f), the reference is 1f9d19d's own output, which differs from b3ab175 on 2 of 10 prompts; bdb129f matches 1f9d19d on 10/10.

## 5. Serve

The server takes a model folder. Put the GGUF and the Q4 release's router file side by side:

```sh
mkdir -p $OPS/runs/bf16-model
ln -s $HOME/models/Qwen4-35B-A3B-BF16.gguf $OPS/runs/bf16-model/
cp $HOME/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4/flash-router.bin $OPS/runs/bf16-model/
```

Profile: the stock `tools/millie2/apple/flash/metal-profile.json` with the expert cache size overridden (`scripts/mkprofile.py` writes this):

```sh
python3 scripts/mkprofile.py $OPS/runs/prof-bf16-s32.json 32        # stock profile + MILLIE_OVERRIDES {"PHONE_PHYSICAL_SLOTS": "32"}
```

Start (here always through the memory guard `gpu_run.sh`):

```sh
scripts/gpu_run.sh <owner> $WT/build-flash/millie-serve-flash \
  $OPS/runs/bf16-model/Qwen4-35B-A3B-BF16.gguf $OPS/runs/prof-bf16-s32.json $OPS/runs/caches/bf16 5931 qwen4-35b-a3b-bf16
```

- argv: `<model.gguf> <profile.json> <cache dir> <port> <identity> [precision]`. Leave precision out: the 242 hyper-connection weights are then quantized to Q8_0 at load. With `bf16` they stay BF16, but the speed drops 58% and the answers do not get closer to the reference.
- `--set PHONE_SLOT_STATS=1` on mkprofile.py (commit a9c73bf) prints `slot_lookup_hits=... slot_lookup_misses=...` after each reply.
- `PHONE_BIAS` is Millie's cache-affinity bonus: it adds a value to the router score of every expert already in the cache. That trades exactness for cache hits, and it is the main reason stock Millie differs from a reference implementation (see "How close it is to a reference"). Since dba4119 the default depends on the expert weights: 0 (exact routing) for BF16, F16 or F32, and the profile's 0.5 for quantized models (1.5 on iOS devices under 9 GB). `--set PHONE_BIAS=<value>` on mkprofile.py overrides it either way; a value that is not a number stops the server. `GET /props` shows the value in use as `runtime.expert_bias`. With a non-default bias, saved prefixes go to a subfolder of the cache folder (for example `bias0`).
- Diagnostics (commit 91d2314): `PHONE_TOP5=1` prints the first reply token's top-5 probabilities; `PHONE_KV_F16=1` keeps the KV cache in F16 instead of Q8_0.
- Requests: `POST /v1/chat/completions` with the model id from `GET /v1/models` (`millie-2-flash-preview` for this file). Any other id gets HTTP 400 "Unknown model".
- One slot holds one BF16 expert (6,291,456 B per layer slot). The bank is 3.66 GiB at 16 slots, 7.31 GiB at 32 and 14.62 GiB at 64. 16 slots aborts on Q4 ("all resident slots protected"); 32 works.

## Measured (10 prompts, greedy)

| Setting | Speed | Slot hit rate | Peak wired | Min free |
|---|---|---|---|---|
| BF16, 32 slots, HC q8, bias 0.5 | 4.41 tok/s with prefill (32-token replies) | 73.0% | 16.61 GiB | 41% |
| BF16, 40 slots, HC q8, bias 0.5 | 7.82 tok/s decode, 2.62 s to first token (median; 128-token replies) | 79.8% | 18.49 GiB | 34% |
| BF16, 32 slots, HC q8, bias 0 (today's default) | 5.84 tok/s decode (32-token replies) | 64.7% | 17.35 GiB | 35% |
| BF16, 32 slots, HC bf16, bias 0.5 | 1.86 tok/s with prefill | 71.5% | 17.18 GiB | 37% |
| Q4 release, 32 slots | 13.37 tok/s with prefill (128-token replies) | 75.3% | 7.29 GiB | 73% |
| Q4 release, 64 slots | 30.00 tok/s with prefill | (not comparable) | 9.31 GiB | 66% |

Prompts are 30-45 tokens. The bias 0.5 rows were measured before dba4119 changed the default. 48 slots was not run: correctness came first in these runs. 40 slots already used 66% of memory, and the guard stops a run at 12% free or 22 GiB wired.

## Long prompts (prefill)

A 4k-token prompt, 2 runs per model: `tools/millie2/apple/flash/bench_op4.py` from branch `perf/qwen4-mac`, unmodified, with `--mode bench --only prefill-long --long-chars 20000` and a unique tag per run, so no prefix is reused. `scripts/bench_alias.py` sets the request's model id, and `scripts/prefill-bf16.sh` wraps it with a memory sampler under `gpu_run.sh`. No draft model. The first run is the first request of a fresh server.

Current branch (bdb129f, which merges upstream 1f9d19d; 4096-row batches):

| Model | Prompt | Time to first token | Prefill | Read from SSD | Peak wired | Min free |
|---|---|---|---|---|---|---|
| BF16, 40 slots, bias 0 | 4178 tokens | 37.6 s, 25.5 s | 111.0, 163.7 tok/s | 90.3, 89.8 GB (21.5 MB per token) | 18.97 GiB | 15% |
| Q4 release, stock profile | 4179 tokens | 10.3 s, 9.8 s | 405, 426 tok/s | 24.4, 22.3 GB (5.3-5.8 MB per token) | 10.79 GiB | 48% |

Before the merge (dba4119 on b3ab175; 1024-row batches):

| Model | Prompt | Time to first token | Prefill | Read from SSD | Peak wired | Min free |
|---|---|---|---|---|---|---|
| BF16, 40 slots, bias 0 | 4176 tokens | 57.3 s, 39.5 s | 72.9, 105.7 tok/s | 182.5, 183.4 GB (43.8 MB per token) | 19.13 GiB | 16% |
| Q4 release, stock profile | 4177 tokens | 12.2 s, 11.0 s | 343, 378 tok/s | 20.7 GB (4.95 MB per token) | 11.13 GiB | 32% |

- Almost all of the time is the forward pass over the prompt (37.5 s of the 37.6 s on bdb129f).
- BF16 is 2.6-3.6x slower than Q4 on the current branch. The BF16 experts total 64.4 GB (60.0 GiB) and do not fit in 32 GiB of memory, so each batch reads most of them from the SSD again: a 4k prompt reads 1.4x the whole expert set with 4096-row batches, and 2.8x with 1024-row batches.
- Upstream 1f9d19d brought the 4096-row batches (when no draft model keeps the decode banks resident). For BF16 that halved the bytes read and cut the time to first token by a third.
- With the draft model, the benchmark runs measured Q4 at 8.7 s for 4170 tokens (479 tok/s, 2048-row batches; median of 3, perf/qwen4-mac at 25aa8a2).
- Free memory went down to 15-16% in the BF16 runs, above the guard's 12% floor (with 1024-row batches it stayed there for most of the run; with 4096-row batches for 4 of 69 one-second samples). So 16k was not run: the rule was 16k only if min free stayed at 30% or more and the 4k time stayed under 120 s, and the memory part failed.

## How close it is to a reference

Upstream llama.cpp, built CPU-only (no Metal), runs the same GGUF coherently: 1.47 tok/s decode, 25.4 GiB RSS. Greedy, 10 prompts, 32 tokens:

- Stock Millie BF16 gives the same facts and structure on all 10, but the same tokens on only 1 of 10. On p4 its first token is "Here" (0.43), where the reference has "A" (0.82).
- The cause is the cache-affinity bonus (`PHONE_BIAS`), not the BF16 path. With `PHONE_BIAS=0`, p4 gives "A" 0.875 and 4 of 10 replies match the reference token for token, with much longer common prefixes.
- What remains comes from Millie's other speed choices: a Q8_0 KV cache without rotation, the hyper-connection weights at Q8_0, and activations rounded to BF16 in the small-batch Metal kernels (relative error 1.6e-3, measured).

## Memory safety

On 17 Dec 2026 at about 04:40, the Mac hung and rebooted during an earlier BF16 attempt. Since then every model process here runs through `scripts/gpu_run.sh`. It kills the run under 12% free memory or over 22 GiB wired. Do not run BF16 through upstream llama.cpp with Metal (`-ngl` above 0).
