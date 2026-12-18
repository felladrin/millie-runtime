# STBLarge ideas for Millie Runtime, ranked

Written on 2026-12-17 by an AI coding agent, before the benchmark runs; README.md says what happened to each idea. Sources: a shallow clone of joyzhang14-14/STBLarge (depth 1, HEAD 79f1468 "chore(merge): server and terminal image input for DeepSeek-V4.1 (#19)"), its 33-page technical report "STBLarge: Making Expert Prefetching Pay Off" (docs/STBLarge-technical-report.pdf, Dec 2026), and the Millie Runtime tree (a local clone at 8e3bdf7, read-only). Verification verdict for STBLarge: VERIFIED (4/4 source checks). License: AGPL-3.0: no code may move into Millie Runtime (MIT, LICENSE); only techniques, re-implemented.

Model context (computed with python3): Qwen4-35B-A3B, 40 layers, 256 experts/layer, 8 active + 1 shared, expert = 3,145,728 params = 6.00 MiB BF16. Routed experts total 60.0 GiB BF16 / 41.7 GiB at STBLarge's 11-bit F11 packing (4,374,528 B/expert, stbl/test_calib_pick.py). On a 32 GB Mac with ~20 GiB for cache: 33% of experts (BF16) or 48% (F11).

## Ranked techniques

### R1. Async SSD-direct reads behind a demand-first priority queue, with settlement
STBLarge: one I/O thread, io_uring + O_DIRECT, 2 MiB pieces, 16 in flight (report §2.1-2.2). Three queues: demand, predicted (≤8 of the 16 entries), background (≤2, only when nothing else). Demand pieces always taken first. Predicted reads issued as soon as demand pieces are *queued*, not after they land ("early issue"). When real routing arrives, every prediction is settled: selected-and-landed = hit; selected-not-started = takeover (moves to demand); selected-in-flight = promote (unsent pieces to demand, bytes already read are not re-read); unselected-not-started = canceled; unselected-in-flight = abandoned (unsent pieces dropped, slot freed on landing); wrong-and-landed = demoted to the eviction end (report §4.2, Table 4, Figures 4-5). Code: stbl/core/io_uring.cu, moe_sched.cu:909,925 ("the demand pieces first; the guess's prefetches as soon as its scores are in" / "the next layer's prefetches queue behind them"), expert_store.h:135 (held slots while abandoned reads land), expert_store.h:79 SumOrder (fixed sum order so arrival order cannot change the result). Measured: naive prefetching is 4.9% SLOWER than none; coordinated + 12-prediction limit is +4.6% over none, faster on all 13 samples (§5.2, Table C.9).

Millie today: the cache uploads misses from HOST memory in the scheduler copy callback (flash/backend/src/llama-moe-cache.cpp:936-953, ggml_backend_tensor_set_async from w->data), synchronously per ubatch; CPU can take a share of misses instead (llama-moe-cache.h:36). Prediction exists and is nominated ahead of routing (apple/flash/backend/src/llama-graph.cpp: 2411-2452 phone_nominate: nominated_at from predicted scores, phone_mark_prefetch top-rank, "An omitted physical prefetch is resolved from the actual router scores before expert execution"), but there is no in-flight byte tracking, no cancel/abandon/demote, and reads go through mmap/page cache, not an async device queue. A macOS counterpart is already written and unused: apple/NativeMetalIO.hpp:2 "Staged transport primitive only. Not installed in any app or benchmark yet." It has MTLIOCommandQueue, loadBuffer file→MTLBuffer for up+down expert spans, priority, 1-8 commands in flight, bounds-checked.

Gain here: HIGH, and it is the prerequisite for full precision (BF16 misses are 3.4x the Q4 bytes; the page-fault path stalls the layer that touches it). Demand-first + settlement is what turns STBLarge's +4.6% (and its "no wear, read-only" property) into real latency hiding.

Work: wire NativeMetalIO into the moe-cache miss path (or a new async miss queue), port the queue rules (demand/predicted/background caps, takeover/promote/cancel/abandon/demote); the rules are ideas, not code; ~1-2 weeks of careful work, medium risk (unlike STBLarge, pieces would land into MTLBuffers the graph then reads).

### R2. Wire the bundled draft head + dynamic verification
STBLarge: speculative decoding with the model's released draft head; the number of drafts verified per forward pass is chosen at run time: verify one more only while it lowers expected time per confirmed token, cost (a + s·(n+1)) fitted online by least squares with 0.97 decay (report §4.4, eqs 1-3). Draft-head experts that are not in memory count as zero and are fetched in the background ("draft head that does not wait", Table 3; moe_sched.cu:998 STBL_DS_NOWAIT). Measured: +9.3% over fixed 5 drafts; dynamic beats every fixed number 1-7 on the 4-sample mean (§5.3); on prose samples fixed-length spec decode gains ~0-1% while dynamic gains 23.6% (§5.3).

Millie today: the draft is bundled but OFF: radix-q8.gguf (431 MB, RadixArk/Qwen4-35B-A3B-Dflash2) in qwen4-release.json "bundled_draft"; DFlash2 kernel code exists (apple/flash/backend/src/models/ dflash2.cpp, dflash.cpp; MTP graph graph_mtp in flash/backend/src/models/qwen4exp.cpp:346,610) but ChatRunner.cpp sets params.load_mtp = false and never loads the draft.

Gain here: HIGH. It is the single largest measured multiplier in STBLarge's stack (draft+dynverify is most of the 64.9% over its base engine, §5.1), on the Q4 model Millie already ships, with no new weights.

Work: load path for the draft (exists as MTP), a verify loop, and the online cost fit (the fit is ~20 lines of host arithmetic, eq 3); acceptance model constants must be refit for DFlash2 on Qwen4 (STBLarge's are for DSpark, §4.4, Table C.10; "what may not transfer", §6).

### R3. Lossless repacking of the weights (11-bit BF16, F11-style)
STBLarge: BF16 experts stored as 11 bits/value (raw sign+7 mantissa bits + 3-bit exponent code with per-row base and exception list), decoding to the exact released bits; kernels read the packed form (stbl/core/f11_format.h header comment "lossless, 11 bits a value"; f11_store.cu; converters f12conv/f12resconv; verified bit-for-bit at conversion and 4 random experts at every load, report §2.3; the engine refuses to load on mismatch). Same trick at 12 bits for Hy4 resident weights (7.59 vs 10.01 GiB) and entropy coding + 7-bit cache layout for GLM FP8 (§2.3). Effect on Hy4-flash: cache holds 36% more experts, token reads less than half the SSD bytes (§5.1).

Millie today: none for experts: Q4_0 is lossy (Q4 census: 34.66B params Q4_0), PLE is type 24.

Gain here: HIGH for the full-precision path, where it is the difference between 60.0 GiB and 41.7 GiB of routed experts on a 32 GB machine (cache share 33% → 48%; per-token expert bytes 48.0 → 33.4 MiB, computed). It also cuts R1's queue depth by a third.

Work: the big one. Format + converter are portable ideas; the bit-exact GEMV that reads packed values in BF16-kernel order (f11_format.h K/W layouts) is a Metal kernel project; STBLarge has it only for CUDA (ops/gemv_f11.cu). Estimate: weeks; do only after R1/R2 prove the pipeline.

### R4. Compute as pieces land; precompute-and-validate during stalls
STBLarge: an expert's gate/up product starts when those two matrices land, down when the third does; each (position, expert) writes a fixed row, rows summed in fixed order so arrival order cannot change bits (report §4.3; expert_store.h:89 early_ok "gate / up may run once their pieces are in, down once all are"; SumOrder expert_store.h:79). During a stall, a low-priority stream also precomputes the next layer's cached experts on the partial state, reusing a row only if the real input is bitwise equal and the routing weight identical (§4.3, Figure 7). Combined with pieces-land it made 12/13 samples faster (§5.2).

Millie today: none: a miss is fully uploaded before the layer computes (moe-cache copy callback), no per-piece compute, no reuse-with-validation.

Gain here: MEDIUM-HIGH, only after R1 (it consumes R1's async arrival stream). Hides the tail of each read behind compute instead of after it.

### R5. Load-time self-test: measure the SSD and the memory, size everything from it
STBLarge: measures SSD throughput at load with its own read pattern (11.35 GiB/s on the Spark, §2.1), memory bandwidth (bw_probe.cu, 222 GiB/s), uses both to set the prediction limit (5 experts single-position, 12 with drafts), the stall threshold (adapts 0.5-12 ms so ~1/20 lookaheads finish late) and cache slot count (Table C.10; calib.cu, calib_pick.h).

Millie today: no self-test found (grep for self-test/bandwidth/probe in moe-cache, model-loader, NativeMetalIO: only a graph probe tensor, llama-moe-cache.cpp:805). Cache size is computed from free memory only (ChatRunner.cpp: memoryMiB>=3072→41 layers; <21504→cpuExperts=40 + cache min(16384, (memoryMiB-3072)/256*256)).

Gain here: MEDIUM, cheap. This Mac's SSD (AP1024R 1 TB) is a different device from every number in the cited reviews (5.1-6.6 GB/s band); a 2-second read test at load would replace guesswork in cache sizing and prediction caps, and would adapt when other benchmarks and the user's browsers compete for the same SSD.

### R6. Certified screen of the output head
STBLarge: a 6-bit copy of the output head with a per-row error bound screens most candidates; the rest are recomputed from the released weights, lossless by the bound (report Table 2; head_screen.cu, head_rows.cpp; +4.2% on DSv4.1, §5.1).

Millie today: none (output.weight Q4_0, 508,559,360 params = 1.02 GB BF16 per token at full precision, 18% of the 5.65 GB dense bytes/token, computed).

Gain here: MEDIUM at full precision (the head is read every token), only worth it once the rest of the pipeline is in place; the screen copy itself costs storage and a bound proof per row.

### R7. Stall-time lookahead (lower priority: Millie already predicts eagerly)
STBLarge: during a stall ≥ threshold, runs the next layer's attention+router on a partial state (missing experts contribute zero) on a low-priority stream, queues its top-r experts, restores the attention state it overwrote (§4.3). Worth +all-samples-faster on top of the coordinator (§5.2).

Millie today: equivalent prediction role is already covered, eagerly: the graph computes the next layer's router every layer (flash/backend/src/models/qwen4exp.cpp:515-575: early = next hc_mix, forecast = build_lora_mm(next.ffn_gate_inp, early)) plus a TRAINED adapter STBLarge does not have (flash-router.bin: 64 trained resident ids + LoRA forecast weights per layer, apple/flash/Model.hpp loadTarget; apple/flash/backend/src/models/flash-preview-routing.h). The trained forecast can beat the real-router prediction at equal cost; keep it. What Millie lacks is only the stall-gating (skip the forecast when there is no stall), a micro-optimization once GPU is the bottleneck (~51 tok/s ceiling), not now.

## What Millie already has (do not rebuild)
- Expert cache with decayed-use-count eviction: crf·2^(-age/half_life), classes by log2(crf), victim = max age/2^class (llama-moe-cache.cpp:122-125,155-176); same family as STBLarge Table 2.
- Router-based prediction ahead of routing (qwen4exp.cpp:515-575; llama-graph.cpp:2411-2452) and a trained resident bank (64/layer) STBLarge lacks.
- CPU fallback for misses (moe_cache_cpu_share, llama-moe-cache.h:36; ChatRunner cpuExperts).
- Lazy tensor reads + row prefetch for the PLE table (qwen4exp.cpp:226 TENSOR_READ_LAZY, :1399 llama_prefetch_rows; llama-mmap.h:90), the counterpart of STBLarge's Engram tables on SSD read through a separate io_uring instance (§2.2).
- Batched prefill (n_ubatch 512/1024, ChatRunner.cpp; ChunkGDNPrefill.hpp; mac profile prefill_chunk 2048) ≈ STBLarge's layer-by-layer prefill with 16,384-position passes (§2.4).
- BF16 in the Metal kernels already: matvec switch handles GGML_TYPE_BF16 (apple/flash/backend/ggml/src/ggml-metal/ggml-metal-device.cpp:1168-1171); fused router path accepts BF16/F16/F32 (apple/flash/backend/src/models/qwen4exp.cpp:1110-1112).

## Not portable / not worth it
- Any STBLarge source line: AGPL-3.0 vs Millie's MIT. Techniques only (this document is the safe artifact: ideas are not copyrightable).
- CUDA kernels (gemv_f11, MMA expert products, CUDA graphs): no Metal equivalent exists to copy.
- DSpark acceptance constants and the 12/5 prediction limits: fitted to their draft head and model (§4.4, §6 "what may not transfer"); refit on Qwen4 if R2 happens.
- The DGX Spark numbers: their machine (11.35 GiB/s SSD, 222 GiB/s memory) is not this Mac (≈5-6.6 GB/s SSD, 400 GB/s theoretical / 290 GB/s measured GEMV on M1 Max in an earlier test). Speed claims do not transfer; the mechanism rankings do.

## One recommendation
Take R1 + R2 into Millie Runtime: R2 first (bundled draft, no new weights, biggest measured multiplier), R1 in parallel as the structural change full precision needs. R3 only after both, as its own project.