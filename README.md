# Millie Runtime

This is a fork of [llmsforall/millie-runtime](https://github.com/llmsforall/millie-runtime). I created it to iterate faster on features I needed to run Qwen4 on my Mac.

## Features this fork adds

- A converter from a Qwen4 MoE Hugging Face checkpoint to a BF16 GGUF, with value checks and a structure check against the official Q4 release's tensor census, which ships next to it ([#2](https://github.com/felladrin/millie-runtime/pull/2), [#5](https://github.com/felladrin/millie-runtime/pull/5)).
- The Flash server runs the full-precision BF16 GGUF on the Mac: full-precision experts are routed exactly by default (the expert type comes from the GGUF headers of every shard of a split file), and the seeded initial expert reads copy any expert type ([#2](https://github.com/felladrin/millie-runtime/pull/2)).
- A writer for the 2-bit per-layer embedding table, and both Flash backends take that table's width from the file's tensor type ([#2](https://github.com/felladrin/millie-runtime/pull/2)).
- A script and a guide to rebuild the Q4 model from the BF16 GGUF ([#2](https://github.com/felladrin/millie-runtime/pull/2), [#3](https://github.com/felladrin/millie-runtime/pull/3)).
- DFlash draft depth chosen per Mac GPU family, from a key in the bundled Metal profile ([#1](https://github.com/felladrin/millie-runtime/pull/1)).
- A benchmark for the Flash server that sets the long prompt length, keeps the prefill phases apart, checks greedy output and records draft depth and verify and draft times ([#1](https://github.com/felladrin/millie-runtime/pull/1)).
- The macOS servers answer chat completions with a llama-server timings block, so a proxy such as llama-swap reports prefill and decode speed ([#9](https://github.com/felladrin/millie-runtime/pull/9)).
- A reasoning reply's turn is computed while the client reads the reply, so the next request reuses it instead of computing it again ([#7](https://github.com/felladrin/millie-runtime/pull/7)).
- A Mac with 24 GB of memory or more skips the bootstrap prefill on long prompts, which keeps the request's tools visible ([#6](https://github.com/felladrin/millie-runtime/pull/6)).
- Diagnostics behind `MILLIE_FLASH_METRICS`, `MILLIE_PHONE_REPORT`, `PHONE_SLOT_STATS`, `PHONE_TOP5` and `PHONE_KV_F16` ([#1](https://github.com/felladrin/millie-runtime/pull/1), [#2](https://github.com/felladrin/millie-runtime/pull/2)).
- Measurement notes, how-to guides and eval scripts for Qwen4 on the Mac, plus the steps to make a Q4 from a fine-tune's checkpoint ([#3](https://github.com/felladrin/millie-runtime/pull/3), [#4](https://github.com/felladrin/millie-runtime/pull/4)).
