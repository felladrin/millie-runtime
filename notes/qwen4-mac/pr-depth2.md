# Per-device DFlash draft depth: facts for an upstream PR

Not a PR description. This is a fact sheet to write a PR description from, by hand. Prepared by an AI coding agent (Claude Code), 2026-12-17.

## Read first: the repo's AI policy blocks an agent-written PR

llmsforall/millie-runtime carries llama.cpp's policy (CONTRIBUTING.md:9-30, AGENTS.md:1-96):

- "This project does **not** accept pull requests that are fully or predominantly AI-generated." Repeated violations "may result in your account being permanently banned from contributing".
- Immediate closure for "AI-written PR descriptions or commit messages" (AGENTS.md:58).
- AI agents must not write "PR descriptions, commit messages, or responses to reviewers" (AGENTS.md:90).
- Permitted: AI-written code only "when the contributor has already designed the solution and can implement it themselves", and the contributor must be able to explain every line without AI help. Disclosure of AI use is required (template field "AI usage disclosure").

This change was designed, coded, measured and committed by AI coding agents while the fork owner was away. The commit messages on fork/perf/qwen4-mac are AI-written too. So, as it stands, an upstream PR breaks the policy. That is why this file is a fact sheet and not a PR description.

Options for the fork owner:

1. Write the description and the commit message himself, re-implement or fully review the 29 lines (walkthrough below), and disclose the AI use in the template. The design is small enough to own.
2. Open an issue instead, written by himself, with the numbers below, and let the maintainer (Ben Krause) decide how to implement it.
3. Keep it on the fork only ("Private forks are exempt", AGENTS.md:38).

## What the change does

One commit: b81c96e on fork/perf/qwen4-mac (after the reverts 3174298 and 12dde40 of the earlier global default). 3 files, 29 insertions, 3 deletions.

- The Metal profile (`tools/millie2/apple/flash/metal-profile.json`) gets a key `MILLIE_FLASH_DFLASH_DRAFT_TOKENS_BY_GPU` that maps a Mac GPU family to a draft depth from 1 to 4. The bundled value is `{"Apple M1": 2}`.
- A family matches the Metal device name exactly, or as its prefix before a space. "Apple M1" covers "Apple M1", "Apple M1 Pro", "Apple M1 Max" and "Apple M1 Ultra", and not a future "Apple M10". This Mac reports "Apple M1 Max" (checked with `MTLCreateSystemDefaultDevice().name`).
- Precedence: env `MILLIE_FLASH_DFLASH_DRAFT_TOKENS` > profile entry > the code default 4.
- macOS only. M1 iPads report "Apple M1" too, but they run the iOS memory tiers and were not measured, so iOS ignores the key.
- Other chips keep 4 until someone measures them. The fork owner's reason for per-chip: on an M1 the value can give a different result than on an M5 chip.

## Line-by-line walkthrough (b81c96e)

`Session.mm`:

- Line 10: `#import <Metal/Metal.h>` moves out of the `#if TARGET_OS_IOS` block, because the macOS path now calls `MTLCreateSystemDefaultDevice()`. The framework was already linked through ggml-metal.
- After `[env removeObjectForKey:@"MILLIE_OVERRIDES"]` (line 617): the init reads the key from the profile dictionary and removes it from `env`. Removal is required because every remaining `env` entry becomes a process environment variable (`for(NSString *key in env)`, line 791), and a dictionary cannot be one. A value that is not a dictionary, or a depth that is not an integer from 1 to 4, throws `std::invalid_argument` before the model loads. There is no silent fallback.
- Where `_draftDepth=4` is set (line 838): on macOS, the loop over the map sets `_draftDepth` when the GPU name matches. The existing `MILLIE_FLASH_DFLASH_DRAFT_TOKENS` block runs right after, so the env value still wins, and it still sets `_customDraftDepth` as before. A depth from the profile does not set `_customDraftDepth`, so the iPhone tuned long-decode path (depth 3) is unchanged.

`metal-profile.json`: one line, `"MILLIE_FLASH_DFLASH_DRAFT_TOKENS_BY_GPU": {"Apple M1": 2}`, in key order after `LLAMA_ATTN_ROT_DISABLE`.

`tools/millie2/README.md`: the DFlash paragraph documents the key, the matching rule, the bundled M1 value, and that the env variable takes precedence. That paragraph is the only place the repo documents these settings.

## Why depth 2 on an M1 Max

The draft proposes tokens, and the target model verifies them all in one batch. Each rejected position still costs expert reads in that batch. At depth 4 only 35-40% of the proposals were accepted. Depth 2 wastes fewer positions, so it reads fewer expert weights per round.

Decode cost per round on 1f9d19d (from MILLIE_FLASH_METRICS, n=9 each): verify of 3 positions (depth 2) 44.0 ms [43.7-44.6], verify of 5 positions (depth 4) 60.4 ms [54.5-68.6]. A plain decode step is 24.5 ms per token. The draft model costs 6.5 ms per round at depth 2 and 8.7 ms at depth 4.

## Measured numbers

Machine: MacBook Pro M1 Max, 32 GB, macOS 27.2.1. Model: Millie-Qwen4-35B-A3B-Q4 with the radix-q8 draft from the 0.4.0 release. Case: decode of 256 tokens after a 4161-token prompt, greedy (temperature 0), streaming. Rate = (completion tokens - 1) / time from first to last token. Paired rounds: both arms use the same prompt, back to back, and the arm order alternates each round. The Mac's llama-swap was idle and no other model process ran (checked before every server start). Expert reads use F_NOCACHE, so the page cache does not affect them.

| build | rounds | depth 4 tok/s, median [range] | depth 2 tok/s, median [range] | depth 2 faster | expert reads per run, d4 vs d2 |
|---|---|---|---|---|---|
| b3ab175 base (perf/qwen4-mac) | 5 | 38.2 [34.5-39.5] | 41.4 [38.9-43.0] | 4 of 5 | 11.4 vs 7.2 GB |
| upstream 1f9d19d | 4 | 33.0 [27.8-42.7] | 41.5 [40.2-49.0] | 4 of 4 | 5.5 vs 4.3 GB |
| re-measure after the default change | 1 | 49.2 | 47.3 | 0 of 1 | 8.1 vs 6.0 GB |

- The gain depends on the prompt. In the re-measure, depth 4 accepted unusually many tokens (74 rounds for 256 tokens) and won by 4%. Over all 10 paired rounds, depth 2 was faster in 8.
- For reference, plain decode (no draft model): v0.4.0 build 40.3 tok/s [40.2-40.6] (4 runs), b3ab175 base 39.8 (1 run). On this Mac, depth 2 beats plain by about 3-4% and depth 4 loses to it.
- Measured with the per-device key itself (b81c96e on 1f9d19d, 3 rounds, 2026-12-17 07:18-07:23): bundled profile gives depth 2 on every run, 41.6 tok/s [40.6-42.0]; the env value 4 gives depth 4, 32.7 [27.1-34.4]; the profile without the key gives depth 4, 33.5 [27.3-34.4]. A profile with `{"Apple M1": 7}` stops the server before the model loads, with the message "MILLIE_FLASH_DFLASH_DRAFT_TOKENS_BY_GPU depths must be integers from 1 to 4". Raw data: results/ab-next/.
- Tried and dropped: upstream's adaptive per-round depth (`MILLIE_FLASH_DFLASH_ADAPTIVE`) with costs measured on this Mac, maximum 4: 41.2 vs fixed depth 2 40.7 tok/s, 2 of 4 paired wins each, same output. No reason to prefer it over a fixed 2 on an M1 Max.

The raw data (JSON per run plus server logs) is not in the repository. Driver script: `scripts/depth-confirm.sh` (the 1f9d19d rows and the re-measure ran variations of it).

## Output check, and the one divergence

- Three short prompts x 128 tokens (poem, "17 * 23", binary search tree): identical at depth 2 and depth 4.
- Long prompt, 256 tokens: identical in 4 of 5 rounds on the b3ab175 base, and in 3 of 4 on 1f9d19d. The 1f9d19d round that differed compared a fresh cache with a restored prefix, which is a separate effect (next bullet).
- Round 5 on the b3ab175 base split at about token 105, on a near-tie ("What's happening" at depth 4, "What's going on" at depth 2). Extra runs isolated it: each depth is deterministic, and with the same prefix state the depth alone decides the tie. Plain greedy decoding with no draft picks "going on" too, so it agrees with depth 2 there. It parts from depth 2 at about token 170, and from depth 4 at token 105.
- So batched verification is not bit-exact with plain decoding at either depth (Session.mm already says "batched verification can alter greedy output"). Depth 2 stayed closer to plain decoding.
- Separate effect: a new cache directory (no 13-token cached prefix) changes the output from character 16 at either depth. The near-tie is sensitive to how the prefix KV was computed.

## Side effects a reviewer may raise

- `apple/tutorial/CMakeLists.txt:33-36` checks that `metal-profile.json` matches the iPhone release by SHA-256. Any edit to the profile (1f9d19d's included) fails that check until the next release.
- One Metal device lookup at load on macOS, only when a draft model is set.
- Not measured: M1 Pro, M1 Ultra, base M1 (the "Apple M1" family entry covers them by assumption), and every other chip.
