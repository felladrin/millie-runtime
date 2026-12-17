#!/usr/bin/env python3
"""Benchmark the Millie-Qwen4-35B-A3B-Q4 Flash chat server (op4-perf order).

Client-side metrics work against any build (release 0.4.0 or a local build):
  prefill cases: non-streaming, max_tokens=1 -> wall ~= prefill + one token + HTTP
  decode case:   non-streaming, max_tokens=256 -> wall - prefill wall ~= 255 decode steps
Builds carrying the MILLIE_FLASH_METRICS patch also report internal numbers
(firstTokenMillis, decodeMillis, prefill/decode read bytes, I/O wait, routing,
GPU, encode, exec) parsed from the server's stderr.

Greedy decoding (temperature 0) everywhere so outputs compare across builds.
"""
import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

MODEL_ID = "llmsforall/Millie-Qwen4-35B-A3B-Q4"

SHORT_PROMPT = (
    "The quick brown fox jumps over the lazy dog while the sun sets behind the hills. "
    "She sells sea shells by the sea shore, and the wind blows through the tall grass "
    "at the edge of the meadow. In the morning the farmers will carry bread and milk "
    "to the market town along the old stone road, past the mill and the church, while "
    "the river keeps flowing toward the sea."
)

LONG_PARAGRAPHS = [
    "Cooking a good meal starts with understanding heat, timing, and the ingredients themselves. "
    "A pan that is not hot enough will steam the food instead of browning it, and browning is where "
    "much of the flavor comes from. Salt before cooking draws out moisture, which then reabsorbs and "
    "carries the salt inward. Patience with the oven matters too: opening the door too early drops "
    "the temperature by a surprising amount and can ruin a custard or a soufflé.",
    "The history of writing is really a history of storage. Clay tablets, papyrus, parchment, paper, "
    "and finally the disk all answer the same question: how do we keep information safe when the "
    "mind that made it is gone? Libraries are the largest of these machines, and a catalog is the "
    "software that runs on them. Every indexing scheme is a trade between the speed of finding a "
    "book and the cost of keeping the catalog up to date.",
    "Ocean tides follow the moon because gravity weakens with distance, and the near side of the "
    "Earth is pulled harder than the center, which is pulled harder than the far side. That difference "
    "stretches the solid planet and the water on it into two bulges. As the Earth rotates beneath them, "
    "a coastal city meets a high tide roughly every twelve hours and twenty-five minutes, the lunar day.",
    "Compilers translate one language into another, but a good compiler also teaches you how your own "
    "code reads to a machine. Loops that look innocent can defeat optimization. Aliasing forces the "
    "compiler to reload values it could have kept. Yet the same machine that punishes carelessness "
    "rewards clean structure with speed that feels like magic, and the gap between the two is where "
    "a programmer's craft lives.",
    "In a forest after a fire, the first plants to return are grasses and fireweeds, whose seeds "
    "waited years in the soil. They bind the ash and cool the ground, and only then do shrubs and "
    "sun-loving trees arrive. Within a century the canopy closes, shade falls, and the fireweeds "
    "retreat. Ecologists call this succession, and it is the same pattern whether the disturbance "
    "was a fire, a flood, or a glacier's retreat.",
    "A city's water system is usually invisible until it fails. Pipes buried under every street carry "
    "treated water to taps and carry waste away, and the engineers who design them think in decades "
    "rather than years. Reservoirs store a season's rain for the dry months. When a meter spins, "
    "somebody's night shift notices, and the pressure graph on a monitor tells operators more about "
    "the network than any single inspection ever could.",
    "Music theory names things that ears have always done. A chord is not a rule but a description "
    "of what sounds settled, and every tradition of music picks its own settled sounds. The circle "
    "of fifths is a map of distance between keys, and modulation is simply the art of walking that "
    "map so the listener barely feels the ground shift. What counts as dissonance is a matter of "
    "exposure as much as of acoustics.",
    "Telescopes do not magnify so much as they collect. A larger mirror gathers more light per "
    "second, and faint objects become visible because enough photons finally arrive. Adaptive optics "
    "bend the mirror thousands of times a second to cancel the atmosphere's shimmer, and space "
    "telescopes skip the atmosphere entirely at the price of being harder to repair. Each generation "
    "of instruments has rewrote the catalogues it was built to observe.",
    "Training a neural network is bookkeeping with consequences. Every weight is a number that "
    "nudges a little after each example, in the direction that reduced a loss yesterday. The "
    "architecture decides which nudges are allowed, the data decides which examples exist, and the "
    "optimizer decides how bold the nudge is. Scale changes the story mostly by smoothing it: "
    "more examples, more parameters, fewer surprises at the end.",
    "Rain on a tin roof has fewer distinct pitches than rain on a lake, and the difference is "
    "resonance. Each surface keeps its own set of frequencies, struck into being by every drop and "
    "released as the drop lands. A drum skin, a cathedral, and a swimming pool are all instruments "
    "played by weather. Engineers learn to read a structure's modes the way a luthier reads grain.",
    "Maps distort, and honesty means saying how. The Mercator projection kept sailors on straight "
    "rhumb lines at the cost of inflating Greenland. The Peters projection traded that for area "
    "accuracy and strange shapes. Every projection is a argument about what distance means, and "
    "none of them is wrong so much as narrow.",
    "The postal service moved before the internet did, at scale and on schedule. A letter dropped "
    "in the morning crossed a continent by night because sorting happened in the sky between. "
    "Tracking numbers are the descendant of the rail signal box: a small protocol that says, with "
    "real authority, where a thing is. What changed is only the clock's resolution.",
    "Sleep does not erase the day so much as file it. The hippocampus replays the afternoon during "
    "slow-wave sleep and copies what mattered into the cortex, where it settles among older "
    "memories. Dreams may be the smell of that filing cabinet open at night. A night of poor sleep "
    "is a night of misfiled paperwork, and the next day's learning pays the interest.",
    "Bread is flour, water, salt, and time, in an argument with temperature. Yeast eats sugars and "
    "breathes out carbon dioxide, which the gluten network holds like soap in a balloon. Oven spring "
    "is the balloon expanding before the crust sets, and the crust itself is the record of everything "
    "that happened before it set. Every bakery that claims simplicity has usually failed at it for years.",
    "Bridges speak in deflection. Under load they bend a little, and the pattern of that bend says "
    "whether the structure is doing what the drawings promised. Instruments on a bridge during "
    "testing are like a doctor's stethoscope: quiet, continuous, and far more informative than "
    "once-a-year inspections. The day a bridge stops bending back is the day engineers start walking.",
]

CORRECTNESS_PROMPTS = [
    "Write a two-line poem about rain.",
    "What is 17 * 23? Answer with just the number.",
    "Explain what a binary search tree is in two sentences.",
]


def http_json(port, path, payload=None, timeout=900):
    url = f"http://127.0.0.1:{port}{path}"
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def llama_swap_busy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/running", timeout=3) as r:
            return json.loads(r.read()).get("running", [])
    except Exception:
        return []


def wait_llama_swap(log):
    # Two model processes on a 32 GB Mac hung and rebooted it (2026-12-17 04:40):
    # stop (which unloads our server) instead of waiting with it loaded.
    busy = llama_swap_busy()
    if busy:
        raise SystemExit(f"llama-swap loaded {busy}; stopping the benchmark")
    return False


class RssSampler:
    def __init__(self, pid):
        self.pid = pid
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)],
                                     capture_output=True, text=True, timeout=5)
                kb = int(out.stdout.strip() or 0)
                self.peak = max(self.peak, kb)
            except Exception:
                pass
            self._stop.wait(0.2)

    def __enter__(self):
        self.peak = 0
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)


def read_metrics(logpath, offset):
    """Return (metrics dict or None, new offset) from MILLIE_METRICS lines."""
    try:
        with open(logpath, "rb") as f:
            f.seek(offset)
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return None, offset
    offset = os.path.getsize(logpath)
    found = None
    for line in data.splitlines():
        i = line.find("MILLIE_METRICS ")
        if i >= 0:
            try:
                found = json.loads(line[i + len("MILLIE_METRICS "):])
            except json.JSONDecodeError:
                pass
    return found, offset


def chat(port, messages, max_tokens, temperature=0):
    return {"model": MODEL_ID, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": True}


def run_request(port, messages, max_tokens, pid, logpath, offset, log):
    # Streaming everywhere: the oldest build (pre-ChatProtocol) rejects stream=false.
    payload = chat(port, messages, max_tokens)
    sampler = RssSampler(pid)
    t0 = time.monotonic()
    first = last = None
    n_events = 0
    content = []
    usage = None
    finish = None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with sampler:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.monotonic()
                choice = (ev.get("choices") or [{}])[0]
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    n_events += 1
                    content.append(piece)
                    if first is None:
                        first = now
                    last = now
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if ev.get("usage"):
                    usage = ev["usage"]
    wall = time.monotonic() - t0
    metrics, offset = read_metrics(logpath, offset)
    usage = usage or {}
    out = {
        "wall_ms": round(wall * 1000, 1),
        "ttft_ms": round((first - t0) * 1000, 1) if first else None,
        "span_ms": round((last - first) * 1000, 1) if first and last and last > first else None,
        "n_events": n_events,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "finish_reason": finish,
        "content": "".join(content),
        "peak_rss_mib": round(sampler.peak / 1024, 1),
    }
    if metrics:
        out["internal"] = {k: metrics.get(k) for k in (
            "firstTokenMillis", "decodeMillis", "promptEvalMillis", "promptTokens",
            "promptTokensReused", "prefillReadBytes", "decodeReadBytes",
            "decodeExpertBytes", "decodeIOWaitMillis", "decodeRoutingMillis",
            "decodeGPUMillis", "decodeEncodeMillis", "decodeExecMillis",
            "prefillMode", "speculative", "rounds", "proposed", "accepted",
            "draftDepth", "depthCounts", "verifyMillis", "draftMillis",
            "prefillPhases", "prefillBatchRows", "prefillGPUMillis")}
    return out, offset


def build_long_prompt(target_chars=20000):
    parts = []
    total = 0
    i = 0
    while total < target_chars:
        p = LONG_PARAGRAPHS[i % len(LONG_PARAGRAPHS)]
        parts.append(p)
        total += len(p) + 1
        i += 1
    return " ".join(parts)


def median(vals):
    return statistics.median(vals) if vals else None


def summarize(runs):
    def col(key, sub=None):
        vals = []
        for r in runs:
            v = r
            if sub:
                v = (v.get("internal") or {}).get(sub)
            else:
                v = r.get(key)
            if isinstance(v, (int, float)):
                vals.append(v)
        if not vals:
            return None
        return {"median": round(median(vals), 2), "min": round(min(vals), 2),
                "max": round(max(vals), 2), "n": len(vals)}
    return {k: col(*spec) for k, spec in {
        "wall_ms": ("wall_ms", None),
        "ttft_ms": ("ttft_ms", None),
        "first_token_ms": (None, "firstTokenMillis"),
        "decode_ms": (None, "decodeMillis"),
        "prefill_read_bytes": (None, "prefillReadBytes"),
        "decode_read_bytes": (None, "decodeReadBytes"),
        "io_wait_ms": (None, "decodeIOWaitMillis"),
        "routing_ms": (None, "decodeRoutingMillis"),
        "gpu_ms": (None, "decodeGPUMillis"),
        "encode_ms": (None, "decodeEncodeMillis"),
        "exec_ms": (None, "decodeExecMillis"),
        "peak_rss_mib": ("peak_rss_mib", None),
    }.items()}


def derived(runs):
    """tok/s from client-side numbers; works on unpatched builds too."""
    out = []
    for r in runs:
        pt, ct = r.get("prompt_tokens"), r.get("completion_tokens")
        d = {"prompt_tokens": pt, "completion_tokens": ct}
        if pt and r.get("ttft_ms"):
            d["prefill_tok_s"] = round(pt / (r["ttft_ms"] / 1000), 2)
        if ct and ct > 1 and r.get("span_ms"):
            d["decode_tok_s_client"] = round((ct - 1) / (r["span_ms"] / 1000), 2)
        internal = r.get("internal") or {}
        if internal.get("decodeMillis") and ct:
            d["decode_tok_s_internal"] = round(ct / (internal["decodeMillis"] / 1000), 2)
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True, help="millie-serve-flash binary")
    ap.add_argument("--model", required=True, help="model directory (first GGUF shard found inside)")
    ap.add_argument("--profile", required=True, help="metal-profile.json")
    ap.add_argument("--cache", required=True, help="writable cache directory")
    ap.add_argument("--port", type=int, default=5900)
    ap.add_argument("--digest", required=True, help="sha256 of the first shard")
    ap.add_argument("--df-model", default=None, help="DFlash draft GGUF (radix-q8.gguf)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--mode", choices=["bench", "correct", "all"], default="all")
    ap.add_argument("--out", required=True, help="write results JSON here")
    ap.add_argument("--keep-server", action="store_true")
    ap.add_argument("--tag", default=None, help="unique prefix for benchmark prompts")
    ap.add_argument("--only", default=None, help="comma-separated case names (prefill-short,prefill-long,decode-256)")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VALUE for the server (repeatable)")
    ap.add_argument("--correct-long-chars", type=int, default=0,
                    help="correct mode: also greedy-decode 128 tokens after a long prompt of this many chars "
                         "(fixed text, so every arm sees the same prompt; use a separate --cache per arm)")
    ap.add_argument("--long-chars", type=int, default=20000,
                    help="length of the long prompt in characters (20000 = ~4160 tokens)")
    args = ap.parse_args()

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    shards = sorted(f for f in os.listdir(args.model) if f.endswith(".gguf"))
    first = os.path.join(args.model, shards[0])
    os.makedirs(args.cache, exist_ok=True)
    env = os.environ.copy()
    if args.df_model:
        env["DF_MODEL"] = args.df_model
    env["MILLIE_FLASH_METRICS"] = "1"
    for extra in args.env:
        k, _, v = extra.partition("=")
        env[k] = v
    logpath = args.out + ".server.log"
    server_log = open(logpath, "wb")
    log(f"starting {args.server} port {args.port}")
    proc = subprocess.Popen([args.server, first, args.profile, args.cache,
                             str(args.port), args.digest],
                            stdout=server_log, stderr=server_log, env=env,
                            preexec_fn=os.setsid)
    try:
        deadline = time.time() + 900
        ready = False
        while time.time() < deadline:
            try:
                http_json(args.port, "/props", timeout=3)
                ready = True
                break
            except Exception:
                if proc.poll() is not None:
                    raise SystemExit(f"server exited early; see {logpath}")
                time.sleep(2)
        if not ready:
            raise SystemExit("server not ready in 900s")
        log("server ready")
        results = {"server": args.server, "model": args.model, "port": args.port,
                   "runs_requested": args.runs, "cases": {}}
        offset = 0
        long_prompt = build_long_prompt(args.long_chars)
        log(f"long prompt: {len(long_prompt)} chars")

        if args.mode in ("bench", "all"):
            all_cases = [
                ("prefill-short", SHORT_PROMPT, 1),
                ("prefill-long", long_prompt, 1),
                ("decode-256", long_prompt, 256),
            ]
            if args.only:
                wanted = set(args.only.split(","))
                cases = [c for c in all_cases if c[0] in wanted]
            else:
                cases = all_cases
            # Prefix caching persists across server restarts, so tag every
            # request uniquely: no run reuses another run's prefix.
            tag = args.tag or time.strftime("%m%d-%H%M%S")
            for name, prompt, mt in cases:
                runs = []
                for i in range(args.runs):
                    busy = wait_llama_swap(log)
                    log(f"{name} run {i+1}/{args.runs} (llama-swap busy={busy})")
                    tagged = f"[{tag} r{i}] " + prompt
                    r, offset = run_request(args.port, [{"role": "user", "content": tagged}],
                                            mt, proc.pid, logpath, offset, log)
                    log(f"  wall={r['wall_ms']}ms ttft={r['ttft_ms']}ms prompt={r['prompt_tokens']} "
                        f"completion={r['completion_tokens']} reused={r['cached_tokens']} "
                        f"peakRSS={r['peak_rss_mib']}MiB"
                        + (f" TTFTint={r['internal'].get('firstTokenMillis')}ms" if r.get("internal") else ""))
                    runs.append(r)
                results["cases"][name] = {"runs": runs, "summary": summarize(runs),
                                          "derived": derived(runs)}
        if args.mode in ("correct", "all"):
            correct = []
            for i, prompt in enumerate(CORRECTNESS_PROMPTS):
                r, offset = run_request(args.port, [{"role": "user", "content": prompt}],
                                        128, proc.pid, logpath, offset, log)
                log(f"correctness {i+1}: {len(r['content'] or '')} chars, finish={r['finish_reason']}")
                correct.append({"prompt": prompt, "content": r["content"],
                                "finish_reason": r["finish_reason"]})
            if args.correct_long_chars:
                prompt = (build_long_prompt(args.correct_long_chars)
                          + "\n\nSummarize the text above in three sentences.")
                r, offset = run_request(args.port, [{"role": "user", "content": prompt}],
                                        128, proc.pid, logpath, offset, log)
                log(f"correctness long: prompt={r['prompt_tokens']} reused={r['cached_tokens']} "
                    f"{len(r['content'] or '')} chars, finish={r['finish_reason']}")
                correct.append({"prompt": f"long {args.correct_long_chars} chars + summarize",
                                "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                                "content": r["content"], "finish_reason": r["finish_reason"]})
            results["correctness"] = correct
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        log(f"wrote {args.out}")
    finally:
        if not args.keep_server and proc.poll() is None:
            log("stopping server")
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        server_log.close()


if __name__ == "__main__":
    main()