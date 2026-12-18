#!/usr/bin/env python3
"""Q4 vs BF16 quality on Millie. One server per run (start it under gpu_run.sh).

Two prompt sets, both greedy (temperature 0), thinking off, no draft model, no system prompt:
  - 200 checkable questions generated from a fixed seed; the expected answers are computed here.
  - 40 open prompts with no expected answer, used only to compare models with each other.
PHONE_TOP5=1 makes the fullprec build print the first reply token's top-5 probabilities
(full-vocabulary softmax) to the server log; we keep them per prompt for top-1 agreement and KL.

Usage: quality.py --server BIN --model DIR --profile JSON --cache DIR --digest X --out OUT.json
                  [--limit N] [--min-free PCT]
"""
import argparse, json, os, random, signal, subprocess, sys, time, urllib.request

PORT = 5902
OPEN_PROMPTS = [
    "Write a haiku about autumn leaves.",
    "Explain photosynthesis to a ten-year-old.",
    "Give three tips for writing clean code.",
    "What are the main causes of inflation?",
    "Write a short story opening about a lighthouse keeper.",
    "Describe the water cycle in four sentences.",
    "Write a Python function that checks whether a string is a palindrome.",
    "What is the difference between a virus and a bacterium?",
    "Suggest a name for a coffee shop run by cats.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "How does a hash table work?",
    "Write a polite email declining a meeting invitation.",
    "What should I pack for a weekend hiking trip?",
    "Explain recursion with a simple example.",
    "Why is the sky blue?",
    "Write a limerick about a forgetful robot.",
    "Compare TCP and UDP in a few sentences.",
    "What are the benefits of regular exercise?",
    "Translate 'Good morning, how are you?' into Spanish and French.",
    "Explain what a neural network is in plain words.",
    "Write a SQL query that counts orders per customer.",
    "What is the Pythagorean theorem?",
    "Give me a recipe idea using rice, eggs and spinach.",
    "Describe a sunset over the ocean.",
    "What is the role of mitochondria in a cell?",
    "Write a short motivational message for a student before an exam.",
    "Explain the difference between weather and climate.",
    "List five common logical fallacies.",
    "How do vaccines train the immune system?",
    "Write a JavaScript function that returns the largest number in an array.",
    "What makes a good password?",
    "Explain supply and demand with an example.",
    "Write two sentences in the style of a fairy tale.",
    "What is the purpose of a version control system?",
    "Describe how a bicycle stays upright when moving.",
    "Give a one-paragraph history of the printing press.",
    "Explain big-O notation briefly.",
    "Write a dialogue line for a grumpy pirate.",
    "What are renewable energy sources?",
    "How would you explain the internet to someone from the 1800s?",
]
SUFFIX = " Answer with only the final answer."


def words(rng, lo, hi, n):
    pool = [w.strip() for w in open("/usr/share/dict/words")
            if w.strip().isalpha() and w.strip().islower() and lo <= len(w.strip()) <= hi]
    return rng.sample(pool, n)


def checkable(seed=8, per=20):
    rng = random.Random(seed)
    items = []
    def add(cat, q, a):
        items.append({"cat": cat, "prompt": q + SUFFIX, "expected": str(a)})
    for _ in range(per):
        a, b = rng.randint(100, 999), rng.randint(100, 999)
        add("add", f"What is {a} + {b}?", a + b)
    for _ in range(per):
        a = rng.randint(100, 999); b = rng.randint(10, a - 1)
        add("sub", f"What is {a} - {b}?", a - b)
    for _ in range(per):
        a, b = rng.randint(12, 99), rng.randint(12, 99)
        add("mul2", f"What is {a} * {b}?", a * b)
    for _ in range(per):
        a, b = rng.randint(100, 999), rng.randint(12, 99)
        add("mul3", f"What is {a} * {b}?", a * b)
    for _ in range(per):
        b, q = rng.randint(3, 19), rng.randint(12, 99)
        add("div", f"What is {b * q} / {b}?", q)
    for _ in range(per):
        a, b = rng.randint(50, 999), rng.randint(3, 13)
        add("mod", f"What is the remainder when {a} is divided by {b}?", a % b)
    for w in words(rng, 6, 10, per):
        c = rng.choice(sorted(set(w)))
        add("count", f"How many times does the letter '{c}' appear in the word '{w}'?", w.count(c))
    for w in words(rng, 5, 8, per):
        add("reverse", f"Write the word '{w}' backwards.", w[::-1])
    for _ in range(per):
        xs = rng.sample(range(1, 100), 5)
        add("sort", f"Sort these numbers in ascending order: {', '.join(map(str, xs))}.",
            ", ".join(map(str, sorted(xs))))
    for _ in range(per):
        a, b, c = rng.randint(20, 90), rng.randint(2, 19), rng.randint(2, 30)
        add("story", f"A box holds {a} pencils. Tom takes {b} pencils out and then puts {c} new pencils in. "
                     f"How many pencils are in the box now?", a - b + c)
    return items


def prompts():
    return checkable() + [{"cat": "open", "prompt": p, "expected": None} for p in OPEN_PROMPTS]


def http(path, payload=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",
                                 data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ask(model_id, prompt, max_tokens):
    payload = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "temperature": 0, "stream": True}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); first = None; content = []; finish = None; usage = {}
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
            choice = (ev.get("choices") or [{}])[0]
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                content.append(piece); first = first or time.monotonic()
            finish = choice.get("finish_reason") or finish
            usage = ev.get("usage") or usage
    return {"content": "".join(content), "finish": finish, "prompt_tokens": usage.get("prompt_tokens"),
            "ttft_ms": round((first - t0) * 1000, 1) if first else None,
            "wall_ms": round((time.monotonic() - t0) * 1000, 1)}


def top5_since(logpath, offset):
    with open(logpath, "rb") as f:
        f.seek(offset); data = f.read()
    rows = []
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("top5 rank="):
            parts = dict(kv.split("=", 1) for kv in line.split(" ", 4)[1:4])
            rows.append({"rank": int(parts["rank"]), "id": int(parts["id"]), "p": float(parts["p"])})
    return rows, offset + len(data)


def free_pct():
    return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_level"]).strip())


def main():
    ap = argparse.ArgumentParser()
    for k in ("server", "model", "profile", "cache", "digest", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N checkable + first N/5 open prompts (0 = all)")
    ap.add_argument("--min-free", type=int, default=20, help="stop before a request when free memory is under this")
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--part", default="0/1", help="i/n: run every n-th prompt starting at i (to keep each server run short)")
    args = ap.parse_args()
    items = prompts()
    if args.limit:
        chk = [i for i in items if i["cat"] != "open"]; opn = [i for i in items if i["cat"] == "open"]
        # Every category keeps the same share: take the first limit/10 of each.
        per = max(1, args.limit // 10)
        cats = sorted({i["cat"] for i in chk}, key=[i["cat"] for i in chk].index)
        items = [i for c in cats for i in [x for x in chk if x["cat"] == c][:per]] + opn[:max(1, args.limit // 5)]
    k, n = map(int, args.part.split("/"))
    items = items[k::n]
    shards = sorted(f for f in os.listdir(args.model) if f.endswith(".gguf"))
    os.makedirs(args.cache, exist_ok=True)
    env = dict(os.environ, PHONE_TOP5="1", MILLIE_FLASH_METRICS="1")
    logpath = args.out + ".server.log"
    log = open(logpath, "wb")
    stamp = lambda: time.strftime("%H:%M:%S")
    proc = subprocess.Popen([args.server, os.path.join(args.model, shards[0]), args.profile, args.cache,
                             str(PORT), args.digest], stdout=log, stderr=log, env=env, preexec_fn=os.setsid)
    results = {"server": args.server, "model": args.model, "profile": args.profile, "items": [], "stopped": None}
    try:
        deadline = time.time() + 900
        while True:
            try:
                props = json.loads(http("/props", timeout=3)); break
            except Exception:
                if proc.poll() is not None:
                    sys.exit(f"server exited early; see {logpath}")
                if time.time() > deadline:
                    sys.exit("server not ready in 900 s")
                time.sleep(2)
        model_id = json.loads(http("/v1/models"))["data"][0]["id"]
        results["model_id"] = model_id
        results["expert_bias"] = props.get("runtime", {}).get("expert_bias")
        print(f"[{stamp()}] ready: model {model_id}, expert_bias {results['expert_bias']}, {len(items)} prompts", flush=True)
        offset = os.path.getsize(logpath)
        for n, item in enumerate(items, 1):
            free = free_pct()
            if free < args.min_free:
                results["stopped"] = f"free memory {free}% < {args.min_free}% before prompt {n}"
                print(f"[{stamp()}] STOP: {results['stopped']}", flush=True); break
            r = ask(model_id, item["prompt"], args.max_tokens)
            time.sleep(0.2)
            r["top5"], offset = top5_since(logpath, offset)
            results["items"].append({**item, **r, "free_pct": free})
            if n % 20 == 0 or n == len(items):
                print(f"[{stamp()}] {n}/{len(items)} free={free}% last ttft={r['ttft_ms']} ms: {r['content'][:40]!r}", flush=True)
    finally:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        log.close()
        print(f"[{stamp()}] wrote {args.out} ({len(results['items'])} items)", flush=True)


if __name__ == "__main__":
    main()
