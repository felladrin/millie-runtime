#!/usr/bin/env python3
"""Check that chat replies carry a llama-server timings block, against a running millie-serve-flash.

llama-swap reads prefill and decode speed from it. The counts must agree with the usage block:
prompt_n is the computed part of the prompt and cache_n the reused part.
"""
import argparse
import json
import math
import sys
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="Server URL ending in /v1")
parser.add_argument("--model", default="millie-2-flash-preview")
args = parser.parse_args()
base = args.base_url.rstrip("/")


def complete(messages, stream=True):
    body = json.dumps({"model": args.model, "messages": messages, "max_tokens": 48, "stream": stream,
                       "temperature": 0, "seed": 1}).encode()
    request = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=720) as response:
        if not stream:
            return json.load(response)
        final, content = None, []
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            for choice in event.get("choices", []):
                content.append(choice.get("delta", {}).get("content") or "")
            if "usage" in event:
                final = event
        final["content"] = "".join(content)
        return final


def check(name, event):
    usage, timings = event["usage"], event.get("timings")
    if timings is None:
        return [f"{name}: no timings block"]
    print(f"{name}: {json.dumps(timings)}")
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    failures = []
    expected = {"cache_n": cached, "prompt_n": usage["prompt_tokens"] - cached,
                "predicted_n": usage["completion_tokens"]}
    for field, value in expected.items():
        if timings.get(field) != value:
            failures.append(f"{name}: {field} is {timings.get(field)}, usage says {value}")
    for count, millis, rate in (("prompt_n", "prompt_ms", "prompt_per_second"),
                                ("predicted_n", "predicted_ms", "predicted_per_second")):
        if not timings.get(millis, 0) > 0:
            failures.append(f"{name}: {millis} is {timings.get(millis)}")
        elif not math.isclose(timings.get(rate, -1), timings[count] * 1000 / timings[millis], rel_tol=1e-6):
            failures.append(f"{name}: {rate} is {timings.get(rate)}, not {count} per {millis}")
    return failures


notes = "\n".join(f"Note {i}: shipment {i * 7 % 13} left depot {i % 5} at hour {i % 24}." for i in range(120))
chat = [{"role": "user", "content": notes + "\n\nWhich depot shipped the most? Answer in one sentence."}]
first = complete(chat)
failures = check("cold", first)
follow_up = complete(chat + [{"role": "assistant", "content": first["content"]},
                             {"role": "user", "content": "And the least?"}])
failures += check("follow-up", follow_up)
if not follow_up.get("timings", {}).get("cache_n"):
    failures.append("follow-up: reused no tokens, so prompt_n was not checked against a cache hit")
failures += check("non-streaming", complete(chat, stream=False))
if failures:
    sys.exit("\n".join(failures))
print("PASS")
