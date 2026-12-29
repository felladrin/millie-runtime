#!/usr/bin/env python3
"""Check that a chat request gets its response headers while another reply runs, against a running millie-serve-flash.

Replies run one at a time, so a second request waits for the first. It must still get its headers
at once and keep-alives while it waits, or the client's timeout fires before its reply starts.

Exits 0 on PASS and 1 on FAIL. Exits 2 when the run cannot tell: the server has no vision projector
(start it with --mmproj), or the first reply ended too soon after the second request was sent.
"""
import argparse
import json
import sys
import threading
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="Server URL ending in /v1")
parser.add_argument("--model", default="millie-2-flash-preview")
parser.add_argument("--tokens", type=int, default=1536, help="Length of the reply that keeps the server busy")
parser.add_argument("--limit", type=float, default=5, help="Most seconds the waiting request may go without headers")
args = parser.parse_args()
base = args.base_url.rstrip("/")


def inconclusive(message):
    print(message, file=sys.stderr)
    sys.exit(2)


# Without a vision projector, the server never took the lock in the request handler, so the check
# would pass whether or not a waiting text request gets its headers.
with urllib.request.urlopen(base + "/models?client_version=1", timeout=60) as response:
    if "image" not in json.load(response)["models"][0]["input_modalities"]:
        inconclusive("The server has no vision projector; start it with --mmproj")


def post(content, max_tokens):
    body = json.dumps({"model": args.model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
                       "stream": True, "reasoning_effort": "off", "temperature": 0, "seed": 1}).encode()
    request = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=720)


busy = threading.Event()
first = {}


def long_reply():
    with post("Count from 1 to 5000, one number per line. Write only the numbers.", args.tokens) as response:
        for line in response:
            if line.startswith(b"data: ") and b'"content"' in line:
                busy.set()
    first["end"] = time.monotonic()
    busy.set()


worker = threading.Thread(target=long_reply)
worker.start()
if not busy.wait(720) or "end" in first:
    inconclusive("The first reply ended before it streamed; this check needs it running")

sent = time.monotonic()
keepalives, done = [], False
with post("Say hello.", 8) as response:
    headers = time.monotonic()
    for line in response:
        if line.startswith(b": keepalive"):
            keepalives.append(time.monotonic())
        elif line.strip() == b"data: [DONE]":
            done = True
worker.join()
end = first["end"]

print(f"second request: headers after {headers - sent:.1f} s, first reply ended {end - sent:.1f} s after it was sent")
# A server that holds back the headers until the first reply ends would also send them within --limit.
if end - sent <= args.limit:
    inconclusive("The first reply ended within --limit of the second request; raise --tokens")
waited = [moment for moment in keepalives if moment < end]
print(f"second request: {len(waited)} keep-alives while the first reply ran")
failures = []
if headers - sent > args.limit:
    failures.append(f"headers took {headers - sent:.1f} s")
# The server sends a keep-alive every 15 s until the reply starts.
if end - headers > 16 and not waited:
    failures.append(f"no keep-alive in the {end - headers:.1f} s the request waited")
if not done:
    failures.append("the second reply did not finish")
if failures:
    sys.exit("FAIL: " + "; ".join(failures))
print("PASS")
