#!/usr/bin/env python3
"""Check that conversations without a conversation_id keep their own prefix, against a running millie-serve-flash.

Agent clients send no conversation_id. Two of them alternate here, A, B, A, with the same system
prompt and tools: A's follow-up must reuse A's first prompt, not only the shared system prefix.
"""
import argparse
import json
import sys
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="Server URL ending in /v1")
parser.add_argument("--model", default="millie-2-flash-preview")
args = parser.parse_args()
base = args.base_url.rstrip("/")
settings = {"model": args.model, "stream": True, "stream_options": {"include_usage": True},
            "max_tokens": 24, "temperature": 0, "seed": 1}
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
system = {"role": "system", "content": "You answer questions about the user's notes in one short sentence.\n" +
          "\n".join(f"Rule {i}: quote note numbers exactly as written." for i in range(40))}


def post(messages, **extra):
    body = json.dumps({**settings, "tools": tools, "messages": messages, **extra}).encode()
    request = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=720)


def complete(messages, **extra):
    content, usage = [], None
    with post(messages, **extra) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                content.append(choice.get("delta", {}).get("content") or "")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"role": "assistant", "content": "".join(content)}, usage["prompt_tokens"], cached


def opening(name, step):
    notes = "\n".join(f"Note {i}: crate {i * step % 17} reached {name} dock {i % 7} at hour {i % 24}." for i in range(150))
    return [system, {"role": "user", "content": notes + "\n\nWhich dock received the most crates?"}]


failures = []
a, b = opening("north", 5), opening("south", 3)
reply_a, prompt_a, _ = complete(a)
_, prompt_b, cached_b = complete(b)
print(f"A: {prompt_a} prompt tokens; B: {prompt_b} prompt tokens, {cached_b} reused")
follow_up = a + [reply_a, {"role": "user", "content": "And the least?"}]
_, prompt, cached = complete(follow_up)
print(f"A follow-up: {prompt} prompt tokens, {cached} reused")
# The saved prefix ends with A's last message, before the reply header that the server adds to the prompt.
if cached < prompt_a - 16:
    failures.append(f"A's follow-up reused {cached} tokens of A's first prompt ({prompt_a}): B replaced A's prefix")
# An explicit conversation_id still names the prefix: a new one has only the system prefix to reuse.
# Delete the one an earlier run left, so the check also passes against the same server again.
explicit = "check-conversation-cache-explicit"
urllib.request.urlopen(urllib.request.Request(f"{base}/conversations/{explicit}", method="DELETE"), timeout=60).close()
_, prompt, cached = complete(follow_up, conversation_id=explicit)
print(f"A follow-up with a new conversation_id: {prompt} prompt tokens, {cached} reused")
if cached >= prompt_a - 16:
    failures.append(f"a new conversation_id reused {cached} tokens of A's prefix")
try:
    post(a, conversation_id="").close()
    failures.append("an empty conversation_id was accepted")
except urllib.error.HTTPError as error:
    if error.code != 400:
        failures.append(f"an empty conversation_id returned HTTP {error.code}, expected 400")
if failures:
    sys.exit("\n".join(failures))
print("ok")
