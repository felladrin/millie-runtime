#!/usr/bin/env python3
"""Check that a follow-up to a reasoning reply reuses that reply, against a running millie-serve-flash.

The client sends the reasoning back as reasoning_content, as agent clients do. Only the new
message and its chat-template framing should be computed again.
"""
import argparse
import json
import sys
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="Server URL ending in /v1")
parser.add_argument("--model", default="millie-2-flash-preview")
parser.add_argument("--limit", type=int, default=32, help="Most tokens a follow-up may compute again")
args = parser.parse_args()
base = args.base_url.rstrip("/")
settings = {"model": args.model, "reasoning_effort": "high", "thinking_budget": 512, "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0.6, "seed": 921}
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def complete(messages, **extra):
    body = json.dumps({**settings, "messages": messages, "max_tokens": 768, **extra}).encode()
    request = urllib.request.Request(base + "/chat/completions", body, {"Content-Type": "application/json"})
    content, reasoning, calls, usage = [], [], {}, None
    with urllib.request.urlopen(request, timeout=720) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
                for call in delta.get("tool_calls") or []:
                    slot = calls.setdefault(call["index"], {"id": call.get("id"), "type": "function",
                                                            "function": {"name": "", "arguments": ""}})
                    slot["function"]["name"] += call.get("function", {}).get("name") or ""
                    slot["function"]["arguments"] += call.get("function", {}).get("arguments") or ""
    reply = {"role": "assistant", "content": "".join(content) or None, "reasoning_content": "".join(reasoning)}
    if calls:
        reply["tool_calls"] = [calls[index] for index in sorted(calls)]
    computed = usage["prompt_tokens"] - ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return reply, computed


failures = []
notes = "\n".join(f"Note {i}: shipment {i * 7 % 13} left depot {i % 5} at hour {i % 24}." for i in range(120))
chat = [{"role": "user", "content": notes + "\n\nWhich depot shipped the most? Answer in one sentence."}]
reply, _ = complete(chat)
if not reply["reasoning_content"]:
    sys.exit("The first reply did not reason; this check needs a thinking model")
_, computed = complete(chat + [reply, {"role": "user", "content": "And the least?"}])
print(f"chat follow-up computed {computed} tokens")
if computed > args.limit:
    failures.append(f"chat follow-up computed {computed} tokens")

agent = [{"role": "system", "content": "You are a coding agent. Use the tools to answer."},
         {"role": "user", "content": "What does notes/plan.md say? Read it first."}]
reply, _ = complete(agent, tools=tools)
if not reply.get("tool_calls"):
    sys.exit("The first reply made no tool call")
result = {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": "Plan: ship the cache fix."}
_, computed = complete(agent + [reply, result], tools=tools)
print(f"tool follow-up computed {computed} tokens")
if computed > args.limit:
    failures.append(f"tool follow-up computed {computed} tokens")

if failures:
    sys.exit("FAIL: " + "; ".join(failures))
print("PASS")
