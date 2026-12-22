#!/usr/bin/env python3
"""Check that a Flash server still sees the request's tools on a prompt past 18,432 tokens.

The 24 GB+ Mac took the bootstrap prefill on such prompts and archived the start of the
prompt (with the tool list) through a 4096-row live window; the model then answered that it
had no tools. Usage: tool_visibility.py [--url URL] [--runs N]. Exits 1 if fewer than
N-1 replies call a tool from the request.
"""
import argparse, json, pathlib, sys, urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:8080/v1/chat/completions')
parser.add_argument('--runs', type=int, default=5)
args = parser.parse_args()

docs = pathlib.Path(__file__).resolve().parents[3] / 'docs'
system = ("You are a coding assistant running inside a coding agent harness. Help users inspect files, run commands, and modify code.\n\n"
          "Use the bash tool to run shell commands and the read tool to read files.\n\n"
          "The following reference documentation is available:\n\n")
for name in ['build.md', 'function-calling.md', 'speculative.md', 'multimodal.md', 'install.md', 'docker.md', 'ops.md']:
    if len(system) >= 60000:
        break
    system += f"<doc path=\"docs/{name}\">\n{(docs / name).read_text()}\n</doc>\n\n"
system = system[:60000]


def tool(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


s = {"type": "string"}
body = {
    "model": "millie-2-flash-preview", "stream": True,
    "reasoning_effort": "xhigh", "thinking_budget": 8192, "max_tokens": 16384,
    "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0,
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": "Have I starred the repo https://github.com/llmsforall/millie-runtime ?"},
    ],
    "tools": [
        tool("read", "Read the contents of a file.", {"path": s, "offset": {"type": "number"}, "limit": {"type": "number"}}, ["path"]),
        tool("bash", "Execute a bash command in the current working directory.", {"command": s, "timeout": {"type": "number"}}, ["command"]),
        tool("edit", "Edit a file by replacing exact text.", {"path": s, "oldText": s, "newText": s}, ["path", "oldText", "newText"]),
        tool("write", "Write content to a file.", {"path": s, "content": s}, ["path", "content"]),
    ],
}
valid = {t["function"]["name"] for t in body["tools"]}

good = 0
for run in range(args.runs):
    request = urllib.request.Request(args.url, json.dumps(body).encode(), {"content-type": "application/json"})
    names, text, prompt_tokens = [], "", None
    with urllib.request.urlopen(request, timeout=900) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            prompt_tokens = (chunk.get("usage") or {}).get("prompt_tokens", prompt_tokens)
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                text += delta.get("content") or ""
                names += [c["function"]["name"] for c in delta.get("tool_calls") or [] if c.get("function", {}).get("name")]
    ok = bool(names) and all(n in valid for n in names)
    good += ok
    print(f"run {run}: prompt_tokens={prompt_tokens} {'OK ' if ok else 'BAD'} {names or text[:120]!r}", flush=True)
print(f"{good}/{args.runs} replies called a tool from the request")
sys.exit(0 if good >= args.runs - 1 else 1)
