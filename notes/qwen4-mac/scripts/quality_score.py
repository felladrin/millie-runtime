#!/usr/bin/env python3
"""Score quality.py runs. Usage: quality_score.py REF.json OTHER.json [MORE.json ...]; join the parts of one run with "+"
Prints per-run accuracy on the checkable questions, then for each OTHER against REF (the first file):
paired accuracy difference with an exact McNemar p-value and a bootstrap 95% interval, exact-output
agreement, first-token top-1 agreement and a first-token KL(REF || OTHER) estimate from the top-5 lists.
Only prompts present in both runs are compared."""
import json, math, random, re, sys

NUMERIC = {"add", "sub", "mul2", "mul3", "div", "mod", "count", "story"}


def answer(item):
    lines = [l for l in item["content"].strip().splitlines() if l.strip()]
    line = lines[0] if lines else ""
    s = re.sub(r"[*`$\\]", "", line).strip().rstrip(".").lower()
    s = re.sub(r"\s+", "", s)
    if item["cat"] in NUMERIC:
        s = s.replace(",", "")
    return s


def correct(item):
    exp = re.sub(r"\s+", "", item["expected"].lower())
    return answer(item) == exp


def lenient(item):
    """Secondary score: the last number on the first line (numeric questions), or the expected text
    anywhere on the first line, so "21 - 4 + 28 = 45" counts as 45."""
    lines = [l for l in item["content"].strip().splitlines() if l.strip()]
    line = (lines[0] if lines else "").lower()
    exp = item["expected"].lower()
    if item["cat"] in NUMERIC:
        nums = re.findall(r"-?\d+", line.replace(",", ""))
        return bool(nums) and nums[-1] == exp
    return re.sub(r"\s+", "", exp) in re.sub(r"[\s*`]", "", line)


def kl_top5(ref, oth):
    """KL(ref || oth) over the union of both top-5 lists plus one bin for the rest.
    A token missing from a list gets half of that list's smallest listed probability (bounded by its
    unlisted mass): an estimate, not the full-vocabulary KL."""
    if len(ref) < 5 or len(oth) < 5:
        return None
    def dist(rows, ids):
        listed = {r["id"]: r["p"] for r in rows}
        tail = max(0.0, 1 - sum(listed.values()))
        est = min(min(listed.values()), tail) / 2
        d = {i: listed.get(i, est) for i in ids}
        d["rest"] = max(1e-6, 1 - sum(d.values()))
        return d
    ids = {r["id"] for r in ref} | {r["id"] for r in oth}
    p, q = dist(ref, ids), dist(oth, ids)
    return sum(p[k] * math.log(p[k] / max(q[k], 1e-6)) for k in p if p[k] > 0)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    def load(arg):  # "a.json+b.json" merges the parts of one run
        parts = [json.load(open(x)) for x in arg.split("+")]
        run = dict(parts[0]); run["items"] = [i for p in parts for i in p["items"]]
        run["stopped"] = [p.get("stopped") for p in parts if p.get("stopped")] or None
        return run
    runs = [(path, load(path)) for path in sys.argv[1:]]
    for path, run in runs:
        chk = [i for i in run["items"] if i["expected"] is not None]
        ok = sum(correct(i) for i in chk)
        cats = {}
        for i in chk:
            cats.setdefault(i["cat"], []).append(correct(i))
        print(f"{path}: model {run.get('model_id')} bias {run.get('expert_bias')} stopped={run.get('stopped')}")
        lok = sum(lenient(i) for i in chk)
        print(f"  lenient {lok}/{len(chk)} = {100 * lok / max(1, len(chk)):.1f}%")
        print(f"  checkable {ok}/{len(chk)} = {100 * ok / max(1, len(chk)):.1f}%   " +
              " ".join(f"{c} {sum(v)}/{len(v)}" for c, v in cats.items()))
    ref_path, ref = runs[0]
    rmap = {i["prompt"]: i for i in ref["items"]}
    rng = random.Random(8)
    for path, run in runs[1:]:
        both = [(rmap[i["prompt"]], i) for i in run["items"] if i["prompt"] in rmap]
        chk = [(a, b) for a, b in both if a["expected"] is not None]
        ra = [correct(a) for a, _ in chk]; oa = [correct(b) for _, b in chk]
        b_ = sum(1 for x, y in zip(ra, oa) if not x and y)   # other right, ref wrong
        c_ = sum(1 for x, y in zip(ra, oa) if x and not y)   # ref right, other wrong
        n = len(chk)
        diff = (sum(oa) - sum(ra)) / max(1, n)
        boots = []
        for _ in range(10000):
            idx = [rng.randrange(n) for _ in range(n)]
            boots.append(sum(oa[k] - ra[k] for k in idx) / n)
        boots.sort()
        same = sum(1 for a, b in both if a["content"] == b["content"])
        top1 = [(a["top5"][0]["id"] == b["top5"][0]["id"]) for a, b in both if a["top5"] and b["top5"]]
        kls = [k for k in (kl_top5(a["top5"], b["top5"]) for a, b in both) if k is not None]
        kls_sorted = sorted(kls)
        print(f"\n{path} vs {ref_path} ({len(both)} shared prompts, {n} checkable)")
        print(f"  accuracy {100 * sum(oa) / max(1, n):.1f}% vs ref {100 * sum(ra) / max(1, n):.1f}%: "
              f"difference {100 * diff:+.1f} points, 95% bootstrap [{100 * boots[250]:+.1f}, {100 * boots[9749]:+.1f}], "
              f"discordant: other-only {b_}, ref-only {c_}, exact McNemar p={mcnemar(b_, c_):.3f}")
        la = [lenient(a) for a, _ in chk]; lo = [lenient(b) for _, b in chk]
        lb = sum(1 for x, y in zip(la, lo) if not x and y); lc = sum(1 for x, y in zip(la, lo) if x and not y)
        print(f"  lenient accuracy {100 * sum(lo) / max(1, n):.1f}% vs ref {100 * sum(la) / max(1, n):.1f}%: "
              f"difference {100 * (sum(lo) - sum(la)) / max(1, n):+.1f} points, other-only {lb}, ref-only {lc}, McNemar p={mcnemar(lb, lc):.3f}")
        print(f"  identical output {same}/{len(both)}; first-token top-1 agreement {sum(top1)}/{len(top1)}")
        if kls:
            print(f"  first-token KL(ref||other) top-5 estimate: mean {sum(kls) / len(kls):.4f} nats, "
                  f"median {kls_sorted[len(kls) // 2]:.4f}, max {kls_sorted[-1]:.4f} ({len(kls)} prompts)")


if __name__ == "__main__":
    main()
