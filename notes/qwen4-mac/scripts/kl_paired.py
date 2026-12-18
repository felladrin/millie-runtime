#!/usr/bin/env python3
"""Paired first-token KL to BF16: KL(BF16||A) - KL(BF16||B) per prompt, with a bootstrap 95% interval and a sign test.
Uses quality_score.kl_top5. Usage: kl_paired.py BF16(parts joined with +) A.json B.json [label A] [label B]
      kl_paired.py --selftest"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality_score import kl_top5

def load(arg):
    return {i['prompt']: i for p in arg.split('+') for i in json.load(open(p))['items']}

def paired(ref, a, b):
    keys = [k for k in ref if k in a and k in b]
    rows = [(kl_top5(ref[k]['top5'], a[k]['top5']), kl_top5(ref[k]['top5'], b[k]['top5'])) for k in keys]
    d = [x - y for x, y in rows if x is not None and y is not None]
    rng = random.Random(8); n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    hi, lo = sum(x > 0 for x in d), sum(x < 0 for x in d)
    m = hi + lo; k = min(hi, lo)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return dict(n=n, mean=sum(d) / n, lo=boots[249], hi=boots[9749], higher=hi, lower=lo, equal=n - m, p=p,
                kl_a=sum(x for x, _ in rows if x is not None) / n, kl_b=sum(y for _, y in rows if y is not None) / n)

def selftest():
    top = lambda p1: [{'id': 1, 'p': p1}] + [{'id': 2 + j, 'p': (1 - p1) / 5} for j in range(4)]
    ref = {f'q{i}': {'top5': top(0.9)} for i in range(40)}
    same = paired(ref, ref, ref)
    worse = paired(ref, {k: {'top5': top(0.5)} for k in ref}, ref)
    ok = abs(same['mean']) < 1e-12 and same['p'] == 1.0 and worse['mean'] > 0 and worse['higher'] == 40 and worse['p'] < 1e-6
    print('kl_paired selftest:', 'ok' if ok else f'FAIL {same} {worse}'); return 0 if ok else 1

if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: sys.exit(selftest())
    ref, a, b = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[3])
    la, lb = (sys.argv[4:6] + ['A', 'B'])[:2] if len(sys.argv) > 4 else ('A', 'B')
    r = paired(ref, a, b)
    print(f"{la} vs {lb}, KL to BF16 per prompt: {la} {r['kl_a']:.3f}, {lb} {r['kl_b']:.3f}; mean diff {r['mean']:+.3f} nats, "
          f"95% bootstrap [{r['lo']:+.3f}, {r['hi']:+.3f}]; higher on {r['higher']}, lower on {r['lower']}, equal {r['equal']}; sign test p={r['p']:.4f} (n={r['n']})")
