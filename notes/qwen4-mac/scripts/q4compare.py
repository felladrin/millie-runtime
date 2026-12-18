"""Compare every tensor of one GGUF with the Q4 release: type, shape, identical bytes, block match. Usage: q4compare.py OURS.gguf RELEASE_DIR"""
import sys, glob, collections
import os
from pathlib import Path
import numpy as np
sys.path.insert(0, os.environ.get('GGUF_PY', str(Path(__file__).resolve().parents[3] / 'gguf-py'))); import gguf
ours = {t.name: t for t in gguf.GGUFReader(sys.argv[1]).tensors}
rel = {}
for f in sorted(glob.glob(str(Path(sys.argv[2]) / '*.gguf'))):
    for t in gguf.GGUFReader(f).tensors: rel[t.name] = t
assert set(ours) == set(rel), (sorted(set(ours) ^ set(rel)))[:10]
def dims(t):  # llama-quantize writes 4 dims ([8192, 1, 1, 1]); the release writes the minimal form
    d = list(map(int, t.shape))
    while len(d) > 1 and d[-1] == 1: d.pop()
    return d
stat = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # tensors, identical tensors, type/shape mismatches, identical blocks, blocks
for n in sorted(rel):
    a, b = ours[n], rel[n]
    k = b.tensor_type.name; s = stat[k]; s[0] += 1
    if a.tensor_type != b.tensor_type or dims(a) != dims(b):
        s[2] += 1; print('MISMATCH', n, a.tensor_type.name, list(a.shape), b.tensor_type.name, list(b.shape)); continue
    blk = {'Q4_0': 18, 'Q8_0': 34, 'I8': 40}.get(k, 4 if k == 'F32' else 1)
    x = np.asarray(a.data).reshape(-1).view(np.uint8); y = np.asarray(b.data).reshape(-1).view(np.uint8)
    step = 1 << 28; same = 0; ident = True
    for i in range(0, x.size, step * blk):
        eq = (x[i:i + step * blk].reshape(-1, blk) == y[i:i + step * blk].reshape(-1, blk)).all(1)
        same += int(eq.sum()); ident &= bool(eq.all())
    s[1] += ident; s[3] += same; s[4] += x.size // blk
for k, (n, i, m, sb, nb) in sorted(stat.items()):
    print(f'{k:5} tensors {n:4} identical {i:4} differing {n - i - m:4} type/shape mismatch {m}  blocks identical {(sb / nb if nb else 0):.4%} of {nb}')
