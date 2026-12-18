#!/usr/bin/env python3
"""Write Millie's 2-bit per-layer embedding table (per_layer_token_embd) into a GGUF.

llama-quantize has no writer for this layout. Each 128-value row becomes 40 bytes:
32 bytes of 2-bit codes (value 4*byte+k in bits 2k) and four fp16 scales, one per
32 values; value = (code - 1.5) * scale (decoder: models/qwen4exp.cpp, q2 gather).

The official release's scales follow no rule we could find (35% of them equal the
least-squares fit below; the rest differ by about 0.13%). This writer searches 61
scales absmax/t, t in [1, 4], refits each by least squares, rounds to fp16 and keeps
the one with the smallest squared error. Codes are the nearest level for the stored
scale, as in the official table. On 20,000 sample rows of the Qwen4-35B-A3B table:
93.5% of bytes equal the official ones (codes 99.999%, scales 67%), and the values
are within 0.19% RMS of the official values. A narrower grid ([1.5, 3.5]) changes
more codes, because 1% of the groups need t below 1.5.

  ple_q2.py --in Q4.gguf --out OUT.gguf --bf16 BF16.gguf [--cache q2.bin] [--workers 8]
  ple_q2.py --in Q4.gguf --out OUT.gguf --copy-from OFFICIAL_Q4_DIR
  ple_q2.py --selftest
"""
import argparse, glob, hashlib, os, sys, tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'gguf-py'))
import gguf  # noqa: E402

NAME = 'per_layer_token_embd.weight'
CANDIDATES = np.linspace(1.0, 4.0, 61, dtype=np.float32)
ROW_BYTES = 40


def quantize_rows(x: np.ndarray) -> np.ndarray:
    """float32 [n, 128] -> uint8 [n, 40]."""
    n = x.shape[0]
    g = x.reshape(-1, 32).astype(np.float32)
    am = np.abs(g).max(1)
    am = np.where(am > 0, am, np.float32(1))
    best = np.full(len(g), np.inf, np.float32)
    scale = np.zeros(len(g), np.float16)
    for t in CANDIDATES:
        q = np.clip(np.floor(g * (t / am)[:, None] + 2), 0, 3) - np.float32(1.5)
        s = ((g * q).sum(1) / (q * q).sum(1)).astype(np.float16)
        sf = s.astype(np.float32)
        safe = np.where(sf != 0, sf, np.float32(1))
        q2 = np.clip(np.floor(g / safe[:, None] + 2), 0, 3) - np.float32(1.5)
        err = ((q2 * sf[:, None] - g) ** 2).sum(1)
        better = err < best
        best[better] = err[better]
        scale[better] = s[better]
    # Exact division for the final codes: in float32, values on a level boundary round
    # the other way often enough to change 0.03% of the codes.
    sf = scale.astype(np.float64)
    safe = np.where(sf != 0, sf, 1.0)
    codes = np.clip(np.floor(g.astype(np.float64) / safe[:, None] + 2), 0, 3).astype(np.uint8).reshape(n, 32, 4)
    packed = (codes << (np.arange(4, dtype=np.uint8) * 2)).sum(2, dtype=np.uint8)
    return np.concatenate([packed, scale.reshape(n, 4).view(np.uint8).reshape(n, 8)], 1)


def dequantize_rows(b: np.ndarray) -> np.ndarray:
    codes = (b[:, :32, None] >> (np.arange(4, dtype=np.uint8) * 2)) & 3
    scales = np.ascontiguousarray(b[:, 32:40]).view(np.float16).astype(np.float32)
    return (codes.reshape(len(b), 128).astype(np.float32) - 1.5) * np.repeat(scales, 32, 1)


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def _work(job):
    src, offset, rows, dst, start, stop = job
    x = np.memmap(src, dtype=np.uint16, mode='r', offset=offset, shape=(rows, 128))
    out = np.memmap(dst, dtype=np.uint8, mode='r+', shape=(rows, ROW_BYTES))
    out[start:stop] = quantize_rows(bf16_to_f32(x[start:stop]))
    out.flush()
    return stop - start


def build_table(bf16_path: str, cache: str, workers: int) -> np.memmap:
    t = next(t for t in gguf.GGUFReader(bf16_path).tensors if t.name == NAME)
    if t.tensor_type != gguf.GGMLQuantizationType.BF16 or int(t.shape[0]) != 128:
        raise SystemExit(f'{NAME} in {bf16_path} must be BF16 [128, *], got {t.tensor_type.name} {list(t.shape)}')
    rows = int(t.shape[1])
    np.memmap(cache, dtype=np.uint8, mode='w+', shape=(rows, ROW_BYTES)).flush()
    step = 1 << 18
    jobs = [(bf16_path, int(t.data_offset), rows, cache, a, min(a + step, rows)) for a in range(0, rows, step)]
    done = 0
    with Pool(workers) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += n
            if done % (step * 64) < step:
                print(f'  q2 rows {done}/{rows}', flush=True)
    return np.memmap(cache, dtype=np.uint8, mode='r', shape=(rows, ROW_BYTES))


def official_table(q4_dir: str) -> np.ndarray:
    for f in sorted(glob.glob(os.path.join(q4_dir, '*.gguf'))):
        for t in gguf.GGUFReader(f).tensors:
            if t.name == NAME:
                if t.tensor_type != gguf.GGMLQuantizationType.I8 or int(t.shape[0]) != ROW_BYTES:
                    raise SystemExit(f'{NAME} in {f} is not the q2 I8 [40, *] table')
                return t.data
    raise SystemExit(f'no {NAME} in {q4_dir}')


def replace_table(src: str, dst: str, table: np.ndarray) -> None:
    reader = gguf.GGUFReader(src)
    align = reader.fields.get(gguf.Keys.General.ALIGNMENT)
    if align is not None and int(align.contents()) != gguf.GGUF_DEFAULT_ALIGNMENT:
        raise SystemExit(f'{src} uses alignment {align.contents()}; only the default is supported')
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue
        kind = field.types[0]
        sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
    found = False
    for t in reader.tensors:
        if t.name == NAME:
            found = True
            rows = int(t.shape[1])
            if table.shape != (rows, ROW_BYTES):
                raise SystemExit(f'table {table.shape} does not match {NAME} rows {rows}')
            writer.add_tensor_info(NAME, (rows, ROW_BYTES), np.dtype(np.int8), rows * ROW_BYTES,
                                   raw_dtype=gguf.GGMLQuantizationType.I8)
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    if not found:
        raise SystemExit(f'no {NAME} in {src}')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in reader.tensors:
        data = table.view(np.int8) if t.name == NAME else t.data
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()


def selftest() -> int:
    failures = []
    check = lambda ok, what: ok or failures.append(what)
    rng = np.random.default_rng(7)
    x = (rng.standard_t(4, size=(512, 128)) * 0.03).astype(np.float32)
    x[0] = 0  # an all-zero row must not divide by zero
    b = quantize_rows(x)
    check(b.shape == (512, 40) and b.dtype == np.uint8, 'shape/dtype')
    # Millie's scalar decoder, written out independently of dequantize_rows.
    ref = np.zeros_like(x)
    for r in (1, 2, 511):
        for col in range(128):
            scale = np.frombuffer(b[r, 32 + 2 * (col // 32):34 + 2 * (col // 32)].tobytes(), np.float16)[0]
            ref[r, col] = (((b[r, col // 4] >> (2 * (col % 4))) & 3) - 1.5) * np.float32(scale)
        check(np.array_equal(ref[r], dequantize_rows(b[r:r + 1])[0]), f'decoder layout row {r}')
    check(np.all(dequantize_rows(b[:1]) == 0), 'zero row decodes to zero')
    g = x[1:].reshape(-1, 32)
    s = np.ascontiguousarray(b[1:, 32:]).view(np.float16).astype(np.float32).reshape(-1)
    codes = ((b[1:, :32, None] >> (np.arange(4, dtype=np.uint8) * 2)) & 3).reshape(-1, 32)
    check(np.array_equal(codes, np.clip(np.floor(g / s[:, None] + 2), 0, 3)), 'codes are the nearest level')
    err = ((dequantize_rows(b[1:]).reshape(-1, 32) - g) ** 2).sum(1)
    naive = (np.abs(g).max(1) / 1.5).astype(np.float16).astype(np.float32)
    naive_err = (((np.clip(np.floor(g / naive[:, None] + 2), 0, 3) - 1.5) * naive[:, None] - g) ** 2).sum(1)
    check(np.all(err <= naive_err * (1 + 1e-6)), 'never worse than absmax/1.5')
    digest = hashlib.sha256(b.tobytes()).hexdigest()
    check(digest == GOLDEN, f'golden bytes changed: {digest}')
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, 'in.gguf'), os.path.join(tmp, 'out.gguf')
        w = gguf.GGUFWriter(src, arch='qwen4exp')
        w.add_uint32('qwen4exp.block_count', 1)
        other = rng.integers(0, 255, size=(3, 18 * 4), dtype=np.uint8)
        w.add_tensor('blk.0.attn_q.weight', other, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
        w.add_tensor(NAME, x.astype(np.float16), raw_dtype=gguf.GGMLQuantizationType.F16)
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        replace_table(src, dst, b)
        out = {t.name: t for t in gguf.GGUFReader(dst).tensors}
        t = out[NAME]
        check(t.tensor_type == gguf.GGMLQuantizationType.I8 and list(map(int, t.shape)) == [40, 512], 'replaced type/shape')
        check(np.array_equal(np.asarray(t.data).view(np.uint8), b), 'replaced bytes')
        check(np.array_equal(np.asarray(out['blk.0.attn_q.weight'].data), other), 'other tensor copied')
        r = gguf.GGUFReader(dst)
        check(int(r.fields['qwen4exp.block_count'].contents()) == 1, 'metadata copied')
    print('ple_q2 selftest: ' + ('ok' if not failures else 'FAIL ' + '; '.join(failures)))
    return 1 if failures else 0


GOLDEN = 'fd0ae173d2ef2d3634a3f535ea7186f3f61bd9a1dc8d70036926633daf206363'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--in', dest='src')
    ap.add_argument('--out')
    src = ap.add_mutually_exclusive_group()
    src.add_argument('--bf16', help='BF16 GGUF whose table is quantized')
    src.add_argument('--copy-from', help='official Q4 folder whose q2 table is copied as is')
    ap.add_argument('--cache', help='where the computed table is kept (default: OUT.q2)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not (a.src and a.out and (a.bf16 or a.copy_from)):
        ap.error('--in, --out and one of --bf16/--copy-from are required')
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    table = build_table(a.bf16, a.cache or a.out + '.q2', a.workers) if a.bf16 else official_table(a.copy_from)
    replace_table(a.src, a.out, table)
    print(f'wrote {a.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
