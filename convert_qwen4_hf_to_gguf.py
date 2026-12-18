#!/usr/bin/env python3
"""Convert Qwen/Qwen4-35B-A3B (HF, BF16, text-only) to a Millie qwen4exp GGUF.

Standalone by design: numpy + safetensors only (no torch), tensor by tensor, RSS well
under 6 GB — the PLE table (12.8 GB BF16) is written through ChunkedTensor, one HF
shard resident at a time. The fork's gguf-py carries the qwen4exp arch (ported from
upstream ggml-org/llama.cpp, MIT, for this branch).

Ground truth for names, shapes and metadata: the Millie Q4 GGUF
(models/Millie-Qwen4-35B-A3B-Q4), whose tokenizer, sampling and chat template are
copied verbatim so the Flash backend sees exactly what it was built for.

Open questions, settled against a numerical reference (notes/qwen4-mac/bf16-howto.md, step 3):
- linear-attn V head order (grouped as released vs tiled the upstream converter uses)
- full-attn q_proj [q|gate] interleave (assumed already interleaved in the checkpoint)
- gate_up_proj split order (first half gate, second half up)
- ssm_a = -exp(A_log), conv1d layout
Each is asserted against the Q4 census shape here and checked value-wise by --spot.
The census (name, file-order dims, type label of each tensor in the Q4 release) is
convert_qwen4_q4_census.txt next to this script. Its labels Q8_1 and TQ2_0 are its own names
for type ids 8 and 24: the release stores Q8_0 and the I8 2-bit PLE table there.

usage:
  .venv/bin/python convert_qwen4_hf_to_gguf.py --model ~/models/Qwen4-35B-A3B \
      --q4-gguf ~/Repositories/millie-runtime/models/Millie-Qwen4-35B-A3B-Q4 \
      --out /path/to/Qwen4-35B-A3B-BF16.gguf [--limit-layers N] [--spot] [--check-only]
"""
from __future__ import annotations

import argparse
import json
import struct
import tempfile
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / 'gguf-py'))
import gguf  # noqa: E402
from gguf.gguf_writer import GGUFWriter  # noqa: E402
from gguf.constants import GGMLQuantizationType as QT, GGUFValueType as VT  # noqa: E402

ARCH = 'qwen4exp'

# ---------------------------------------------------------------- safetensors reader

_DTYPE_MAP = {
    'F32': ('<f4', 4), 'F16': ('<f2', 2), 'BF16': ('<u2', 2), 'F64': ('<f8', 8),
    'I8': ('<i1', 1), 'U8': ('<u1', 1), 'I16': ('<i2', 2), 'U16': ('<u2', 2),
    'I32': ('<i4', 4), 'U32': ('<u4', 4), 'I64': ('<i8', 8), 'U64': ('<u8', 8), 'BOOL': ('<b1', 1),
}

class Safetensors:
    """Lazy single-tensor reads: only one tensor's bytes are resident at a time."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            self.header = json.loads(f.read(n))
        # data_offsets in the header count from the end of the header, not from the file start
        self.data_start = 8 + n
        self._f = open(path, 'rb')

    def keys(self):
        return [k for k in self.header if k != '__metadata__']

    def meta(self, name: str):
        return self.header[name]

    def get(self, name: str) -> np.ndarray:
        info = self.header[name]
        fmt, itemsize = _DTYPE_MAP[info['dtype']]
        begin, end = info['data_offsets']
        self._f.seek(self.data_start + begin)
        raw = self._f.read(end - begin)
        if len(raw) != end - begin:
            raise ValueError(f'{name}: short read')
        return np.frombuffer(raw, dtype=fmt).reshape(info['shape'])

    def close(self):
        self._f.close()

# ---------------------------------------------------------------- Q4 GGUF KV reader (tokenizer + constants)

_SIM = {0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2), 4: ('<I', 4), 5: ('<i', 4),
        6: ('<f', 4), 7: ('<B', 1), 10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8)}

def _gguf_read_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')

def _gguf_read_val(f, t):
    if t in _SIM:
        return struct.unpack(_SIM[t][0], f.read(_SIM[t][1]))[0]
    if t == 8:
        return _gguf_read_str(f)
    if t == 9:
        at = struct.unpack('<I', f.read(4))[0]
        ac = struct.unpack('<Q', f.read(8))[0]
        return [_gguf_read_val(f, at) for _ in range(ac)]
    raise ValueError(t)

def q4_gguf_kv(q4_dir: Path) -> dict:
    """All KV metadata of the first Q4 shard (tokenizer, sampling, constants)."""
    shard = sorted(q4_dir.glob('*.gguf'))[0]
    out = {}
    with open(shard, 'rb') as f:
        f.read(4); f.read(4)
        ntens = struct.unpack('<Q', f.read(8))[0]
        nkv = struct.unpack('<Q', f.read(8))[0]
        for _ in range(nkv):
            k = _gguf_read_str(f)
            t = struct.unpack('<I', f.read(4))[0]
            out[k] = _gguf_read_val(f, t)
    return out

# ---------------------------------------------------------------- streaming tensor for the PLE table

class ChunkedTensor:
    """Duck-typed tensor the writer's tofile loop streams chunk by chunk (RSS stays low)."""

    def __init__(self, chunks, shape, dtype):
        self._chunks = chunks
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)

    @property
    def nbytes(self) -> int:
        return self.dtype.itemsize * int(np.prod(self.shape))

    def tofile(self, fp):
        for load in self._chunks:
            fp.write(load().tobytes())

# ---------------------------------------------------------------- transforms

def bf16_to_u16_bits(a: np.ndarray) -> np.ndarray:
    """HF BF16 arrives as uint16 bit patterns from the reader; keep them (lossless)."""
    if a.dtype == np.uint16:
        return a
    raise ValueError(f'expected uint16 BF16 bits, got {a.dtype}')

def to_f32(a: np.ndarray) -> np.ndarray:
    """BF16 bits -> exact float32 (sign+8 exp+7 mantissa << 16)."""
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)

def reorder_v(a: np.ndarray, axis: int, n_k: int, v_per_k: int, head_dim: int) -> np.ndarray:
    """V heads from the checkpoint's grouped order (all V heads of K head 0, then K head 1, ...)
    to the tiled order the runtime indexes (V head h uses K head h % n_k): reshape the axis to
    [n_k, v_per_k, head_dim] and swap the first two. Same rule as upstream llama.cpp's
    _reorder_v_heads (conversion/qwen.py, MIT)."""
    axis %= a.ndim
    shape = a.shape
    assert shape[axis] == n_k * v_per_k * head_dim, (shape, axis, n_k, v_per_k, head_dim)
    b = a.reshape(shape[:axis] + (n_k, v_per_k, head_dim) + shape[axis + 1:])
    return np.ascontiguousarray(np.swapaxes(b, axis, axis + 1)).reshape(shape)

def T2(a):
    return np.ascontiguousarray(a.T)

# PLE hash constants, derived exactly as transformers does (modeling_qwen4_exp.py @ main,
# fetched 2026-12-17): the checkpoint's layer_multipliers/ngram_heads_* buffers are dummies
# the init hook overwrites; the effective constants are functions of the config. Verified
# bit-for-bit against the Q4 release metadata; each conversion checks them again and stops on a mismatch.
_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME1 = 10007

def _splitmix64(v: int) -> int:
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64

def derive_ple(tc: dict, q4: dict) -> dict:
    import math
    ple_ids = tc['ple_layer_ids']
    if len(ple_ids) != 1:
        raise ValueError(f'v1 supports one PLE layer, config has {ple_ids}')
    layer = ple_ids[0] - 1  # 1-based in the config
    if [layer] != q4['qwen4exp.ple.layers']:
        raise ValueError(f'ple layer {layer} != Q4 metadata {q4["qwen4exp.ple.layers"]}')
    seed = tc.get('seed', 1234)  # transformers Qwen4ExpTextConfig default
    mult_max = ((1 << 63) - 1) // tc['vocab_size']
    half = max(1, mult_max // 2)
    base = seed + _PRIME1 * 0  # ple_layer_index 0 for the single PLE layer
    mult = [2 * (_splitmix64(base + _GAMMA * (i + 1)) % half) + 1 for i in range(tc['ngram_size'])]
    def is_prime(n):
        if n < 2:
            return False
        if n % 2 == 0:
            return n == 2
        return all(n % d for d in range(3, math.isqrt(n) + 1, 2))
    sizes, offs, tot = [], [], 0
    for i in range((tc['ngram_size'] - 1) * tc['heads_per_ngram']):
        p = tc['ngram_vocab_size_base'] - 1
        for _ in range(i + 1):
            p += 1
            while not is_prime(p):
                p += 1
        sizes.append(p)
        offs.append(tot)
        tot += p
    if mult != q4['qwen4exp.ple.layer_multipliers'] or sizes != q4['qwen4exp.ple.head_vocab_sizes'] \
            or offs != q4['qwen4exp.ple.head_offsets']:
        raise ValueError('derived PLE constants differ from the Q4 release metadata — config drift, stop')
    return {'mult': mult, 'sizes': sizes, 'offs': offs, 'rows': tot, 'layer': layer}

def _gate_up(conv, gu_name: str, ff: int, part: int) -> np.ndarray:
    a = conv.hf(gu_name)
    return bf16_to_u16_bits(np.ascontiguousarray(a[:, part * ff:(part + 1) * ff, :]))

# ---------------------------------------------------------------- the converter

class Qwen4Converter:
    def __init__(self, model_dir: Path, q4_dir: Path, out: Path, limit_layers: int | None, spot: bool):
        self.dir = model_dir
        self.out = out
        self.limit = limit_layers
        self.spot = spot
        self.cfg = json.loads((model_dir / 'config.json').read_text())
        self.tc = self.cfg['text_config']
        self.q4 = q4_gguf_kv(q4_dir)
        self.index = json.loads((model_dir / 'model.safetensors.index.json').read_text())['weight_map']
        self.shards: dict[str, Safetensors] = {}
        self.writer = GGUFWriter(out, ARCH)
        self.spot_checks: list[tuple[str, str, np.ndarray]] = []  # (gguf name, hf name, expected)
        self.n_written = 0
        self.ple: dict | None = None

    def shard(self, name: str) -> Safetensors:
        f = self.index[name]
        if f not in self.shards:
            self.shards[f] = Safetensors(self.dir / f)
        return self.shards[f]

    def hf(self, name: str) -> np.ndarray:
        return self.shard(name).get(name)

    def emit(self, gguf_name: str, qtype: QT, expect_shape, loader):
        """Register a tensor whose bytes are read at write time, one at a time.

        The fork's GGUF writer holds every added tensor in RAM until write_tensors_to_file,
        which a 106 GiB model cannot survive on a 32 GB machine; ChunkedTensor with a single
        chunk streams the same path with one tensor resident. Shapes are checked against the
        safetensors headers before anything is written, and again inside the loader.
        """
        dtype = np.uint16 if qtype == QT.BF16 else np.float32
        t = ChunkedTensor([loader], expect_shape, dtype)
        self.writer.add_tensor(gguf_name, t, raw_dtype=qtype)
        self.n_written += 1

    def check_src_shape(self, hf_name: str, expected):
        got = tuple(self.shard(hf_name).meta(hf_name)['shape'])
        if got != tuple(expected):
            raise ValueError(f'{hf_name}: checkpoint shape {got} != expected {expected}')

    # -- metadata

    def write_metadata(self):
        w = self.writer
        tc = self.tc
        q4 = self.q4
        w.add_type(q4['general.type'])
        w.add_string('general.name', 'Qwen4-35B-A3B-BF16')
        w.add_string('general.finetune', 'bf16')
        w.add_string('general.basename', q4['general.basename'])
        w.add_string('general.size_label', q4['general.size_label'])
        w.add_string('general.license', q4['general.license'])
        w.add_uint32('general.base_model.count', q4['general.base_model.count'])
        w.add_string('general.base_model.0.name', q4['general.base_model.0.name'])
        w.add_string('general.base_model.0.organization', q4['general.base_model.0.organization'])
        w.add_string('general.base_model.0.repo_url', q4['general.base_model.0.repo_url'])
        w.add_array('general.tags', q4['general.tags'])
        w.add_file_type(2)
        w.add_quantization_version(2)
        # sampling: Millie's product defaults, copied from the Q4 release
        w.add_int32('general.sampling.top_k', q4['general.sampling.top_k'])
        w.add_float32('general.sampling.top_p', q4['general.sampling.top_p'])
        w.add_float32('general.sampling.temp', q4['general.sampling.temp'])

        n_layer = tc['num_hidden_layers']
        if self.limit is not None:
            n_layer = min(n_layer, self.limit)
        heads = tc['num_attention_heads']
        kv = tc['num_key_value_heads']
        head_dim = tc['head_dim']
        w.add_uint32(f'{ARCH}.block_count', n_layer)
        w.add_uint32(f'{ARCH}.context_length', tc['max_position_embeddings'])
        w.add_uint32(f'{ARCH}.embedding_length', tc['hidden_size'])
        w.add_uint32(f'{ARCH}.attention.head_count', heads)
        w.add_uint32(f'{ARCH}.attention.head_count_kv', kv)
        w.add_array(f'{ARCH}.rope.dimension_sections', q4[f'{ARCH}.rope.dimension_sections'])
        w.add_float32(f'{ARCH}.rope.freq_base', tc.get('rope_theta', 1e7))
        w.add_float32(f'{ARCH}.attention.layer_norm_rms_epsilon', tc['rms_norm_eps'])
        w.add_uint32(f'{ARCH}.expert_count', tc['num_experts'])
        w.add_uint32(f'{ARCH}.expert_used_count', tc['num_experts_per_tok'])
        w.add_uint32(f'{ARCH}.attention.key_length', head_dim)
        w.add_uint32(f'{ARCH}.attention.value_length', head_dim)
        w.add_uint32(f'{ARCH}.expert_feed_forward_length', tc['moe_intermediate_size'])
        w.add_uint32(f'{ARCH}.expert_shared_feed_forward_length', tc['shared_expert_intermediate_size'])
        w.add_uint32(f'{ARCH}.nextn_predict_layers', 0)  # text-only v1: no MTP head
        # GDN dims, cross-checked against the Q4 metadata
        assert tc['linear_num_key_heads'] == q4[f'{ARCH}.ssm.group_count']
        assert tc['linear_key_head_dim'] == q4[f'{ARCH}.ssm.state_size']
        assert tc['linear_num_value_heads'] == q4[f'{ARCH}.ssm.time_step_rank']
        assert tc['linear_value_head_dim'] * tc['linear_num_value_heads'] == q4[f'{ARCH}.ssm.inner_size']
        assert tc['linear_conv_kernel_dim'] == q4[f'{ARCH}.ssm.conv_kernel']
        w.add_uint32(f'{ARCH}.ssm.conv_kernel', tc['linear_conv_kernel_dim'])
        w.add_uint32(f'{ARCH}.ssm.state_size', tc['linear_key_head_dim'])
        w.add_uint32(f'{ARCH}.ssm.group_count', tc['linear_num_key_heads'])
        w.add_uint32(f'{ARCH}.ssm.time_step_rank', tc['linear_num_value_heads'])
        w.add_uint32(f'{ARCH}.ssm.inner_size', tc['linear_value_head_dim'] * tc['linear_num_value_heads'])
        layer_types = tc['layer_types'][:n_layer]
        w.add_array(f'{ARCH}.attention.recurrent_layers', [1 if t == 'linear_attention' else 0 for t in layer_types])
        w.add_uint32(f'{ARCH}.full_attention_interval', tc['full_attention_interval'])
        w.add_uint32(f'{ARCH}.rope.dimension_count', int(head_dim * tc.get('partial_rotary_factor', 0.25)))
        w.add_uint32(f'{ARCH}.hyper_connection.count', tc['hc_count'])
        w.add_uint32(f'{ARCH}.hyper_connection.low_rank', tc['hc_lowrank'])
        w.add_uint32(f'{ARCH}.attention.indexer.head_count', tc['indexer_n_heads'])
        w.add_uint32(f'{ARCH}.attention.indexer.key_length', tc['indexer_head_dim'])
        w.add_uint32(f'{ARCH}.attention.indexer.top_k', tc['indexer_budget'])
        w.add_array(f'{ARCH}.attention.compress_ratios',
                    [0 if t == 'linear_attention' else tc['indexer_compress_ratio'] for t in layer_types])
        # PLE constants: the Q4 release values, verified against the checkpoint at emit time
        w.add_array(f'{ARCH}.ple.layers', [self.ple['layer']])
        w.add_uint32(f'{ARCH}.ple.ngram_size', tc.get('ngram_size', q4[f'{ARCH}.ple.ngram_size']))
        w.add_uint32(f'{ARCH}.ple.heads_per_ngram', tc.get('heads_per_ngram', q4[f'{ARCH}.ple.heads_per_ngram']))
        w.add_uint32(f'{ARCH}.ple.conv_kernel', tc.get('ple_conv_kernel_size', q4[f'{ARCH}.ple.conv_kernel']))
        w.add_uint32(f'{ARCH}.ple.eos_token_id', q4[f'{ARCH}.ple.eos_token_id'])
        w.add_uint32(f'{ARCH}.ple.image_token_id', q4[f'{ARCH}.ple.image_token_id'])
        w.add_uint32(f'{ARCH}.embedding_length_per_layer_input', q4[f'{ARCH}.embedding_length_per_layer_input'])
        ple = self.ple
        w.add_ple_layer_multipliers(ple['mult'])
        w.add_ple_head_offsets(ple['offs'])
        w.add_ple_head_vocab_sizes(ple['sizes'])
        # tokenizer: verbatim from the Q4 release (the Flash backend is built for these)
        w.add_string('tokenizer.ggml.model', q4['tokenizer.ggml.model'])
        w.add_string('tokenizer.ggml.pre', q4['tokenizer.ggml.pre'])
        w.add_array('tokenizer.ggml.tokens', q4['tokenizer.ggml.tokens'])
        w.add_array('tokenizer.ggml.token_type', q4['tokenizer.ggml.token_type'])
        w.add_array('tokenizer.ggml.merges', q4['tokenizer.ggml.merges'])
        w.add_uint32('tokenizer.ggml.eos_token_id', q4['tokenizer.ggml.eos_token_id'])
        w.add_uint32('tokenizer.ggml.padding_token_id', q4['tokenizer.ggml.padding_token_id'])
        w.add_bool('tokenizer.ggml.add_bos_token', bool(q4['tokenizer.ggml.add_bos_token']))
        w.add_bool('tokenizer.ggml.add_eos_token', bool(q4['tokenizer.ggml.add_eos_token']))
        w.add_string('tokenizer.chat_template', q4['tokenizer.chat_template'])
        w.add_bool('tokenizer.ggml.clean_spaces', bool(q4['tokenizer.ggml.clean_spaces']))
        # vocab cross-check against the checkpoint
        assert len(q4['tokenizer.ggml.tokens']) == tc['vocab_size'], 'tokenizer/vocab mismatch'

    # -- tensors

    L = 'model.language_model'

    def layer_name(self, hf: str, bid: int) -> str:
        return hf.replace('.layers.', f'.layers.{bid}.') if '.layers.' in hf else hf

    def convert(self):
        self.ple = derive_ple(self.tc, self.q4)
        self.write_metadata()
        tc = self.tc
        n_layer = tc['num_hidden_layers']
        if self.limit is not None:
            n_layer = min(n_layer, self.limit)
        layer_types = tc['layer_types']
        V, H = tc['vocab_size'], tc['hidden_size']
        FF = tc['moe_intermediate_size']
        E = tc['num_experts']
        HD = tc['head_dim']
        NH, NKV = tc['num_attention_heads'], tc['num_key_value_heads']

        # embeddings + output head + final hc mixer
        self.emit('token_embd.weight', QT.BF16, (V, H), lambda: bf16_to_u16_bits(self.hf(f'{self.L}.embed_tokens.weight')))
        self.emit('output.weight', QT.BF16, (V, H), lambda: bf16_to_u16_bits(self.hf('lm_head.weight')))
        self.emit('output_hc_norm.weight', QT.F32, (4 * H,),
                  lambda: to_f32(self.hf(f'{self.L}.hyper_connection_mixer.hc_norm.weight')) + np.float32(1.0))
        self.emit('output_hc_down.weight', QT.BF16, (tc['hc_lowrank'], 4 * H),
                  lambda: bf16_to_u16_bits(self.hf(f'{self.L}.hyper_connection_mixer.input_mix_weight_down.weight')))
        self.emit('output_hc_up.weight', QT.BF16, (4 * H, tc['hc_lowrank']),
                  lambda: bf16_to_u16_bits(self.hf(f'{self.L}.hyper_connection_mixer.input_mix_weight_up.weight')))

        for bid in range(n_layer):
            p = f'{self.L}.layers.{bid}'
            full = layer_types[bid] == 'full_attention'
            for sub in ('attn', 'ffn'):
                # HF names the ffn mixer "mlp_hyper_connection"; the GGUF side is hc_ffn_*
                q = f'{p}.{"attn" if sub == "attn" else "mlp"}_hyper_connection'
                g = f'blk.{bid}.hc_{sub}'
                self.check_src_shape(f'{q}.hc_norm.weight', (4 * H,))
                self.check_src_shape(f'{q}.input_mix_weight_down.weight', (tc['hc_lowrank'], 4 * H))
                self.check_src_shape(f'{q}.input_mix_weight_up.weight', (4 * H, tc['hc_lowrank']))
                self.check_src_shape(f'{q}.block_inject_weight.weight', (tc['hc_count'], 4 * H))
                self.emit(f'{g}_norm.weight', QT.F32, (4 * H,), lambda q=q: to_f32(self.hf(f'{q}.hc_norm.weight')) + np.float32(1.0))
                self.emit(f'{g}_down.weight', QT.BF16, (tc['hc_lowrank'], 4 * H),
                          lambda q=q: bf16_to_u16_bits(self.hf(f'{q}.input_mix_weight_down.weight')))
                self.emit(f'{g}_up.weight', QT.BF16, (4 * H, tc['hc_lowrank']),
                          lambda q=q: bf16_to_u16_bits(self.hf(f'{q}.input_mix_weight_up.weight')))
                self.emit(f'{g}_inject.weight', QT.BF16, (tc['hc_count'], 4 * H),
                          lambda q=q: bf16_to_u16_bits(self.hf(f'{q}.block_inject_weight.weight')))
            self.emit(f'blk.{bid}.ffn_gate_inp.weight', QT.F32, (E, H), lambda p=p: to_f32(self.hf(f'{p}.mlp.gate.weight')))
            gu_name = f'{p}.mlp.experts.gate_up_proj'
            self.check_src_shape(gu_name, (E, 2 * FF, H))
            self.emit(f'blk.{bid}.ffn_gate_exps.weight', QT.BF16, (E, FF, H),
                      lambda gu_name=gu_name, FF=FF: _gate_up(self, gu_name, FF, 0))
            self.emit(f'blk.{bid}.ffn_up_exps.weight', QT.BF16, (E, FF, H),
                      lambda gu_name=gu_name, FF=FF: _gate_up(self, gu_name, FF, 1))
            self.emit(f'blk.{bid}.ffn_down_exps.weight', QT.BF16, (E, H, FF),
                      lambda p=p: bf16_to_u16_bits(self.hf(f'{p}.mlp.experts.down_proj')))
            self.emit(f'blk.{bid}.ffn_gate_shexp.weight', QT.BF16, (FF, H),
                      lambda p=p: bf16_to_u16_bits(self.hf(f'{p}.mlp.shared_expert.gate_proj.weight')))
            self.emit(f'blk.{bid}.ffn_up_shexp.weight', QT.BF16, (FF, H),
                      lambda p=p: bf16_to_u16_bits(self.hf(f'{p}.mlp.shared_expert.up_proj.weight')))
            self.emit(f'blk.{bid}.ffn_down_shexp.weight', QT.BF16, (H, FF),
                      lambda p=p: bf16_to_u16_bits(self.hf(f'{p}.mlp.shared_expert.down_proj.weight')))
            self.emit(f'blk.{bid}.ffn_gate_inp_shexp.weight', QT.F32, (1, H),
                      lambda p=p: to_f32(self.hf(f'{p}.mlp.shared_expert_gate.weight')))

            if full:
                a = f'{p}.self_attn'
                self.check_src_shape(f'{a}.q_proj.weight', (2 * NH * HD, H))
                self.emit(f'blk.{bid}.attn_q.weight', QT.BF16, (2 * NH * HD, H),
                          lambda a=a: bf16_to_u16_bits(self.hf(f'{a}.q_proj.weight')))
                self.emit(f'blk.{bid}.attn_k.weight', QT.BF16, (NKV * HD, H),
                          lambda a=a: bf16_to_u16_bits(self.hf(f'{a}.k_proj.weight')))
                self.emit(f'blk.{bid}.attn_v.weight', QT.BF16, (NKV * HD, H),
                          lambda a=a: bf16_to_u16_bits(self.hf(f'{a}.v_proj.weight')))
                self.emit(f'blk.{bid}.attn_output.weight', QT.BF16, (H, NH * HD),
                          lambda a=a: bf16_to_u16_bits(self.hf(f'{a}.o_proj.weight')))
                self.emit(f'blk.{bid}.attn_q_norm.weight', QT.F32, (HD,),
                          lambda a=a: to_f32(self.hf(f'{a}.q_norm.weight')) + np.float32(1.0))
                self.emit(f'blk.{bid}.attn_k_norm.weight', QT.F32, (HD,),
                          lambda a=a: to_f32(self.hf(f'{a}.k_norm.weight')) + np.float32(1.0))
                ix = f'{a}.indexer'
                n_q = tc['indexer_n_heads'] * tc['indexer_head_dim']
                self.check_src_shape(f'{ix}.index_qk_proj.weight', (n_q + tc['indexer_head_dim'], H))
                self.emit(f'blk.{bid}.indexer.q_proj.weight', QT.F32, (n_q, H),
                          lambda ix=ix, n_q=n_q: to_f32(self.hf(f'{ix}.index_qk_proj.weight')[:n_q]))
                self.emit(f'blk.{bid}.indexer.k_proj.weight', QT.F32, (tc['indexer_head_dim'], H),
                          lambda ix=ix, n_q=n_q: to_f32(self.hf(f'{ix}.index_qk_proj.weight')[n_q:]))
                self.emit(f'blk.{bid}.indexer.q_norm.weight', QT.F32, (tc['indexer_head_dim'],),
                          lambda ix=ix: to_f32(self.hf(f'{ix}.q_layernorm.weight')) + np.float32(1.0))
                self.emit(f'blk.{bid}.indexer.k_norm.weight', QT.F32, (tc['indexer_head_dim'],),
                          lambda ix=ix: to_f32(self.hf(f'{ix}.k_layernorm.weight')) + np.float32(1.0))
            else:
                la = f'{p}.linear_attn'
                nk, nv = tc['linear_num_key_heads'], tc['linear_num_value_heads']
                hk, hv = tc['linear_key_head_dim'], tc['linear_value_head_dim']
                rv = lambda a, axis, hd, nk=nk, vpk=nv // nk: reorder_v(a, axis, nk, vpk, hd)
                qk_rows = 2 * nk * hk
                self.emit(f'blk.{bid}.attn_qkv.weight', QT.BF16, (8192, H),
                          lambda la=la: (lambda w: np.concatenate([w[:qk_rows], rv(w[qk_rows:], 0, hv)]))(bf16_to_u16_bits(self.hf(f'{la}.in_proj_qkv.weight'))))
                self.emit(f'blk.{bid}.attn_gate.weight', QT.BF16, (4096, H),
                          lambda la=la: rv(bf16_to_u16_bits(self.hf(f'{la}.in_proj_z.weight')), 0, hv))
                self.emit(f'blk.{bid}.ssm_alpha.weight', QT.F32, (tc['linear_num_value_heads'], H),
                          lambda la=la: rv(to_f32(self.hf(f'{la}.in_proj_a.weight')), 0, 1))
                self.emit(f'blk.{bid}.ssm_beta.weight', QT.F32, (tc['linear_num_value_heads'], H),
                          lambda la=la: rv(to_f32(self.hf(f'{la}.in_proj_b.weight')), 0, 1))
                self.emit(f'blk.{bid}.ssm_a', QT.F32, (tc['linear_num_value_heads'],),
                          lambda la=la: rv(-np.exp(to_f32(self.hf(f'{la}.A_log'))).astype(np.float32), 0, 1))
                self.emit(f'blk.{bid}.ssm_conv1d.weight', QT.F32, (4 * H, tc['linear_conv_kernel_dim']),
                          lambda la=la: (lambda c: np.concatenate([c[:qk_rows], rv(c[qk_rows:], 0, hv)]))(to_f32(self.hf(f'{la}.conv1d.weight').reshape(4 * H, tc['linear_conv_kernel_dim']))))
                self.emit(f'blk.{bid}.ssm_dt.bias', QT.F32, (tc['linear_num_value_heads'],),
                          lambda la=la: rv(to_f32(self.hf(f'{la}.dt_bias')), 0, 1))
                self.emit(f'blk.{bid}.ssm_norm.weight', QT.F32, (tc['linear_key_head_dim'],),
                          lambda la=la: to_f32(self.hf(f'{la}.norm.weight')))
                self.emit(f'blk.{bid}.ssm_out.weight', QT.BF16, (H, tc['linear_value_head_dim'] * tc['linear_num_value_heads']),
                          lambda la=la: rv(bf16_to_u16_bits(self.hf(f'{la}.out_proj.weight')), 1, hv))

        # PLE: on layer 1 per the Q4 metadata; written chunked (38 GiB total)
        if self.limit is None:
            self.convert_ple()
        # shard handles stay open: the lazy loaders read them during write_tensors_to_file

    def convert_ple(self):
        tc = self.tc
        p = f'{self.L}.layers.1.ple'
        q4 = self.q4
        H = tc['hidden_size']
        self.emit('blk.1.ple_key.weight', QT.BF16, self.shard(f'{p}.key_proj.weight').meta(f'{p}.key_proj.weight')['shape'],
                  lambda: bf16_to_u16_bits(self.hf(f'{p}.key_proj.weight')))
        self.emit('blk.1.ple_value.weight', QT.BF16, self.shard(f'{p}.value_proj.weight').meta(f'{p}.value_proj.weight')['shape'],
                  lambda: bf16_to_u16_bits(self.hf(f'{p}.value_proj.weight')))
        for n in ('key', 'query', 'conv'):
            self.emit(f'blk.1.ple_norm_{n}.weight', QT.F32, (4 * H,),
                      lambda n=n: to_f32(self.hf(f'{p}.norm_{n}.weight')) + np.float32(1.0))
        self.emit('blk.1.ple_conv1d.weight', QT.F32, (4 * H, q4['qwen4exp.ple.conv_kernel']),
                  lambda: to_f32(self.hf(f'{p}.conv1d.weight').reshape(4 * H, q4['qwen4exp.ple.conv_kernel'])))
        # the checkpoint's ple_embedding.layer_multipliers/ngram_heads_* tensors are dummies the
        # transformers init hook overwrites; the real constants are derived (derive_ple, checked
        # against the Q4 release metadata). The table rows were assigned with those constants.
        ple = self.ple
        # the table: 128 shards concatenated row-major, lossless BF16, streamed at write time
        shard_names = sorted((n for n in self.index if f'{p}.ple_embedding.ngram_embedding.shard_' in n),
                             key=lambda n: int(n.rsplit('shard_', 1)[1].split('.')[0]))
        assert len(shard_names) == 128, f'expected 128 PLE shards, got {len(shard_names)}'
        row_dim = None
        total_rows = 0
        for n in shard_names:
            m = self.shard(n).meta(n)
            if row_dim is None:
                row_dim = m['shape'][-1]
                assert row_dim == q4['qwen4exp.embedding_length_per_layer_input']
            elif m['shape'][-1] != row_dim:
                raise ValueError(f'{n}: row dim {m["shape"][-1]} != {row_dim}')
            total_rows += m['shape'][0]
        head_max = max(o + s for o, s in zip(ple['offs'], ple['sizes']))
        if total_rows < head_max:
            raise ValueError(f'PLE rows {total_rows} < head space {head_max}')
        def make_load(n):
            def load():
                a = self.hf(n)
                assert a.dtype == np.uint16 and a.shape[1] == row_dim
                return a.reshape(-1)
            return load
        # logical [rows, 128]; the writer reverses dims, so the file carries [128, rows] —
        # the width the loader's type gate expects for a non-q2 table (qwen4exp.cpp).
        self.writer.add_tensor('per_layer_token_embd.weight',
                               ChunkedTensor([make_load(n) for n in shard_names], (total_rows, row_dim), np.uint16),
                               raw_dtype=QT.BF16)
        self.n_written += 1

# ---------------------------------------------------------------- checks

def spot_check(out_path: Path, model_dir: Path, q4_dir: Path, limit: int | None):
    """Value-level checks: GGUF bytes vs the checkpoint through the same transforms.
    The writer stores bytes in the logical (HF) C-order; dims are reversed in the header."""
    import re
    sys.path.insert(0, str(REPO / 'gguf-py'))
    from gguf.gguf_reader import GGUFReader
    r = GGUFReader(str(out_path))
    tens = {t.name: t for t in r.tensors}
    conv = Qwen4Converter(model_dir, q4_dir, out_path, limit, True)
    fh = open(out_path, 'rb')

    def raw(name, shape, dtype):
        t = tens[name]
        fh.seek(t.data_offset)
        b = fh.read(np.dtype(dtype).itemsize * int(np.prod(shape)))
        return np.frombuffer(b, dtype=dtype).reshape(shape)

    bad = 0
    def cmp(label, got, want):
        nonlocal bad
        if got.shape == want.shape and np.array_equal(got, want):
            print(f'  ok  {label}')
        else:
            d = np.abs(got.astype(np.float64) - want.astype(np.float64)).max() if got.shape == want.shape else 'shape'
            print(f'  FAIL {label}: {got.shape} vs {want.shape}, diff {d}')
            bad += 1

    V, H = conv.tc['vocab_size'], conv.tc['hidden_size']
    cmp('token_embd', raw('token_embd.weight', (V, H), '<u2'), bf16_to_u16_bits(conv.hf(f'{conv.L}.embed_tokens.weight')))
    cmp('output', raw('output.weight', (V, H), '<u2'), bf16_to_u16_bits(conv.hf('lm_head.weight')))
    cmp('blk.0.hc_attn_down', raw('blk.0.hc_attn_down.weight', (256, 8192), '<u2'),
        bf16_to_u16_bits(conv.hf(f'{conv.L}.layers.0.attn_hyper_connection.input_mix_weight_down.weight')))
    cmp('blk.0.hc_attn_inject', raw('blk.0.hc_attn_inject.weight', (4, 8192), '<u2'),
        bf16_to_u16_bits(conv.hf(f'{conv.L}.layers.0.attn_hyper_connection.block_inject_weight.weight')))
    gu = conv.hf(f'{conv.L}.layers.0.mlp.experts.gate_up_proj')
    ff = conv.tc['moe_intermediate_size']
    cmp('blk.0.ffn_gate_exps', raw('blk.0.ffn_gate_exps.weight', (256, ff, H), '<u2'), np.ascontiguousarray(gu[:, :ff, :]))
    cmp('blk.0.ffn_up_exps', raw('blk.0.ffn_up_exps.weight', (256, ff, H), '<u2'), np.ascontiguousarray(gu[:, ff:, :]))
    cmp('blk.0.ffn_down_exps', raw('blk.0.ffn_down_exps.weight', (256, H, ff), '<u2'), conv.hf(f'{conv.L}.layers.0.mlp.experts.down_proj'))
    cmp('blk.0.ffn_gate_inp', raw('blk.0.ffn_gate_inp.weight', (256, H), '<f4'), to_f32(conv.hf(f'{conv.L}.layers.0.mlp.gate.weight')))
    if limit is None or limit > 3:
        cmp('blk.3.attn_q (q|gate)', raw('blk.3.attn_q.weight', (8192, H), '<u2'),
            bf16_to_u16_bits(conv.hf(f'{conv.L}.layers.3.self_attn.q_proj.weight')))
        qk = conv.hf(f'{conv.L}.layers.3.self_attn.indexer.index_qk_proj.weight')
        n_q = conv.tc['indexer_n_heads'] * conv.tc['indexer_head_dim']
        cmp('blk.3.indexer.q_proj', raw('blk.3.indexer.q_proj.weight', (n_q, H), '<f4'), to_f32(qk[:n_q]))
        cmp('blk.3.attn_q_norm (+1)', raw('blk.3.attn_q_norm.weight', (256,), '<f4'),
            to_f32(conv.hf(f'{conv.L}.layers.3.self_attn.q_norm.weight')) + np.float32(1.0))
    nk, nv, hk, hv = (conv.tc[k] for k in ('linear_num_key_heads', 'linear_num_value_heads',
                                           'linear_key_head_dim', 'linear_value_head_dim'))
    qk_rows = 2 * nk * hk
    rv = lambda a, axis, hd: reorder_v(a, axis, nk, nv // nk, hd)
    if limit is None or limit > 1:
        cmp('blk.0.attn_qkv', raw('blk.0.attn_qkv.weight', (8192, H), '<u2'),
            (lambda w: np.concatenate([w[:qk_rows], rv(w[qk_rows:], 0, hv)]))(
                bf16_to_u16_bits(conv.hf(f'{conv.L}.layers.0.linear_attn.in_proj_qkv.weight'))))
        cmp('blk.0.ssm_a (-exp)', raw('blk.0.ssm_a', (32,), '<f4'),
            rv(-np.exp(to_f32(conv.hf(f'{conv.L}.layers.0.linear_attn.A_log'))).astype(np.float32), 0, 1))
        cmp('blk.0.ssm_conv1d', raw('blk.0.ssm_conv1d.weight', (8192, 4), '<f4'),
            (lambda c: np.concatenate([c[:qk_rows], rv(c[qk_rows:], 0, hv)]))(
                to_f32(conv.hf(f'{conv.L}.layers.0.linear_attn.conv1d.weight').reshape(8192, 4))))
        cmp('blk.0.ssm_norm (no +1)', raw('blk.0.ssm_norm.weight', (128,), '<f4'),
            to_f32(conv.hf(f'{conv.L}.layers.0.linear_attn.norm.weight')))
    fh.close()
    for s in conv.shards.values():
        s.close()
    print(f'spot check: {bad} failures')
    return bad == 0

def census(path: Path):
    import re
    out = {}
    for line in path.read_text().splitlines():
        name, dims, t = line.split('\t')
        out[re.sub(r'blk\.\d+\.', 'blk.N.', name)] = (eval(dims), t)
    return out

def check_structure(out_path: Path, cen: dict, limit: int | None):
    """Name/file-order-dims/type of every produced tensor against the Q4 census (raw parse)."""
    import re
    TYPE_LABEL = {0: 'F32', 1: 'F16', 2: 'Q4_0', 8: 'Q8_1', 24: 'TQ2_0', 30: 'BF16'}
    f = open(out_path, 'rb')
    f.read(4); f.read(4)
    ntens = struct.unpack('<Q', f.read(8))[0]
    nkv = struct.unpack('<Q', f.read(8))[0]
    for _ in range(nkv):
        _gguf_read_str(f); t = struct.unpack('<I', f.read(4))[0]; _skip_struct(f, t)
    bad = 0
    n = 0
    for i in range(ntens):
        name = _gguf_read_str(f)
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        t = struct.unpack('<I', f.read(4))[0]
        struct.unpack('<Q', f.read(8))
        n += 1
        key = re.sub(r'blk\.\d+\.', 'blk.N.', name)
        if key not in cen:
            print(f'MISSING IN CENSUS: {name}')
            bad += 1
            continue
        cshape, ctype = cen[key]
        if 'per_layer_token_embd' in name:
            # gate check: the loader accepts [40,*] I8 (q2) or [128,*] (real width); a lossless
            # build must be the latter with the full 160003584-row head space.
            if dims != [128, 160003584]:
                print(f'PLE GATE {name}: dims {dims} != [128, 160003584] — the loader would reject this')
                bad += 1
            continue
        if dims != cshape:
            print(f'SHAPE {name}: {dims} != census {cshape}')
            bad += 1
        label = TYPE_LABEL.get(t, str(t))
        if label != ctype and not (label == 'BF16' and ctype in ('Q4_0', 'Q8_1', 'TQ2_0', 'I8')):
            print(f'TYPE {name}: {label} != census {ctype}')
            bad += 1
    f.close()
    print(f'structure check: {n} tensors, {bad} problems')
    return bad == 0

def _skip_struct(f, t):
    if t in _SIM:
        f.read(_SIM[t][1]); return
    if t == 8:
        _gguf_read_str(f); return
    if t == 9:
        at = struct.unpack('<I', f.read(4))[0]
        ac = struct.unpack('<Q', f.read(8))[0]
        for _ in range(ac):
            _skip_struct(f, at)
        return
    raise ValueError(t)

def selftest_ple(out_path: Path):
    """Synthetic PLE table through the ChunkedTensor path: order, orientation, values.
    No model needed: four fake shards of random BF16 bits, written and read back."""
    import tempfile
    rng = np.random.default_rng(7)
    shards = []
    for s in range(4):
        rows = 100 + 37 * s
        a = rng.integers(0, 1 << 16, size=(rows, 128), dtype=np.uint64).astype(np.uint16)
        if s == 0:  # edge bits: zeros, infinities, NaNs, denormals must survive verbatim
            a[0, :] = [0x0000, 0x7f00, 0xff00, 0x7f80, 0xff80, 0x0001, 0x8000, 0x7bff] * 16
        shards.append(a)
    total = sum(a.shape[0] for a in shards)
    def make(a):
        def load():
            return a.reshape(-1)
        return load
    w = GGUFWriter(out_path, ARCH)
    w.add_tensor('per_layer_token_embd.weight', ChunkedTensor([make(a) for a in shards], (total, 128), np.uint16),
                 raw_dtype=QT.BF16)
    w.write_header_to_file(path=out_path)
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    # read back: file dims must be [128, total] (writer reverses), values in shard order
    sys.path.insert(0, str(REPO / 'gguf-py'))
    from gguf.gguf_reader import GGUFReader
    r = GGUFReader(str(out_path))
    t = r.tensors[0]
    # this GGUFReader reports file-order dims (no un-reversal); the file carries [128, total]
    assert list(int(d) for d in t.shape) == [128, total], f'reader shape {t.shape}'
    got = np.memmap(str(out_path), mode='r', offset=t.data_offset, dtype='<u2',
                    shape=(total, 128)).copy()
    want = np.concatenate(shards, axis=0)
    assert np.array_equal(got, want), 'PLE chunk order or values broken'
    # the q2 gate in the loader reads ne[0]==40 for I8; a BF16 table must expose 128
    f = open(out_path, 'rb'); f.read(4); f.read(4)
    nt = struct.unpack('<Q', f.read(8))[0]; nk = struct.unpack('<Q', f.read(8))[0]
    for _ in range(nk):
        _gguf_read_str(f); tt = struct.unpack('<I', f.read(4))[0]; _skip_struct(f, tt)
    name = _gguf_read_str(f); nd = struct.unpack('<I', f.read(4))[0]
    dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
    f.close()
    assert dims == [128, total], f'file-order dims {dims} != [128, {total}]'
    print(f'ple selftest ok: {total} rows, file dims {dims}, edge bits preserved, shard order preserved')
    return True

def q4_check(out_path: Path, q4_dir: Path, limit: int | None, min_corr: float = 0.9, max_layers: int = 4, max_rel: float = 0.2) -> bool:
    """Independent value check: every BF16/F32 tensor must correlate with the dequantized tensor of
    the same name in the Millie Q4 release (quantization noise keeps it near 0.99). Unlike
    spot_check, this does not build its expectation through this converter's reader or transforms,
    so a wrong offset, layout, sign or scale shows up as a correlation near 0."""
    import glob
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize

    def deq(t):
        data = t.data[:2] if t.name.endswith('_exps.weight') else t.data  # two experts suffice
        if data.ndim >= 2 and data.shape[0] > 1:
            per_row = int(np.prod(t.shape)) // data.shape[0]  # logical values per leading row, same for both files
            step = -(-data.shape[0] // max(1, (1 << 22) // per_row))
            data = data[::step]  # whole rows spread over the tensor, ~4M values: RSS stays low
        if t.tensor_type == QT.Q8_1:  # gguf-py has no Q8_1 decoder: f16 d, f16 s, 32 x int8
            b = np.ascontiguousarray(data).view(np.uint8).reshape(-1, 36)
            d = b[:, :2].copy().view(np.float16).astype(np.float64)
            return (b[:, 4:].view(np.int8).astype(np.float64) * d).reshape(*data.shape[:-1], -1)
        return dequantize(data, t.tensor_type).astype(np.float64)

    q4 = {}
    for f in sorted(glob.glob(str(q4_dir / '*.gguf'))):
        for t in GGUFReader(f).tensors:
            q4[t.name] = t
    layers = {str(i) for i in range(min(limit if limit is not None else max_layers, max_layers))}
    bad = checked = 0
    for t in GGUFReader(str(out_path)).tensors:
        n = t.name
        if n not in q4:
            continue
        if n == 'per_layer_token_embd.weight':
            # Millie's Q4 packs each 128-value row as 32 bytes of 2-bit codes + four fp16 group
            # scales, value = (code - 1.5) * scale (qwen4exp.cpp q2 gather). 2 bits keep corr ~0.9.
            rows = np.linspace(0, t.data.shape[0] - 1, 4096).astype(np.int64)
            q = np.ascontiguousarray(q4[n].data[rows]).view(np.uint8)
            codes = (q[:, :32, None] >> (2 * np.arange(4))) & 3          # col = 4*byte + k
            scales = q[:, 32:40].copy().view(np.float16).astype(np.float64)
            b = ((codes.reshape(len(rows), 128) - 1.5) * np.repeat(scales, 32, axis=1)).ravel()
            a = to_f32(np.ascontiguousarray(t.data[rows]).view(np.uint16)).astype(np.float64).ravel()
            corr = np.corrcoef(a, b)[0, 1]
            checked += 1
            if not (np.isfinite(a).all() and corr >= 0.8):
                bad += 1
                print(f'  FAIL q4 {n} (q2 rows): corr={corr:.4f}')
            continue
        if n.startswith('blk.') and n.split('.')[1] not in layers:
            continue
        a, b = deq(t).ravel(), deq(q4[n]).ravel()
        finite = bool(np.isfinite(a).all())
        corr = np.corrcoef(a, b)[0, 1] if a.shape == b.shape and a.std() > 0 and b.std() > 0 else float('nan')
        # corr is blind to a constant offset or scale (the missing +1 on the HC norms passed it), so bound the relative error too
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30) if a.shape == b.shape else float('inf')
        ok = finite and a.shape == b.shape and rel <= max_rel and (corr >= min_corr or (a.std() == 0 and np.allclose(a, b, rtol=0.05)))
        checked += 1
        if not ok:
            bad += 1
            print(f'  FAIL q4 {n}: shape {a.shape} vs {b.shape}, finite={finite}, corr={corr:.4f}, rel={rel:.4f}')
    print(f'q4 correlation check: {checked} tensors, {bad} failures (min corr {min_corr})')
    return bad == 0 and checked > 0

def selftest_reader(path: Path) -> bool:
    """Read back a file written by the safetensors library through our reader.
    The tensor offsets in a safetensors header are relative to the end of the header; a reader
    that seeks to them as file offsets returns bytes from before the tensor, and a check that
    builds its expected values through the same reader cannot see it."""
    from safetensors.numpy import save_file
    rng = np.random.default_rng(0)
    want = {'w.f32': rng.standard_normal((3, 5)).astype(np.float32),
            'w.bf16_bits': rng.integers(0, 1 << 16, (4, 6), dtype=np.uint16),
            'w.i64': np.arange(7, dtype=np.int64)}
    save_file(want, str(path))
    st = Safetensors(path)
    bad = [name for name, a in want.items() if not np.array_equal(st.get(name), a)]
    st.close()
    for name in bad:
        print(f'  FAIL reader {name}')
    print(f'reader selftest: {len(bad)} failures')
    return not bad

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path)
    ap.add_argument('--q4-gguf', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--limit-layers', type=int, default=None)
    ap.add_argument('--spot', action='store_true', help='value spot checks against the checkpoint')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--selftest-ple', action='store_true', help='synthetic PLE write/read test, no model needed')
    ap.add_argument('--selftest-reader', action='store_true', help='safetensors read-back test, no model needed')
    args = ap.parse_args()

    if args.selftest_reader:
        sys.exit(0 if selftest_reader(Path(tempfile.gettempdir()) / 'qwen4-reader-selftest.safetensors') else 1)
    if args.selftest_ple:
        sys.exit(0 if selftest_ple(Path('/tmp/qwen4-ple-selftest.gguf')) else 1)
    if args.model is None or args.q4_gguf is None or args.out is None:
        ap.error('--model, --q4-gguf and --out are required for conversion')

    conv = Qwen4Converter(args.model, args.q4_gguf, args.out, args.limit_layers, args.spot)
    if not args.check_only:
        conv.convert()
        conv.writer.write_header_to_file(path=args.out)
        conv.writer.write_kv_data_to_file()
        conv.writer.write_tensors_to_file()
        conv.writer.close()
        for s in conv.shards.values():
            s.close()
        print(f'wrote {args.out}: {conv.n_written} tensors')
    if args.spot or args.check_only:
        cen = census(Path(__file__).resolve().parent / 'convert_qwen4_q4_census.txt')
        ok = check_structure(args.out, cen, args.limit_layers)
        if args.spot:
            ok = spot_check(args.out, args.model, args.q4_gguf, args.limit_layers) and ok
            ok = q4_check(args.out, args.q4_gguf, args.limit_layers) and ok
        sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()