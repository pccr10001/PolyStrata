#!/usr/bin/env python3
"""
Generate a fast, realistic synthetic glm5-next (RED-SNOW-5.3-FLASH UD-Q4_K_XL)
GGUF test model for PolyStrata H100 verification and benchmarking.

Matches exact RED-SNOW-5.3-FLASH widths, metadata keys, tensor names, shapes,
and upstream-protected UD-Q4_K_XL quantization types across:
  - 6 main layers:
      blk.0: dense KDA
      blk.1: MoE KDA (gate/up Q4_K, down Q5_K)
      blk.2: MoE KDA (gate/up Q4_K, down Q5_K)
      blk.3: MoE DSA (gate/up Q5_K, down Q5_K)
      blk.4: MoE KDA (gate/up Q4_K, down Q5_K)
      blk.5: MoE DSA (gate/up Q4_K, down Q6_K)
  - 1 MTP draft layer:
      blk.6: MTP MoE DSA (gate/up Q4_K, down Q5_K) + nextn.{enorm,hnorm,eh_proj,shared_head_norm}

Uses libggml-base.so (ggml_quantize_chunk) in parallel across CPU threads for
exact llama.cpp K-quant / Q8_0 / BF16 encoding (~10-15s for ~4.4 GB).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure gguf-py is importable
for _cand in (
    "/home/ubuntu/llama.cpp/gguf-py",
    "/home/ubuntu/PolyStrata/engine/third_party/strata-gguf-py",
):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import gguf
from gguf import GGMLQuantizationType as QT
from gguf import GGUFValueType, GGUFWriter


# ---------------------------------------------------------------------------
# Exact RED-SNOW-5.3-FLASH widths + compact test layer/expert/vocab counts
# ---------------------------------------------------------------------------
N_LAYER_MAIN = 6          # blk.0 .. blk.5
N_NEXTN = 1               # blk.6 (MTP draft block)
BLOCK_COUNT = N_LAYER_MAIN + N_NEXTN  # 7

N_EMBD = 4096
N_FF = 12288
N_FF_EXP = 2048
N_FF_SHEXP = 2048
N_HEAD = 64
KDA_DIM = 128
D_INNER = N_HEAD * KDA_DIM  # 8192
KDA_GATE_RANK = 128         # exact rank in ud_q4_k_xl_recipe.json (ssm_{f,g}_{a,b})
KDA_CONV_KERNEL = 4
KDA_GATE_LOWER_BOUND = -5.0

Q_RANK = 1536
KV_RANK = 512
MLA_K = 256
MLA_V = 256
IDX_HEADS = 32
IDX_DIM = 128
KPOOL = 4
IDX_TOP_K = 64              # small so 128-512 tok tests cover BOTH dense (<=66) and sparse (>66) DSA!

HC_MULT = 4
HC_SINKHORN_ITERS = 20
HC_EPS = 1e-6
HC_MIX = HC_MULT * (2 + HC_MULT)  # 24

RMS_EPS = 1e-5
NORM_EPS = 1e-6
SWIGLU_LIMIT = 10.0

N_EXPERT = 32
N_USED = 8
N_SHARED = 1
EXPERT_WEIGHTS_SCALE = 2.5
EXPERT_WEIGHTS_NORM = True

VOCAB_SIZE = 8192
CONTEXT_LENGTH = 1048576

# Layer schedule: blk.0 dense KDA, blk.1/2/4 MoE KDA, blk.3/5 MoE DSA, blk.6 MTP MoE DSA
DSA_LAYERS = {3, 5, 6}
DENSE_LAYERS = {0}
HEAD_COUNT_KV = [1 if i in DSA_LAYERS else 0 for i in range(BLOCK_COUNT)]


# ---------------------------------------------------------------------------
# Fast exact ggml quantizer backed by libggml-base.so
# ---------------------------------------------------------------------------
class GgmlQuantizer:
    def __init__(self, lib_path: str, n_threads: int) -> None:
        self.lib = ctypes.CDLL(lib_path)
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_init.restype = None
        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_row_size.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.n_threads = max(1, n_threads)
        for qt in (QT.Q8_0, QT.Q4_K, QT.Q5_K, QT.Q6_K, QT.BF16):
            self.lib.ggml_quantize_init(int(qt))

    def row_bytes(self, qt: QT, n_per_row: int) -> int:
        if qt == QT.F32:
            return n_per_row * 4
        return int(self.lib.ggml_row_size(int(qt), int(n_per_row)))

    def quantize_f32_rows(
        self,
        src: np.ndarray,
        qt: QT,
        pool: ThreadPoolExecutor | None = None,
    ) -> np.ndarray:
        """Quantize a contiguous float32 array with shape (nrows, n_per_row) into uint8 bytes."""
        assert src.dtype == np.float32 and src.flags["C_CONTIGUOUS"]
        assert src.ndim == 2
        nrows, n_per_row = src.shape
        if qt == QT.F32:
            return src.view(np.uint8).reshape(-1)

        rb = self.row_bytes(qt, n_per_row)
        dst = np.empty((nrows, rb), dtype=np.uint8)
        qt_int = int(qt)

        if pool is None or self.n_threads <= 1 or nrows * n_per_row < 262144:
            written = self.lib.ggml_quantize_chunk(
                qt_int, src.ctypes.data, dst.ctypes.data, 0, nrows, n_per_row, None
            )
            if written != dst.nbytes:
                raise RuntimeError(f"ggml_quantize_chunk wrote {written}, expected {dst.nbytes}")
            return dst.reshape(-1)

        n_chunks = min(self.n_threads * 2, nrows)
        chunk_rows = (nrows + n_chunks - 1) // n_chunks
        src_base = src.ctypes.data
        dst_base = dst.ctypes.data

        def _work(r0: int, r1: int) -> int:
            nr = r1 - r0
            s_ptr = src_base + r0 * n_per_row * 4
            d_ptr = dst_base + r0 * rb
            return int(self.lib.ggml_quantize_chunk(qt_int, s_ptr, d_ptr, 0, nr, n_per_row, None))

        futures = []
        for r0 in range(0, nrows, chunk_rows):
            r1 = min(nrows, r0 + chunk_rows)
            futures.append(pool.submit(_work, r0, r1))

        total_written = sum(f.result() for f in futures)
        if total_written != dst.nbytes:
            raise RuntimeError(f"parallel ggml_quantize_chunk wrote {total_written}, expected {dst.nbytes}")
        return dst.reshape(-1)


# ---------------------------------------------------------------------------
# Deterministic per-tensor weight generation
# ---------------------------------------------------------------------------
def _tensor_seed(base_seed: int, name: str, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{base_seed}:{name}:{extra}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _gen_normal(
    base_seed: int,
    name: str,
    shape: tuple[int, ...],
    std: float,
    mean: float = 0.0,
    clip: tuple[float, float] | None = None,
    pool: ThreadPoolExecutor | None = None,
) -> np.ndarray:
    """Fast multi-threaded deterministic Gaussian generation."""
    total = math.prod(shape)
    if pool is None or total < 1_000_000:
        rng = np.random.default_rng(_tensor_seed(base_seed, name))
        arr = rng.standard_normal(shape, dtype=np.float32)
        if std != 1.0:
            arr *= np.float32(std)
        if mean != 0.0:
            arr += np.float32(mean)
        if clip is not None:
            np.clip(arr, clip[0], clip[1], out=arr)
        return arr

    # Parallelize along axis 0 for large tensors
    outer = shape[0]
    inner_shape = shape[1:]
    out = np.empty(shape, dtype=np.float32)
    n_workers = getattr(pool, "_max_workers", 8)
    n_chunks = min(n_workers * 2, outer)
    step = (outer + n_chunks - 1) // n_chunks

    def _fill(i0: int, i1: int, cid: int) -> None:
        rng = np.random.default_rng(_tensor_seed(base_seed, name, cid))
        sub = rng.standard_normal((i1 - i0, *inner_shape), dtype=np.float32)
        if std != 1.0:
            sub *= np.float32(std)
        if mean != 0.0:
            sub += np.float32(mean)
        if clip is not None:
            np.clip(sub, clip[0], clip[1], out=sub)
        out[i0:i1] = sub

    futs = []
    for cid, i0 in enumerate(range(0, outer, step)):
        i1 = min(outer, i0 + step)
        futs.append(pool.submit(_fill, i0, i1, cid))
    for f in futs:
        f.result()
    return out


def _make_hc_base(base_seed: int, name: str) -> np.ndarray:
    """Well-conditioned Hyper-Connection base vector [24]:
      [0..3]  pre:  sigmoid(-1.1) ~= 0.25 per stream (sum ~= 1.0)
      [4..7]  post: 2*sigmoid(-0.5) ~= 0.75 per stream
      [8..23] comb: identity-dominant 4x4 matrix (+2.0 diag, -2.0 off-diag)
                    so Sinkhorn produces a near-identity doubly-stochastic mix.
    """
    rng = np.random.default_rng(_tensor_seed(base_seed, name))
    v = np.zeros((HC_MIX,), dtype=np.float32)
    v[0:HC_MULT] = -1.1 + rng.normal(0.0, 0.05, size=HC_MULT).astype(np.float32)
    v[HC_MULT : 2 * HC_MULT] = -0.5 + rng.normal(0.0, 0.05, size=HC_MULT).astype(np.float32)
    comb = np.full((HC_MULT, HC_MULT), -2.0, dtype=np.float32)
    np.fill_diagonal(comb, 2.0)
    comb += rng.normal(0.0, 0.1, size=(HC_MULT, HC_MULT)).astype(np.float32)
    v[2 * HC_MULT :] = comb.reshape(-1)
    return v


def _make_hc_scale(base_seed: int, name: str) -> np.ndarray:
    rng = np.random.default_rng(_tensor_seed(base_seed, name))
    return (0.1 + rng.normal(0.0, 0.01, size=3)).astype(np.float32)


def _make_conv1d(base_seed: int, name: str) -> np.ndarray:
    # GGUF dims [4, 1, 8192] -> numpy shape (8192, 1, 4)
    rng = np.random.default_rng(_tensor_seed(base_seed, name))
    base = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32).reshape(1, 1, KDA_CONV_KERNEL)
    noise = rng.normal(0.0, 0.08, size=(D_INNER, 1, KDA_CONV_KERNEL)).astype(np.float32)
    return (base + noise).astype(np.float32)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    gguf_dims: tuple[int, ...]   # [ne0, ne1, ...] (GGUF / ggml order; ne0 is contiguous row length)
    qt: QT
    make_fn: Callable[[int, str, ThreadPoolExecutor | None], np.ndarray]

    @property
    def np_shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.gguf_dims))

    @property
    def n_per_row(self) -> int:
        return self.gguf_dims[0]

    @property
    def nrows(self) -> int:
        return math.prod(self.gguf_dims[1:]) if len(self.gguf_dims) > 1 else 1


def _norm_maker(dims: tuple[int, ...]) -> Callable[[int, str, ThreadPoolExecutor | None], np.ndarray]:
    shape = tuple(reversed(dims))
    return lambda seed, name, pool: _gen_normal(seed, name, shape, std=0.05, mean=1.0, clip=(0.5, 1.5), pool=pool)


def _gauss_maker(
    dims: tuple[int, ...],
    std: float,
    mean: float = 0.0,
    clip: tuple[float, float] | None = None,
) -> Callable[[int, str, ThreadPoolExecutor | None], np.ndarray]:
    shape = tuple(reversed(dims))
    return lambda seed, name, pool: _gen_normal(seed, name, shape, std=std, mean=mean, clip=clip, pool=pool)


def build_tensor_specs() -> list[TensorSpec]:
    specs: list[TensorSpec] = []

    def add(name: str, dims: tuple[int, ...], qt: QT, maker) -> None:
        specs.append(TensorSpec(name=name, gguf_dims=dims, qt=qt, make_fn=maker))

    # Global tensors
    add("token_embd.weight", (N_EMBD, VOCAB_SIZE), QT.Q8_0, _gauss_maker((N_EMBD, VOCAB_SIZE), std=0.08))
    add("output_norm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))
    add("output.weight", (N_EMBD, VOCAB_SIZE), QT.Q8_0, _gauss_maker((N_EMBD, VOCAB_SIZE), std=0.02))

    # Per-layer tensors (blk.0 .. blk.5 main + blk.6 MTP)
    for il in range(BLOCK_COUNT):
        p = f"blk.{il}."
        is_dsa = il in DSA_LAYERS
        is_dense = il in DENSE_LAYERS
        is_mtp = il >= N_LAYER_MAIN

        # Layer norms
        add(p + "attn_norm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))
        add(p + "ffn_norm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))

        # Hyper-Connections (main layers only; blk.6 MTP has single residual stream)
        if not is_mtp:
            add(p + "hc_attn_fn.weight", (HC_MULT * N_EMBD, HC_MIX), QT.F32,
                _gauss_maker((HC_MULT * N_EMBD, HC_MIX), std=0.008))
            add(p + "hc_attn_scale.weight", (3,), QT.F32,
                lambda s, n, _p: _make_hc_scale(s, n))
            add(p + "hc_attn_base.weight", (HC_MIX,), QT.F32,
                lambda s, n, _p: _make_hc_base(s, n))
            add(p + "hc_ffn_fn.weight", (HC_MULT * N_EMBD, HC_MIX), QT.F32,
                _gauss_maker((HC_MULT * N_EMBD, HC_MIX), std=0.008))
            add(p + "hc_ffn_scale.weight", (3,), QT.F32,
                lambda s, n, _p: _make_hc_scale(s, n))
            add(p + "hc_ffn_base.weight", (HC_MIX,), QT.F32,
                lambda s, n, _p: _make_hc_base(s, n))

        # Attention: DSA vs KDA
        if is_dsa:
            add(p + "attn_q_a.weight", (N_EMBD, Q_RANK), QT.Q8_0,
                _gauss_maker((N_EMBD, Q_RANK), std=0.015))
            add(p + "attn_q_a_norm.weight", (Q_RANK,), QT.F32, _norm_maker((Q_RANK,)))
            add(p + "attn_q_b.weight", (Q_RANK, N_HEAD * MLA_K), QT.Q8_0,
                _gauss_maker((Q_RANK, N_HEAD * MLA_K), std=0.02))
            add(p + "attn_kv_a_mqa.weight", (N_EMBD, KV_RANK), QT.BF16,
                _gauss_maker((N_EMBD, KV_RANK), std=0.015))
            add(p + "attn_kv_a_norm.weight", (KV_RANK,), QT.F32, _norm_maker((KV_RANK,)))
            add(p + "attn_k_b.weight", (MLA_K, KV_RANK, N_HEAD), QT.BF16,
                _gauss_maker((MLA_K, KV_RANK, N_HEAD), std=0.02))
            add(p + "attn_v_b.weight", (KV_RANK, MLA_V, N_HEAD), QT.BF16,
                _gauss_maker((KV_RANK, MLA_V, N_HEAD), std=0.015))
            add(p + "attn_output.weight", (N_HEAD * MLA_V, N_EMBD), QT.Q8_0,
                _gauss_maker((N_HEAD * MLA_V, N_EMBD), std=0.004))

            # DSA Indexer
            add(p + "indexer.attn_k.weight", (N_EMBD, IDX_DIM), QT.BF16,
                _gauss_maker((N_EMBD, IDX_DIM), std=0.015))
            add(p + "indexer.k_norm.weight", (IDX_DIM,), QT.F32, _norm_maker((IDX_DIM,)))
            add(p + "indexer.k_norm.bias", (IDX_DIM,), QT.F32,
                _gauss_maker((IDX_DIM,), std=0.02))
            add(p + "indexer.attn_q_b.weight", (Q_RANK, IDX_DIM * IDX_HEADS), QT.BF16,
                _gauss_maker((Q_RANK, IDX_DIM * IDX_HEADS), std=0.02))
            add(p + "indexer.proj.weight", (N_EMBD, IDX_HEADS), QT.F32,
                _gauss_maker((N_EMBD, IDX_HEADS), std=0.015))
            add(p + "indexer_compressor_gate.weight", (N_EMBD, IDX_DIM), QT.F32,
                _gauss_maker((N_EMBD, IDX_DIM), std=0.015))
            add(p + "indexer_compressor_ape.weight", (IDX_DIM, KPOOL), QT.F32,
                _gauss_maker((IDX_DIM, KPOOL), std=0.05))
        else:
            # KDA linear attention
            add(p + "attn_q.weight", (N_EMBD, D_INNER), QT.Q8_0,
                _gauss_maker((N_EMBD, D_INNER), std=0.015))
            add(p + "attn_k.weight", (N_EMBD, D_INNER), QT.Q8_0,
                _gauss_maker((N_EMBD, D_INNER), std=0.015))
            add(p + "attn_v.weight", (N_EMBD, D_INNER), QT.Q8_0,
                _gauss_maker((N_EMBD, D_INNER), std=0.015))
            add(p + "attn_output.weight", (D_INNER, N_EMBD), QT.Q8_0,
                _gauss_maker((D_INNER, N_EMBD), std=0.0055))

            add(p + "ssm_conv1d_q.weight", (KDA_CONV_KERNEL, 1, D_INNER), QT.F32,
                lambda s, n, _p: _make_conv1d(s, n))
            add(p + "ssm_conv1d_k.weight", (KDA_CONV_KERNEL, 1, D_INNER), QT.F32,
                lambda s, n, _p: _make_conv1d(s, n))
            add(p + "ssm_conv1d_v.weight", (KDA_CONV_KERNEL, 1, D_INNER), QT.F32,
                lambda s, n, _p: _make_conv1d(s, n))

            add(p + "ssm_f_a.weight", (N_EMBD, KDA_GATE_RANK), QT.BF16,
                _gauss_maker((N_EMBD, KDA_GATE_RANK), std=0.015))
            add(p + "ssm_f_b.weight", (KDA_GATE_RANK, D_INNER), QT.BF16,
                _gauss_maker((KDA_GATE_RANK, D_INNER), std=0.05))
            add(p + "ssm_dt.bias", (D_INNER,), QT.F32,
                _gauss_maker((D_INNER,), std=0.25, mean=-1.0))
            add(p + "ssm_beta.weight", (N_EMBD, N_HEAD), QT.BF16,
                _gauss_maker((N_EMBD, N_HEAD), std=0.015))
            # Strictly negative -exp(A_log)
            add(p + "ssm_a", (N_HEAD,), QT.F32,
                _gauss_maker((N_HEAD,), std=0.2, mean=-1.0, clip=(-2.0, -0.25)))
            add(p + "ssm_g_a.weight", (N_EMBD, KDA_GATE_RANK), QT.BF16,
                _gauss_maker((N_EMBD, KDA_GATE_RANK), std=0.015))
            add(p + "ssm_g_b.weight", (KDA_GATE_RANK, D_INNER), QT.BF16,
                _gauss_maker((KDA_GATE_RANK, D_INNER), std=0.05))
            add(p + "ssm_norm.weight", (KDA_DIM,), QT.F32, _norm_maker((KDA_DIM,)))

        # FFN: Dense (blk.0) vs MoE (blk.1..6)
        if is_dense:
            add(p + "ffn_gate.weight", (N_EMBD, N_FF), QT.Q8_0,
                _gauss_maker((N_EMBD, N_FF), std=0.015))
            add(p + "ffn_up.weight", (N_EMBD, N_FF), QT.Q8_0,
                _gauss_maker((N_EMBD, N_FF), std=0.015))
            add(p + "ffn_down.weight", (N_FF, N_EMBD), QT.Q8_0,
                _gauss_maker((N_FF, N_EMBD), std=0.006))
        else:
            # Router + routing bias
            add(p + "ffn_gate_inp.weight", (N_EMBD, N_EXPERT), QT.F32,
                _gauss_maker((N_EMBD, N_EXPERT), std=0.02))
            add(p + "exp_probs_b.bias", (N_EXPERT,), QT.F32,
                _gauss_maker((N_EXPERT,), std=0.05))

            # Shared expert (Q8_0)
            add(p + "ffn_gate_shexp.weight", (N_EMBD, N_FF_SHEXP), QT.Q8_0,
                _gauss_maker((N_EMBD, N_FF_SHEXP), std=0.015))
            add(p + "ffn_up_shexp.weight", (N_EMBD, N_FF_SHEXP), QT.Q8_0,
                _gauss_maker((N_EMBD, N_FF_SHEXP), std=0.015))
            add(p + "ffn_down_shexp.weight", (N_FF_SHEXP, N_EMBD), QT.Q8_0,
                _gauss_maker((N_FF_SHEXP, N_EMBD), std=0.01))

            # Routed experts: exact UD-Q4_K_XL mixed K-quant schedule
            #   gate/up: Q5_K on blk.3; Q4_K on blk.1,2,4,5,6
            #   down:    Q6_K on blk.5; Q5_K on blk.1,2,3,4,6
            gu_qt = QT.Q5_K if il == 3 else QT.Q4_K
            down_qt = QT.Q6_K if il == 5 else QT.Q5_K
            add(p + "ffn_gate_exps.weight", (N_EMBD, N_FF_EXP, N_EXPERT), gu_qt,
                _gauss_maker((N_EMBD, N_FF_EXP, N_EXPERT), std=0.015))
            add(p + "ffn_up_exps.weight", (N_EMBD, N_FF_EXP, N_EXPERT), gu_qt,
                _gauss_maker((N_EMBD, N_FF_EXP, N_EXPERT), std=0.015))
            add(p + "ffn_down_exps.weight", (N_FF_EXP, N_EMBD, N_EXPERT), down_qt,
                _gauss_maker((N_FF_EXP, N_EMBD, N_EXPERT), std=0.008))

        # MTP / NextN projections on blk.6
        if is_mtp:
            add(p + "nextn.eh_proj.weight", (2 * N_EMBD, N_EMBD), QT.Q8_0,
                _gauss_maker((2 * N_EMBD, N_EMBD), std=0.011))
            add(p + "nextn.enorm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))
            add(p + "nextn.hnorm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))
            add(p + "nextn.shared_head_norm.weight", (N_EMBD,), QT.F32, _norm_maker((N_EMBD,)))

    return specs


def add_metadata(writer: GGUFWriter) -> None:
    arch = "glm5-next"

    # General
    writer.add_string("general.type", "model")
    writer.add_string("general.name", "RED-SNOW-5.3-FLASH-Synthetic-Test-UD-Q4_K_XL")
    writer.add_string("general.size_label", f"{N_EXPERT}x6L-test")
    writer.add_uint32("general.quantization_version", 2)
    writer.add_uint32("general.file_type", 15)  # Q4_K_M / UD-Q4_K_XL base file_type

    # Architecture geometry (exact keys from ud_q4_k_xl_recipe.json & glm5next.cpp)
    writer.add_uint32(f"{arch}.block_count", BLOCK_COUNT)
    writer.add_uint32(f"{arch}.context_length", CONTEXT_LENGTH)
    writer.add_uint32(f"{arch}.embedding_length", N_EMBD)
    writer.add_uint32(f"{arch}.feed_forward_length", N_FF)
    writer.add_uint32(f"{arch}.attention.head_count", N_HEAD)
    writer.add_key_value(
        f"{arch}.attention.head_count_kv",
        HEAD_COUNT_KV,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.UINT32,
    )
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", RMS_EPS)
    writer.add_float32(f"{arch}.attention.layer_norm_epsilon", NORM_EPS)
    writer.add_uint32(f"{arch}.attention.q_lora_rank", Q_RANK)
    writer.add_uint32(f"{arch}.attention.kv_lora_rank", KV_RANK)
    writer.add_uint32(f"{arch}.rope.dimension_count", 0)
    writer.add_uint32(f"{arch}.attention.key_length", 512)
    writer.add_uint32(f"{arch}.attention.value_length", 512)
    writer.add_uint32(f"{arch}.attention.key_length_mla", MLA_K)
    writer.add_uint32(f"{arch}.attention.value_length_mla", MLA_V)

    # KDA / SSM
    writer.add_uint32(f"{arch}.ssm.conv_kernel", KDA_CONV_KERNEL)
    writer.add_uint32(f"{arch}.kda.head_dim", KDA_DIM)
    writer.add_float32(f"{arch}.kda.gate_lower_bound", KDA_GATE_LOWER_BOUND)

    # DSA Indexer
    writer.add_uint32(f"{arch}.attention.indexer.head_count", IDX_HEADS)
    writer.add_uint32(f"{arch}.attention.indexer.key_length", IDX_DIM)
    writer.add_uint32(f"{arch}.attention.indexer.top_k", IDX_TOP_K)
    writer.add_uint32(f"{arch}.attention.indexer.kpool", KPOOL)
    writer.add_bool(f"{arch}.attention.indexer.index_share_mtp", True)

    # Hyper-Connections
    writer.add_uint32(f"{arch}.hyper_connection.count", HC_MULT)
    writer.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", HC_SINKHORN_ITERS)
    writer.add_float32(f"{arch}.hyper_connection.epsilon", HC_EPS)

    # MoE + SwiGLU clamp + MTP
    writer.add_uint32(f"{arch}.vocab_size", VOCAB_SIZE)
    writer.add_uint32(f"{arch}.expert_count", N_EXPERT)
    writer.add_uint32(f"{arch}.expert_used_count", N_USED)
    writer.add_uint32(f"{arch}.expert_group_count", 1)
    writer.add_uint32(f"{arch}.expert_group_used_count", 1)
    writer.add_uint32(f"{arch}.expert_gating_func", 2)  # sigmoid
    writer.add_uint32(f"{arch}.expert_feed_forward_length", N_FF_EXP)
    writer.add_uint32(f"{arch}.expert_shared_feed_forward_length", N_FF_SHEXP)
    writer.add_uint32(f"{arch}.expert_shared_count", N_SHARED)
    writer.add_uint32(f"{arch}.leading_dense_block_count", len(DENSE_LAYERS))
    writer.add_float32(f"{arch}.expert_weights_scale", EXPERT_WEIGHTS_SCALE)
    writer.add_bool(f"{arch}.expert_weights_norm", EXPERT_WEIGHTS_NORM)
    writer.add_key_value(
        f"{arch}.swiglu_clamp_exp",
        [SWIGLU_LIMIT] * BLOCK_COUNT,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.FLOAT32,
    )
    writer.add_key_value(
        f"{arch}.swiglu_clamp_shexp",
        [SWIGLU_LIMIT] * BLOCK_COUNT,
        GGUFValueType.ARRAY,
        sub_type=GGUFValueType.FLOAT32,
    )
    writer.add_uint32(f"{arch}.nextn_predict_layers", N_NEXTN)

    # Minimal valid GPT-2 tokenizer metadata
    tokens = [f"tok_{i}" for i in range(VOCAB_SIZE - 4)] + [
        "<|endoftext|>",
        "<|bos|>",
        "<|eot|>",
        "<|eom|>",
    ]
    token_types = [1] * (VOCAB_SIZE - 4) + [3, 3, 3, 3]
    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "glm4")
    writer.add_key_value("tokenizer.ggml.tokens", tokens, GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
    writer.add_key_value("tokenizer.ggml.token_type", token_types, GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    writer.add_uint32("tokenizer.ggml.eos_token_id", VOCAB_SIZE - 4)
    writer.add_uint32("tokenizer.ggml.padding_token_id", VOCAB_SIZE - 4)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", VOCAB_SIZE - 4)
    writer.add_uint32("tokenizer.ggml.bos_token_id", VOCAB_SIZE - 3)
    writer.add_uint32("tokenizer.ggml.eot_token_id", VOCAB_SIZE - 2)
    writer.add_uint32("tokenizer.ggml.eom_token_id", VOCAB_SIZE - 1)


def generate_gguf(out_path: Path, lib_path: str, seed: int, n_threads: int) -> None:
    t0 = time.time()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantizer = GgmlQuantizer(lib_path=lib_path, n_threads=n_threads)
    specs = build_tensor_specs()

    writer = GGUFWriter(path=out_path, arch="glm5-next", use_temp_file=False)
    add_metadata(writer)

    type_counts: Counter[str] = Counter()
    total_tensor_bytes = 0
    for spec in specs:
        nbytes = spec.nrows * quantizer.row_bytes(spec.qt, spec.n_per_row)
        total_tensor_bytes += nbytes
        type_counts[spec.qt.name] += 1
        # Pass tensor_dtype=np.float32 so GGUFWriter preserves exact element np_shape
        # while recording raw_dtype=spec.qt and exact quantized nbytes.
        writer.add_tensor_info(
            spec.name,
            spec.np_shape,
            np.float32,
            nbytes,
            raw_dtype=spec.qt,
        )

    print(
        f"Generating {out_path} ({len(specs)} tensors, "
        f"{total_tensor_bytes / (1024**3):.2f} GiB payload, {n_threads} threads)..."
    )
    print("Quant type breakdown:", dict(sorted(type_counts.items())))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    written_bytes = 0
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for idx, spec in enumerate(specs, start=1):
            arr = spec.make_fn(seed, spec.name, pool)
            assert arr.shape == spec.np_shape, f"{spec.name}: got {arr.shape}, expected {spec.np_shape}"
            arr2d = np.ascontiguousarray(arr, dtype=np.float32).reshape(spec.nrows, spec.n_per_row)
            qbytes = quantizer.quantize_f32_rows(arr2d, spec.qt, pool=pool)
            writer.write_tensor_data(qbytes)
            written_bytes += qbytes.nbytes
            if idx % 30 == 0 or idx == len(specs):
                elapsed = time.time() - t0
                print(
                    f"  [{idx:3d}/{len(specs)}] {written_bytes / (1024**3):.2f} / "
                    f"{total_tensor_bytes / (1024**3):.2f} GiB ({elapsed:.1f}s)"
                )

    writer.close()
    dt = time.time() - t0
    file_size = out_path.stat().st_size
    print(f"Done in {dt:.2f}s -> {out_path} ({file_size / (1024**3):.3f} GiB, {file_size:,} bytes)")

    # Quick structural readback verification with GGUFReader
    reader = gguf.GGUFReader(str(out_path))
    assert len(reader.tensors) == len(specs), f"tensor count mismatch: {len(reader.tensors)} vs {len(specs)}"
    for rt, spec in zip(reader.tensors, specs):
        assert rt.name == spec.name, f"name mismatch: {rt.name} vs {spec.name}"
        assert tuple(int(x) for x in rt.shape) == spec.gguf_dims, (
            f"shape mismatch on {rt.name}: {tuple(rt.shape)} vs {spec.gguf_dims}"
        )
        assert rt.tensor_type == spec.qt, f"type mismatch on {rt.name}: {rt.tensor_type} vs {spec.qt}"
    print(f"GGUFReader verified: {len(reader.tensors)}/{len(specs)} tensors match exact names, dims, and quant types.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Create synthetic RED-SNOW-5.3-FLASH UD-Q4_K_XL test GGUF.")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/dlami/nvme/test_glm5_udq4kxl.gguf"),
        help="Output GGUF path",
    )
    ap.add_argument(
        "--libggml",
        type=str,
        default="/home/ubuntu/llama.cpp/build/bin/libggml-base.so",
        help="Path to libggml-base.so for ggml_quantize_chunk",
    )
    ap.add_argument("--seed", type=int, default=20261130, help="Deterministic RNG seed")
    ap.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 16,
        help="Number of CPU threads for parallel generation & quantization",
    )
    args = ap.parse_args()
    generate_gguf(args.out, args.libggml, args.seed, args.threads)


if __name__ == "__main__":
    main()
