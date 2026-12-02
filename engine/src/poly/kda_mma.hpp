// src/poly/kda_mma.hpp - H100-optimized Key-gated Delta Attention (KDA) kernels for GLM 5.3 Flash.
//
// Three components in namespace strata::poly:
//   1. kda_step_chunk_mma  : Overflow-free chunked Tensor-Core WY KDA prefill (BF16 hi+lo mma.sync.m16n8k16).
//   2. kda_step_decode_h100: High-occupancy split-head H100 KDA decode / speculative-verify kernel with
//                            vectorized __ldcs float4 state IO, Hopper cluster RMSNorm fusion, Hopper PDL,
//                            and sparse uint64_t snap_bits.
//   3. kda_conv_decode_h100: Spread-snapshot H100 causal depthwise conv1d (d_conv == 4) + SiLU with
//                            Hopper PDL and sparse uint64_t snap_bits.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Returns true if the current CUDA device can execute the KDA chunked Tensor-Core MMA kernel
/// for the given geometry (sm_80+, head_dim == 128, rows >= 32, lower_bound <= 0, no snapshots).
bool kda_mma_available(int head_dim, int n_head, int rows, float gate_lower_bound, bool has_snap = false);

/// Overflow-free chunked Tensor-Core WY KDA prefill (BF16 hi+lo exact MMA).
/// Does NOT allocate temporary memory and does NOT overwrite qkv or g1.
/// Returns true if the Tensor-Core kernel ran; returns false (with inputs untouched) when unsupported
/// (caller should fall back to kda_step_decode_h100 or legacy kda_state_kernel).
bool kda_step_chunk_mma(const float* qkv, const float* g1, const float* a, const float* beta,
                        float* s, const float* g2, const float* o_norm, float* out,
                        int head_dim, int n_head, int rows, float gate_lower_bound,
                        float norm_eps, void* stream,
                        float* snap = nullptr, size_t stride = 0, uint64_t snap_bits = 0);

/// High-occupancy H100 KDA decode / speculative-verify kernel.
/// Splits each head's value columns across multiple blocks to saturate all 132 H100 SMs,
/// keeps state in registers across `rows`, uses vectorized __ldcs float4 loads,
/// Hopper PDL (pdl_wait/pdl_trigger + launch_pdl), and sparse uint64_t snap_bits.
/// Returns true if executed (head_dim == 128); returns false otherwise for caller fallback.
bool kda_step_decode_h100(const float* qkv, const float* g1, const float* a, const float* beta,
                          float* s, const float* g2, const float* o_norm, float* out,
                          int head_dim, int n_head, int rows, float gate_lower_bound,
                          float norm_eps, void* stream,
                          float* snap = nullptr, size_t stride = 0, uint64_t snap_bits = 0);

/// Spread-snapshot H100 KDA causal depthwise conv1d (d_conv == 4) + SiLU.
/// Supports sparse uint64_t snap_bits (unlocking speculative windows up to 8+) and Hopper PDL.
void kda_conv_decode_h100(const float* proj, float* state,
                          const float* wq, const float* wk, const float* wv,
                          float* out, int d_inner, int rows, void* stream,
                          float* snap = nullptr, size_t stride = 0, uint64_t snap_bits = 0);

/// Unified H100 KDA step dispatcher:
///   - Prefill (head_dim == 128, rows >= 32, no snapshots, lower_bound <= 0): kda_step_chunk_mma
///   - Decode / verify (head_dim == 128): kda_step_decode_h100
///   - Unsupported head_dim != 128: returns false (caller falls back to legacy kda_step_kernel).
bool kda_step_h100(const float* qkv, const float* g1, const float* a, const float* beta,
                   float* s, const float* g2, const float* o_norm, float* out,
                   int head_dim, int n_head, int rows, float gate_lower_bound,
                   float norm_eps, void* stream,
                   float* snap = nullptr, size_t stride = 0, uint64_t snap_bits = 0);

// ---- Explicit tuning/benchmark variants (used by bench_h100/test_kda_mma.cu) ----

enum class KdaChunkConfig {
    Auto = 0,
    C32_V32 = 1,
    C32_V64 = 2,
    C64_V32 = 3,
    C64_V64 = 4,
    C32_V64_W16 = 5,
    C64_V64_W16 = 6,
};

enum class KdaDecodeConfig {
    Auto = 0,
    Split4_TwoLaunch = 1,   // S_SPLIT=4 (V_BLK=32, LANES=8), 2-launch PDL (state + kda_out)
    Split8_TwoLaunch = 2,   // S_SPLIT=8 (V_BLK=16, LANES=16), 2-launch PDL (state + kda_out)
    Split4_Cluster   = 3,   // S_SPLIT=4 (V_BLK=32, LANES=8), 1-launch Hopper cluster + PDL
    Split8_Cluster   = 4,   // S_SPLIT=8 (V_BLK=16, LANES=16), 1-launch Hopper cluster + PDL
    Split2_Cluster   = 5,   // S_SPLIT=2 (V_BLK=64, LANES=4), 1-launch Hopper cluster + PDL
    Split2_Hibana    = 6,   // S_SPLIT=2 (V_BLK=64, LANES=1, Hibana padded-SMEM load_rows), 2-launch PDL
};

bool kda_step_chunk_mma_cfg(const float* qkv, const float* g1, const float* a, const float* beta,
                            float* s, const float* g2, const float* o_norm, float* out,
                            int head_dim, int n_head, int rows, float gate_lower_bound,
                            float norm_eps, void* stream, KdaChunkConfig cfg);

bool kda_step_decode_h100_cfg(const float* qkv, const float* g1, const float* a, const float* beta,
                              float* s, const float* g2, const float* o_norm, float* out,
                              int head_dim, int n_head, int rows, float gate_lower_bound,
                              float norm_eps, void* stream,
                              float* snap, size_t stride, uint64_t snap_bits, KdaDecodeConfig cfg);

}  // namespace strata::poly
