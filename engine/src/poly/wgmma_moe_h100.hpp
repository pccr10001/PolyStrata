// src/poly/wgmma_moe_h100.hpp - Hopper sm_90a WGMMA FP16 magic-bias fused-dequant grouped MoE GEMM.
//
// Supports Q4_K (12), Q5_K (13), Q6_K (14), and Q8_0 (8) with K % 256 == 0 on NVIDIA H100 (sm_90).
// Decodes quantized weights on-the-fly into 128B-swizzled FP16 SMEM using exact 3-op PRMT+HSUB2+HFMA2
// magic-bias SIMD, overlapping decode & cp.async HBM fetches directly with asynchronous Hopper
// wgmma.mma_async.sync.aligned.m64n{32,64,128}k16.f32.f16.f16 (989 TFLOPS peak, 2 CTAs/SM).
// Uses exact power-of-2 per-row FP16 activation scaling (11-bit mantissa, zero overflow, strictly
// higher precision than INT8 activation quantization) folded into the epilogue with zero extra pass.
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::hibana {

/// True on H100 (sm_90) when compiled with sm_90a WGMMA support and STRATA_H100_WGMMA_MOE != "0".
bool wgmma_moe_h100_available() noexcept;

/// True when the Hopper WGMMA FP16 grouped kernel supports ggml type `ty` and row length `K`.
bool wgmma_moe_h100_takes(int ty, int K) noexcept;

/// Required buffer size in bytes for `x_f16_buf` / `h_f16_buf` holding `rows` rows of `K` elements.
size_t wgmma_moe_h100_f16_bytes(int64_t rows, int K) noexcept;

/// Quantize `rows` FP32 rows (`x[ids[r] * ld]` or `x[r * ld]`) into exact power-of-2 scaled FP16
/// layout `[rows][K]` half + `[rows]` float `back` inside `x_f16_buf` (`wgmma_moe_h100_f16_bytes`).
void wgmma_moe_h100_quant_f16(const float* x, const int32_t* ids, int64_t ld, int64_t rows, int K,
                              void* x_f16_buf, void* stream);

/// Fused SwiGLU + clamp (+ optional NVFP4 ExpertScales) + exact power-of-2 scaled FP16 conversion
/// writing `[rows][n_ff]` half + `[rows]` float `back` directly into `h_f16_buf` (`wgmma_moe_h100_f16_bytes`).
void wgmma_moe_h100_swiglu_f16(const float* gate_up, void* h_f16_buf, int n_ff, int rows, float limit,
                               void* stream, const ExpertScales* scales = nullptr);

/// Grouped MoE GEMM on Hopper WGMMA FP16 tensor cores.
/// Returns false if alignment/arch constraints are not met (caller falls back cleanly to Mmq).
bool wgmma_moe_h100_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K,
                            const void* x_f16_buf, int64_t total_rows, const int32_t* bounds,
                            int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                            void* stream, const int32_t* from = nullptr, const int64_t* at = nullptr);

}  // namespace strata::poly::hibana
