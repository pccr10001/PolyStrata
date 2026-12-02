// src/poly/hibana_opt.cu - Hibana GPU engine optimizations & H100 high-occupancy GLM micro-kernels.
//
// Standalone, CUDA-Graph-capturable CUDA implementation for namespace `strata::poly::hibana`.
// Compiles both inside PolyStrata CMake and standalone with `nvcc -O3 -arch=sm_90 -lcublas`.
#define STRATA_Q81_FASTMATH_DIV 1
#include "hibana_opt.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::poly::hibana {
namespace {

constexpr int kQ8K = 32;

// Exact GGUF / native_mmvq block layouts.
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4, "Q81Block layout mismatch");

struct Q80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2, "Q80Block layout mismatch");

// Hopper Programmatic Dependent Launch (PDL) intrinsics (no external symbols required).
#if defined(__HIPCC__)
#define HIBANA_PDL_RESTRICT __restrict__
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define HIBANA_PDL_RESTRICT __restrict__
#else
#define HIBANA_PDL_RESTRICT
#endif

__device__ __forceinline__ void pdl_wait() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

std::atomic<int>& pdl_flag() {
    static std::atomic<int> flag{[]() {
        const char* env = std::getenv("STRATA_HIBANA_PDL");
        return (env && env[0] && env[0] != '0') ? 1 : 0;
    }()};
    return flag;
}

template <typename... KArgs, typename... Args>
inline void launch_maybe_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                             cudaStream_t stream, bool use_pdl, Args&&... args) {
#if !defined(__HIPCC__) && CUDART_VERSION >= 12000
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        return;
    }
#endif
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

inline void ck_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline void ck_cuda_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline void ck_blas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cuBLAS error " + std::to_string(int(st)));
    }
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

__device__ __forceinline__ int warp_sum_int(int x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float subwarp_sum(float x, int lanes) {
    for (int o = lanes >> 1; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

// ============================================================================
// Component 1: Native BF16 Tensor-Core GEMM & Fast H100 BF16 GEMV
// ============================================================================

__global__ void f32_to_bf16_vec8_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t n8 = n >> 3;
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    uint4* __restrict__ o4 = reinterpret_cast<uint4*>(out);
    for (size_t i = tid; i < n8; i += stride) {
        const float4 a = x4[2 * i];
        const float4 b = x4[2 * i + 1];
        const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(a.x, a.y));
        const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(a.z, a.w));
        const __nv_bfloat162 h2 = __float22bfloat162_rn(make_float2(b.x, b.y));
        const __nv_bfloat162 h3 = __float22bfloat162_rn(make_float2(b.z, b.w));
        uint4 v;
        v.x = *reinterpret_cast<const uint32_t*>(&h0);
        v.y = *reinterpret_cast<const uint32_t*>(&h1);
        v.z = *reinterpret_cast<const uint32_t*>(&h2);
        v.w = *reinterpret_cast<const uint32_t*>(&h3);
        o4[i] = v;
    }
    const size_t tail_base = n8 << 3;
    for (size_t i = tail_base + tid; i < n; i += stride) {
        const __nv_bfloat16 h = __float2bfloat16_rn(x[i]);
        out[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

__global__ void f32_to_bf16_vec4_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t n4 = n >> 2;
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
    uint2* __restrict__ o2 = reinterpret_cast<uint2*>(out);
    for (size_t i = tid; i < n4; i += stride) {
        const float4 a = x4[i];
        const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(a.x, a.y));
        const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(a.z, a.w));
        uint2 v;
        v.x = *reinterpret_cast<const uint32_t*>(&h0);
        v.y = *reinterpret_cast<const uint32_t*>(&h1);
        o2[i] = v;
    }
    const size_t tail_base = n4 << 2;
    for (size_t i = tail_base + tid; i < n; i += stride) {
        const __nv_bfloat16 h = __float2bfloat16_rn(x[i]);
        out[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

__global__ void f32_to_bf16_scalar_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, size_t n) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        const __nv_bfloat16 h = __float2bfloat16_rn(x[i]);
        out[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

// Fast H100 BF16 GEMV: 1 sub-warp (LANES = 16 or 32) per output row, 4 warps/block (128 threads).
// Loads uint4 = 8 BF16s per streaming __ldcs; reuses weights across all R rows (1..8) with PDL prefetch.
template <int R, int LANES>
__global__ void __launch_bounds__(128) gemv_bf16_warp_u4_kernel(
    const uint16_t* __restrict__ w, const float* x_, float* y_,
    int n_in, int n_out, int rows_per_x, int groups, int rows) {
    const float* HIBANA_PDL_RESTRICT x = x_;
    float* HIBANA_PDL_RESTRICT y = y_;
    constexpr int kRowsPerWarp = 32 / LANES;
    constexpr int kRowsPerBlock = 4 * kRowsPerWarp;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane / LANES;
    const int sub_lane = lane % LANES;
    const int o = int(blockIdx.x) * kRowsPerBlock + warp * kRowsPerWarp + sub_row;
    if (o >= n_out) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    const int n8 = n_in >> 3;
    const uint4* __restrict__ w8 = reinterpret_cast<const uint4*>(w + size_t(o) * n_in);
    const int g = (groups == 1) ? 0 : (o / rows_per_x);
    const size_t x_row_stride = size_t(groups) * n_in;
    const float* x_base = x + size_t(g) * n_in;

    // Prefetch first weight vector before pdl_wait() (weights are constant!).
    uint4 w_cur = (sub_lane < n8) ? __ldcs(w8 + sub_lane) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int k = sub_lane; k < n8; k += LANES) {
        const uint4 w_use = w_cur;
        const int next_k = k + LANES;
        if (next_k < n8) w_cur = __ldcs(w8 + next_k);

        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&w_use);
        const float2 f0 = __bfloat1622float2(bh[0]);
        const float2 f1 = __bfloat1622float2(bh[1]);
        const float2 f2 = __bfloat1622float2(bh[2]);
        const float2 f3 = __bfloat1622float2(bh[3]);
        const size_t xoff = size_t(k) * 8;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float4* xr = reinterpret_cast<const float4*>(x_base + size_t(r) * x_row_stride + xoff);
                const float4 x0 = __ldg(xr);
                const float4 x1 = __ldg(xr + 1);
                acc[r] = fmaf(f0.x, x0.x, acc[r]);
                acc[r] = fmaf(f0.y, x0.y, acc[r]);
                acc[r] = fmaf(f1.x, x0.z, acc[r]);
                acc[r] = fmaf(f1.y, x0.w, acc[r]);
                acc[r] = fmaf(f2.x, x1.x, acc[r]);
                acc[r] = fmaf(f2.y, x1.y, acc[r]);
                acc[r] = fmaf(f3.x, x1.z, acc[r]);
                acc[r] = fmaf(f3.y, x1.w, acc[r]);
            }
        }
    }

    pdl_trigger();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = subwarp_sum(acc[r], LANES);
            if (sub_lane == 0) y[size_t(r) * n_out + o] = s;
        }
    }
}

// High-occupancy block-per-row BF16 GEMV for n_out <= 1024 and large n_in >= 1024:
// e.g. ssm_beta [32, 4096], ssm_f_a [128, 4096], indexer.attn_k [128, 4096], attn_kv_a_mqa [512, 4096].
template <int R, int THREADS>
__global__ void __launch_bounds__(THREADS) gemv_bf16_block_u4_kernel(
    const uint16_t* __restrict__ w, const float* x_, float* y_,
    int n_in, int n_out, int rows_per_x, int groups, int rows) {
    const float* HIBANA_PDL_RESTRICT x = x_;
    float* HIBANA_PDL_RESTRICT y = y_;
    constexpr int kWarps = THREADS / 32;
    __shared__ float s_part[kWarps][R];

    const int o = int(blockIdx.x);
    if (o >= n_out) {
        pdl_wait();
        pdl_trigger();
        return;
    }

    const int tid = int(threadIdx.x);
    const int n8 = n_in >> 3;
    const uint4* __restrict__ w8 = reinterpret_cast<const uint4*>(w + size_t(o) * n_in);
    const int g = (groups == 1) ? 0 : (o / rows_per_x);
    const size_t x_row_stride = size_t(groups) * n_in;
    const float* x_base = x + size_t(g) * n_in;

    uint4 w_cur = (tid < n8) ? __ldcs(w8 + tid) : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int k = tid; k < n8; k += THREADS) {
        const uint4 w_use = w_cur;
        const int next_k = k + THREADS;
        if (next_k < n8) w_cur = __ldcs(w8 + next_k);

        const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&w_use);
        const float2 f0 = __bfloat1622float2(bh[0]);
        const float2 f1 = __bfloat1622float2(bh[1]);
        const float2 f2 = __bfloat1622float2(bh[2]);
        const float2 f3 = __bfloat1622float2(bh[3]);
        const size_t xoff = size_t(k) * 8;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float4* xr = reinterpret_cast<const float4*>(x_base + size_t(r) * x_row_stride + xoff);
                const float4 x0 = __ldg(xr);
                const float4 x1 = __ldg(xr + 1);
                acc[r] = fmaf(f0.x, x0.x, acc[r]);
                acc[r] = fmaf(f0.y, x0.y, acc[r]);
                acc[r] = fmaf(f1.x, x0.z, acc[r]);
                acc[r] = fmaf(f1.y, x0.w, acc[r]);
                acc[r] = fmaf(f2.x, x1.x, acc[r]);
                acc[r] = fmaf(f2.y, x1.y, acc[r]);
                acc[r] = fmaf(f3.x, x1.z, acc[r]);
                acc[r] = fmaf(f3.y, x1.w, acc[r]);
            }
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (lane == 0) s_part[warp][r] = s;
        }
    }
    __syncthreads();
    pdl_trigger();
    if (tid < rows) {
        float sum = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < kWarps; ++w_i) sum += s_part[w_i][tid];
        y[size_t(tid) * n_out + o] = sum;
    }
}

// Generic fallback BF16 GEMV for arbitrary alignment / n_in not divisible by 8.
template <int R>
__global__ void __launch_bounds__(128) gemv_bf16_generic_kernel(
    const uint16_t* __restrict__ w, const float* x_, float* y_,
    int n_in, int n_out, int rows_per_x, int groups, int rows) {
    const float* HIBANA_PDL_RESTRICT x = x_;
    float* HIBANA_PDL_RESTRICT y = y_;
    pdl_wait();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = int(blockIdx.x) * 4 + warp;
    if (o >= n_out) {
        pdl_trigger();
        return;
    }
    const uint16_t* wr = w + size_t(o) * n_in;
    const int g = (groups == 1) ? 0 : (o / rows_per_x);
    const size_t x_row_stride = size_t(groups) * n_in;
    const size_t x_group_off = size_t(g) * n_in;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        const float wv = __uint_as_float(uint32_t(wr[i]) << 16);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) acc[r] = fmaf(wv, x[size_t(r) * x_row_stride + x_group_off + i], acc[r]);
        }
    }
    pdl_trigger();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (lane == 0) y[size_t(r) * n_out + o] = s;
        }
    }
}

template <int R>
void dispatch_gemv_bf16_r(const uint16_t* w, const float* x, float* y,
                          int n_in, int n_out, int rows_per_x, int groups, int rows,
                          cudaStream_t s, bool use_pdl) {
    const bool aligned_u4 = (n_in % 8 == 0) &&
                            (((uintptr_t) w & 15) == 0) &&
                            (((uintptr_t) x & 15) == 0) &&
                            (((size_t(groups) * n_in) % 4) == 0);
    if (!aligned_u4) {
        launch_maybe_pdl(gemv_bf16_generic_kernel<R>, dim3((unsigned) ((n_out + 3) / 4)), dim3(128), 0, s, use_pdl,
                         w, x, y, n_in, n_out, rows_per_x, groups, rows);
        return;
    }
    if (n_out <= 1024 && n_in >= 1024) {
        if (n_out <= 64 && n_in >= 2048) {
            launch_maybe_pdl(gemv_bf16_block_u4_kernel<R, 512>, dim3((unsigned) n_out), dim3(512), 0, s, use_pdl,
                             w, x, y, n_in, n_out, rows_per_x, groups, rows);
        } else if (n_out <= 512) {
            launch_maybe_pdl(gemv_bf16_block_u4_kernel<R, 256>, dim3((unsigned) n_out), dim3(256), 0, s, use_pdl,
                             w, x, y, n_in, n_out, rows_per_x, groups, rows);
        } else {
            launch_maybe_pdl(gemv_bf16_block_u4_kernel<R, 128>, dim3((unsigned) n_out), dim3(128), 0, s, use_pdl,
                             w, x, y, n_in, n_out, rows_per_x, groups, rows);
        }
        return;
    }
    if (n_in <= 128) {
        constexpr int kLanes = 16;
        constexpr int kRowsPerBlk = 4 * (32 / kLanes);
        launch_maybe_pdl(gemv_bf16_warp_u4_kernel<R, kLanes>, dim3((unsigned) ((n_out + kRowsPerBlk - 1) / kRowsPerBlk)),
                         dim3(128), 0, s, use_pdl, w, x, y, n_in, n_out, rows_per_x, groups, rows);
    } else {
        constexpr int kLanes = 32;
        constexpr int kRowsPerBlk = 4;
        launch_maybe_pdl(gemv_bf16_warp_u4_kernel<R, kLanes>, dim3((unsigned) ((n_out + kRowsPerBlk - 1) / kRowsPerBlk)),
                         dim3(128), 0, s, use_pdl, w, x, y, n_in, n_out, rows_per_x, groups, rows);
    }
}

// ============================================================================
// Component 2: Fused H100 Hyper-Connections + RMSNorm + Q8_1 Quantization
// ============================================================================

// High-occupancy Split-K hc_mix for small rows (1..8):
// 8 groups of 3 fn rows x 16 K-splits = 128 blocks (1 full wave on 132-SM H100!).
// Group 0 also accumulates r . r using the exact same r float4s already in registers!
// Zero atomics, zero memset, deterministic partial output in `mix_part`.
template <int R>
__global__ void __launch_bounds__(128) hc_mix_splitk_kernel(
    const float* r_, const float* __restrict__ fn, float* mix_part_,
    int width, int rows) {
    const float* HIBANA_PDL_RESTRICT r = r_;
    float* HIBANA_PDL_RESTRICT mix_part = mix_part_;
    pdl_wait();

    __shared__ float s_part[4][4][R]; // [warp][output 0..3][row]
    const int g = int(blockIdx.x);    // 0..7 (3 fn rows each = 24 total)
    const int sp = int(blockIdx.y);   // 0..kHcSplitK-1
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int o0 = 3 * g;
    const int o1 = o0 + 1;
    const int o2 = o0 + 2;
    const int w4 = width >> 2;
    const int chunk4 = (w4 + kHcSplitK - 1) / kHcSplitK;
    const int k_beg = sp * chunk4;
    const int k_end = min(w4, k_beg + chunk4);

    const float4* __restrict__ f0 = reinterpret_cast<const float4*>(fn + size_t(o0) * width);
    const float4* __restrict__ f1 = reinterpret_cast<const float4*>(fn + size_t(o1) * width);
    const float4* __restrict__ f2 = reinterpret_cast<const float4*>(fn + size_t(o2) * width);

    float a0[R], a1[R], a2[R], asq[R];
#pragma unroll
    for (int t = 0; t < R; ++t) {
        a0[t] = 0.0f;
        a1[t] = 0.0f;
        a2[t] = 0.0f;
        asq[t] = 0.0f;
    }

    for (int k = k_beg + tid; k < k_end; k += 128) {
        const float4 w0 = __ldcs(f0 + k);
        const float4 w1 = __ldcs(f1 + k);
        const float4 w2 = __ldcs(f2 + k);
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if (t < rows) {
                const float4 rv = __ldg(reinterpret_cast<const float4*>(r + size_t(t) * width) + k);
                a0[t] = fmaf(w0.x, rv.x, fmaf(w0.y, rv.y, fmaf(w0.z, rv.z, fmaf(w0.w, rv.w, a0[t]))));
                a1[t] = fmaf(w1.x, rv.x, fmaf(w1.y, rv.y, fmaf(w1.z, rv.z, fmaf(w1.w, rv.w, a1[t]))));
                a2[t] = fmaf(w2.x, rv.x, fmaf(w2.y, rv.y, fmaf(w2.z, rv.z, fmaf(w2.w, rv.w, a2[t]))));
                if (g == 0) {
                    asq[t] = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, asq[t]))));
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < R; ++t) {
        if (t < rows) {
            const float s0 = warp_sum(a0[t]);
            const float s1 = warp_sum(a1[t]);
            const float s2 = warp_sum(a2[t]);
            if (lane == 0) {
                s_part[warp][0][t] = s0;
                s_part[warp][1][t] = s1;
                s_part[warp][2][t] = s2;
            }
            if (g == 0) {
                const float s3 = warp_sum(asq[t]);
                if (lane == 0) s_part[warp][3][t] = s3;
            }
        }
    }
    __syncthreads();
    pdl_trigger();

    const int n_out_g = (g == 0) ? 4 : 3;
    const int total_writes = n_out_g * rows;
    if (tid < total_writes) {
        const int t = tid / n_out_g;
        const int m = tid % n_out_g;
        const float sum = (s_part[0][m][t] + s_part[1][m][t]) + (s_part[2][m][t] + s_part[3][m][t]);
        const int o = (m < 3) ? (o0 + m) : kHcMix;
        mix_part[(size_t(t) * (kHcMix + 1) + o) * kHcSplitK + sp] = sum;
    }
}

// Direct vectorized non-split fallback when mix_part is not supplied.
__global__ void __launch_bounds__(256) hc_mix_direct_vec4_kernel(
    const float* __restrict__ r, const float* __restrict__ fn, float* __restrict__ mix, int width) {
    __shared__ float part[8];
    const int o = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(r + size_t(row) * width);
    const int w4 = width >> 2;
    float acc = 0.0f;
    if (o < kHcMix) {
        const float4* __restrict__ f4 = reinterpret_cast<const float4*>(fn + size_t(o) * width);
        for (int i = tid; i < w4; i += 256) {
            const float4 rv = __ldg(r4 + i);
            const float4 fv = __ldcs(f4 + i);
            acc = fmaf(fv.x, rv.x, fmaf(fv.y, rv.y, fmaf(fv.z, rv.z, fmaf(fv.w, rv.w, acc))));
        }
    } else {
        for (int i = tid; i < w4; i += 256) {
            const float4 rv = __ldg(r4 + i);
            acc = fmaf(rv.x, rv.x, fmaf(rv.y, rv.y, fmaf(rv.z, rv.z, fmaf(rv.w, rv.w, acc))));
        }
    }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += part[k];
        mix[size_t(row) * (kHcMix + 1) + o] = s;
    }
}

// Vectorized row norm-squared writer into mix[row * 25 + 24] after cuBLAS GEMM for rows >= 4.
__global__ void __launch_bounds__(512) hc_row_norm_sq_kernel(
    const float* __restrict__ r, float* __restrict__ mix, int width) {
    __shared__ float part[16];
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int w4 = width >> 2;
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(r + size_t(row) * width);
    float acc = 0.0f;
    for (int i = tid; i < w4; i += 512) {
        const float4 v = __ldg(r4 + i);
        acc = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, acc))));
    }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) part[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) s += part[k];
        mix[size_t(row) * (kHcMix + 1) + kHcMix] = s;
    }
}

// Fused hc_read + 16-lane parallel Sinkhorn-Knopp + stream mix + RMSNorm + Q8_1 quant in registers.
// 1 block of 1024 threads (32 warps) per token; holds up to 4096 elems (4/thread) entirely in registers!
__global__ void __launch_bounds__(1024, 1) hc_read_norm_q8_kernel(
    const float* r_, float* mix_, const float* mix_part_, int reduce_part,
    const float* __restrict__ scale, const float* __restrict__ base, const float* __restrict__ norm_w,
    float* hcw_, float* cur_, float* xn_, Q81Block* xq_,
    int n_embd, float norm_eps, float hc_eps, int iters) {
    const float* HIBANA_PDL_RESTRICT r = r_;
    float* HIBANA_PDL_RESTRICT mix = mix_;
    const float* HIBANA_PDL_RESTRICT mix_part = mix_part_;
    float* HIBANA_PDL_RESTRICT hcw = hcw_;
    float* HIBANA_PDL_RESTRICT cur = cur_;
    float* HIBANA_PDL_RESTRICT xn = xn_;
    Q81Block* HIBANA_PDL_RESTRICT xq = xq_;

    pdl_wait();

    __shared__ float s_mix[kHcMix + 1];
    __shared__ float s_pre[kHc];
    __shared__ float s_part[32];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* r_row = r + size_t(row) * kHc * n_embd;
    float* mix_row = mix ? (mix + size_t(row) * (kHcMix + 1)) : nullptr;
    float* hcw_row = hcw + size_t(row) * kHcWeights;
    float* cur_row = cur ? (cur + size_t(row) * n_embd) : nullptr;
    float* xn_row = xn ? (xn + size_t(row) * n_embd) : nullptr;
    Q81Block* xq_row = xq ? (xq + size_t(row) * (n_embd / kQ8K)) : nullptr;

    // Warp 0: reduce split-K partials (if any) + 16-lane parallel 4x4 Sinkhorn-Knopp!
    if (warp == 0) {
        if (lane <= kHcMix) {
            float mv = 0.0f;
            if (reduce_part) {
                const float* mp = mix_part + (size_t(row) * (kHcMix + 1) + lane) * kHcSplitK;
#pragma unroll
                for (int s = 0; s < kHcSplitK; ++s) mv += mp[s];
                if (mix_row) mix_row[lane] = mv;
            } else {
                mv = mix_row[lane];
            }
            s_mix[lane] = mv;
        }
        __syncwarp();

        float rs = 0.0f;
        if (lane == 0) {
            rs = 1.0f / sqrtf(s_mix[kHcMix] / float(kHc * n_embd) + norm_eps);
        }
        rs = __shfl_sync(0xffffffffu, rs, 0);

        float sc_lane = (lane < 3) ? scale[lane] : 0.0f;
        const float sc0 = __shfl_sync(0xffffffffu, sc_lane, 0);
        const float sc1 = __shfl_sync(0xffffffffu, sc_lane, 1);
        const float sc2 = __shfl_sync(0xffffffffu, sc_lane, 2);

        if (lane < kHc) {
            s_pre[lane] = sigmoidf(s_mix[lane] * rs * sc0 + base[lane]) + hc_eps;
            hcw_row[lane] = 2.0f * sigmoidf(s_mix[kHc + lane] * rs * sc1 + base[kHc + lane]);
        }

        // Lanes 0..15 execute 4x4 Sinkhorn-Knopp in parallel (k = dst + 4 * src).
        if (lane < 16) {
            constexpr uint32_t kMask16 = 0x0000ffffu;
            const int dst = lane & 3;
            const int src = lane >> 2;
            const int row_base = src << 2;

            float val = s_mix[2 * kHc + lane] * rs * sc2 + base[2 * kHc + lane];

            // Softmax over dst within each src row (lanes row_base + {0,1,2,3}).
            float mx = val;
            mx = fmaxf(mx, __shfl_xor_sync(kMask16, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(kMask16, mx, 2));
            val = expf(val - mx);
            {
                const float v0 = __shfl_sync(kMask16, val, row_base + 0);
                const float v1 = __shfl_sync(kMask16, val, row_base + 1);
                const float v2 = __shfl_sync(kMask16, val, row_base + 2);
                const float v3 = __shfl_sync(kMask16, val, row_base + 3);
                const float inv = 1.0f / (((v0 + v1) + v2) + v3);
                val = val * inv + hc_eps;
            }

            // First comb_norm_cols (sum over src for each dst).
            {
                const float c0 = __shfl_sync(kMask16, val, dst + 0);
                const float c1 = __shfl_sync(kMask16, val, dst + 4);
                const float c2 = __shfl_sync(kMask16, val, dst + 8);
                const float c3 = __shfl_sync(kMask16, val, dst + 12);
                val *= 1.0f / ((((hc_eps + c0) + c1) + c2) + c3);
            }

            // Remaining (iters - 1) Sinkhorn iterations: norm_rows then norm_cols.
            for (int it = 1; it < iters; ++it) {
                {
                    const float r0 = __shfl_sync(kMask16, val, row_base + 0);
                    const float r1 = __shfl_sync(kMask16, val, row_base + 1);
                    const float r2 = __shfl_sync(kMask16, val, row_base + 2);
                    const float r3 = __shfl_sync(kMask16, val, row_base + 3);
                    val *= 1.0f / ((((hc_eps + r0) + r1) + r2) + r3);
                }
                {
                    const float c0 = __shfl_sync(kMask16, val, dst + 0);
                    const float c1 = __shfl_sync(kMask16, val, dst + 4);
                    const float c2 = __shfl_sync(kMask16, val, dst + 8);
                    const float c3 = __shfl_sync(kMask16, val, dst + 12);
                    val *= 1.0f / ((((hc_eps + c0) + c1) + c2) + c3);
                }
            }
            hcw_row[kHc + lane] = val;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0];
    const float p1 = s_pre[1];
    const float p2 = s_pre[2];
    const float p3 = s_pre[3];
    const int nb = n_embd >> 5;

    if (n_embd <= 4096) {
        // Fast path: every thread keeps its <= 4 mixed stream values right in registers!
        float c_reg[4];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = warp + k * 32;
            if (b < nb) {
                const int i = (b << 5) + lane;
                float s = 0.0f;
                s += r_row[size_t(0) * n_embd + i] * p0;
                s += r_row[size_t(1) * n_embd + i] * p1;
                s += r_row[size_t(2) * n_embd + i] * p2;
                s += r_row[size_t(3) * n_embd + i] * p3;
                c_reg[k] = s;
                if (cur_row) cur_row[i] = s;
                ss += s * s;
            }
        }
        ss = warp_sum(ss);
        if (lane == 0) s_part[warp] = ss;
        __syncthreads();

        float total_ss = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < 32; ++w_i) total_ss += s_part[w_i];
        const float rms_scale = 1.0f / sqrtf(total_ss / float(n_embd) + norm_eps);

        // Trigger dependent projections so they can start prefetching weights while we write xn & xq.
        pdl_trigger();

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = warp + k * 32;
            if (b < nb) {
                const int i = (b << 5) + lane;
                const float xi = norm_w ? (c_reg[k] * rms_scale * norm_w[i]) : (c_reg[k] * rms_scale);
                if (xn_row) xn_row[i] = xi;
                if (xq_row) {
                    const float amax = warp_max(fabsf(xi));
                    const float bsum = warp_sum(xi);
                    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
                    xq_row[b].qs[lane] = q;
                    if (lane == 0) xq_row[b].ds = strata::kernels::q8_1_ds(d, bsum);
                }
            }
        }
    } else {
        // General fallback for n_embd > 4096 (uses cur_row or re-reads r_row if cur_row is null).
        float ss = 0.0f;
        for (int b = warp; b < nb; b += 32) {
            const int i = (b << 5) + lane;
            float s = 0.0f;
            s += r_row[size_t(0) * n_embd + i] * p0;
            s += r_row[size_t(1) * n_embd + i] * p1;
            s += r_row[size_t(2) * n_embd + i] * p2;
            s += r_row[size_t(3) * n_embd + i] * p3;
            if (cur_row) cur_row[i] = s;
            ss += s * s;
        }
        ss = warp_sum(ss);
        if (lane == 0) s_part[warp] = ss;
        __syncthreads();

        float total_ss = 0.0f;
#pragma unroll
        for (int w_i = 0; w_i < 32; ++w_i) total_ss += s_part[w_i];
        const float rms_scale = 1.0f / sqrtf(total_ss / float(n_embd) + norm_eps);
        pdl_trigger();

        for (int b = warp; b < nb; b += 32) {
            const int i = (b << 5) + lane;
            float s = cur_row ? cur_row[i]
                              : (r_row[size_t(0) * n_embd + i] * p0 + r_row[size_t(1) * n_embd + i] * p1 +
                                 r_row[size_t(2) * n_embd + i] * p2 + r_row[size_t(3) * n_embd + i] * p3);
            const float xi = norm_w ? (s * rms_scale * norm_w[i]) : (s * rms_scale);
            if (xn_row) xn_row[i] = xi;
            if (xq_row) {
                const float amax = warp_max(fabsf(xi));
                const float bsum = warp_sum(xi);
                const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
                xq_row[b].qs[lane] = q;
                if (lane == 0) xq_row[b].ds = strata::kernels::q8_1_ds(d, bsum);
            }
        }
    }
}

// ============================================================================
// Component 3: Residency-Aware Budgeted Expert Sharing Router (Hibana #26)
// ============================================================================

// Exact mode (bit-identical to kernels.cu route_kernel with gate=1, in_scale=1, escale=null).
template <int PER>
__global__ void route_exact_1blk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const void* const* __restrict__ slots,
    int n_expert, int n_used, int rows, bool norm, float w_scale,
    int32_t* __restrict__ ids, float* __restrict__ w, int32_t* __restrict__ out_cold_count) {
    const int row = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    __shared__ uint32_t s_cold_mask[16];
    if (out_cold_count && int(threadIdx.x) < 16) s_cold_mask[threadIdx.x] = 0u;
    if (out_cold_count) __syncthreads();

    if (row < rows) {
        const float* lg = logits + size_t(row) * n_expert;
        float p[PER], pick[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * 32;
            const float x = (e < n_expert) ? lg[e] : -INFINITY;
            p[k] = 1.0f / (1.0f + expf(-x));
            pick[k] = (e < n_expert) ? (p[k] + (bias ? bias[e] : 0.0f)) : -INFINITY;
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                if (pick[k] > best) {
                    best = pick[k];
                    at = lane + k * 32;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffffu, best, o, 32);
                const int a = __shfl_xor_sync(0xffffffffu, at, o, 32);
                if (b > best || (b == best && a < at)) {
                    best = b;
                    at = a;
                }
            }
            float pw = 0.0f;
            if (at < n_expert) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    if (lane + k * 32 == at) {
                        pw = p[k];
                        pick[k] = -INFINITY;
                    }
                }
                pw = __shfl_sync(0xffffffffu, pw, at & 31, 32);
            } else {
                at = j % n_expert;
                pw = 0.0f;
            }
            sum += pw;
            if (lane == j) {
                mine = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            float v = mine;
            if (norm) v /= fmaxf(sum, kMinWeightSum);
            if (w_scale != 0.0f) v *= w_scale;
            ids[size_t(row) * n_used + lane] = my_id;
            w[size_t(row) * n_used + lane] = v;
            if (out_cold_count && slots && my_id < n_expert && slots[my_id] == nullptr) {
                atomicOr(&s_cold_mask[my_id >> 5], 1u << (my_id & 31));
            }
        }
    }
    if (out_cold_count) {
        __syncthreads();
        if (threadIdx.x == 0) {
            int cnt = 0;
            for (int i = 0; i < 16; ++i) cnt += __popc(s_cold_mask[i]);
            *out_cold_count = cnt;
        }
    }
}

// 1-block 512-thread residency-aware budgeted expert sharing router (Hibana #26).
// Zero global scratch, zero atomics, 100% deterministic and CUDA-Graph capturable.
template <int PER>
__global__ void __launch_bounds__(512) route_budget_1blk_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    const void* const* __restrict__ slots,
    int n_expert, int n_used, int rows, bool norm, float w_scale,
    int cold_cap, int guarantee,
    int32_t* __restrict__ ids, float* __restrict__ w, int32_t* __restrict__ out_cold_count) {
    __shared__ int32_t s_top_id[kMaxRouteRows][kMaxRouteUsed];
    __shared__ float s_top_prob[kMaxRouteRows][kMaxRouteUsed];
    __shared__ float s_cold_score[kMaxRouteExperts];
    __shared__ uint32_t s_cand_mask[16];
    __shared__ uint32_t s_sel_mask[16];
    __shared__ int32_t s_guar_cnt[16];
    __shared__ int32_t s_cand_cnt[16];

    const int tid = int(threadIdx.x); // 0..511
    const int warp = tid >> 5;        // 0..15 (1 warp per row)
    const int lane = tid & 31;        // 0..31

    // Registers kept alive across Phase 1 -> Phase 3 for warp `row = warp`.
    float p[PER];
    float pick_orig[PER];

    // Phase 1: Each warp `row < rows` evaluates sigmoid + bias and records its unconstrained top-n_used.
    if (warp < rows) {
        const float* lg = logits + size_t(warp) * n_expert;
        float pick[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * 32;
            const float x = (e < n_expert) ? lg[e] : -INFINITY;
            p[k] = 1.0f / (1.0f + expf(-x));
            pick_orig[k] = (e < n_expert) ? (p[k] + (bias ? bias[e] : 0.0f)) : -INFINITY;
            pick[k] = pick_orig[k];
        }
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                if (pick[k] > best) {
                    best = pick[k];
                    at = lane + k * 32;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffffu, best, o, 32);
                const int a = __shfl_xor_sync(0xffffffffu, at, o, 32);
                if (b > best || (b == best && a < at)) {
                    best = b;
                    at = a;
                }
            }
            float pw = 0.0f;
            if (at < n_expert) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    if (lane + k * 32 == at) {
                        pw = p[k];
                        pick[k] = -INFINITY;
                    }
                }
                pw = __shfl_sync(0xffffffffu, pw, at & 31, 32);
            } else {
                at = j % n_expert;
                pw = 0.0f;
            }
            if (lane == 0) {
                s_top_id[warp][j] = at;
                s_top_prob[warp][j] = pw;
            }
        }
    }
    __syncthreads();

    // Phase 2: All 512 threads (1 thread per expert) deterministically score cold experts & select bitmask.
    const bool valid = (tid < n_expert);
    const bool is_res = valid && (slots[tid] != nullptr);
    float batch_score = 0.0f;
    bool is_guar = false;
    if (valid && !is_res) {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < n_used; ++j) {
                if (s_top_id[r][j] == tid) {
                    batch_score += s_top_prob[r][j];
                    if (j < guarantee) is_guar = true;
                }
            }
        }
    }
    const bool is_guar_cold = valid && !is_res && is_guar;
    const bool is_cand = valid && !is_res && !is_guar && (batch_score > 0.0f);
    bool in_set = valid && (is_res || is_guar);
    s_cold_score[tid] = is_cand ? batch_score : -1.0f;

    const uint32_t g_ballot = __ballot_sync(0xffffffffu, is_guar_cold);
    const uint32_t c_ballot = __ballot_sync(0xffffffffu, is_cand);
    if (lane == 0) {
        s_guar_cnt[warp] = __popc(g_ballot);
        s_cand_cnt[warp] = __popc(c_ballot);
        s_cand_mask[warp] = c_ballot;
    }
    __syncthreads();

    int guar_total = 0;
    int cand_total = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        guar_total += s_guar_cnt[i];
        cand_total += s_cand_cnt[i];
    }
    const int rem = max(0, cold_cap - guar_total);
    if (is_cand && rem > 0) {
        int ahead = 0;
#pragma unroll
        for (int w_i = 0; w_i < 16; ++w_i) {
            uint32_t m = s_cand_mask[w_i];
            while (m) {
                const int bit = __ffs(m) - 1;
                m &= (m - 1u);
                const int e = (w_i << 5) + bit;
                const float se = s_cold_score[e];
                if (se > batch_score || (se == batch_score && e < tid)) ++ahead;
            }
        }
        if (ahead < rem) in_set = true;
    }

    const uint32_t sel_word = __ballot_sync(0xffffffffu, in_set);
    if (lane == 0) s_sel_mask[warp] = sel_word;
    if (tid == 0 && out_cold_count) {
        *out_cold_count = guar_total + min(rem, cand_total);
    }
    __syncthreads();

    // Phase 3: Each warp `row < rows` selects its top-n_used from the residency + budgeted bitmask & renormalizes.
    if (warp < rows) {
        float pick[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int e = lane + k * 32;
            const bool ok = (e < n_expert) && (((s_sel_mask[e >> 5] >> (e & 31)) & 1u) != 0u);
            pick[k] = ok ? pick_orig[k] : -INFINITY;
        }
        float sum = 0.0f, mine = 0.0f;
        int my_id = 0;
        int first_id = s_top_id[warp][0];
        if (first_id < 0 || first_id >= n_expert) first_id = 0;
        for (int j = 0; j < n_used; ++j) {
            float best = -INFINITY;
            int at = n_expert;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                if (pick[k] > best) {
                    best = pick[k];
                    at = lane + k * 32;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float b = __shfl_xor_sync(0xffffffffu, best, o, 32);
                const int a = __shfl_xor_sync(0xffffffffu, at, o, 32);
                if (b > best || (b == best && a < at)) {
                    best = b;
                    at = a;
                }
            }
            float pw = 0.0f;
            if (best > -INFINITY && at < n_expert) {
#pragma unroll
                for (int k = 0; k < PER; ++k) {
                    if (lane + k * 32 == at) {
                        pw = p[k];
                        pick[k] = -INFINITY;
                    }
                }
                pw = __shfl_sync(0xffffffffu, pw, at & 31, 32);
                if (j == 0) first_id = at;
            } else {
                // Edge case: fewer than n_used total experts in bitmask -> repeat first_id at weight 0 (no new fetch).
                at = first_id;
                pw = 0.0f;
            }
            sum += pw;
            if (lane == j) {
                mine = pw;
                my_id = at;
            }
        }
        if (lane < n_used) {
            float v = mine;
            if (norm) v /= fmaxf(sum, kMinWeightSum);
            if (w_scale != 0.0f) v *= w_scale;
            ids[size_t(warp) * n_used + lane] = my_id;
            w[size_t(warp) * n_used + lane] = v;
        }
    }
}

// ============================================================================
// Component 4: Split-Plan `far_plan_split` & Multi-Stream Overlap `far_pull_h100`
// ============================================================================

__global__ void __launch_bounds__(256) far_plan_split_kernel(
    const void* const* __restrict__ slots, const void* const* __restrict__ far,
    const int32_t* __restrict__ ids, int rr, int n_expert,
    uint8_t* stage, size_t stride,
    void** __restrict__ tab, FarFetch* __restrict__ fetch, int32_t* __restrict__ fetch_count,
    IdsGroups* __restrict__ hit_grp, IdsGroups* __restrict__ miss_grp,
    int32_t* __restrict__ hit_slots, int32_t* __restrict__ hit_count,
    int32_t* __restrict__ miss_slots, int32_t* __restrict__ miss_count) {
    __shared__ int32_t se[64];
    __shared__ uint8_t s_grp[64];
    __shared__ uint32_t s_um[2], s_hl[2], s_ml[2], s_hb[2], s_mb[2];

    const int tid = int(threadIdx.x);
    if (tab) {
        for (int e = tid; e < n_expert; e += 256) {
            tab[e] = const_cast<void*>(slots[e]);
        }
    }
    if (tid < 64) {
        se[tid] = (tid < rr) ? ids[tid] : -1;
    }
    __syncthreads();

    int prev = 0;
    int lead = tid;
    int32_t e = -1;
    bool is_hit = false;
    bool is_miss = false;
    bool unique_miss = false;
    bool hit_lead = false;
    bool miss_lead = false;

    if (tid < 64) {
        e = se[tid];
        const bool valid = (tid < rr) && (e >= 0) && (e < n_expert);
        is_hit = valid && (slots[e] != nullptr);
        is_miss = valid && (slots[e] == nullptr);
        if (valid) {
            for (int k = 0; k < tid; ++k) {
                if (se[k] == e) {
                    if ((prev & 7) == 0) lead = k;
                    ++prev;
                }
            }
            if ((prev & 7) == 0) lead = tid;
        }
        unique_miss = is_miss && (prev == 0);
        hit_lead = is_hit && ((prev & 7) == 0);
        miss_lead = is_miss && ((prev & 7) == 0);

        const int w = tid >> 5;
        const int lane = tid & 31;
        const uint32_t b_um = __ballot_sync(0xffffffffu, unique_miss);
        const uint32_t b_hl = __ballot_sync(0xffffffffu, hit_lead);
        const uint32_t b_ml = __ballot_sync(0xffffffffu, miss_lead);
        const uint32_t b_hb = __ballot_sync(0xffffffffu, is_hit);
        const uint32_t b_mb = __ballot_sync(0xffffffffu, is_miss);
        if (lane == 0) {
            s_um[w] = b_um;
            s_hl[w] = b_hl;
            s_ml[w] = b_ml;
            s_hb[w] = b_hb;
            s_mb[w] = b_mb;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const uint64_t um = uint64_t(s_um[0]) | (uint64_t(s_um[1]) << 32);
        const uint64_t hl = uint64_t(s_hl[0]) | (uint64_t(s_hl[1]) << 32);
        const uint64_t ml = uint64_t(s_ml[0]) | (uint64_t(s_ml[1]) << 32);
        const uint64_t hb = uint64_t(s_hb[0]) | (uint64_t(s_hb[1]) << 32);
        const uint64_t mb = uint64_t(s_mb[0]) | (uint64_t(s_mb[1]) << 32);
        const uint64_t below = (tid == 0) ? 0ULL : ((1ULL << tid) - 1ULL);

        if (tid == 0) {
            if (fetch_count) *fetch_count = __popcll(um);
            if (hit_grp) hit_grp->count = __popcll(hl);
            if (miss_grp) miss_grp->count = __popcll(ml);
            if (hit_count) *hit_count = __popcll(hb);
            if (miss_count) *miss_count = __popcll(mb);
        }
        if (unique_miss && stage) {
            const int f = __popcll(um & below);
            void* dst = stage + size_t(f) * stride;
            if (tab) tab[e] = dst;
            if (fetch && far) fetch[f] = FarFetch{far[e], dst};
        }
        if (hit_lead && hit_grp) {
            const int g = __popcll(hl & below);
            s_grp[tid] = uint8_t(g);
            int n_g = 1;
            for (int k = tid + 1; k < rr && n_g < 8; ++k) {
                if (se[k] == e) ++n_g;
            }
            hit_grp->expert[g] = e;
            hit_grp->n[g] = uint8_t(n_g);
        }
        if (miss_lead && miss_grp) {
            const int g = __popcll(ml & below);
            s_grp[tid] = uint8_t(g);
            int n_g = 1;
            for (int k = tid + 1; k < rr && n_g < 8; ++k) {
                if (se[k] == e) ++n_g;
            }
            miss_grp->expert[g] = e;
            miss_grp->n[g] = uint8_t(n_g);
        }
        if (is_hit && hit_slots) {
            hit_slots[__popcll(hb & below)] = tid;
        }
        if (is_miss && miss_slots) {
            miss_slots[__popcll(mb & below)] = tid;
        }
    }
    __syncthreads();

    if (tid < 64) {
        if (is_hit && hit_grp) {
            hit_grp->slot[s_grp[lead]][prev & 7] = uint8_t(tid);
        }
        if (is_miss && miss_grp) {
            miss_grp->slot[s_grp[lead]][prev & 7] = uint8_t(tid);
        }
    }
}

__global__ void __launch_bounds__(256) far_plan_hybrid_kernel(
    const void* const* __restrict__ slots, const void* const* __restrict__ far,
    const int32_t* __restrict__ ids, int rr, int n_expert,
    uint8_t* stage, size_t stride,
    int max_dma_cap, int dma_pct, int min_dma_unique,
    void** __restrict__ tab, FarFetch* __restrict__ fetch, int32_t* __restrict__ fetch_count,
    IdsGroups* __restrict__ hit_grp, IdsGroups* __restrict__ miss_grp) {
    __shared__ int32_t se[64];
    __shared__ int32_t s_um_cnt[64];
    __shared__ uint8_t s_grp[64];
    __shared__ uint32_t s_hl[2], s_ml[2];

    const int tid = int(threadIdx.x);
    for (int e = tid; e < n_expert; e += 256) {
        tab[e] = const_cast<void*>(slots[e]);
    }
    if (tid < 64) {
        se[tid] = (tid < rr) ? ids[tid] : -1;
        s_um_cnt[tid] = 0;
    }
    __syncthreads();

    int prev = 0;
    int lead = tid;
    int32_t e = -1;
    bool is_hit = false;
    bool is_miss_far = false;

    if (tid < 64) {
        e = se[tid];
        const bool valid = (tid < rr) && (e >= 0) && (e < n_expert);
        is_hit = valid && (slots[e] != nullptr);
        is_miss_far = valid && (slots[e] == nullptr) && (far != nullptr) && (far[e] != nullptr);
        int total_cnt = 0;
        if (valid) {
            for (int k = 0; k < rr; ++k) {
                if (se[k] == e) {
                    if (k < tid) {
                        if ((prev & 7) == 0) lead = k;
                        ++prev;
                    }
                    ++total_cnt;
                }
            }
            if ((prev & 7) == 0) lead = tid;
        }
        if (is_miss_far && prev == 0) {
            s_um_cnt[tid] = total_cnt;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int u_cnt = 0;
        int max_c = 0;
        for (int k = 0; k < rr; ++k) {
            if (s_um_cnt[k] > 0) {
                ++u_cnt;
                if (s_um_cnt[k] > max_c) max_c = s_um_cnt[k];
            }
        }
        int k_dma = 0;
        if (max_dma_cap > 0 && dma_pct > 0 && stage != nullptr) {
            if (u_cnt >= min_dma_unique) {
                // Floor division so PCIe transfer time (1.11 ms/exp) never exceeds CPU time ((u - k_dma) * 0.35 ms).
                k_dma = (u_cnt * dma_pct) / 100;
                if (k_dma < 1) k_dma = 1;
            } else if (u_cnt == min_dma_unique - 1 && u_cnt >= 3 && max_c >= 3) {
                // High-multiplicity cold expert (m >= 3 rows): GPU computes m rows in ~20 us after 1 PCIe pull.
                k_dma = 1;
            }
            if (k_dma > max_dma_cap) k_dma = max_dma_cap;
            if (k_dma > u_cnt) k_dma = u_cnt;
        }
        int nf = 0;
        for (int pick = 0; pick < k_dma; ++pick) {
            int best_k = -1, best_c = -1, best_e = 0x7fffffff;
            for (int k = 0; k < rr; ++k) {
                const int c = s_um_cnt[k];
                if (c > best_c || (c == best_c && c > 0 && se[k] < best_e)) {
                    best_c = c;
                    best_k = k;
                    best_e = se[k];
                }
            }
            if (best_k < 0 || best_c <= 0) break;
            s_um_cnt[best_k] = 0;
            void* dst = stage + size_t(nf) * stride;
            tab[best_e] = dst;
            fetch[nf] = FarFetch{far[best_e], dst};
            ++nf;
        }
        *fetch_count = nf;
    }
    __syncthreads();

    bool is_dma = false;
    bool hit_lead = false;
    bool dma_lead = false;
    if (tid < 64) {
        is_dma = is_miss_far && (tab[e] != nullptr);
        hit_lead = is_hit && ((prev & 7) == 0);
        dma_lead = is_dma && ((prev & 7) == 0);
        const int w = tid >> 5;
        const int lane = tid & 31;
        const uint32_t b_hl = __ballot_sync(0xffffffffu, hit_lead);
        const uint32_t b_ml = __ballot_sync(0xffffffffu, dma_lead);
        if (lane == 0) {
            s_hl[w] = b_hl;
            s_ml[w] = b_ml;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const uint64_t hl = uint64_t(s_hl[0]) | (uint64_t(s_hl[1]) << 32);
        const uint64_t ml = uint64_t(s_ml[0]) | (uint64_t(s_ml[1]) << 32);
        const uint64_t below = (tid == 0) ? 0ULL : ((1ULL << tid) - 1ULL);

        if (tid == 0) {
            if (hit_grp) hit_grp->count = __popcll(hl);
            if (miss_grp) miss_grp->count = __popcll(ml);
        }
        if (hit_lead && hit_grp) {
            const int g = __popcll(hl & below);
            s_grp[tid] = uint8_t(g);
            int n_g = 1;
            for (int k = tid + 1; k < rr && n_g < 8; ++k) {
                if (se[k] == e) ++n_g;
            }
            hit_grp->expert[g] = e;
            hit_grp->n[g] = uint8_t(n_g);
        }
        if (dma_lead && miss_grp) {
            const int g = __popcll(ml & below);
            s_grp[tid] = uint8_t(g);
            int n_g = 1;
            for (int k = tid + 1; k < rr && n_g < 8; ++k) {
                if (se[k] == e) ++n_g;
            }
            miss_grp->expert[g] = e;
            miss_grp->n[g] = uint8_t(n_g);
        }
    }
    __syncthreads();

    if (tid < 64) {
        if (is_hit && hit_grp) {
            hit_grp->slot[s_grp[lead]][prev & 7] = uint8_t(tid);
        }
        if (is_dma && miss_grp) {
            miss_grp->slot[s_grp[lead]][prev & 7] = uint8_t(tid);
        }
    }
}

// 4x unrolled uint4 streaming PCIe Gen5 x16 copy kernel.
__global__ void __launch_bounds__(256) far_pull_h100_kernel(
    const FarFetch* __restrict__ fetch, const int32_t* __restrict__ count, size_t n16) {
    if (int(blockIdx.y) >= *count) return;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(fetch[blockIdx.y].src);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(fetch[blockIdx.y].dst);
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    const size_t step4 = stride * 4;
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    for (; k + 3 * stride < n16; k += step4) {
        const uint4 v0 = src[k];
        const uint4 v1 = src[k + stride];
        const uint4 v2 = src[k + 2 * stride];
        const uint4 v3 = src[k + 3 * stride];
        dst[k] = v0;
        dst[k + stride] = v1;
        dst[k + 2 * stride] = v2;
        dst[k + 3 * stride] = v3;
    }
    for (; k < n16; k += stride) {
        dst[k] = src[k];
    }
}

// ============================================================================
// Component 5: 132-SM Split-V `likeliest_h100`, `relaxed_rank_h100`, `embed_q8_0_hc_h100`
// ============================================================================

struct alignas(16) LikeliestPart {
    float m;
    float sum;
    int32_t token;
    int32_t pad;
};
static_assert(sizeof(LikeliestPart) == 16, "LikeliestPart must be 16 bytes");

inline int likeliest_splits(int n_vocab, int rows) {
    const int by_sm = std::max(1, 132 / std::max(1, rows));
    const int by_v = std::max(1, (n_vocab + 1023) / 1024);
    return std::min(132, std::min(by_sm, by_v));
}

__global__ void __launch_bounds__(256) likeliest_split_stage1_kernel(
    const float* __restrict__ logits, int n_vocab, int splits, LikeliestPart* __restrict__ parts) {
    __shared__ float s_m[8];
    __shared__ int32_t s_tok[8];
    __shared__ float s_sum[8];

    const int part = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* x = logits + size_t(row) * n_vocab;
    const int chunk = (((n_vocab + splits - 1) / splits) + 3) & ~3;
    const int beg = min(n_vocab, part * chunk);
    const int end = min(n_vocab, beg + chunk);

    if (beg >= end) {
        if (tid == 0) parts[size_t(row) * splits + part] = LikeliestPart{-INFINITY, 0.0f, n_vocab, 0};
        return;
    }

    const bool aligned4 = (((uintptr_t) x & 15) == 0);
    const int beg4 = aligned4 ? (beg >> 2) : 0;
    const int end4 = aligned4 ? (end >> 2) : 0;
    const int tail_start = aligned4 ? (end4 << 2) : beg;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);

    float m = -INFINITY;
    int32_t tok = n_vocab;

    auto upd = [&](float v, int idx) {
        if (v > m || (v == m && idx < tok)) {
            m = v;
            tok = idx;
        }
    };

    if (aligned4) {
        for (int i = beg4 + tid; i < end4; i += 256) {
            const float4 v = __ldg(x4 + i);
            const int base = i << 2;
            upd(v.x, base);
            upd(v.y, base + 1);
            upd(v.z, base + 2);
            upd(v.w, base + 3);
        }
    }
    for (int i = tail_start + tid; i < end; i += 256) {
        upd(__ldg(x + i), i);
    }

    // Warp max + lowest-index tie-break.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o, 32);
        const int32_t ot = __shfl_xor_sync(0xffffffffu, tok, o, 32);
        if (om > m || (om == m && ot < tok)) {
            m = om;
            tok = ot;
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_tok[warp] = tok;
    }
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 8) ? s_m[lane] : -INFINITY;
        int32_t bt = (lane < 8) ? s_tok[lane] : n_vocab;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o, 32);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, o, 32);
            if (om > bm || (om == bm && ot < bt)) {
                bm = om;
                bt = ot;
            }
        }
        if (lane == 0) {
            s_m[0] = bm;
            s_tok[0] = bt;
        }
    }
    __syncthreads();

    const float blk_m = s_m[0];
    const int32_t blk_tok = s_tok[0];

    // Pass 2 hits L1 cache (only ~4.7 KB/block at 132 splits!) and skips expf below blk_m - 20.
    float sum = 0.0f;
    auto acc_exp = [&](float v) {
        if (v > blk_m - 20.0f) sum += expf(v - blk_m);
    };
    if (aligned4) {
        for (int i = beg4 + tid; i < end4; i += 256) {
            const float4 v = __ldg(x4 + i);
            acc_exp(v.x);
            acc_exp(v.y);
            acc_exp(v.z);
            acc_exp(v.w);
        }
    }
    for (int i = tail_start + tid; i < end; i += 256) {
        acc_exp(__ldg(x + i));
    }

    sum = warp_sum(sum);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) total += s_sum[k];
        parts[size_t(row) * splits + part] = LikeliestPart{blk_m, total, blk_tok, 0};
    }
}

__global__ void __launch_bounds__(128) likeliest_split_stage2_kernel(
    const LikeliestPart* __restrict__ parts, int n_vocab, int splits, Likeliest* __restrict__ out) {
    __shared__ float s_m[4];
    __shared__ int32_t s_tok[4];
    __shared__ float s_sum[4];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const LikeliestPart* rp = parts + size_t(row) * splits;

    float m = -INFINITY;
    int32_t tok = n_vocab;
    for (int i = tid; i < splits; i += 128) {
        const LikeliestPart p = rp[i];
        if (p.m > m || (p.m == m && p.token < tok)) {
            m = p.m;
            tok = p.token;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, o, 32);
        const int32_t ot = __shfl_xor_sync(0xffffffffu, tok, o, 32);
        if (om > m || (om == m && ot < tok)) {
            m = om;
            tok = ot;
        }
    }
    if (lane == 0) {
        s_m[warp] = m;
        s_tok[warp] = tok;
    }
    __syncthreads();

    if (warp == 0) {
        float bm = (lane < 4) ? s_m[lane] : -INFINITY;
        int32_t bt = (lane < 4) ? s_tok[lane] : n_vocab;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, bm, o, 32);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, o, 32);
            if (om > bm || (om == bm && ot < bt)) {
                bm = om;
                bt = ot;
            }
        }
        if (lane == 0) {
            s_m[0] = bm;
            s_tok[0] = bt;
        }
    }
    __syncthreads();

    const float gm = s_m[0];
    const int32_t gtok = s_tok[0];

    float sum = 0.0f;
    for (int i = tid; i < splits; i += 128) {
        const LikeliestPart p = rp[i];
        if (p.sum > 0.0f && p.m > gm - 25.0f) {
            sum += p.sum * expf(p.m - gm);
        }
    }
    sum = warp_sum(sum);
    if (lane == 0) s_sum[warp] = sum;
    __syncthreads();

    if (tid == 0) {
        const float total = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
        out[row].token = (gtok < n_vocab) ? gtok : 0;
        out[row].prob = (total > 0.0f) ? (1.0f / total) : 0.0f;
    }
}

struct alignas(8) RankPart {
    int32_t above;
    float top;
};
static_assert(sizeof(RankPart) == 8, "RankPart must be 8 bytes");

constexpr int32_t kRankSkipped = 1 << 30;

__global__ void __launch_bounds__(256) relaxed_rank_stage1_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ draft_tokens,
    int n_vocab, int splits, RankPart* __restrict__ parts) {
    __shared__ int32_t s_ab[8];
    __shared__ float s_top[8];

    const int part = int(blockIdx.x);
    const int row = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t y = draft_tokens[row];
    if (y < 0 || y >= n_vocab) {
        if (tid == 0) {
            parts[size_t(row) * splits + part] = RankPart{(part == 0) ? kRankSkipped : 0, INFINITY};
        }
        return;
    }

    const float* x = logits + size_t(row) * n_vocab;
    const float val = x[y];

    const int chunk = (((n_vocab + splits - 1) / splits) + 3) & ~3;
    const int beg = min(n_vocab, part * chunk);
    const int end = min(n_vocab, beg + chunk);

    const bool aligned4 = (((uintptr_t) x & 15) == 0);
    const int beg4 = aligned4 ? (beg >> 2) : 0;
    const int end4 = aligned4 ? (end >> 2) : 0;
    const int tail_start = aligned4 ? (end4 << 2) : beg;
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);

    int32_t above = 0;
    float top = -INFINITY;
    if (aligned4) {
        for (int i = beg4 + tid; i < end4; i += 256) {
            const float4 v = __ldg(x4 + i);
            above += int32_t(v.x > val) + int32_t(v.y > val) + int32_t(v.z > val) + int32_t(v.w > val);
            top = fmaxf(top, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    for (int i = tail_start + tid; i < end; i += 256) {
        const float v = __ldg(x + i);
        above += int32_t(v > val);
        top = fmaxf(top, v);
    }

    above = warp_sum_int(above);
    top = warp_max(top);
    if (lane == 0) {
        s_ab[warp] = above;
        s_top[warp] = top;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t ab_tot = 0;
        float top_tot = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ab_tot += s_ab[k];
            top_tot = fmaxf(top_tot, s_top[k]);
        }
        parts[size_t(row) * splits + part] = RankPart{ab_tot, top_tot};
    }
}

__global__ void __launch_bounds__(128) relaxed_rank_stage2_kernel(
    const float* __restrict__ logits, const int32_t* __restrict__ draft_tokens,
    const RankPart* __restrict__ parts, int n_vocab, int splits, int top_k, float margin,
    int32_t* __restrict__ out_above, float* __restrict__ out_gap, uint8_t* __restrict__ out_accept) {
    __shared__ int32_t s_ab[4];
    __shared__ float s_top[4];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t y = draft_tokens[row];
    if (y < 0 || y >= n_vocab) {
        if (tid == 0) {
            out_above[row] = kRankSkipped;
            out_gap[row] = INFINITY;
            if (out_accept) out_accept[row] = 0;
        }
        return;
    }

    const RankPart* rp = parts + size_t(row) * splits;
    int32_t ab = 0;
    float top = -INFINITY;
    for (int i = tid; i < splits; i += 128) {
        const RankPart p = rp[i];
        ab += p.above;
        top = fmaxf(top, p.top);
    }
    ab = warp_sum_int(ab);
    top = warp_max(top);
    if (lane == 0) {
        s_ab[warp] = ab;
        s_top[warp] = top;
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t total_ab = (s_ab[0] + s_ab[1]) + (s_ab[2] + s_ab[3]);
        const float max_top = fmaxf(fmaxf(s_top[0], s_top[1]), fmaxf(s_top[2], s_top[3]));
        const float gap = max_top - logits[size_t(row) * n_vocab + y];
        out_above[row] = total_ab;
        out_gap[row] = gap;
        if (out_accept) {
            out_accept[row] = (total_ab < top_k && gap <= margin) ? uint8_t(1) : uint8_t(0);
        }
    }
}

// GPU Q8_0 token embedding directly into n_streams residual streams (4 for HC r_, 1 for draft cur_).
template <int WARPS_PER_BLK>
__global__ void __launch_bounds__(WARPS_PER_BLK * 32) embed_q8_0_hc_kernel(
    const uint8_t* __restrict__ embd, const int32_t* __restrict__ tokens,
    float* __restrict__ out, int n_embd, int n_vocab, int n_streams, float embed_scale) {
    const int nb = n_embd >> 5;
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int b = int(blockIdx.x) * WARPS_PER_BLK + warp;
    if (b >= nb) return;

    const int row = int(blockIdx.y);
    const int32_t tok = tokens[row];
    const int i = (b << 5) + lane;

    float val = 0.0f;
    if (tok >= 0 && tok < n_vocab) {
        const uint8_t* blk = embd + (size_t(tok) * nb + size_t(b)) * sizeof(Q80Block);
        const uint16_t raw_d = *reinterpret_cast<const uint16_t*>(blk); // always 2-byte aligned (34 is even)
        const float d = __half2float(__ushort_as_half(raw_d)) * embed_scale;
        const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
        val = float(q) * d;
    }

    float* out_row = out + size_t(row) * n_streams * n_embd;
    if (n_streams == 4) {
        out_row[size_t(0) * n_embd + i] = val;
        out_row[size_t(1) * n_embd + i] = val;
        out_row[size_t(2) * n_embd + i] = val;
        out_row[size_t(3) * n_embd + i] = val;
    } else if (n_streams == 1) {
        out_row[i] = val;
    } else {
        for (int h = 0; h < n_streams; ++h) out_row[size_t(h) * n_embd + i] = val;
    }
}

// ============================================================================
// Component 6: Hibana 2-bit Shortlist Draft Head (`ShortlistHead2Bit`, Hibana #20)
// ============================================================================

// Exact symmetric Gaussian Lloyd-Max 4-level codebook: {-1.51, -0.453, +0.453, +1.51}
// = 0.0151 * {-100, -30, +30, +100} (exact int8 representation for Hopper dp4a!).
constexpr uint32_t kLloyd2Lut =
    uint32_t(uint8_t(int8_t(-100))) |
    (uint32_t(uint8_t(int8_t(-30))) << 8) |
    (uint32_t(uint8_t(int8_t(30))) << 16) |
    (uint32_t(uint8_t(int8_t(100))) << 24);
constexpr float kLloyd2Step = 0.0151f;
constexpr int kMaxShortlistBlocks = 640; // 640 * 16 / 512 = 20 cands/thread; covers V <= 163,840 in 1 tile/warp!

// Pack one 32-element Q8_0 block into (w0, w1, fp16_scale) using Lloyd2 codebook (with optional FIT_SCALES MSE search).
__device__ __forceinline__ void pack_one_q8_0_group_lloyd2(
    const uint8_t* __restrict__ blk, bool fit_scales, uint32_t& w0_out, uint32_t& w1_out, half& hs_out) {
    const uint16_t raw_d = *reinterpret_cast<const uint16_t*>(blk);
    const float d = __half2float(__ushort_as_half(raw_d));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);

    float w[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float v = float(qs[j]) * d;
        w[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }

    if (amax == 0.0f) {
        w0_out = 0u;
        w1_out = 0u;
        hs_out = __float2half(0.0f);
        return;
    }

    constexpr float kLv[4] = {-1.51f, -0.453f, 0.453f, 1.51f};
    const float s0 = amax * (1.0f / 1.51f);
    float best_s = s0;

    if (fit_scales) {
        float best_err = INFINITY;
#pragma unroll
        for (int fi = 0; fi < 10; ++fi) {
            const float s = s0 * (0.55f + 0.05f * float(fi));
            const float inv_s = 1.0f / s;
            float err = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float u = w[j] * inv_s;
                const int c = (u < -0.9815f) ? 0 : (u < 0.0f) ? 1 : (u < 0.9815f) ? 2 : 3;
                const float diff = kLv[c] * s - w[j];
                err = fmaf(diff, diff, err);
            }
            if (err < best_err) {
                best_err = err;
                best_s = s;
            }
        }
    }

    const half hs = __float2half(best_s);
    const float s_eff = __half2float(hs);
    const float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;

    uint32_t q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float u = w[j] * inv_s;
        q[j] = (u < -0.9815f) ? 0u : (u < 0.0f) ? 1u : (u < 0.9815f) ? 2u : 3u;
    }

    auto pack16 = [](const uint32_t* p) -> uint32_t {
        uint32_t word = 0u;
        word |= (p[0] << 0) | (p[1] << 4) | (p[2] << 8) | (p[3] << 12);
        word |= (p[4] << 2) | (p[5] << 6) | (p[6] << 10) | (p[7] << 14);
        word |= (p[8] << 16) | (p[9] << 20) | (p[10] << 24) | (p[11] << 28);
        word |= (p[12] << 18) | (p[13] << 22) | (p[14] << 26) | (p[15] << 30);
        return word;
    };

    w0_out = pack16(q);
    w1_out = pack16(q + 16);
    hs_out = hs;
}

// 32-row SOA tile packer:
//   codes_u4[(v_tile * nb2 + p) * 32 + lane]  = uint4(w0_g0, w1_g0, w0_g1, w1_g1)  (16B/lane = 512B coalesced!)
//   scales_h2[(v_tile * nb2 + p) * 32 + lane] = half2(hs_g0, hs_g1)                 (4B/lane  = 128B coalesced!)
// Allows 1 warp to compute 32 vocab rows simultaneously with UNIFORM BROADCAST loads on x_q8_1 (ZERO L1 replays!).
__global__ void __launch_bounds__(256) shortlist_pack_soa32_kernel(
    const uint8_t* __restrict__ q8_0, uint4* __restrict__ codes_u4, half2* __restrict__ scales_h2,
    int n_vocab, int nb, bool fit_scales) {
    const int nb2 = nb >> 1;
    const int n_vtiles = (n_vocab + 31) >> 5;
    const int warp_global = int(blockIdx.x) * 8 + (int(threadIdx.x) >> 5);
    const int total_warps = n_vtiles * nb2;
    if (warp_global >= total_warps) return;

    const int lane = int(threadIdx.x) & 31;
    const int v_tile = warp_global / nb2;
    const int p = warp_global - v_tile * nb2;
    const int v = (v_tile << 5) + lane;
    const size_t dst_idx = size_t(warp_global) * 32 + size_t(lane);

    if (v >= n_vocab) {
        codes_u4[dst_idx] = make_uint4(0u, 0u, 0u, 0u);
        scales_h2[dst_idx] = make_half2(__float2half(0.0f), __float2half(0.0f));
        return;
    }

    const size_t g0 = size_t(v) * size_t(nb) + size_t(p << 1);
    uint32_t w0, w1, w2, w3;
    half h0, h1;
    pack_one_q8_0_group_lloyd2(q8_0 + g0 * sizeof(Q80Block), fit_scales, w0, w1, h0);
    pack_one_q8_0_group_lloyd2(q8_0 + (g0 + 1) * sizeof(Q80Block), fit_scales, w2, w3, h1);
    codes_u4[dst_idx] = make_uint4(w0, w1, w2, w3);
    scales_h2[dst_idx] = make_half2(h0, h1);
}

// Fast standalone Q8_1 quantizer (exact match to native_quantize_q8_1) for ShortlistHead2Bit.
__global__ void __launch_bounds__(256) shortlist_quant_q8_1_kernel(
    const float* __restrict__ x, Q81Block* __restrict__ y, int n_total) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_total) return;
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y[i >> 5].qs[i & 31] = q;
    if ((i & 31) == 0) y[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// Fast 1-barrier shared-memory evaluator for n_embd <= 4096 (nb <= 128, covers GLM K=4096!):
// Loads ALL [rows, nb] Q8_1 blocks ONCE into 16B-aligned shared memory (1 single __syncthreads()!),
// then runs an uninterrupted software-pipelined __ldcs weight stream across all nb/2 group pairs!
template <int R>
__device__ __forceinline__ void eval_2bit_tile32_smem(
    const uint4* __restrict__ c4_tile, const half2* __restrict__ s2_tile,
    const Q81Block* __restrict__ x_q8_1, int nb, int rows, int lane, bool active_tile,
    int4 (&s_xq)[R][128][2], float (&s_xd)[R][128], float (&acc)[R]) {
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const int tid = int(threadIdx.x);

    for (int g_base = 0; g_base < nb; g_base += 128) {
        const int g_cnt = min(128, nb - g_base);
        // Collaboratively load [rows, g_cnt] Q8_1 blocks into 16-byte-aligned shared memory (1 barrier per 4096 K!).
        const int total_blks = rows * g_cnt;
        for (int idx = tid; idx < total_blks; idx += 256) {
            const int r = idx / g_cnt;
            const int gl = idx - r * g_cnt;
            const Q81Block* xb = x_q8_1 + size_t(r) * nb + (g_base + gl);
            const int* qs = reinterpret_cast<const int*>(xb->qs);
            s_xq[r][gl][0] = make_int4(qs[0], qs[1], qs[2], qs[3]);
            s_xq[r][gl][1] = make_int4(qs[4], qs[5], qs[6], qs[7]);
            s_xd[r][gl] = __low2float(xb->ds);
        }
        __syncthreads();

        if (active_tile) {
            const int p_beg = g_base >> 1;
            const int p_cnt = g_cnt >> 1;
            uint4 cw_next = __ldcs(c4_tile + size_t(p_beg) * 32 + lane);
            half2 sh_next = __ldcs(s2_tile + size_t(p_beg) * 32 + lane);

            for (int pl = 0; pl < p_cnt; ++pl) {
                const uint4 cw = cw_next;
                const half2 sh = sh_next;
                if (pl + 1 < p_cnt) {
                    cw_next = __ldcs(c4_tile + size_t(p_beg + pl + 1) * 32 + lane);
                    sh_next = __ldcs(s2_tile + size_t(p_beg + pl + 1) * 32 + lane);
                }
                const float2 sf = __half22float2(sh);
                const int gl0 = pl << 1;

                // Unpack group 0's 8 int8x4 quads ONCE, reuse across all R rows via 2x LDS.128 broadcasts!
                const int w0[8] = {
                    int(prmt_b32(kLloyd2Lut, 0u, cw.x & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.x >> 2) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.x >> 16) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.x >> 18) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, cw.y & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.y >> 2) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.y >> 16) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.y >> 18) & 0x3333u)),
                };
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < rows) {
                        const int4 xa = s_xq[r][gl0][0];
                        const int4 xb = s_xq[r][gl0][1];
                        int d0 = 0;
                        d0 = __dp4a(w0[0], xa.x, d0);
                        d0 = __dp4a(w0[1], xa.y, d0);
                        d0 = __dp4a(w0[2], xa.z, d0);
                        d0 = __dp4a(w0[3], xa.w, d0);
                        d0 = __dp4a(w0[4], xb.x, d0);
                        d0 = __dp4a(w0[5], xb.y, d0);
                        d0 = __dp4a(w0[6], xb.z, d0);
                        d0 = __dp4a(w0[7], xb.w, d0);
                        acc[r] = fmaf(float(d0), sf.x * s_xd[r][gl0], acc[r]);
                    }
                }

                // Unpack group 1's 8 int8x4 quads ONCE, reuse across all R rows via 2x LDS.128 broadcasts!
                const int w1[8] = {
                    int(prmt_b32(kLloyd2Lut, 0u, cw.z & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.z >> 2) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.z >> 16) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.z >> 18) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, cw.w & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.w >> 2) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.w >> 16) & 0x3333u)),
                    int(prmt_b32(kLloyd2Lut, 0u, (cw.w >> 18) & 0x3333u)),
                };
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (r < rows) {
                        const int4 xa = s_xq[r][gl0 + 1][0];
                        const int4 xb = s_xq[r][gl0 + 1][1];
                        int d1 = 0;
                        d1 = __dp4a(w1[0], xa.x, d1);
                        d1 = __dp4a(w1[1], xa.y, d1);
                        d1 = __dp4a(w1[2], xa.z, d1);
                        d1 = __dp4a(w1[3], xa.w, d1);
                        d1 = __dp4a(w1[4], xb.x, d1);
                        d1 = __dp4a(w1[5], xb.y, d1);
                        d1 = __dp4a(w1[6], xb.z, d1);
                        d1 = __dp4a(w1[7], xb.w, d1);
                        acc[r] = fmaf(float(d1), sf.y * s_xd[r][gl0 + 1], acc[r]);
                    }
                }
            }
        }
        if (g_base + 128 < nb) __syncthreads();
    }
}

// Full-vocab 2-bit GEMV writing all [rows, n_vocab] approx logits (100% coalesced reads & writes!).
template <int R>
__global__ void __launch_bounds__(256) shortlist_gemv_2bit_u4_kernel(
    const uint4* __restrict__ codes_u4, const half2* __restrict__ scales_h2,
    const Q81Block* x_q8_1_, float* logits_approx_,
    int n_vocab, int n_embd, int rows) {
    const Q81Block* HIBANA_PDL_RESTRICT x_q8_1 = x_q8_1_;
    float* HIBANA_PDL_RESTRICT logits_approx = logits_approx_;

    __shared__ int4 s_xq[R][128][2];
    __shared__ float s_xd[R][128];

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int v_tile = int(blockIdx.x) * 8 + warp;
    const int n_vtiles = (n_vocab + 31) >> 5;
    const int nb = n_embd >> 5;
    const int nb2 = nb >> 1;
    const bool active = (v_tile < n_vtiles);
    const uint4* c4_tile = active ? (codes_u4 + size_t(v_tile) * nb2 * 32) : codes_u4;
    const half2* s2_tile = active ? (scales_h2 + size_t(v_tile) * nb2 * 32) : scales_h2;

    pdl_wait();
    float acc[R];
    eval_2bit_tile32_smem<R>(c4_tile, s2_tile, x_q8_1, nb, rows, lane, active, s_xq, s_xd, acc);
    pdl_trigger();

    const int v = (v_tile << 5) + lane;
    if (active && v < n_vocab) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) logits_approx[size_t(r) * n_vocab + v] = acc[r] * kLloyd2Step;
        }
    }
}

struct alignas(8) CandPair {
    float val;
    int32_t id;
};
static_assert(sizeof(CandPair) == 8, "CandPair must be 8 bytes");

// Fast Single-Tile Stage 1 (covers V <= 163,840 including RED-SNOW 154,880!):
// ZERO stack frame, ZERO register spill, 1 single barrier for x_q8_1 + 1 barrier for parallel warp-per-row top-16!
template <int R>
__global__ void __launch_bounds__(256) shortlist_gemv_top16_single_kernel(
    const uint4* __restrict__ codes_u4, const half2* __restrict__ scales_h2,
    const Q81Block* x_q8_1_, CandPair* part_buf_,
    int n_vocab, int n_embd, int rows) {
    const Q81Block* HIBANA_PDL_RESTRICT x_q8_1 = x_q8_1_;
    CandPair* HIBANA_PDL_RESTRICT part_buf = part_buf_;
    pdl_wait();

    // Reuse shared memory between the Q8_1 activation buffer and the post-GEMV score table (keeps smem <= 37 KB!).
    __shared__ union {
        struct {
            int4 xq[R][128][2];
            float xd[R][128];
        } act;
        float scores[R][256];
    } smem;

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int nb = n_embd >> 5;
    const int nb2 = nb >> 1;
    const int n_vtiles = (n_vocab + 31) >> 5;
    const int num_blocks = int(gridDim.x);
    const int v_tile = int(blockIdx.x) * 8 + warp;
    const int v = (v_tile << 5) + lane;
    const bool active = (v_tile < n_vtiles);

    const uint4* c4_tile = active ? (codes_u4 + size_t(v_tile) * nb2 * 32) : codes_u4;
    const half2* s2_tile = active ? (scales_h2 + size_t(v_tile) * nb2 * 32) : scales_h2;

    float acc[R];
    eval_2bit_tile32_smem<R>(c4_tile, s2_tile, x_q8_1, nb, rows, lane, active, smem.act.xq, smem.act.xd, acc);
    __syncthreads(); // Ensure all warps finish reading smem.act before overwriting smem.scores.

    const int local_idx = (warp << 5) + lane;
    const bool v_ok = active && (v < n_vocab);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) smem.scores[r][local_idx] = v_ok ? (acc[r] * kLloyd2Step) : -INFINITY;
    }
    __syncthreads();

    // Warp `warp` handles batch row `r = warp` (for rows <= 8, ALL batch rows extract top-16 in parallel!).
    if (warp < rows) {
        const int r = warp;
        const int blk_v0 = int(blockIdx.x) * 256;
        float lv[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) lv[c] = smem.scores[r][c * 32 + lane];

        for (int k = 0; k < kShortlistK; ++k) {
            float best = -INFINITY;
            int best_local = 256;
            int best_c = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int loc = c * 32 + lane;
                if (lv[c] > best || (lv[c] == best && loc < best_local)) {
                    best = lv[c];
                    best_local = loc;
                    best_c = c;
                }
            }
            int best_lane = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, best, o, 32);
                const int oloc = __shfl_xor_sync(0xffffffffu, best_local, o, 32);
                const int ol = __shfl_xor_sync(0xffffffffu, best_lane, o, 32);
                if (ob > best || (ob == best && oloc < best_local)) {
                    best = ob;
                    best_local = oloc;
                    best_lane = ol;
                }
            }
            if (lane == best_lane) lv[best_c] = -INFINITY;
            if (lane == 0) {
                const int32_t gid = blk_v0 + best_local;
                const int32_t out_id = (best > -INFINITY && gid < n_vocab) ? gid : -1;
                part_buf[(size_t(r) * num_blocks + blockIdx.x) * kShortlistK + k] = CandPair{best, out_id};
            }
        }
    }
    pdl_trigger();
}

// General Multi-Tile Stage 1 for huge vocabularies V > 163,840.
template <int R>
__global__ void __launch_bounds__(256) shortlist_gemv_top16_multi_kernel(
    const uint4* __restrict__ codes_u4, const half2* __restrict__ scales_h2,
    const Q81Block* x_q8_1_, CandPair* part_buf_,
    int n_vocab, int n_embd, int rows) {
    const Q81Block* HIBANA_PDL_RESTRICT x_q8_1 = x_q8_1_;
    CandPair* HIBANA_PDL_RESTRICT part_buf = part_buf_;
    pdl_wait();

    __shared__ union {
        struct {
            int4 xq[R][128][2];
            float xd[R][128];
        } act;
        struct {
            float v[128];
            int32_t id[128];
        } merge;
    } smem;

    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int nb = n_embd >> 5;
    const int nb2 = nb >> 1;
    const int n_vtiles = (n_vocab + 31) >> 5;
    const int num_blocks = int(gridDim.x);
    const int stride_tiles = num_blocks * 8;
    const int first_tile = int(blockIdx.x) * 8 + warp;

    float top_v[R];
    int32_t top_id[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        top_v[r] = -INFINITY;
        top_id[r] = -1;
    }

    const int n_iters = (n_vtiles + stride_tiles - 1) / stride_tiles;
    for (int it = 0; it < n_iters; ++it) {
        const int v_tile = first_tile + it * stride_tiles;
        const bool active = (v_tile < n_vtiles);
        const uint4* c4_tile = active ? (codes_u4 + size_t(v_tile) * nb2 * 32) : codes_u4;
        const half2* s2_tile = active ? (scales_h2 + size_t(v_tile) * nb2 * 32) : scales_h2;
        float acc[R];
        eval_2bit_tile32_smem<R>(c4_tile, s2_tile, x_q8_1, nb, rows, lane, active, smem.act.xq, smem.act.xd, acc);
        __syncthreads();
        const int v = (v_tile << 5) + lane;

#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                float c0 = (active && v < n_vocab) ? (acc[r] * kLloyd2Step) : -INFINITY;
                int32_t i0 = (active && v < n_vocab) ? v : -1;
                float c1 = (lane < kShortlistK) ? top_v[r] : -INFINITY;
                int32_t i1 = (lane < kShortlistK) ? top_id[r] : -1;
                float nv = -INFINITY;
                int32_t ni = -1;
                for (int k = 0; k < kShortlistK; ++k) {
                    const bool pick1 = (c1 > c0) || (c1 == c0 && i1 >= 0 && (i0 < 0 || i1 < i0));
                    float best = pick1 ? c1 : c0;
                    int32_t best_id = pick1 ? i1 : i0;
                    int best_lane = (lane << 1) | int(pick1);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ob = __shfl_xor_sync(0xffffffffu, best, o, 32);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o, 32);
                        const int ol = __shfl_xor_sync(0xffffffffu, best_lane, o, 32);
                        if (ob > best || (ob == best && oi >= 0 && (best_id < 0 || oi < best_id))) {
                            best = ob;
                            best_id = oi;
                            best_lane = ol;
                        }
                    }
                    if ((best_lane >> 1) == lane) {
                        if (best_lane & 1) { c1 = -INFINITY; i1 = -1; }
                        else { c0 = -INFINITY; i0 = -1; }
                    }
                    if (lane == k) { nv = best; ni = best_id; }
                }
                top_v[r] = nv;
                top_id[r] = ni;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (lane < kShortlistK) {
            smem.merge.v[warp * kShortlistK + lane] = top_v[r];
            smem.merge.id[warp * kShortlistK + lane] = top_id[r];
        }
        __syncthreads();
        if (warp == 0) {
            float lv[4];
            int32_t lid[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                lv[c] = smem.merge.v[c * 32 + lane];
                lid[c] = smem.merge.id[c * 32 + lane];
            }
            for (int k = 0; k < kShortlistK; ++k) {
                float best = -INFINITY;
                int32_t best_id = n_vocab;
                int best_c = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (lv[c] > best || (lv[c] == best && lid[c] >= 0 && lid[c] < best_id)) {
                        best = lv[c];
                        best_id = lid[c];
                        best_c = c;
                    }
                }
                int best_lane = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, best, o, 32);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o, 32);
                    const int ol = __shfl_xor_sync(0xffffffffu, best_lane, o, 32);
                    if (ob > best || (ob == best && oi < best_id)) {
                        best = ob;
                        best_id = oi;
                        best_lane = ol;
                    }
                }
                if (lane == best_lane) lv[best_c] = -INFINITY;
                if (lane == 0) {
                    const int32_t out_id = (best > -INFINITY && best_id < n_vocab) ? best_id : -1;
                    part_buf[(size_t(r) * num_blocks + blockIdx.x) * kShortlistK + k] = CandPair{best, out_id};
                }
            }
        }
        __syncthreads();
    }
    pdl_trigger();
}

// Helper: exact Q8_0 x FP32 dot product for 1 row `cand_id` using 1 full warp (32 lanes).
__device__ __forceinline__ float exact_q8_0_row_dot_warp(
    const uint8_t* __restrict__ q8_0, const float* __restrict__ x_row,
    int cand_id, int n_vocab, int nb, int lane) {
    if (cand_id < 0 || cand_id >= n_vocab) return -INFINITY;
    const uint8_t* row_ptr = q8_0 + size_t(cand_id) * nb * sizeof(Q80Block);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * sizeof(Q80Block);
        const uint16_t raw_d = *reinterpret_cast<const uint16_t*>(blk);
        const float d = __half2float(__ushort_as_half(raw_d));
        const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[lane];
        const float xv = __ldg(x_row + (b << 5) + lane);
        acc = fmaf(float(q) * d, xv, acc);
    }
    return warp_sum(acc);
}

// Helper: sort 16 candidates in warp 0 (lanes 0..15), compute top-16 softmax, and store outputs.
__device__ __forceinline__ void sort16_softmax_store(
    const float* s_exact, const int32_t* s_cand_id, int row, int n_vocab,
    Likeliest* top1_out, int32_t* cand_ids_out, float* cand_logits_out, float* cand_probs_out, int lane) {
    if (lane >= kShortlistK) return;
    constexpr uint32_t kMask16 = 0x0000ffffu;
    float my_v = s_exact[lane];
    int32_t my_id = s_cand_id[lane];

    float sorted_v = -INFINITY;
    int32_t sorted_id = -1;
    for (int k = 0; k < kShortlistK; ++k) {
        float best = my_v;
        int32_t best_id = my_id;
        int best_lane = lane;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(kMask16, best, o, 16);
            const int32_t oi = __shfl_xor_sync(kMask16, best_id, o, 16);
            const int ol = __shfl_xor_sync(kMask16, best_lane, o, 16);
            if (ob > best || (ob == best && oi >= 0 && (best_id < 0 || oi < best_id))) {
                best = ob;
                best_id = oi;
                best_lane = ol;
            }
        }
        if (lane == best_lane) {
            my_v = -INFINITY;
            my_id = -1;
        }
        if (lane == k) {
            sorted_v = best;
            sorted_id = best_id;
        }
    }

    const float max_v = __shfl_sync(kMask16, sorted_v, 0, 16);
    const float ev = (sorted_v > -INFINITY && max_v > -INFINITY) ? expf(sorted_v - max_v) : 0.0f;
    float sum_e = ev;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) sum_e += __shfl_xor_sync(kMask16, sum_e, o, 16);
    const float prob = (sum_e > 0.0f) ? (ev / sum_e) : 0.0f;

    const size_t base = size_t(row) * kShortlistK + lane;
    if (cand_ids_out) cand_ids_out[base] = (sorted_id >= 0 && sorted_id < n_vocab) ? sorted_id : 0;
    if (cand_logits_out) cand_logits_out[base] = sorted_v;
    if (cand_probs_out) cand_probs_out[base] = prob;
    if (lane == 0 && top1_out) {
        top1_out[row].token = (sorted_id >= 0 && sorted_id < n_vocab) ? sorted_id : 0;
        top1_out[row].prob = prob;
    }
}

// Fused Stage 2: merge Stage-1 partial top-16s -> global top-16 -> exact 16-row Q8_0 rescore -> sort + softmax!
// 1 block of 512 threads (16 warps) per batch row: all 16 candidates rescored in parallel!
__global__ void __launch_bounds__(512) shortlist_merge_rescore_q8_0_kernel(
    const CandPair* part_buf_, int total_cands,
    const uint8_t* __restrict__ q8_0, const float* x_,
    int n_vocab, int n_embd,
    Likeliest* top1_out_, int32_t* cand_ids_out_, float* cand_logits_out_, float* cand_probs_out_) {
    const CandPair* HIBANA_PDL_RESTRICT part_buf = part_buf_;
    const float* HIBANA_PDL_RESTRICT x = x_;
    Likeliest* HIBANA_PDL_RESTRICT top1_out = top1_out_;
    int32_t* HIBANA_PDL_RESTRICT cand_ids_out = cand_ids_out_;
    float* HIBANA_PDL_RESTRICT cand_logits_out = cand_logits_out_;
    float* HIBANA_PDL_RESTRICT cand_probs_out = cand_probs_out_;
    pdl_wait();

    __shared__ float s_wm[16];
    __shared__ int32_t s_wid[16];
    __shared__ int32_t s_widx[16];
    __shared__ int32_t s_cand_id[kShortlistK];
    __shared__ float s_exact[kShortlistK];

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5; // 0..15
    const int lane = tid & 31;

    const CandPair* rp = part_buf + size_t(row) * total_cands;

    // Load each thread's share of candidates into registers (max 640*16 / 512 = 20 candidates/thread!).
    constexpr int kMaxPerThread = 20;
    float cv[kMaxPerThread];
    int32_t cid[kMaxPerThread];
    int n_mine = 0;
    float t_best = -INFINITY;
    int32_t t_id = n_vocab;
    int32_t t_slot = -1;
    for (int idx = tid; idx < total_cands && n_mine < kMaxPerThread; idx += 512) {
        const CandPair cp = rp[idx];
        cv[n_mine] = cp.val;
        cid[n_mine] = cp.id;
        if (cp.val > t_best || (cp.val == t_best && cp.id >= 0 && cp.id < t_id)) {
            t_best = cp.val;
            t_id = cp.id;
            t_slot = (tid << 5) | n_mine;
        }
        ++n_mine;
    }

    // Extract global top-16 across all 512 threads: ONLY the single winning thread rescans its local array!
    for (int k = 0; k < kShortlistK; ++k) {
        float best = t_best;
        int32_t best_id = t_id;
        int32_t best_slot = t_slot;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o, 32);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_id, o, 32);
            const int32_t os = __shfl_xor_sync(0xffffffffu, best_slot, o, 32);
            if (ob > best || (ob == best && oi < best_id)) {
                best = ob;
                best_id = oi;
                best_slot = os;
            }
        }
        if (lane == 0) {
            s_wm[warp] = best;
            s_wid[warp] = best_id;
            s_widx[warp] = best_slot;
        }
        __syncthreads();

        if (warp == 0) {
            float gm = (lane < 16) ? s_wm[lane] : -INFINITY;
            int32_t gi = (lane < 16) ? s_wid[lane] : n_vocab;
            int32_t gs = (lane < 16) ? s_widx[lane] : -1;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ob = __shfl_xor_sync(0xffffffffu, gm, o, 32);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, o, 32);
                const int32_t os = __shfl_xor_sync(0xffffffffu, gs, o, 32);
                if (ob > gm || (ob == gm && oi < gi)) {
                    gm = ob;
                    gi = oi;
                    gs = os;
                }
            }
            if (lane == 0) {
                s_cand_id[k] = (gm > -INFINITY && gi < n_vocab) ? gi : -1;
                s_widx[0] = gs;
            }
        }
        __syncthreads();

        const int32_t win = s_widx[0];
        if (win >= 0 && (win >> 5) == tid) {
            cv[win & 31] = -INFINITY;
            t_best = -INFINITY;
            t_id = n_vocab;
            t_slot = -1;
            for (int c = 0; c < n_mine; ++c) {
                if (cv[c] > t_best || (cv[c] == t_best && cid[c] >= 0 && cid[c] < t_id)) {
                    t_best = cv[c];
                    t_id = cid[c];
                    t_slot = (tid << 5) | c;
                }
            }
        }
    }

    // Exact Q8_0 x FP32 rescore: all 16 warps score the 16 candidates in parallel!
    const int nb = n_embd >> 5;
    const float* x_row = x + size_t(row) * n_embd;
    const float exact_logit = exact_q8_0_row_dot_warp(q8_0, x_row, s_cand_id[warp], n_vocab, nb, lane);
    if (lane == 0) s_exact[warp] = exact_logit;
    __syncthreads();

    // Warp 0 sorts exact logits descending, computes top-16 softmax, and writes outputs.
    if (warp == 0) {
        sort16_softmax_store(s_exact, s_cand_id, row, n_vocab, top1_out, cand_ids_out,
                             cand_logits_out, cand_probs_out, lane);
    }
    pdl_trigger();
}

// Standalone exact Q8_0 rescore kernel given explicit cand_ids_in[rows * 16].
__global__ void __launch_bounds__(512) shortlist_rescore_only_kernel(
    const uint8_t* __restrict__ q8_0, const float* __restrict__ x,
    const int32_t* __restrict__ cand_ids_in, int n_vocab, int n_embd,
    Likeliest* __restrict__ top1_out, int32_t* __restrict__ cand_ids_out,
    float* __restrict__ cand_logits_out, float* __restrict__ cand_probs_out) {
    __shared__ int32_t s_cand_id[kShortlistK];
    __shared__ float s_exact[kShortlistK];

    const int row = int(blockIdx.x);
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;

    if (threadIdx.x < kShortlistK) {
        s_cand_id[threadIdx.x] = cand_ids_in[size_t(row) * kShortlistK + threadIdx.x];
    }
    __syncthreads();

    const int nb = n_embd >> 5;
    const float* x_row = x + size_t(row) * n_embd;
    const float exact_logit = exact_q8_0_row_dot_warp(q8_0, x_row, s_cand_id[warp], n_vocab, nb, lane);
    if (lane == 0) s_exact[warp] = exact_logit;
    __syncthreads();

    if (warp == 0) {
        sort16_softmax_store(s_exact, s_cand_id, row, n_vocab, top1_out, cand_ids_out,
                             cand_logits_out, cand_probs_out, lane);
    }
}

template <int R>
void launch_shortlist_gemv_2bit_r(const uint32_t* codes, const uint16_t* scales,
                                  const Q81Block* x_q8_1, float* logits_approx,
                                  int n_vocab, int n_embd, int rows, cudaStream_t s, bool use_pdl) {
    const int n_vtiles = (n_vocab + 31) / 32;
    const dim3 grid((unsigned) ((n_vtiles + 7) / 8));
    launch_maybe_pdl(shortlist_gemv_2bit_u4_kernel<R>, grid, dim3(256), 0, s, use_pdl,
                     reinterpret_cast<const uint4*>(codes), reinterpret_cast<const half2*>(scales),
                     x_q8_1, logits_approx, n_vocab, n_embd, rows);
}

template <int R>
void launch_shortlist_stage1_r(const uint32_t* codes, const uint16_t* scales,
                               const Q81Block* x_q8_1, CandPair* part_buf,
                               int num_blocks, int n_vocab, int n_embd, int rows, cudaStream_t s, bool use_pdl) {
    const int n_vtiles = (n_vocab + 31) / 32;
    if (num_blocks * 8 >= n_vtiles) {
        launch_maybe_pdl(shortlist_gemv_top16_single_kernel<R>, dim3((unsigned) num_blocks), dim3(256), 0, s, use_pdl,
                         reinterpret_cast<const uint4*>(codes), reinterpret_cast<const half2*>(scales),
                         x_q8_1, part_buf, n_vocab, n_embd, rows);
    } else {
        launch_maybe_pdl(shortlist_gemv_top16_multi_kernel<R>, dim3((unsigned) num_blocks), dim3(256), 0, s, use_pdl,
                         reinterpret_cast<const uint4*>(codes), reinterpret_cast<const half2*>(scales),
                         x_q8_1, part_buf, n_vocab, n_embd, rows);
    }
}

}  // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

void set_pdl_enabled(bool enable) { pdl_flag().store(enable ? 1 : 0, std::memory_order_relaxed); }
bool pdl_enabled() { return pdl_flag().load(std::memory_order_relaxed) != 0; }

void f32_to_bf16_vec4(const float* x, uint16_t* out, size_t n, void* stream) {
    if (n == 0) return;
    const cudaStream_t s = cs(stream);
    const bool align16_x = (((uintptr_t) x & 15) == 0);
    const bool align16_o = (((uintptr_t) out & 15) == 0);
    const bool align8_o = (((uintptr_t) out & 7) == 0);
    if (align16_x && align16_o && n >= 8) {
        const size_t n8 = (n + 7) / 8;
        const unsigned blocks = (unsigned) std::min<size_t>((n8 + 255) / 256, 65535);
        f32_to_bf16_vec8_kernel<<<blocks, 256, 0, s>>>(x, out, n);
    } else if (align16_x && align8_o && n >= 4) {
        const size_t n4 = (n + 3) / 4;
        const unsigned blocks = (unsigned) std::min<size_t>((n4 + 255) / 256, 65535);
        f32_to_bf16_vec4_kernel<<<blocks, 256, 0, s>>>(x, out, n);
    } else {
        const unsigned blocks = (unsigned) std::min<size_t>((n + 255) / 256, 65535);
        f32_to_bf16_scalar_kernel<<<blocks, 256, 0, s>>>(x, out, n);
    }
    ck_cuda("f32_to_bf16_vec4");
}

__global__ void q8_0_to_bf16_h100_kernel(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n_blocks) {
    const int64_t total_threads = n_blocks << 2;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; tid < total_threads; tid += stride) {
        const int64_t blk = tid >> 2;
        const int sub = (int) (tid & 3);
        const uint8_t* bp = src + blk * 34;
        const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + sub * 8);
        __nv_bfloat162 out[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = __float22bfloat162_rn(make_float2(d * (float) qs[2 * i], d * (float) qs[2 * i + 1]));
        }
        *reinterpret_cast<uint4*>(dst + blk * 32 + sub * 8) = *reinterpret_cast<const uint4*>(out);
    }
}

void q8_0_to_bf16_h100(const void* w_q8_0, uint16_t* dst_bf16, int64_t n_elems, void* stream) {
    if (n_elems <= 0) return;
    const int64_t n_blocks = n_elems / 32;
    const int64_t total_t = n_blocks * 4;
    const unsigned blocks = (unsigned) std::min<int64_t>((total_t + 255) / 256, 65535);
    q8_0_to_bf16_h100_kernel<<<blocks, 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(w_q8_0), dst_bf16, n_blocks);
    ck_cuda("q8_0_to_bf16_h100");
}

void gemm_bf16_tc(void* blas, const uint16_t* w, const float* x, uint16_t* x_bf16, float* y,
                  int n_in, int n_out, int rows_per_x, int rows, void* stream, bool x_already_bf16) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    const int per = (rows_per_x <= 0) ? n_out : rows_per_x;
    if (n_out % per != 0) throw std::invalid_argument("gemm_bf16_tc: n_out must be a multiple of rows_per_x");
    const int groups = n_out / per;

    cudaStream_t s = cs(stream);
    if (!s) ck_blas(cublasGetStream(h, &s), "gemm_bf16_tc: cublasGetStream");

    if (!x_already_bf16) f32_to_bf16_vec4(x, x_bf16, size_t(rows) * size_t(groups) * size_t(n_in), s);

    const float one = 1.0f;
    const float zero = 0.0f;
    if (groups == 1) {
        ck_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                             n_out, rows, n_in,
                             &one,
                             w, CUDA_R_16BF, n_in,
                             x_bf16, CUDA_R_16BF, n_in,
                             &zero,
                             y, CUDA_R_32F, n_out,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "gemm_bf16_tc");
    } else {
        ck_blas(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                           per, rows, n_in,
                                           &one,
                                           w, CUDA_R_16BF, n_in, (long long) per * n_in,
                                           x_bf16, CUDA_R_16BF, groups * n_in, n_in,
                                           &zero,
                                           y, CUDA_R_32F, n_out, per,
                                           groups,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "gemm_bf16_tc strided");
    }
}

void gemm_q8_0_bf16_tc(void* blas, const void* w_q8_0, const float* x, uint16_t* x_bf16, uint16_t* w_bf16,
                       float* y, int n_in, int n_out, int rows, void* stream, bool x_already_bf16) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    cudaStream_t s = cs(stream);
    if (!s) ck_blas(cublasGetStream(h, &s), "gemm_q8_0_bf16_tc: cublasGetStream");
    if (!x_already_bf16) f32_to_bf16_vec4(x, x_bf16, size_t(rows) * size_t(n_in), s);
    q8_0_to_bf16_h100(w_q8_0, w_bf16, int64_t(n_out) * int64_t(n_in), s);
    const float one = 1.0f, zero = 0.0f;
    ck_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                         n_out, rows, n_in,
                         &one,
                         w_bf16, CUDA_R_16BF, n_in,
                         x_bf16, CUDA_R_16BF, n_in,
                         &zero,
                         y, CUDA_R_32F, n_out,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            "gemm_q8_0_bf16_tc");
}

void gemv_bf16_h100(const uint16_t* w, const float* x, float* y, int n_in, int n_out,
                    int rows_per_x, int rows, void* stream) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const int per = (rows_per_x <= 0) ? n_out : rows_per_x;
    if (n_out % per != 0) throw std::invalid_argument("gemv_bf16_h100: n_out must be a multiple of rows_per_x");
    const int groups = n_out / per;
    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();
    const size_t x_row_stride = size_t(groups) * size_t(n_in);

    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int r = std::min(8, rows - r0);
        const float* xr = x + size_t(r0) * x_row_stride;
        float* yr = y + size_t(r0) * size_t(n_out);
        switch (r) {
            case 1: dispatch_gemv_bf16_r<1>(w, xr, yr, n_in, n_out, per, groups, 1, s, use_pdl); break;
            case 2: dispatch_gemv_bf16_r<2>(w, xr, yr, n_in, n_out, per, groups, 2, s, use_pdl); break;
            case 3: dispatch_gemv_bf16_r<3>(w, xr, yr, n_in, n_out, per, groups, 3, s, use_pdl); break;
            case 4: dispatch_gemv_bf16_r<4>(w, xr, yr, n_in, n_out, per, groups, 4, s, use_pdl); break;
            default: dispatch_gemv_bf16_r<8>(w, xr, yr, n_in, n_out, per, groups, r, s, use_pdl); break;
        }
    }
    ck_cuda("gemv_bf16_h100");
}

bool hc_mix_h100(void* blas, const float* r, const float* fn, float* mix, float* mix_part,
                 int n_embd, int rows, void* stream, bool use_tf32) {
    if (rows <= 0) return false;
    const int width = kHc * n_embd;
    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();

    // For rows = 1..8 in exact FP32 mode (or whenever mix_part is provided and rows <= 8 without TF32),
    // our 128-block fused split-K kernel computes fn @ r AND r . r in 1 single launch (~13-16 us on H100 vs ~27 us for cuBLAS+norm!).
    // For prefill (rows > 8) or TF32 Tensor-Core mode (rows >= 4 && use_tf32), use cuBLAS GemmEx + row_norm_sq.
    const bool use_cublas = (blas != nullptr) && ((rows > 8) || (rows >= 4 && (use_tf32 || mix_part == nullptr)));
    if (use_cublas) {
        const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
        const float one = 1.0f;
        const float zero = 0.0f;
        const cublasComputeType_t compute = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
        ck_blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                             kHcMix, rows, width,
                             &one,
                             fn, CUDA_R_32F, width,
                             r, CUDA_R_32F, width,
                             &zero,
                             mix, CUDA_R_32F, kHcMix + 1,
                             compute, CUBLAS_GEMM_DEFAULT),
                "hc_mix_h100: cublasGemmEx");
        hc_row_norm_sq_kernel<<<(unsigned) rows, 512, 0, s>>>(r, mix, width);
        ck_cuda("hc_mix_h100: row_norm_sq");
        return false;
    }

    if (mix_part != nullptr && (width % 4 == 0) && (((uintptr_t) r & 15) == 0) && (((uintptr_t) fn & 15) == 0)) {
        for (int r0 = 0; r0 < rows; r0 += 8) {
            const int chunk = std::min(8, rows - r0);
            const float* rr = r + size_t(r0) * width;
            float* mp = mix_part + size_t(r0) * (kHcMix + 1) * kHcSplitK;
            const dim3 grid(8, kHcSplitK);
            switch (chunk) {
                case 1: launch_maybe_pdl(hc_mix_splitk_kernel<1>, grid, dim3(128), 0, s, use_pdl, rr, fn, mp, width, 1); break;
                case 2: launch_maybe_pdl(hc_mix_splitk_kernel<2>, grid, dim3(128), 0, s, use_pdl, rr, fn, mp, width, 2); break;
                case 3: launch_maybe_pdl(hc_mix_splitk_kernel<3>, grid, dim3(128), 0, s, use_pdl, rr, fn, mp, width, 3); break;
                case 4: launch_maybe_pdl(hc_mix_splitk_kernel<4>, grid, dim3(128), 0, s, use_pdl, rr, fn, mp, width, 4); break;
                default: launch_maybe_pdl(hc_mix_splitk_kernel<8>, grid, dim3(128), 0, s, use_pdl, rr, fn, mp, width, chunk); break;
            }
        }
        ck_cuda("hc_mix_h100: splitk");
        return true;
    }

    hc_mix_direct_vec4_kernel<<<dim3(kHcMix + 1, (unsigned) rows), 256, 0, s>>>(r, fn, mix, width);
    ck_cuda("hc_mix_h100: direct");
    return false;
}

void hc_read_norm_q8_h100(const float* r, float* mix, const float* mix_part, bool reduce_part,
                          const float* scale, const float* base, const float* norm_w,
                          float* hcw, float* cur, float* xn, void* xq,
                          int n_embd, int rows, float norm_eps, float hc_eps, int sinkhorn_iters,
                          void* stream) {
    if (rows <= 0) return;
    if (n_embd % kQ8K != 0) throw std::invalid_argument("hc_read_norm_q8_h100: n_embd must be a multiple of 32");
    const cudaStream_t s = cs(stream);
    launch_maybe_pdl(hc_read_norm_q8_kernel, dim3((unsigned) rows), dim3(1024), 0, s, pdl_enabled(),
                     r, mix, mix_part, reduce_part ? 1 : 0, scale, base, norm_w,
                     hcw, cur, xn, static_cast<Q81Block*>(xq),
                     n_embd, norm_eps, hc_eps, sinkhorn_iters);
    ck_cuda("hc_read_norm_q8_h100");
}

void hc_pre_norm_q8_h100(void* blas, const float* r, const float* fn, const float* scale, const float* base,
                         const float* norm_w, float* mix, float* mix_part, float* hcw, float* cur,
                         float* xn, void* xq, int n_embd, int rows, float norm_eps, float hc_eps,
                         int sinkhorn_iters, void* stream, bool use_tf32) {
    if (rows <= 0) return;
    const bool has_part = hc_mix_h100(blas, r, fn, mix, mix_part, n_embd, rows, stream, use_tf32);
    hc_read_norm_q8_h100(r, mix, mix_part, has_part, scale, base, norm_w,
                         hcw, cur, xn, xq, n_embd, rows, norm_eps, hc_eps, sinkhorn_iters, stream);
}

void route_budget_h100(const float* logits, const float* bias, const void* const* slots,
                       int n_expert, int n_used, int rows, bool norm, float w_scale,
                       int cold_cap, int guarantee, int32_t* ids, float* w, void* stream,
                       int32_t* out_cold_count) {
    if (rows <= 0) return;
    if (n_expert <= 0 || n_expert > kMaxRouteExperts)
        throw std::invalid_argument("route_budget_h100: n_expert must be in [1, 512]");
    if (n_used <= 0 || n_used > kMaxRouteUsed || n_used > n_expert)
        throw std::invalid_argument("route_budget_h100: n_used must be in [1, min(16, n_expert)]");
    if (rows > kMaxRouteRows)
        throw std::invalid_argument("route_budget_h100: rows must be in [1, 16]");

    const cudaStream_t s = cs(stream);
    const bool budgeted = (cold_cap > 0) && (rows > 1 || guarantee == 0) && (slots != nullptr);
    const int guar = std::clamp(guarantee, 0, n_used);

    if (!budgeted) {
        const unsigned threads = (unsigned) (rows * 32);
        if (n_expert <= 256) {
            route_exact_1blk_kernel<8><<<1, threads, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                             norm, w_scale, ids, w, out_cold_count);
        } else if (n_expert <= 320) {
            route_exact_1blk_kernel<10><<<1, threads, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                              norm, w_scale, ids, w, out_cold_count);
        } else {
            route_exact_1blk_kernel<16><<<1, threads, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                              norm, w_scale, ids, w, out_cold_count);
        }
    } else {
        if (n_expert <= 256) {
            route_budget_1blk_kernel<8><<<1, 512, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                          norm, w_scale, cold_cap, guar, ids, w, out_cold_count);
        } else if (n_expert <= 320) {
            route_budget_1blk_kernel<10><<<1, 512, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                           norm, w_scale, cold_cap, guar, ids, w, out_cold_count);
        } else {
            route_budget_1blk_kernel<16><<<1, 512, 0, s>>>(logits, bias, slots, n_expert, n_used, rows,
                                                           norm, w_scale, cold_cap, guar, ids, w, out_cold_count);
        }
    }
    ck_cuda("route_budget_h100");
}

template <int PER>
__global__ void route_prefill_masked_h100_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const uint8_t* __restrict__ allowed_mask,
    int n_expert,
    int n_used,
    int n_pick,
    int rows,
    bool norm,
    float w_scale,
    int32_t* __restrict__ ids,
    float* __restrict__ w) {
    const int warp_id = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (warp_id >= rows) return;

    const float* row_l = logits + (size_t) warp_id * (size_t) n_expert;
    float p_reg[PER];
    float s_reg[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int e = i * 32 + lane;
        if (e < n_expert) {
            const float pr = 1.0f / (1.0f + expf(-row_l[e]));
            p_reg[i] = pr;
            const bool ok = !allowed_mask || (allowed_mask[e] != 0);
            s_reg[i] = ok ? (pr + (bias ? bias[e] : 0.0f)) : -1e30f;
        } else {
            p_reg[i] = 0.0f;
            s_reg[i] = -INFINITY;
        }
    }

    int32_t picked_id[kMaxRouteUsed];
    float picked_p[kMaxRouteUsed];
    float sum = 0.0f;

    for (int k = 0; k < n_pick; ++k) {
        float best_s = -INFINITY;
        int best_e = n_expert;
        float best_p = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = i * 32 + lane;
            const float sc = s_reg[i];
            if (sc > best_s || (sc == best_s && e < best_e)) {
                best_s = sc;
                best_e = e;
                best_p = p_reg[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float op = __shfl_xor_sync(0xffffffffu, best_p, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
                best_p = op;
            }
        }
        if (best_e >= n_expert) {
            best_e = k % n_expert;
            best_p = 0.0f;
        }
        picked_id[k] = best_e;
        picked_p[k] = best_p;
        sum += best_p;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            if (i * 32 + lane == best_e) s_reg[i] = -INFINITY;
        }
    }

    const float denom = norm ? fmaxf(sum, kMinWeightSum) : 1.0f;
    const float mul = (w_scale != 0.0f ? w_scale : 1.0f) / denom;
    if (lane < n_used) {
        const size_t out_off = (size_t) warp_id * (size_t) n_used + (size_t) lane;
        if (lane < n_pick) {
            ids[out_off] = picked_id[lane];
            w[out_off] = picked_p[lane] * mul;
        } else {
            ids[out_off] = 0;
            w[out_off] = 0.0f;
        }
    }
}

void route_prefill_masked_h100(const float* logits, const float* bias, const uint8_t* allowed_mask,
                               int n_expert, int n_used, int rows, bool norm, float w_scale,
                               int32_t* ids, float* w, void* stream, int n_pick) {
    if (rows <= 0) return;
    if (n_expert <= 0 || n_expert > kMaxRouteExperts || n_used <= 0 || n_used > kMaxRouteUsed)
        throw std::invalid_argument("route_prefill_masked_h100: unsupported shape");
    const int eff_pick = (n_pick > 0 && n_pick < n_used) ? n_pick : n_used;
    const cudaStream_t s = cs(stream);
    const unsigned blocks = (unsigned) ((rows + 7) / 8);
    if (n_expert <= 256) {
        route_prefill_masked_h100_kernel<8><<<blocks, 256, 0, s>>>(
            logits, bias, allowed_mask, n_expert, n_used, eff_pick, rows, norm, w_scale, ids, w);
    } else if (n_expert <= 320) {
        route_prefill_masked_h100_kernel<10><<<blocks, 256, 0, s>>>(
            logits, bias, allowed_mask, n_expert, n_used, eff_pick, rows, norm, w_scale, ids, w);
    } else {
        route_prefill_masked_h100_kernel<16><<<blocks, 256, 0, s>>>(
            logits, bias, allowed_mask, n_expert, n_used, eff_pick, rows, norm, w_scale, ids, w);
    }
    ck_cuda("route_prefill_masked_h100");
}

void far_plan_split(const void* const* slots, const void* const* far,
                    const int32_t* ids, int rr, int n_expert,
                    uint8_t* stage, size_t stride,
                    void** tab, FarFetch* fetch, int32_t* fetch_count,
                    IdsGroups* hit_grp, IdsGroups* miss_grp,
                    int32_t* hit_slots, int32_t* hit_count,
                    int32_t* miss_slots, int32_t* miss_count,
                    void* stream) {
    if (rr < 0 || rr > 64) throw std::invalid_argument("far_plan_split: rr must be in [0, 64]");
    far_plan_split_kernel<<<1, 256, 0, cs(stream)>>>(
        slots, far, ids, rr, n_expert, stage, stride, tab, fetch, fetch_count,
        hit_grp, miss_grp, hit_slots, hit_count, miss_slots, miss_count);
    ck_cuda("far_plan_split");
}

void far_plan_hybrid(const void* const* slots, const void* const* far,
                     const int32_t* ids, int rr, int n_expert,
                     uint8_t* stage, size_t stride,
                     int max_dma_cap, int dma_pct, int min_dma_unique,
                     void** tab, FarFetch* fetch, int32_t* fetch_count,
                     IdsGroups* hit_grp, IdsGroups* miss_grp,
                     void* stream) {
    if (rr < 0 || rr > 64) throw std::invalid_argument("far_plan_hybrid: rr must be in [0, 64]");
    far_plan_hybrid_kernel<<<1, 256, 0, cs(stream)>>>(
        slots, far, ids, rr, n_expert, stage, stride,
        max_dma_cap, dma_pct, min_dma_unique,
        tab, fetch, fetch_count, hit_grp, miss_grp);
    ck_cuda("far_plan_hybrid");
}

__global__ void broadcast_streams_h100_vec4_kernel(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    int n_embd4,
    int rows,
    int n_streams) {
    const size_t total = (size_t) rows * (size_t) n_embd4;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t row = idx / (size_t) n_embd4;
        const size_t col = idx - row * (size_t) n_embd4;
        const float4 v = src[idx];
        float4* out = dst + row * (size_t) n_streams * (size_t) n_embd4 + col;
#pragma unroll
        for (int h = 0; h < n_streams; ++h) {
            out[(size_t) h * (size_t) n_embd4] = v;
        }
    }
}

__global__ void broadcast_streams_h100_scalar_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n_embd,
    int rows,
    int n_streams) {
    const size_t total = (size_t) rows * (size_t) n_embd;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t row = idx / (size_t) n_embd;
        const size_t col = idx - row * (size_t) n_embd;
        const float v = src[idx];
        float* out = dst + row * (size_t) n_streams * (size_t) n_embd + col;
        for (int h = 0; h < n_streams; ++h) {
            out[(size_t) h * (size_t) n_embd] = v;
        }
    }
}

void broadcast_streams_h100(const float* src, float* dst, int n_embd, int rows, int n_streams, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_streams <= 0) return;
    if ((n_embd & 3) == 0 && (((uintptr_t) src | (uintptr_t) dst) & 15u) == 0) {
        const int e4 = n_embd >> 2;
        const size_t total = (size_t) rows * (size_t) e4;
        const unsigned blocks = (unsigned) std::min<size_t>((total + 255) / 256, 2048);
        broadcast_streams_h100_vec4_kernel<<<blocks, 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<float4*>(dst), e4, rows, n_streams);
    } else {
        const size_t total = (size_t) rows * (size_t) n_embd;
        const unsigned blocks = (unsigned) std::min<size_t>((total + 255) / 256, 2048);
        broadcast_streams_h100_scalar_kernel<<<blocks, 256, 0, cs(stream)>>>(src, dst, n_embd, rows, n_streams);
    }
    ck_cuda("broadcast_streams_h100");
}

void warmup_cublas_h100(void* blas, void* stream) {
    if (!blas) return;
    const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    const cudaStream_t s = cs(stream);
    void* buf = nullptr;
    // 16x16 matrices for TF32, FP32, FP16, BF16, and StridedBatched FP16/BF16 (2 batches): 16 KiB total.
    if (cudaMalloc(&buf, 16384) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    (void) cudaMemsetAsync(buf, 0, 16384, s);
    float* fA = static_cast<float*>(buf);
    float* fB = fA + 256;
    float* fC = fB + 256;
    uint16_t* bA = reinterpret_cast<uint16_t*>(fC + 256);
    uint16_t* bB = bA + 512;
    const float one = 1.0f, zero = 0.0f;
    (void) cublasSetStream(h, s);
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                        fA, CUDA_R_32F, 16, fB, CUDA_R_32F, 16, &zero,
                        fC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                        fA, CUDA_R_32F, 16, fB, CUDA_R_32F, 16, &zero,
                        fC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                        bA, CUDA_R_16BF, 16, bB, CUDA_R_16BF, 16, &zero,
                        fC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    (void) cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                                      bA, CUDA_R_16BF, 16, 256,
                                      bB, CUDA_R_16BF, 16, 256, &zero,
                                      fC, CUDA_R_32F, 16, 256, 2,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    // Warm FP16 Tensor-Core GEMM & StridedBatched GEMM (used by DSA indexer & FlashMLA cuBLAS fallback on blk.3!).
    (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                        bA, CUDA_R_16F, 16, bB, CUDA_R_16F, 16, &zero,
                        fC, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    (void) cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                                      bA, CUDA_R_16F, 16, 256,
                                      bB, CUDA_R_16F, 16, 256, &zero,
                                      fC, CUDA_R_32F, 16, 256, 2,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    (void) cudaStreamSynchronize(s);
    (void) cudaFree(buf);
}

void far_pull_h100(const FarFetch* fetch, const int32_t* count, int most, size_t bytes,
                   void* stream, int blocks_per_fetch) {
    if (most <= 0 || bytes == 0) return;
    if (bytes % 16 != 0) throw std::invalid_argument("far_pull_h100: bytes must be a multiple of 16");
    const int bpf = (blocks_per_fetch > 0) ? blocks_per_fetch : 32;
    far_pull_h100_kernel<<<dim3((unsigned) bpf, (unsigned) most), 256, 0, cs(stream)>>>(fetch, count, bytes / 16);
    ck_cuda("far_pull_h100");
}

void far_overlap_launch(void* compute_stream, void* pull_stream, void* plan_ready_event,
                        const FarFetch* fetch, const int32_t* count, int most, size_t bytes,
                        void* pull_done_event, int blocks_per_fetch) {
    const cudaStream_t cst = cs(compute_stream);
    const cudaStream_t pst = cs(pull_stream);
    const cudaEvent_t ev_plan = static_cast<cudaEvent_t>(plan_ready_event);
    const cudaEvent_t ev_done = static_cast<cudaEvent_t>(pull_done_event);
    ck_cuda_err(cudaEventRecord(ev_plan, cst), "far_overlap_launch: record plan");
    ck_cuda_err(cudaStreamWaitEvent(pst, ev_plan, 0), "far_overlap_launch: wait plan");
    far_pull_h100(fetch, count, most, bytes, pull_stream, blocks_per_fetch);
    ck_cuda_err(cudaEventRecord(ev_done, pst), "far_overlap_launch: record done");
}

void far_overlap_join(void* compute_stream, void* pull_done_event) {
    ck_cuda_err(cudaStreamWaitEvent(cs(compute_stream), static_cast<cudaEvent_t>(pull_done_event), 0),
                "far_overlap_join: wait done");
}

size_t likeliest_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 0;
    const int slots = std::max(132, max_rows * 16);
    return size_t(slots) * sizeof(LikeliestPart);
}

void likeliest_h100(const float* logits, int n_vocab, int rows, Likeliest* out,
                    void* scratch, void* stream) {
    if (rows <= 0 || n_vocab <= 0) return;
    const cudaStream_t s = cs(stream);
    const int splits = likeliest_splits(n_vocab, rows);
    auto* parts = static_cast<LikeliestPart*>(scratch);
    likeliest_split_stage1_kernel<<<dim3((unsigned) splits, (unsigned) rows), 256, 0, s>>>(
        logits, n_vocab, splits, parts);
    likeliest_split_stage2_kernel<<<(unsigned) rows, 128, 0, s>>>(parts, n_vocab, splits, out);
    ck_cuda("likeliest_h100");
}

size_t relaxed_rank_scratch_bytes(int max_rows) {
    if (max_rows <= 0) return 0;
    const int slots = std::max(132, max_rows * 16);
    return size_t(slots) * sizeof(RankPart);
}

void relaxed_rank_h100(const float* logits, const int32_t* draft_tokens, int n_vocab, int rows,
                       int top_k, float margin, int32_t* out_above, float* out_gap,
                       uint8_t* out_accept, void* scratch, void* stream) {
    if (rows <= 0 || n_vocab <= 0) return;
    const cudaStream_t s = cs(stream);
    const int splits = likeliest_splits(n_vocab, rows);
    auto* parts = static_cast<RankPart*>(scratch);
    relaxed_rank_stage1_kernel<<<dim3((unsigned) splits, (unsigned) rows), 256, 0, s>>>(
        logits, draft_tokens, n_vocab, splits, parts);
    relaxed_rank_stage2_kernel<<<(unsigned) rows, 128, 0, s>>>(
        logits, draft_tokens, parts, n_vocab, splits, top_k, margin, out_above, out_gap, out_accept);
    ck_cuda("relaxed_rank_h100");
}

void embed_q8_0_hc_h100(const void* token_embd_q8_0, const int32_t* tokens, float* out,
                        int n_embd, int n_vocab, int rows, int n_streams,
                        float embed_scale, void* stream) {
    if (rows <= 0 || n_embd <= 0 || n_streams <= 0) return;
    if (n_embd % kQ8K != 0) throw std::invalid_argument("embed_q8_0_hc_h100: n_embd must be a multiple of 32");
    const cudaStream_t s = cs(stream);
    const int nb = n_embd / kQ8K;
    const auto* embd = static_cast<const uint8_t*>(token_embd_q8_0);
    if (rows <= 4) {
        embed_q8_0_hc_kernel<1><<<dim3((unsigned) nb, (unsigned) rows), 32, 0, s>>>(
            embd, tokens, out, n_embd, n_vocab, n_streams, embed_scale);
    } else {
        embed_q8_0_hc_kernel<4><<<dim3((unsigned) ((nb + 3) / 4), (unsigned) rows), 128, 0, s>>>(
            embd, tokens, out, n_embd, n_vocab, n_streams, embed_scale);
    }
    ck_cuda("embed_q8_0_hc_h100");
}

void shortlist_pack_q8_0_to_2bit(const void* lm_head_q8_0, uint32_t* codes_out, uint16_t* scales_out,
                                 int n_vocab, int n_embd, bool fit_scales, void* stream) {
    if (n_vocab <= 0 || n_embd <= 0) return;
    if (n_embd % 64 != 0) throw std::invalid_argument("shortlist_pack_q8_0_to_2bit: n_embd must be a multiple of 64");
    const int nb = n_embd / 32;
    const int nb2 = nb / 2;
    const int n_vtiles = (n_vocab + 31) / 32;
    const int total_warps = n_vtiles * nb2;
    const unsigned blocks = (unsigned) ((total_warps + 7) / 8);
    shortlist_pack_soa32_kernel<<<blocks, 256, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(lm_head_q8_0),
        reinterpret_cast<uint4*>(codes_out), reinterpret_cast<half2*>(scales_out),
        n_vocab, nb, fit_scales);
    ck_cuda("shortlist_pack_q8_0_to_2bit");
}

void shortlist_gemv_2bit(const uint32_t* codes, const uint16_t* scales,
                         const float* x, const void* x_q8_1, void* q8_1_scratch,
                         float* logits_approx, int n_vocab, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_vocab <= 0 || n_embd <= 0) return;
    if (n_embd % 64 != 0) throw std::invalid_argument("shortlist_gemv_2bit: n_embd must be a multiple of 64");
    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    if (!xq) {
        if (!q8_1_scratch) throw std::invalid_argument("shortlist_gemv_2bit: requires x_q8_1 or q8_1_scratch");
        const int n_total = rows * n_embd;
        shortlist_quant_q8_1_kernel<<<(unsigned) ((n_total + 255) / 256), 256, 0, s>>>(
            x, static_cast<Q81Block*>(q8_1_scratch), n_total);
        xq = static_cast<const Q81Block*>(q8_1_scratch);
    }
    const size_t nb = size_t(n_embd / 32);
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int r = std::min(8, rows - r0);
        const Q81Block* xqr = xq + size_t(r0) * nb;
        float* lr = logits_approx + size_t(r0) * size_t(n_vocab);
        switch (r) {
            case 1: launch_shortlist_gemv_2bit_r<1>(codes, scales, xqr, lr, n_vocab, n_embd, 1, s, use_pdl); break;
            case 2: launch_shortlist_gemv_2bit_r<2>(codes, scales, xqr, lr, n_vocab, n_embd, 2, s, use_pdl); break;
            case 3: launch_shortlist_gemv_2bit_r<3>(codes, scales, xqr, lr, n_vocab, n_embd, 3, s, use_pdl); break;
            case 4: launch_shortlist_gemv_2bit_r<4>(codes, scales, xqr, lr, n_vocab, n_embd, 4, s, use_pdl); break;
            default: launch_shortlist_gemv_2bit_r<8>(codes, scales, xqr, lr, n_vocab, n_embd, r, s, use_pdl); break;
        }
    }
    ck_cuda("shortlist_gemv_2bit");
}

void shortlist_rescore_q8_0(const void* lm_head_q8_0, const float* x, const int32_t* cand_ids_in,
                            int n_vocab, int n_embd, int rows,
                            Likeliest* top1_out, int32_t* cand_ids_out,
                            float* cand_logits_out, float* cand_probs_out, void* stream) {
    if (rows <= 0 || n_vocab <= 0 || n_embd <= 0) return;
    if (n_embd % 32 != 0) throw std::invalid_argument("shortlist_rescore_q8_0: n_embd must be a multiple of 32");
    shortlist_rescore_only_kernel<<<(unsigned) rows, 512, 0, cs(stream)>>>(
        static_cast<const uint8_t*>(lm_head_q8_0), x, cand_ids_in, n_vocab, n_embd,
        top1_out, cand_ids_out, cand_logits_out, cand_probs_out);
    ck_cuda("shortlist_rescore_q8_0");
}

// ---- ShortlistHead2Bit RAII class ----

ShortlistHead2Bit::~ShortlistHead2Bit() { release(); }

ShortlistHead2Bit::ShortlistHead2Bit(ShortlistHead2Bit&& o) noexcept
    : d_q8_0_ref_(o.d_q8_0_ref_),
      d_codes_(o.d_codes_),
      d_scales_(o.d_scales_),
      d_x_q8_1_(o.d_x_q8_1_),
      d_part_buf_(o.d_part_buf_),
      n_vocab_(o.n_vocab_),
      n_embd_(o.n_embd_),
      max_rows_(o.max_rows_),
      num_blocks_(o.num_blocks_) {
    o.d_q8_0_ref_ = nullptr;
    o.d_codes_ = nullptr;
    o.d_scales_ = nullptr;
    o.d_x_q8_1_ = nullptr;
    o.d_part_buf_ = nullptr;
    o.n_vocab_ = o.n_embd_ = o.max_rows_ = o.num_blocks_ = 0;
}

ShortlistHead2Bit& ShortlistHead2Bit::operator=(ShortlistHead2Bit&& o) noexcept {
    if (this != &o) {
        release();
        d_q8_0_ref_ = o.d_q8_0_ref_;
        d_codes_ = o.d_codes_;
        d_scales_ = o.d_scales_;
        d_x_q8_1_ = o.d_x_q8_1_;
        d_part_buf_ = o.d_part_buf_;
        n_vocab_ = o.n_vocab_;
        n_embd_ = o.n_embd_;
        max_rows_ = o.max_rows_;
        num_blocks_ = o.num_blocks_;
        o.d_q8_0_ref_ = nullptr;
        o.d_codes_ = nullptr;
        o.d_scales_ = nullptr;
        o.d_x_q8_1_ = nullptr;
        o.d_part_buf_ = nullptr;
        o.n_vocab_ = o.n_embd_ = o.max_rows_ = o.num_blocks_ = 0;
    }
    return *this;
}

void ShortlistHead2Bit::release() {
    if (d_codes_) cudaFree(d_codes_);
    if (d_scales_) cudaFree(d_scales_);
    if (d_x_q8_1_) cudaFree(d_x_q8_1_);
    if (d_part_buf_) cudaFree(d_part_buf_);
    d_q8_0_ref_ = nullptr;
    d_codes_ = nullptr;
    d_scales_ = nullptr;
    d_x_q8_1_ = nullptr;
    d_part_buf_ = nullptr;
    n_vocab_ = n_embd_ = max_rows_ = num_blocks_ = 0;
}

size_t ShortlistHead2Bit::weight_bytes() const noexcept {
    if (!d_codes_) return 0;
    const size_t v_pad = size_t((n_vocab_ + 31) / 32) * 32;
    const size_t code_bytes = v_pad * size_t(n_embd_ / 16) * sizeof(uint32_t);
    const size_t scale_bytes = v_pad * size_t(n_embd_ / 32) * sizeof(uint16_t);
    return code_bytes + scale_bytes;
}

size_t ShortlistHead2Bit::scratch_bytes() const noexcept {
    if (!d_codes_) return 0;
    const size_t xq_bytes = size_t(max_rows_) * size_t(n_embd_ / 32) * sizeof(Q81Block);
    const size_t part_bytes = size_t(max_rows_) * size_t(num_blocks_) * size_t(kShortlistK) * sizeof(CandPair);
    return xq_bytes + part_bytes;
}

void ShortlistHead2Bit::pack_from_q8_0(const void* lm_head_q8_0, int n_vocab, int n_embd,
                                       int max_rows, void* stream, bool fit_scales) {
    if (!lm_head_q8_0 || n_vocab <= 0 || n_embd <= 0 || n_embd % 64 != 0 || max_rows <= 0) {
        throw std::invalid_argument("ShortlistHead2Bit::pack_from_q8_0: invalid shape");
    }
    release();

    n_vocab_ = n_vocab;
    n_embd_ = n_embd;
    max_rows_ = max_rows;
    d_q8_0_ref_ = lm_head_q8_0;
    const int n_vtiles = (n_vocab + 31) / 32;
    const size_t v_pad = size_t(n_vtiles) * 32;
    // 1 block = 8 warps = 256 vocab rows; capped at 640 so Stage 2 fits <= 20 cands/thread.
    // For GLM 154,880: 605 blocks -> 1 tile/warp, zero load imbalance!
    num_blocks_ = std::min(kMaxShortlistBlocks, std::max(1, (n_vtiles + 7) / 8));

    const size_t code_bytes = v_pad * size_t(n_embd / 16) * sizeof(uint32_t);
    const size_t scale_bytes = v_pad * size_t(n_embd / 32) * sizeof(uint16_t);
    const size_t xq_bytes = size_t(max_rows) * size_t(n_embd / 32) * sizeof(Q81Block);
    const size_t part_bytes = size_t(max_rows) * size_t(num_blocks_) * size_t(kShortlistK) * sizeof(CandPair);

    try {
        ck_cuda_err(cudaMalloc(&d_codes_, code_bytes), "ShortlistHead2Bit: malloc codes");
        ck_cuda_err(cudaMalloc(&d_scales_, scale_bytes), "ShortlistHead2Bit: malloc scales");
        ck_cuda_err(cudaMalloc(&d_x_q8_1_, xq_bytes), "ShortlistHead2Bit: malloc x_q8_1");
        ck_cuda_err(cudaMalloc(&d_part_buf_, part_bytes), "ShortlistHead2Bit: malloc part_buf");
        shortlist_pack_q8_0_to_2bit(lm_head_q8_0, d_codes_, d_scales_, n_vocab, n_embd, fit_scales, stream);
    } catch (...) {
        release();
        throw;
    }
}

void ShortlistHead2Bit::gemv_2bit(const float* x, const void* x_q8_1, float* logits_approx,
                                  int rows, void* stream) const {
    if (!d_codes_) throw std::logic_error("ShortlistHead2Bit::gemv_2bit: not packed");
    if (rows > max_rows_ && !x_q8_1)
        throw std::invalid_argument("ShortlistHead2Bit::gemv_2bit: rows exceeds max_rows scratch");
    shortlist_gemv_2bit(d_codes_, d_scales_, x, x_q8_1, d_x_q8_1_, logits_approx,
                        n_vocab_, n_embd_, rows, stream);
}

void ShortlistHead2Bit::run(const float* x, const void* x_q8_1, int rows,
                            Likeliest* top1_out, int32_t* cand_ids_out,
                            float* cand_logits_out, float* cand_probs_out, void* stream) const {
    if (!d_codes_) throw std::logic_error("ShortlistHead2Bit::run: not packed");
    if (rows <= 0) return;
    if (rows > max_rows_) throw std::invalid_argument("ShortlistHead2Bit::run: rows exceeds max_rows");

    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();
    const Q81Block* xq = static_cast<const Q81Block*>(x_q8_1);
    if (!xq) {
        const int n_total = rows * n_embd_;
        shortlist_quant_q8_1_kernel<<<(unsigned) ((n_total + 255) / 256), 256, 0, s>>>(
            x, static_cast<Q81Block*>(d_x_q8_1_), n_total);
        xq = static_cast<const Q81Block*>(d_x_q8_1_);
    }

    auto* parts = static_cast<CandPair*>(d_part_buf_);
    const size_t nb = size_t(n_embd_ / 32);
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int r = std::min(8, rows - r0);
        const Q81Block* xqr = xq + size_t(r0) * nb;
        CandPair* pr = parts + size_t(r0) * size_t(num_blocks_) * size_t(kShortlistK);
        switch (r) {
            case 1: launch_shortlist_stage1_r<1>(d_codes_, d_scales_, xqr, pr, num_blocks_, n_vocab_, n_embd_, 1, s, use_pdl); break;
            case 2: launch_shortlist_stage1_r<2>(d_codes_, d_scales_, xqr, pr, num_blocks_, n_vocab_, n_embd_, 2, s, use_pdl); break;
            case 3: launch_shortlist_stage1_r<3>(d_codes_, d_scales_, xqr, pr, num_blocks_, n_vocab_, n_embd_, 3, s, use_pdl); break;
            case 4: launch_shortlist_stage1_r<4>(d_codes_, d_scales_, xqr, pr, num_blocks_, n_vocab_, n_embd_, 4, s, use_pdl); break;
            default: launch_shortlist_stage1_r<8>(d_codes_, d_scales_, xqr, pr, num_blocks_, n_vocab_, n_embd_, r, s, use_pdl); break;
        }
    }

    const int total_cands = num_blocks_ * kShortlistK;
    launch_maybe_pdl(shortlist_merge_rescore_q8_0_kernel, dim3((unsigned) rows), dim3(512), 0, s, use_pdl,
                     parts, total_cands, static_cast<const uint8_t*>(d_q8_0_ref_), x,
                     n_vocab_, n_embd_, top1_out, cand_ids_out, cand_logits_out, cand_probs_out);
    ck_cuda("ShortlistHead2Bit::run");
}

// ============================================================================
// Component 6: Fused GLM-5.3-Flash KDA Gate BF16 Projections (cuts 4 launches/layer)
// ============================================================================

template <int R>
__global__ void __launch_bounds__(256) kda_gates_a_bf16_kernel(
    const uint16_t* __restrict__ w_fa, const uint16_t* __restrict__ w_ga, const uint16_t* __restrict__ w_beta,
    const float* xn_, float* fa_, float* ga_, float* beta_,
    int n_embd, int r_f, int r_g, int n_head, int rows) {
    const float* HIBANA_PDL_RESTRICT xn = xn_;
    float* HIBANA_PDL_RESTRICT fa = fa_;
    float* HIBANA_PDL_RESTRICT ga = ga_;
    float* HIBANA_PDL_RESTRICT beta = beta_;
    pdl_wait();

    const int blk = int(blockIdx.x);
    const uint16_t* wr;
    float* y_base;
    int y_stride;
    int o;
    if (blk < r_f) {
        o = blk;
        wr = w_fa + size_t(o) * n_embd;
        y_base = fa;
        y_stride = r_f;
    } else if (blk < r_f + r_g) {
        o = blk - r_f;
        wr = w_ga + size_t(o) * n_embd;
        y_base = ga;
        y_stride = r_g;
    } else {
        o = blk - r_f - r_g;
        wr = w_beta + size_t(o) * n_embd;
        y_base = beta;
        y_stride = n_head;
    }

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8 = n_embd >> 3;
    const uint4* wr4 = reinterpret_cast<const uint4*>(wr);

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int i8 = tid; i8 < n8; i8 += 256) {
        const uint4 wv = wr4[i8];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float4* xr = reinterpret_cast<const float4*>(xn + size_t(r) * n_embd);
                const float4 a0 = xr[2 * i8 + 0];
                const float4 a1 = xr[2 * i8 + 1];
                float t = acc[r];
                t = fmaf(f0.x, a0.x, t);
                t = fmaf(f0.y, a0.y, t);
                t = fmaf(f1.x, a0.z, t);
                t = fmaf(f1.y, a0.w, t);
                t = fmaf(f2.x, a1.x, t);
                t = fmaf(f2.y, a1.y, t);
                t = fmaf(f3.x, a1.z, t);
                t = fmaf(f3.y, a1.w, t);
                acc[r] = t;
            }
        }
    }

    __shared__ float s_part[8][R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            const float s = warp_sum(acc[r]);
            if (lane == 0) s_part[warp][r] = s;
        }
    }
    __syncthreads();
    pdl_trigger();
    if (tid < rows) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_part[w][tid];
        y_base[size_t(tid) * y_stride + o] = sum;
    }
}

template <int R>
__global__ void __launch_bounds__(128) kda_gates_b_bf16_kernel(
    const uint16_t* __restrict__ w_fb, const float* __restrict__ dt_b, const float* fa_,
    const uint16_t* __restrict__ w_gb, const float* ga_,
    float* g1_, float* g2_,
    int r_f, int r_g, int d_inner, int rows) {
    const float* HIBANA_PDL_RESTRICT fa = fa_;
    const float* HIBANA_PDL_RESTRICT ga = ga_;
    float* HIBANA_PDL_RESTRICT g1 = g1_;
    float* HIBANA_PDL_RESTRICT g2 = g2_;
    pdl_wait();

    const bool is_g2 = (blockIdx.y != 0);
    const int n_in = is_g2 ? r_g : r_f;
    const uint16_t* w = is_g2 ? w_gb : w_fb;
    const float* x = is_g2 ? ga : fa;
    float* y = is_g2 ? g2 : g1;

    const int sub = threadIdx.x >> 4;   // 0..7 (8 output rows per 128-thread block)
    const int lane = threadIdx.x & 15;  // 16 lanes per output row
    const int o = int(blockIdx.x) * 8 + sub;
    if (o >= d_inner) {
        pdl_trigger();
        return;
    }

    const int n8 = n_in >> 3;
    const uint4* wr4 = reinterpret_cast<const uint4*>(w + size_t(o) * n_in);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int i8 = lane; i8 < n8; i8 += 16) {
        const uint4 wv = wr4[i8];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < rows) {
                const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * n_in);
                const float4 a0 = xr[2 * i8 + 0];
                const float4 a1 = xr[2 * i8 + 1];
                float t = acc[r];
                t = fmaf(f0.x, a0.x, t);
                t = fmaf(f0.y, a0.y, t);
                t = fmaf(f1.x, a0.z, t);
                t = fmaf(f1.y, a0.w, t);
                t = fmaf(f2.x, a1.x, t);
                t = fmaf(f2.y, a1.y, t);
                t = fmaf(f3.x, a1.z, t);
                t = fmaf(f3.y, a1.w, t);
                acc[r] = t;
            }
        }
    }

    const float bias = (!is_g2 && dt_b) ? dt_b[o] : 0.0f;
    pdl_trigger();
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < rows) {
            float s = acc[r];
            s += __shfl_xor_sync(0xffffffffu, s, 8, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 4, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 2, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 1, 16);
            if (lane == 0) y[size_t(r) * d_inner + o] = s + bias;
        }
    }
}

void kda_gates_a_bf16_h100(const void* w_fa, const void* w_ga, const void* w_beta,
                           const float* xn, float* fa, float* ga, float* beta,
                           int n_embd, int r_f, int r_g, int n_head, int rows, void* stream) {
    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();
    const dim3 grid((unsigned) (r_f + r_g + n_head));
    const dim3 blk(256);
    const auto* wf = static_cast<const uint16_t*>(w_fa);
    const auto* wg = static_cast<const uint16_t*>(w_ga);
    const auto* wb = static_cast<const uint16_t*>(w_beta);
    switch (rows) {
        case 1: launch_maybe_pdl(kda_gates_a_bf16_kernel<1>, grid, blk, 0, s, use_pdl, wf, wg, wb, xn, fa, ga, beta, n_embd, r_f, r_g, n_head, 1); break;
        case 2: launch_maybe_pdl(kda_gates_a_bf16_kernel<2>, grid, blk, 0, s, use_pdl, wf, wg, wb, xn, fa, ga, beta, n_embd, r_f, r_g, n_head, 2); break;
        case 3: launch_maybe_pdl(kda_gates_a_bf16_kernel<3>, grid, blk, 0, s, use_pdl, wf, wg, wb, xn, fa, ga, beta, n_embd, r_f, r_g, n_head, 3); break;
        case 4: launch_maybe_pdl(kda_gates_a_bf16_kernel<4>, grid, blk, 0, s, use_pdl, wf, wg, wb, xn, fa, ga, beta, n_embd, r_f, r_g, n_head, 4); break;
        default: launch_maybe_pdl(kda_gates_a_bf16_kernel<8>, grid, blk, 0, s, use_pdl, wf, wg, wb, xn, fa, ga, beta, n_embd, r_f, r_g, n_head, rows); break;
    }
    ck_cuda("kda_gates_a_bf16_h100");
}

void kda_gates_b_bf16_h100(const void* w_fb, const float* dt_b, const float* fa,
                           const void* w_gb, const float* ga,
                           float* g1, float* g2,
                           int r_f, int r_g, int d_inner, int rows, void* stream) {
    const cudaStream_t s = cs(stream);
    const bool use_pdl = pdl_enabled();
    const dim3 grid((unsigned) ((d_inner + 7) / 8), 2u);
    const dim3 blk(128);
    const auto* wfb = static_cast<const uint16_t*>(w_fb);
    const auto* wgb = static_cast<const uint16_t*>(w_gb);
    switch (rows) {
        case 1: launch_maybe_pdl(kda_gates_b_bf16_kernel<1>, grid, blk, 0, s, use_pdl, wfb, dt_b, fa, wgb, ga, g1, g2, r_f, r_g, d_inner, 1); break;
        case 2: launch_maybe_pdl(kda_gates_b_bf16_kernel<2>, grid, blk, 0, s, use_pdl, wfb, dt_b, fa, wgb, ga, g1, g2, r_f, r_g, d_inner, 2); break;
        case 3: launch_maybe_pdl(kda_gates_b_bf16_kernel<3>, grid, blk, 0, s, use_pdl, wfb, dt_b, fa, wgb, ga, g1, g2, r_f, r_g, d_inner, 3); break;
        case 4: launch_maybe_pdl(kda_gates_b_bf16_kernel<4>, grid, blk, 0, s, use_pdl, wfb, dt_b, fa, wgb, ga, g1, g2, r_f, r_g, d_inner, 4); break;
        default: launch_maybe_pdl(kda_gates_b_bf16_kernel<8>, grid, blk, 0, s, use_pdl, wfb, dt_b, fa, wgb, ga, g1, g2, r_f, r_g, d_inner, rows); break;
    }
    ck_cuda("kda_gates_b_bf16_h100");
}

}  // namespace strata::poly::hibana
