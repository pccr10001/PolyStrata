// src/poly/wgmma_moe_h100.cu - Hopper sm_90a WGMMA FP16 magic-bias fused-dequant grouped MoE GEMM.
#include "wgmma_moe_h100.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly::hibana {
namespace {

constexpr float kHalfMax = 65504.f;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

inline size_t f16_data_bytes(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols * 2 + 15) & ~size_t(15);
}

inline void ck_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__host__ __device__ constexpr int wgmma_raw_bytes(int T) {
    return T == 12 ? 144 : T == 13 ? 176 : T == 14 ? 210 : T == 8 ? 272 : 0;
}

__device__ __forceinline__ float warp_max_f(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// Fast vectorized power-of-2 scaled FP32 -> FP16 row quantizer (11-bit mantissa, zero overflow/underflow).
__global__ void __launch_bounds__(256) wgmma_quant_f16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ ids, int64_t ld, int K, int64_t rows,
    __half* __restrict__ dst_h, float* __restrict__ back) {
    const int64_t row = (int64_t) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (int64_t) ids[row] : row) * ld;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_max[8];

    const bool vec4 = (((uintptr_t) src & 15) == 0) && ((K & 3) == 0);
    float m = 0.f;
    if (vec4) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        const int k4 = K >> 2;
        for (int i = tid; i < k4; i += 256) {
            const float4 v = s4[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int c = tid; c < K; c += 256) m = fmaxf(m, fabsf(src[c]));
    }
    m = warp_max_f(m);
    if (lane == 0) s_max[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_max[lane] : 0.f;
        bm = warp_max_f(bm);
        if (lane == 0) s_max[0] = bm;
    }
    __syncthreads();

    const float amax = s_max[0];
    int e = 11;
    if (amax > 0.f && amax <= 3.0e38f) {
        frexpf(amax, &e);
        e = max(-100, min(127, e));
    }
    const float f = ldexpf(1.f, 11 - e);
    __half* out = dst_h + row * (int64_t) K;
    if (vec4 && (((uintptr_t) out & 7) == 0)) {
        const float4* s4 = reinterpret_cast<const float4*>(src);
        uint2* o2 = reinterpret_cast<uint2*>(out);
        const int k4 = K >> 2;
        for (int i = tid; i < k4; i += 256) {
            const float4 v = s4[i];
            const __half2 h0 = __float22half2_rn(make_float2(
                fminf(fmaxf(v.x * f, -kHalfMax), kHalfMax),
                fminf(fmaxf(v.y * f, -kHalfMax), kHalfMax)));
            const __half2 h1 = __float22half2_rn(make_float2(
                fminf(fmaxf(v.z * f, -kHalfMax), kHalfMax),
                fminf(fmaxf(v.w * f, -kHalfMax), kHalfMax)));
            uint2 u;
            std::memcpy(&u.x, &h0, 4);
            std::memcpy(&u.y, &h1, 4);
            o2[i] = u;
        }
    } else {
        for (int c = tid; c < K; c += 256)
            out[c] = __float2half_rn(fminf(fmaxf(src[c] * f, -kHalfMax), kHalfMax));
    }
    if (tid == 0) back[row] = ldexpf(1.f, e - 11);
}

// Fused SwiGLU + clamp (+ optional NVFP4 ExpertScales) + exact power-of-2 scaled FP16 row quantizer.
// Exact match to kernels.cu swiglu_clamp_i8_rows_kernel math:
//   g = min(gate * sc.x, limit), u = clamp(up * sc.y, -limit, limit), v = (g / (1 + exp(-g))) * u
__global__ void __launch_bounds__(256) wgmma_swiglu_f16_kernel(
    const float* __restrict__ gate_up, __half* __restrict__ dst_h, float* __restrict__ back,
    int n_ff, int rows, float limit, ExpertScales es) {
    const int row = (int) ((int64_t) blockIdx.y * gridDim.x + blockIdx.x);
    if (row >= rows) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_max[8];

    const float* g_ptr = gate_up + (size_t) row * (size_t) (2 * n_ff);
    const float* u_ptr = g_ptr + n_ff;
    float scx = 1.f, scy = 1.f;
    if (es.ids) {
        const int ex = es.ids[row];
        if (es.gate) scx = es.gate[ex];
        if (es.up) scy = es.up[ex];
    }

    if (n_ff <= 4096) {
        // Fast single-pass register path (for GLM n_ff = 2048: 8 floats/thread, zero HBM re-read!)
        float vals[16];
        int cnt = 0;
        float m = 0.f;
        for (int c = tid; c < n_ff; c += 256) {
            const float g = fminf(g_ptr[c] * scx, limit);
            const float u = fminf(fmaxf(u_ptr[c] * scy, -limit), limit);
            const float v = (g / (1.0f + expf(-g))) * u;
            vals[cnt++] = v;
            m = fmaxf(m, fabsf(v));
        }
        m = warp_max_f(m);
        if (lane == 0) s_max[warp] = m;
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < 8) ? s_max[lane] : 0.f;
            bm = warp_max_f(bm);
            if (lane == 0) s_max[0] = bm;
        }
        __syncthreads();

        const float amax = s_max[0];
        int e = 11;
        if (amax > 0.f && amax <= 3.0e38f) {
            frexpf(amax, &e);
            e = max(-100, min(127, e));
        }
        const float f = ldexpf(1.f, 11 - e);
        __half* out = dst_h + (size_t) row * (size_t) n_ff;
        int idx = 0;
        for (int c = tid; c < n_ff; c += 256) {
            out[c] = __float2half_rn(fminf(fmaxf(vals[idx++] * f, -kHalfMax), kHalfMax));
        }
        if (tid == 0) back[row] = ldexpf(1.f, e - 11);
    } else {
        // General fallback for n_ff > 4096
        float m = 0.f;
        for (int c = tid; c < n_ff; c += 256) {
            const float g = fminf(g_ptr[c] * scx, limit);
            const float u = fminf(fmaxf(u_ptr[c] * scy, -limit), limit);
            const float v = (g / (1.0f + expf(-g))) * u;
            m = fmaxf(m, fabsf(v));
        }
        m = warp_max_f(m);
        if (lane == 0) s_max[warp] = m;
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < 8) ? s_max[lane] : 0.f;
            bm = warp_max_f(bm);
            if (lane == 0) s_max[0] = bm;
        }
        __syncthreads();

        const float amax = s_max[0];
        int e = 11;
        if (amax > 0.f && amax <= 3.0e38f) {
            frexpf(amax, &e);
            e = max(-100, min(127, e));
        }
        const float f = ldexpf(1.f, 11 - e);
        __half* out = dst_h + (size_t) row * (size_t) n_ff;
        for (int c = tid; c < n_ff; c += 256) {
            const float g = fminf(g_ptr[c] * scx, limit);
            const float u = fminf(fmaxf(u_ptr[c] * scy, -limit), limit);
            const float v = (g / (1.0f + expf(-g))) * u;
            out[c] = __float2half_rn(fminf(fmaxf(v * f, -kHalfMax), kHalfMax));
        }
        if (tid == 0) back[row] = ldexpf(1.f, e - 11);
    }
}

// ============================================================================
// Hopper sm_90a WGMMA FP16 Magic-Bias Fused-Dequant MoE Grouped Kernel
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define STRATA_HAS_WGMMA_90A 1
#else
#define STRATA_HAS_WGMMA_90A 0
#endif

__device__ __forceinline__ uint64_t make_wgmma_desc_128b(uint32_t smem_addr) {
    uint64_t desc = 0;
    desc |= ((uint64_t) ((smem_addr & 0x3FFFFu) >> 4));
    desc |= ((uint64_t) (1u) << 16);
    desc |= ((uint64_t) (64u) << 32);
    desc |= ((uint64_t) (1ULL) << 62);
    return desc;
}

__device__ __forceinline__ uint32_t swiz128(int r, int c16) {
    return (uint32_t) (r * 128 + ((c16 ^ (r & 7)) << 4));
}

__device__ __forceinline__ void wgmma_proxy_fence() {
#if STRATA_HAS_WGMMA_90A
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if STRATA_HAS_WGMMA_90A
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if STRATA_HAS_WGMMA_90A
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if STRATA_HAS_WGMMA_90A
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void wgmma_m64n32k16_f16(float (&d)[16], uint64_t desc_a, uint64_t desc_b) {
#if STRATA_HAS_WGMMA_90A
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "l"(desc_a), "l"(desc_b)
    );
#else
    (void) d; (void) desc_a; (void) desc_b;
#endif
}

__device__ __forceinline__ void wgmma_m64n64k16_f16(float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
#if STRATA_HAS_WGMMA_90A
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(desc_a), "l"(desc_b)
    );
#else
    (void) d; (void) desc_a; (void) desc_b;
#endif
}

__device__ __forceinline__ void wgmma_m64n128k16_f16(float (&d)[64], uint64_t desc_a, uint64_t desc_b) {
#if STRATA_HAS_WGMMA_90A
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, 1, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
        : "l"(desc_a), "l"(desc_b)
    );
#else
    (void) d; (void) desc_a; (void) desc_b;
#endif
}

__device__ __forceinline__ uint64_t mk_pol(bool evict_first) {
    uint64_t p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (evict_first) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    else             asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
#else
    (void) evict_first;
#endif
    return p;
}
__device__ __forceinline__ void cp16_w(uint32_t sa, const void* g, int n, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(sa), "l"(g), "r"(n), "l"(pol));
#else
    (void) sa; (void) g; (void) n; (void) pol;
#endif
}
__device__ __forceinline__ void cp16_x(uint32_t sa, const void* g, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(n));
#else
    (void) sa; (void) g; (void) n;
#endif
}
__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ float h16_f(uint32_t bits) {
    uint16_t h = (uint16_t) bits;
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ uint32_t u8x2_to_f16x2_lo(uint32_t u4, __half2 bias, __half2 f2, __half2 mn2) {
    uint32_t raw = __byte_perm(u4, 0x64006400u, 0x5150u);
    __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw), bias);
    __half2 out = __hfma2(q, f2, mn2);
    return *reinterpret_cast<const uint32_t*>(&out);
}
__device__ __forceinline__ uint32_t u8x2_to_f16x2_hi(uint32_t u4, __half2 bias, __half2 f2, __half2 mn2) {
    uint32_t raw = __byte_perm(u4, 0x64006400u, 0x5352u);
    __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw), bias);
    __half2 out = __hfma2(q, f2, mn2);
    return *reinterpret_cast<const uint32_t*>(&out);
}
__device__ __forceinline__ uint32_t u8x2_to_f16x2_lo_mul(uint32_t u4, __half2 bias, __half2 f2) {
    uint32_t raw = __byte_perm(u4, 0x64006400u, 0x5150u);
    __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw), bias);
    __half2 out = __hmul2(q, f2);
    return *reinterpret_cast<const uint32_t*>(&out);
}
__device__ __forceinline__ uint32_t u8x2_to_f16x2_hi_mul(uint32_t u4, __half2 bias, __half2 f2) {
    uint32_t raw = __byte_perm(u4, 0x64006400u, 0x5352u);
    __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw), bias);
    __half2 out = __hmul2(q, f2);
    return *reinterpret_cast<const uint32_t*>(&out);
}

template <int T, int MT, bool DB_RAW>
struct WgmmaF16Smem {
    static constexpr int WR = 128;
    static constexpr int RB = wgmma_raw_bytes(T);
    static constexpr int RW = (RB % 16 == 0) ? (RB / 4) : (((RB + 15) / 16 + 1) * 4);
    static constexpr int NP = RW / 4;
    static constexpr int NR = DB_RAW ? 2 : 1;
    static constexpr int o_wf16 = 0;
    static constexpr int o_xf16 = o_wf16 + 2 * WR * 128;
    static constexpr int o_raw  = o_xf16 + 2 * MT * 128;
    static constexpr int o_id   = o_raw + NR * WR * RW * 4;
    static constexpr int o_from = o_id + MT * 4;
    static constexpr int bytes  = (o_from + MT * 4 + 127) & ~127;
};

template <int T, int RW>
__device__ __forceinline__ void decode_sub64_f16_swiz128(
    const uint32_t* __restrict__ s_raw, uint8_t* __restrict__ s_wf16,
    int wr, int r0, bool w_in, int raw_align, int sub) {
    const uint8_t* const row_p = (const uint8_t*) (s_raw + wr * RW) + raw_align;
    const int ib = 2 * sub + r0;

    if constexpr (T == 12) {
        const uint4 sc4 = w_in ? *(const uint4*) row_p : make_uint4(0, 0, 0, 0);
        const float d = h16_f(sc4.x), dmin = -h16_f(sc4.x >> 16);
        auto sb = [&](int j) -> uint32_t {
            const int jw = j >> 2;
            return ((jw == 0 ? sc4.y : jw == 1 ? sc4.z : sc4.w) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
        else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
        const __half2 f2 = __float2half2_rn(d * (float) sc);
        const __half2 mn2 = __float2half2_rn(dmin * (float) m);
        const __half2 bias = __float2half2_rn(1024.0f);
        const int sh = 4 * r0;
        const uint4* qp4 = (const uint4*) (row_p + 16 + 32 * sub);
        const uint4 q0 = w_in ? qp4[0] : make_uint4(0, 0, 0, 0);
        const uint4 q1 = w_in ? qp4[1] : make_uint4(0, 0, 0, 0);
        const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t u0 = (qs[2 * p] >> sh) & 0x0F0F0F0Fu;
            const uint32_t u1 = (qs[2 * p + 1] >> sh) & 0x0F0F0F0Fu;
            uint4 o;
            o.x = u8x2_to_f16x2_lo(u0, bias, f2, mn2);
            o.y = u8x2_to_f16x2_hi(u0, bias, f2, mn2);
            o.z = u8x2_to_f16x2_lo(u1, bias, f2, mn2);
            o.w = u8x2_to_f16x2_hi(u1, bias, f2, mn2);
            *(uint4*) (s_wf16 + swiz128(wr, r0 * 4 + p)) = o;
        }
    } else if constexpr (T == 13) {
        const uint4 sc4 = w_in ? *(const uint4*) row_p : make_uint4(0, 0, 0, 0);
        const float d = h16_f(sc4.x), dmin = -h16_f(sc4.x >> 16);
        auto sb = [&](int j) -> uint32_t {
            const int jw = j >> 2;
            return ((jw == 0 ? sc4.y : jw == 1 ? sc4.z : sc4.w) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
        else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
        const __half2 f2 = __float2half2_rn(d * (float) sc);
        const __half2 mn2 = __float2half2_rn(dmin * (float) m);
        const __half2 bias = __float2half2_rn(1024.0f);
        const int sh = 4 * r0;
        const uint4* qp4 = (const uint4*) (row_p + 48 + 32 * sub);
        const uint4* hp4 = (const uint4*) (row_p + 16);
        const uint4 q0 = w_in ? qp4[0] : make_uint4(0, 0, 0, 0);
        const uint4 q1 = w_in ? qp4[1] : make_uint4(0, 0, 0, 0);
        const uint4 h0 = w_in ? hp4[0] : make_uint4(0, 0, 0, 0);
        const uint4 h1 = w_in ? hp4[1] : make_uint4(0, 0, 0, 0);
        const uint32_t qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const uint32_t hs[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t u0 = ((qs[2 * p] >> sh) & 0x0F0F0F0Fu) | (((hs[2 * p] >> ib) & 0x01010101u) << 4);
            const uint32_t u1 = ((qs[2 * p + 1] >> sh) & 0x0F0F0F0Fu) | (((hs[2 * p + 1] >> ib) & 0x01010101u) << 4);
            uint4 o;
            o.x = u8x2_to_f16x2_lo(u0, bias, f2, mn2);
            o.y = u8x2_to_f16x2_hi(u0, bias, f2, mn2);
            o.z = u8x2_to_f16x2_lo(u1, bias, f2, mn2);
            o.w = u8x2_to_f16x2_hi(u1, bias, f2, mn2);
            *(uint4*) (s_wf16 + swiz128(wr, r0 * 4 + p)) = o;
        }
    } else if constexpr (T == 14) {
        const float d = w_in ? h16_f(*(const uint16_t*) (row_p + 208)) : 0.f;
        const int h = ib >> 2, k4 = ib & 3;
        const int sh_lo = 4 * (k4 >> 1), sh_hi = 2 * k4;
        const int8_t* scp = reinterpret_cast<const int8_t*>(row_p + 192);
        const __half2 f2_0 = __float2half2_rn(w_in ? (d * (float) scp[2 * ib]) : 0.f);
        const __half2 f2_1 = __float2half2_rn(w_in ? (d * (float) scp[2 * ib + 1]) : 0.f);
        const __half2 bias = __float2half2_rn(1056.0f);
        auto ld8 = [&](const uint8_t* p, uint32_t (&out)[8]) {
            const uint32_t sh = (uint32_t) ((uintptr_t) p & 3u) * 8u;
            const uint32_t* b = (const uint32_t*) (p - (sh >> 3));
            uint32_t w[9];
#pragma unroll
            for (int k = 0; k < 8; ++k) w[k] = b[k];
            w[8] = sh ? *(const uint16_t*) (b + 8) : 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = sh ? __funnelshift_r(w[k], w[k + 1], sh) : w[k];
        };
        uint32_t lo[8] = {}, hi[8] = {};
        if (w_in) {
            ld8(row_p + 64 * h + 32 * (k4 & 1), lo);
            ld8(row_p + 128 + 32 * h, hi);
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const __half2 f2 = (p < 2) ? f2_0 : f2_1;
            const uint32_t u0 = ((lo[2 * p] >> sh_lo) & 0x0F0F0F0Fu) | (((hi[2 * p] >> sh_hi) & 0x03030303u) << 4);
            const uint32_t u1 = ((lo[2 * p + 1] >> sh_lo) & 0x0F0F0F0Fu) | (((hi[2 * p + 1] >> sh_hi) & 0x03030303u) << 4);
            uint4 o;
            o.x = u8x2_to_f16x2_lo_mul(u0, bias, f2);
            o.y = u8x2_to_f16x2_hi_mul(u0, bias, f2);
            o.z = u8x2_to_f16x2_lo_mul(u1, bias, f2);
            o.w = u8x2_to_f16x2_hi_mul(u1, bias, f2);
            *(uint4*) (s_wf16 + swiz128(wr, r0 * 4 + p)) = o;
        }
    } else if constexpr (T == 8) {
        const uint32_t* p = (const uint32_t*) (row_p + 68 * sub);
        const __half2 bias = __float2half2_rn(1152.0f);
        uint32_t qs[8];
        uint16_t dbits;
        if (r0 == 0) {
            uint32_t w[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) w[k] = w_in ? p[k] : 0u;
            dbits = (uint16_t) w[0];
#pragma unroll
            for (int k = 0; k < 8; ++k) qs[k] = __byte_perm(w[k], w[k + 1], 0x5432u) ^ 0x80808080u;
        } else {
            dbits = w_in ? (uint16_t) (p[8] >> 16) : 0u;
#pragma unroll
            for (int k = 0; k < 8; ++k) qs[k] = (w_in ? p[9 + k] : 0u) ^ 0x80808080u;
        }
        const __half d_h = *reinterpret_cast<const __half*>(&dbits);
        const __half2 f2 = __halves2half2(d_h, d_h);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint4 o;
            o.x = u8x2_to_f16x2_lo_mul(qs[2 * p], bias, f2);
            o.y = u8x2_to_f16x2_hi_mul(qs[2 * p], bias, f2);
            o.z = u8x2_to_f16x2_lo_mul(qs[2 * p + 1], bias, f2);
            o.w = u8x2_to_f16x2_hi_mul(qs[2 * p + 1], bias, f2);
            *(uint4*) (s_wf16 + swiz128(wr, r0 * 4 + p)) = o;
        }
    }
}

template <int T, int MT, bool DB_RAW>
__global__ void __launch_bounds__(256) wgmma_f16_moe_kernel(
    const uint8_t* __restrict__ W, size_t mat_bytes, size_t row_bytes, int n_out, int K,
    const uint16_t* __restrict__ X, const float* __restrict__ Xback,
    const int32_t* __restrict__ bounds, int ch_per_e, int grid_n, int32_t single_rows,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ from,
    const long long* __restrict__ at, float* __restrict__ Y, long long ldy) {
#if STRATA_HAS_WGMMA_90A
    using SM = WgmmaF16Smem<T, MT, DB_RAW>;
    constexpr int WR = 128, RW = SM::RW, NP = SM::NP, RB = SM::RB;
    constexpr int NT = 256, RT = 2;
    constexpr int SWIZ = 8;

    const int e = (int) blockIdx.y;
    const int bpg = SWIZ * ch_per_e;
    const int grp = (int) blockIdx.x / bpg;
    const int rem = (int) blockIdx.x - grp * bpg;
    const int gn = min(SWIZ, grid_n - grp * SWIZ);
    const int n_tile = grp * SWIZ + (rem % gn);
    const int ch = rem / gn;

    const int c0 = (bounds ? bounds[e] : 0) + ch * MT;
    const int r1 = bounds ? bounds[e + 1] : single_rows;
    if (c0 >= r1) return;
    const int ntok = min(MT, r1 - c0);
    const int n0 = n_tile * WR;
    const int tid = (int) threadIdx.x;
    const uint8_t* const mat = W + (at ? (size_t) at[e] : (size_t) e * mat_bytes);

    extern __shared__ __align__(128) uint8_t dyn_smem[];
    const uint32_t sbase = (uint32_t) __cvta_generic_to_shared(dyn_smem);
    int* const s_id = (int*) (dyn_smem + SM::o_id);
    int* const s_from = (int*) (dyn_smem + SM::o_from);
    if (tid < MT) {
        s_id[tid] = tid < ntok ? (ids ? ids[c0 + tid] : c0 + tid) : -1;
        s_from[tid] = tid < ntok ? (from ? from[c0 + tid] : c0 + tid) : 0;
    }
    __syncthreads();

    const int wr = tid >> 1, r0 = tid & 1;
    const bool w_in = n0 + wr < n_out;
    const uint8_t* const w_row_ptr = mat + (w_in ? (size_t) (n0 + wr) * row_bytes : 0);
    const int wg = tid >> 7;
    const uint64_t w_pol = mk_pol(ch_per_e == 1);

    float acc[MT / 2];
#pragma unroll
    for (int i = 0; i < MT / 2; ++i) acc[i] = 0.f;

    auto fetch_raw = [&](int S, int rbuf) {
        const uint32_t dst_row = sbase + (uint32_t) (SM::o_raw + (rbuf * WR + wr) * RW * 4);
        if constexpr (RB % 16 == 0) {
            const uint8_t* const src = w_row_ptr + (size_t) S * RB;
#pragma unroll
            for (int c = r0; c < NP; c += RT)
                cp16_w(dst_row + (uint32_t) (c * 16), src + 16 * c, w_in ? 16 : 0, w_pol);
        } else {
            const uint8_t* const mat_end = mat + (size_t) n_out * row_bytes;
            const uint8_t* const dummy_g = (const uint8_t*) ((uintptr_t) mat & ~(uintptr_t) 15);
            const uint8_t* const at_p = w_row_ptr + (size_t) S * RB;
            const uint8_t* const base_p = (const uint8_t*) ((uintptr_t) at_p & ~(uintptr_t) 15);
#pragma unroll
            for (int c = r0; c < NP; c += RT) {
                const uint8_t* const pc = base_p + 16 * c;
                const bool ok = w_in && pc < at_p + RB;
                const int nbytes = !ok ? 0 : (mat_end - pc < 16 ? (int) (mat_end - pc) : 16);
                cp16_w(dst_row + (uint32_t) (c * 16), ok ? pc : dummy_g, nbytes, w_pol);
            }
        }
    };

    auto fetch_x64 = [&](int k0, int xbuf) {
        const uint32_t x_base = sbase + (uint32_t) (SM::o_xf16 + xbuf * MT * 128);
        constexpr int TOT = MT * 8;
        constexpr int ITERS = TOT / NT;
#pragma unroll
        for (int it = 0; it < ITERS; ++it) {
            const int idx = tid + it * NT;
            const int tok = idx >> 3;
            const int c16 = idx & 7;
            const bool ok = tok < ntok;
            const int xr = s_from[tok];
            cp16_x(x_base + swiz128(tok, c16), ok ? (X + (size_t) xr * K + k0 + c16 * 8) : X, ok ? 16 : 0);
        }
    };

    const int stages = K >> 8;
    fetch_raw(0, 0);
    fetch_x64(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    const int align0 = (RB % 16 == 0) ? 0 : (int) ((uintptr_t) w_row_ptr & 15u);
    decode_sub64_f16_swiz128<T, RW>((const uint32_t*) (dyn_smem + SM::o_raw), dyn_smem + SM::o_wf16, wr, r0, w_in, align0, 0);
    fetch_x64(64, 1);
    cp_commit();
    bool raw_inflight = false;
    if constexpr (DB_RAW) {
        if (stages > 1) { fetch_raw(1, 1); cp_commit(); raw_inflight = true; }
    }
    // Release generic-proxy SMEM writes (decode_sub64 st.shared & cp.async) to Hopper async proxy (wgmma.mma_async).
    wgmma_proxy_fence();
    __syncthreads();

    int cur_buf = 0;
    for (int S = 0; S < stages; ++S) {
        const int rbuf = DB_RAW ? (S & 1) : 0;
        const int raw_align = (RB % 16 == 0) ? 0 : (int) ((uintptr_t) (w_row_ptr + (size_t) S * RB) & 15u);
        const uint32_t* s_raw_cur = (const uint32_t*) (dyn_smem + SM::o_raw + rbuf * WR * RW * 4);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int nxt_buf = cur_buf ^ 1;
            const uint32_t a_sa = sbase + (uint32_t) (SM::o_wf16 + cur_buf * WR * 128 + wg * 64 * 128);
            const uint32_t b_sa = sbase + (uint32_t) (SM::o_xf16 + cur_buf * MT * 128);
            wgmma_fence();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint64_t da = make_wgmma_desc_128b(a_sa + (uint32_t) (k * 32));
                const uint64_t db = make_wgmma_desc_128b(b_sa + (uint32_t) (k * 32));
                if constexpr (MT == 32) wgmma_m64n32k16_f16(acc, da, db);
                else if constexpr (MT == 64) wgmma_m64n64k16_f16(acc, da, db);
                else wgmma_m64n128k16_f16(acc, da, db);
            }
            wgmma_commit();

            const bool has_next = (sub < 3) || (S + 1 < stages);
            if (has_next) {
                if (sub < 3) {
                    decode_sub64_f16_swiz128<T, RW>(s_raw_cur, dyn_smem + SM::o_wf16 + nxt_buf * WR * 128,
                                                    wr, r0, w_in, raw_align, sub + 1);
                    if constexpr (!DB_RAW) {
                        if (sub == 2 && S + 1 < stages) {
                            __syncwarp();
                            fetch_raw(S + 1, 0);
                            cp_commit();
                            raw_inflight = true;
                        }
                    }
                } else {
                    cp_wait<0>();
                    raw_inflight = false;
                    __syncthreads();
                    const int nrbuf = DB_RAW ? (rbuf ^ 1) : 0;
                    const int nalign = (RB % 16 == 0) ? 0 : (int) ((uintptr_t) (w_row_ptr + (size_t) (S + 1) * RB) & 15u);
                    decode_sub64_f16_swiz128<T, RW>((const uint32_t*) (dyn_smem + SM::o_raw + nrbuf * WR * RW * 4),
                                                    dyn_smem + SM::o_wf16 + nxt_buf * WR * 128,
                                                    wr, r0, w_in, nalign, 0);
                }
            }

            wgmma_wait<0>();
            if (has_next && sub < 3) {
                if ((DB_RAW && sub == 0 && raw_inflight) || (!DB_RAW && sub == 2 && raw_inflight)) {
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                    if (sub > 0) raw_inflight = false;
                }
            }
            if (has_next) wgmma_proxy_fence();
            __syncthreads();

            if (has_next) {
                const int nxt_s = (sub < 3) ? S : (S + 1);
                const int nxt_sub = (sub < 3) ? (sub + 1) : 0;
                const int nn_s = (nxt_sub < 3) ? nxt_s : (nxt_s + 1);
                const int nn_sub = (nxt_sub < 3) ? (nxt_sub + 1) : 0;
                if (nn_s < stages) {
                    fetch_x64(nn_s * 256 + nn_sub * 64, cur_buf);
                    cp_commit();
                    if constexpr (DB_RAW) {
                        if (sub == 3 && S + 2 < stages) {
                            fetch_raw(S + 2, rbuf);
                            cp_commit();
                            raw_inflight = true;
                        }
                    }
                }
            }
            cur_buf = nxt_buf;
        }
    }

    const int warp_in_wg = (tid >> 5) & 3;
    const int lane = tid & 31, g = lane >> 2, tg = lane & 3;
    const int row_lo = n0 + wg * 64 + warp_in_wg * 16 + g;
    const int row_hi = row_lo + 8;
#pragma unroll
    for (int j = 0; j < MT / 8; ++j) {
        const int col0 = j * 8 + 2 * tg;
        if (col0 >= ntok) break;
        const int id0 = s_id[col0];
        if (id0 >= 0) {
            const float sc0 = Xback ? Xback[s_from[col0]] : 1.f;
            float* out0 = Y + (size_t) id0 * (size_t) ldy;
            if (row_lo < n_out) out0[row_lo] = acc[4 * j + 0] * sc0;
            if (row_hi < n_out) out0[row_hi] = acc[4 * j + 2] * sc0;
        }
        const int id1 = s_id[col0 + 1];
        if (id1 >= 0) {
            const float sc1 = Xback ? Xback[s_from[col0 + 1]] : 1.f;
            float* out1 = Y + (size_t) id1 * (size_t) ldy;
            if (row_lo < n_out) out1[row_lo] = acc[4 * j + 1] * sc1;
            if (row_hi < n_out) out1[row_hi] = acc[4 * j + 3] * sc1;
        }
    }
#else
    (void) W; (void) mat_bytes; (void) row_bytes; (void) n_out; (void) K;
    (void) X; (void) Xback; (void) bounds; (void) ch_per_e; (void) grid_n; (void) single_rows;
    (void) ids; (void) from; (void) at; (void) Y; (void) ldy;
#endif
}

struct WgmmaCard {
    bool read = false;
    bool ok = false;
    size_t shared = 0;
};

WgmmaCard wgmma_card() {
    static WgmmaCard known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return WgmmaCard{};
    if (!known[dev].read) {
        WgmmaCard c;
        c.read = true;
        int maj = 0, min = 0, sm = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess) {
            c.shared = (size_t) sm;
            c.ok = (maj == 9 && min == 0 && sm >= 115000);
        }
        known[dev] = c;
    }
    return known[dev];
}

template <int T, int MT, bool DB_RAW>
bool launch_wgmma_one(const WgmmaCard& card, int dev, cudaStream_t s, const uint8_t* W, size_t mat_bytes,
                      size_t row_bytes, int n_out, int K, const uint16_t* X, const float* Xback,
                      const int32_t* bounds, int n_mats, int max_rows, int32_t single_rows,
                      const int32_t* ids, const int32_t* from, const long long* at, float* Y, long long ldy) {
    constexpr size_t bytes = WgmmaF16Smem<T, MT, DB_RAW>::bytes;
    if (bytes > card.shared) return false;
    static bool attr[64];
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(wgmma_f16_moe_kernel<T, MT, DB_RAW>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const int ch = (max_rows + MT - 1) / MT;
    const int gn = (n_out + 127) / 128;
    const long long gx = (long long) gn * (long long) ch;
    if (gx <= 0 || gx > 0x7fffffffLL) return false;
    wgmma_f16_moe_kernel<T, MT, DB_RAW><<<dim3((unsigned) gx, (unsigned) n_mats), 256, bytes, s>>>(
        W, mat_bytes, row_bytes, n_out, K, X, Xback, bounds, ch, gn, single_rows, ids, from, at, Y, ldy);
    return cudaGetLastError() == cudaSuccess;
}

template <int T, bool DB_RAW>
bool launch_wgmma_type(const WgmmaCard& card, int dev, cudaStream_t s, const uint8_t* W, size_t mat_bytes,
                       size_t row_bytes, int n_out, int K, const uint16_t* X, const float* Xback,
                       const int32_t* bounds, int n_mats, int max_rows, int32_t single_rows,
                       const int32_t* ids, const int32_t* from, const long long* at, float* Y, long long ldy) {
    if (n_mats > 65535) {
        if (!bounds) return false;
        for (int m0 = 0; m0 < n_mats; m0 += 65535) {
            const int cnt = std::min(65535, n_mats - m0);
            if (!launch_wgmma_type<T, DB_RAW>(card, dev, s, at ? W : W + (size_t) m0 * mat_bytes, mat_bytes,
                                              row_bytes, n_out, K, X, Xback, bounds + m0, cnt, max_rows, 0,
                                              ids, from, at ? at + m0 : nullptr, Y, ldy))
                return false;
        }
        return true;
    }
    if (max_rows <= 32)
        return launch_wgmma_one<T, 32, DB_RAW>(card, dev, s, W, mat_bytes, row_bytes, n_out, K, X, Xback,
                                               bounds, n_mats, max_rows, single_rows, ids, from, at, Y, ldy);
    if (max_rows <= 64)
        return launch_wgmma_one<T, 64, DB_RAW>(card, dev, s, W, mat_bytes, row_bytes, n_out, K, X, Xback,
                                               bounds, n_mats, max_rows, single_rows, ids, from, at, Y, ldy);
    return launch_wgmma_one<T, 128, DB_RAW>(card, dev, s, W, mat_bytes, row_bytes, n_out, K, X, Xback,
                                            bounds, n_mats, max_rows, single_rows, ids, from, at, Y, ldy);
}

}  // namespace

bool wgmma_moe_h100_available() noexcept {
#if defined(STRATA_POLY_WGMMA_90A)
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_H100_WGMMA_MOE");
        return !v || v[0] != '0';
    }();
    return env_on && wgmma_card().ok;
#else
    return false;
#endif
}

bool wgmma_moe_h100_takes(int ty, int K) noexcept {
    if (!wgmma_moe_h100_available()) return false;
    return (ty == 12 || ty == 13 || ty == 14 || ty == 8) && K >= 256 && (K % 256 == 0);
}

size_t wgmma_moe_h100_f16_bytes(int64_t rows, int K) noexcept {
    if (rows <= 0 || K <= 0) return 0;
    return f16_data_bytes(rows, K) + (size_t) rows * sizeof(float);
}

void wgmma_moe_h100_quant_f16(const float* x, const int32_t* ids, int64_t ld, int64_t rows, int K,
                              void* x_f16_buf, void* stream) {
    if (rows <= 0) return;
    __half* dst = static_cast<__half*>(x_f16_buf);
    float* back = reinterpret_cast<float*>(static_cast<char*>(x_f16_buf) + f16_data_bytes(rows, K));
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const unsigned gy = (unsigned) ((rows + gx - 1) / gx);
    wgmma_quant_f16_kernel<<<dim3(gx, gy), 256, 0, cs(stream)>>>(x, ids, ld, K, rows, dst, back);
    ck_cuda("wgmma_moe_h100_quant_f16");
}

void wgmma_moe_h100_swiglu_f16(const float* gate_up, void* h_f16_buf, int n_ff, int rows, float limit,
                               void* stream, const ExpertScales* scales) {
    if (rows <= 0) return;
    __half* dst = static_cast<__half*>(h_f16_buf);
    float* back = reinterpret_cast<float*>(static_cast<char*>(h_f16_buf) + f16_data_bytes(rows, n_ff));
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const unsigned gy = (unsigned) ((rows + gx - 1) / gx);
    wgmma_swiglu_f16_kernel<<<dim3(gx, gy), 256, 0, cs(stream)>>>(
        gate_up, dst, back, n_ff, rows, limit, scales ? *scales : ExpertScales{});
    ck_cuda("wgmma_moe_h100_swiglu_f16");
}

bool wgmma_moe_h100_grouped(int ty, const void* W, size_t mat_bytes, int n_out, int K,
                            const void* x_f16_buf, int64_t total_rows, const int32_t* bounds,
                            int n_mats, int max_rows, const int32_t* ids, float* Y, int64_t ldy,
                            void* stream, const int32_t* from, const int64_t* at) {
    if (!wgmma_moe_h100_takes(ty, K) || n_out <= 0 || n_mats <= 0 || max_rows <= 0 || total_rows <= 0) return false;
    if (!bounds && n_mats != 1) return false;
    if (((uintptr_t) W & 15) != 0 || ((uintptr_t) x_f16_buf & 15) != 0) return false;
    const size_t row_bytes = kernels::iq_row_bytes(ty, K);
    const int rb = wgmma_raw_bytes(ty);
    const size_t align = (rb % 16 == 0) ? 16 : 2;
    if (row_bytes % align != 0 || (!at && mat_bytes % align != 0)) return false;

    const WgmmaCard card = wgmma_card();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;

    const uint16_t* X = static_cast<const uint16_t*>(x_f16_buf);
    const float* Xback = reinterpret_cast<const float*>(static_cast<const char*>(x_f16_buf) + f16_data_bytes(total_rows, K));
    const int32_t single_rows = bounds ? 0 : (int32_t) total_rows;
    cudaStream_t s = cs(stream);
    switch (ty) {
        case 12: return launch_wgmma_type<12, true>(card, dev, s, (const uint8_t*) W, mat_bytes, row_bytes, n_out, K,
                                                    X, Xback, bounds, n_mats, max_rows, single_rows, ids, from,
                                                    (const long long*) at, Y, (long long) ldy);
        case 13: return launch_wgmma_type<13, true>(card, dev, s, (const uint8_t*) W, mat_bytes, row_bytes, n_out, K,
                                                    X, Xback, bounds, n_mats, max_rows, single_rows, ids, from,
                                                    (const long long*) at, Y, (long long) ldy);
        case 14: return launch_wgmma_type<14, false>(card, dev, s, (const uint8_t*) W, mat_bytes, row_bytes, n_out, K,
                                                     X, Xback, bounds, n_mats, max_rows, single_rows, ids, from,
                                                     (const long long*) at, Y, (long long) ldy);
        case 8:  return launch_wgmma_type<8, false>(card, dev, s, (const uint8_t*) W, mat_bytes, row_bytes, n_out, K,
                                                    X, Xback, bounds, n_mats, max_rows, single_rows, ids, from,
                                                    (const long long*) at, Y, (long long) ldy);
        default: return false;
    }
}

}  // namespace strata::poly::hibana
