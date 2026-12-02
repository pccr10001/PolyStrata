// src/poly/dsa_h100.cu - H100-optimized, CUDA-Graph-compatible Dynamic Sparse MLA Attention
// and Compressed-Pool Indexer kernels for GLM 5.3 Flash (and general MLA + DSA models).
//
// Incorporates:
//   - Graphable *_at device-position pointer dispatch (zero host sync / graph re-record across context)
//   - Hopper PDL (griddepcontrol.wait / griddepcontrol.launch_dependents) hooks
//   - Vectorized float4 idx_store_at & single-pass register-cached idx_pool_at
//   - H100 Tensor-Core decode/verify idx_score_at (FP16 m16n8k16 & TF32 m16n8k8) + persistent grid
//   - H100 Fused 64x128 Tensor-Core prefill indexer scorer (zero intermediate HBM dot matrix, causal skip)
//     plus FP16/BF16/TF32 cuBLAS + vectorized weigh options
//   - 2-pass 11-bit radix top-k + warp-register parallel bitonic sort idx_select_at (Hibana topk_pages)
//   - Fused Online-Softmax Tensor-Core FlashMLA (transposed S^T=KQ^T, O^T=V^TP^T, 3-stage cp.async,
//     shared single-load FP16 latent across all 64 heads, wave-aligned Split-K + vectorized merge)
//   - L2-resident FP16-TC batched cuBLAS prefill attention option for direct H100 comparison
#include "dsa_h100.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if !defined(STRATA_DSA_STANDALONE) && defined(__has_include)
#if __has_include("strata/kernels/pdl.hpp")
#define STRATA_DSA_WITH_PDL_HEADER 1
#include "strata/kernels/pdl.hpp"
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kWarp = 32;
constexpr float kLog2E = 1.44269504088896340736f;

inline cudaStream_t cs(void* stream) { return static_cast<cudaStream_t>(stream); }

inline unsigned div_up(size_t n, size_t d) { return static_cast<unsigned>((n + d - 1) / d); }

inline void blas_ck(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublas error " + std::to_string(int(st)));
    }
}

// ---- Hopper PDL helpers (works both inside PolyStrata and standalone) ----
#if defined(STRATA_DSA_WITH_PDL_HEADER)
__device__ __forceinline__ void dsa_pdl_wait() { strata::kernels::pdl_wait(); }
__device__ __forceinline__ void dsa_pdl_trigger() { strata::kernels::pdl_trigger(); }
template <typename... KArgs, typename... Args>
inline void dsa_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    strata::kernels::launch_pdl(kernel, grid, block, smem, stream, std::forward<Args>(args)...);
}
#else
__device__ __forceinline__ void dsa_pdl_wait() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void dsa_pdl_trigger() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
template <typename... KArgs, typename... Args>
inline void dsa_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args&&... args) {
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
}
#endif

// ---- Low-level PTX primitives (sm_80 / sm_90 compatible) ----

__device__ __forceinline__ void mma_f16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_e4m3(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x2, x3), __NV_SATFINITE, __NV_E4M3);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void cp_async16_ca(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(n));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* smem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_trans(uint32_t r[4], const void* smem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ uint32_t movt(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float4 ldcs_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

// =================================================================================================
// 1. Graphable Indexer Store & Pool (idx_store_at, idx_pool_at)
// =================================================================================================

__global__ void idx_store_at_vec4_kernel(const float* key, const float* gate, float* ring,
                                         int ring_rows, int dim4, const long long* at) {
    dsa_pdl_wait();
    const long long pos = *at;
    const int tok = blockIdx.x;
    const long long dst_row = (pos + tok) % ring_rows;
    float4* dst = reinterpret_cast<float4*>(ring) + size_t(dst_row) * 2 * dim4;
    const float4* ksrc = reinterpret_cast<const float4*>(key) + size_t(tok) * dim4;
    const float4* gsrc = reinterpret_cast<const float4*>(gate) + size_t(tok) * dim4;
    for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
        dst[d] = ksrc[d];
        dst[dim4 + d] = gsrc[d];
    }
    dsa_pdl_trigger();
}

__global__ void idx_store_at_scalar_kernel(const float* key, const float* gate, float* ring,
                                           int ring_rows, int dim, const long long* at) {
    dsa_pdl_wait();
    const long long pos = *at;
    const int tok = blockIdx.x;
    const long long dst_row = (pos + tok) % ring_rows;
    float* dst = ring + size_t(dst_row) * 2 * dim;
    const float* ksrc = key + size_t(tok) * dim;
    const float* gsrc = gate + size_t(tok) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        dst[d] = ksrc[d];
        dst[dim + d] = gsrc[d];
    }
    dsa_pdl_trigger();
}

__global__ void idx_pool_at_vec4_kernel(const float* ring, int ring_rows, float* pool,
                                        const float* __restrict__ ape, int dim4, int kpool,
                                        const long long* at) {
    dsa_pdl_wait();
    const long long last = *at + blockIdx.x;
    if ((last + 1) % kpool != 0) {
        dsa_pdl_trigger();
        return;
    }
    const float4* ring4 = reinterpret_cast<const float4*>(ring);
    const float4* ape4 = reinterpret_cast<const float4*>(ape);
    float4* dst4 = reinterpret_cast<float4*>(pool) + size_t(last / kpool) * dim4;
    const long long base = last - kpool + 1;

    if (kpool <= 8) {
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            float4 kv[8], gv[8];
            float4 mx = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                kv[k] = row[d];
                const float4 g = row[dim4 + d];
                gv[k] = make_float4(g.x + a.x, g.y + a.y, g.z + a.z, g.w + a.w);
                mx.x = fmaxf(mx.x, gv[k].x);
                mx.y = fmaxf(mx.y, gv[k].y);
                mx.z = fmaxf(mx.z, gv[k].z);
                mx.w = fmaxf(mx.w, gv[k].w);
            }
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < kpool; ++k) {
                const float ex = expf(gv[k].x - mx.x);
                const float ey = expf(gv[k].y - mx.y);
                const float ez = expf(gv[k].z - mx.z);
                const float ew = expf(gv[k].w - mx.w);
                sum.x += ex; acc.x = fmaf(ex, kv[k].x, acc.x);
                sum.y += ey; acc.y = fmaf(ey, kv[k].y, acc.y);
                sum.z += ez; acc.z = fmaf(ez, kv[k].z, acc.z);
                sum.w += ew; acc.w = fmaf(ew, kv[k].w, acc.w);
            }
            dst4[d] = make_float4(acc.x / sum.x, acc.y / sum.y, acc.z / sum.z, acc.w / sum.w);
        }
    } else {
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            float4 mx = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                const float4 g = row[dim4 + d];
                mx.x = fmaxf(mx.x, g.x + a.x);
                mx.y = fmaxf(mx.y, g.y + a.y);
                mx.z = fmaxf(mx.z, g.z + a.z);
                mx.w = fmaxf(mx.w, g.w + a.w);
            }
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                const float4 kv = row[d];
                const float4 g = row[dim4 + d];
                const float ex = expf(g.x + a.x - mx.x);
                const float ey = expf(g.y + a.y - mx.y);
                const float ez = expf(g.z + a.z - mx.z);
                const float ew = expf(g.w + a.w - mx.w);
                sum.x += ex; acc.x = fmaf(ex, kv.x, acc.x);
                sum.y += ey; acc.y = fmaf(ey, kv.y, acc.y);
                sum.z += ez; acc.z = fmaf(ez, kv.z, acc.z);
                sum.w += ew; acc.w = fmaf(ew, kv.w, acc.w);
            }
            dst4[d] = make_float4(acc.x / sum.x, acc.y / sum.y, acc.z / sum.z, acc.w / sum.w);
        }
    }
    dsa_pdl_trigger();
}

__global__ void idx_pool_at_scalar_kernel(const float* ring, int ring_rows, float* pool,
                                          const float* __restrict__ ape, int dim, int kpool,
                                          const long long* at) {
    dsa_pdl_wait();
    const long long last = *at + blockIdx.x;
    if ((last + 1) % kpool != 0) {
        dsa_pdl_trigger();
        return;
    }
    const long long base = last - kpool + 1;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mx = -INFINITY;
        for (int k = 0; k < kpool; ++k) {
            const float* row = ring + size_t((base + k) % ring_rows) * 2 * dim;
            mx = fmaxf(mx, row[dim + d] + ape[d + dim * k]);
        }
        float sum = 0.f, acc = 0.f;
        for (int k = 0; k < kpool; ++k) {
            const float* row = ring + size_t((base + k) % ring_rows) * 2 * dim;
            const float e = expf(row[dim + d] + ape[d + dim * k] - mx);
            sum += e;
            acc = fmaf(e, row[d], acc);
        }
        pool[size_t(last / kpool) * dim + d] = acc / sum;
    }
    dsa_pdl_trigger();
}

template <bool GRAPH_AT>
__global__ void idx_pool_f16_vec4_kernel(const float* ring, int ring_rows, uint16_t* pool16,
                                         const float* __restrict__ ape, int dim4, int kpool,
                                         long long pos_host, const long long* at) {
    dsa_pdl_wait();
    const long long last = (GRAPH_AT ? *at : pos_host) + blockIdx.x;
    if ((last + 1) % kpool != 0) {
        dsa_pdl_trigger();
        return;
    }
    const float4* ring4 = reinterpret_cast<const float4*>(ring);
    const float4* ape4 = reinterpret_cast<const float4*>(ape);
    uint2* dst2 = reinterpret_cast<uint2*>(pool16) + size_t(last / kpool) * dim4;
    const long long base = last - kpool + 1;

    if (kpool <= 8) {
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            float4 kv[8], gv[8];
            float4 mx = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                kv[k] = row[d];
                const float4 g = row[dim4 + d];
                gv[k] = make_float4(g.x + a.x, g.y + a.y, g.z + a.z, g.w + a.w);
                mx.x = fmaxf(mx.x, gv[k].x);
                mx.y = fmaxf(mx.y, gv[k].y);
                mx.z = fmaxf(mx.z, gv[k].z);
                mx.w = fmaxf(mx.w, gv[k].w);
            }
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < kpool; ++k) {
                const float ex = expf(gv[k].x - mx.x);
                const float ey = expf(gv[k].y - mx.y);
                const float ez = expf(gv[k].z - mx.z);
                const float ew = expf(gv[k].w - mx.w);
                sum.x += ex; acc.x = fmaf(ex, kv[k].x, acc.x);
                sum.y += ey; acc.y = fmaf(ey, kv[k].y, acc.y);
                sum.z += ez; acc.z = fmaf(ez, kv[k].z, acc.z);
                sum.w += ew; acc.w = fmaf(ew, kv[k].w, acc.w);
            }
            dst2[d] = make_uint2(pack_f16(acc.x / sum.x, acc.y / sum.y),
                                 pack_f16(acc.z / sum.z, acc.w / sum.w));
        }
    } else {
        for (int d = threadIdx.x; d < dim4; d += blockDim.x) {
            float4 mx = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                const float4 g = row[dim4 + d];
                mx.x = fmaxf(mx.x, g.x + a.x);
                mx.y = fmaxf(mx.y, g.y + a.y);
                mx.z = fmaxf(mx.z, g.z + a.z);
                mx.w = fmaxf(mx.w, g.w + a.w);
            }
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < kpool; ++k) {
                const float4* row = ring4 + size_t((base + k) % ring_rows) * 2 * dim4;
                const float4 a = ape4[size_t(k) * dim4 + d];
                const float4 kv = row[d];
                const float4 g = row[dim4 + d];
                const float ex = expf(g.x + a.x - mx.x);
                const float ey = expf(g.y + a.y - mx.y);
                const float ez = expf(g.z + a.z - mx.z);
                const float ew = expf(g.w + a.w - mx.w);
                sum.x += ex; acc.x = fmaf(ex, kv.x, acc.x);
                sum.y += ey; acc.y = fmaf(ey, kv.y, acc.y);
                sum.z += ez; acc.z = fmaf(ez, kv.z, acc.z);
                sum.w += ew; acc.w = fmaf(ew, kv.w, acc.w);
            }
            dst2[d] = make_uint2(pack_f16(acc.x / sum.x, acc.y / sum.y),
                                 pack_f16(acc.z / sum.z, acc.w / sum.w));
        }
    }
    dsa_pdl_trigger();
}

template <bool GRAPH_AT>
__global__ void idx_pool_f16_scalar_kernel(const float* ring, int ring_rows, uint16_t* pool16,
                                           const float* __restrict__ ape, int dim, int kpool,
                                           long long pos_host, const long long* at) {
    dsa_pdl_wait();
    const long long last = (GRAPH_AT ? *at : pos_host) + blockIdx.x;
    if ((last + 1) % kpool != 0) {
        dsa_pdl_trigger();
        return;
    }
    const long long base = last - kpool + 1;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float mx = -INFINITY;
        for (int k = 0; k < kpool; ++k) {
            const float* row = ring + size_t((base + k) % ring_rows) * 2 * dim;
            mx = fmaxf(mx, row[dim + d] + ape[d + dim * k]);
        }
        float sum = 0.f, acc = 0.f;
        for (int k = 0; k < kpool; ++k) {
            const float* row = ring + size_t((base + k) % ring_rows) * 2 * dim;
            const float e = expf(row[dim + d] + ape[d + dim * k] - mx);
            sum += e;
            acc = fmaf(e, row[d], acc);
        }
        const __half hv = __float2half_rn(acc / sum);
        pool16[size_t(last / kpool) * dim + d] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    dsa_pdl_trigger();
}

// =================================================================================================
// 2A. Graphable H100 Tensor-Core Indexer Scoring for Decode/Verify (idx_score_at)
// =================================================================================================
// 4 warps (128 threads), BP = 16 pools per tile, DIM = 128.
// Each warp handles 8 heads (covering 32 heads in 1 pass; loops for n_head > 32).
// A = Pool_tile [16, 128], B = Q [8, 128]^T -> D = [16 pools, 8 heads].
// ReLU + weight multiply + 4-lane warp shuffle reduces 8 heads per warp into 16 pool scores;
// double-buffered warp_out + double-buffered pool_s achieves 1 __syncthreads() per tile with
// software-pipelined __ldcs streaming loads on pool!

constexpr int kIdxDim = 128;
constexpr int kIdxDecodeBP = 16;
constexpr int kIdxDecodeHRowF16 = kIdxDim * 2 + 16;  // 272 bytes (4 banks/row -> conflict-free)

template <int MAX_R>
__global__ void __launch_bounds__(128) idx_score_at_f16_kernel(
    const float* q, const float* w, const float* pool, float* score, int score_stride,
    int n_head, int kpool, int top_rows, const long long* at, int rows, float wscale) {
    __shared__ __align__(16) uint8_t pool_s[2][kIdxDecodeBP * kIdxDecodeHRowF16];
    __shared__ float warp_out[2][MAX_R][4][kIdxDecodeBP];

    dsa_pdl_wait();
    const long long pos = *at;
    if (top_rows > 0 && pos + rows <= (long long) top_rows + kpool - 1) {
        dsa_pdl_trigger();
        return;
    }
    const int n_pool_all = int((pos + rows) / kpool);
    if (n_pool_all <= 0) {
        dsa_pdl_trigger();
        return;
    }
    const int tok0 = int(blockIdx.y) * MAX_R;
    const int r_cnt = min(MAX_R, rows - tok0);
    if (r_cnt <= 0) return;
    if (top_rows > 0 && pos + tok0 + r_cnt <= (long long) top_rows + kpool - 1) return;

    const int tiles_total = (n_pool_all + kIdxDecodeBP - 1) / kIdxDecodeBP;
    const int base_t = tiles_total / int(gridDim.x);
    const int rem_t = tiles_total % int(gridDim.x);
    const int t0 = int(blockIdx.x) * base_t + min(int(blockIdx.x), rem_t);
    const int t1 = t0 + base_t + (int(blockIdx.x) < rem_t ? 1 : 0);
    if (t0 >= t1) return;

    int n_pool_tok[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        const long long n_tok = pos + tok0 + r + 1;
        const bool live = (r < r_cnt) && (top_rows <= 0 || n_tok > (long long) top_rows + kpool - 1);
        n_pool_tok[r] = live ? int(n_tok / kpool) : 0;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Fast path for n_head <= 32 (GLM 5.3 Flash has n_head = 32): keep Q in registers!
    uint32_t qb[MAX_R][8][2];
    float w0[MAX_R], w1[MAX_R];
    const int h_base = warp * 8;
    const int hq = h_base + g;
    const int h0 = h_base + 2 * t;
    const int h1 = h_base + 2 * t + 1;

    if (n_head <= 32) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r < r_cnt && hq < n_head) {
                const float* qrow = q + (size_t(tok0 + r) * n_head + hq) * kIdxDim;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float2 v0 = *reinterpret_cast<const float2*>(qrow + c * 16 + 2 * t);
                    const float2 v1 = *reinterpret_cast<const float2*>(qrow + c * 16 + 8 + 2 * t);
                    qb[r][c][0] = pack_f16(v0.x, v0.y);
                    qb[r][c][1] = pack_f16(v1.x, v1.y);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) { qb[r][c][0] = 0u; qb[r][c][1] = 0u; }
            }
            w0[r] = (r < r_cnt && h0 < n_head) ? w[size_t(tok0 + r) * n_head + h0] * wscale : 0.f;
            w1[r] = (r < r_cnt && h1 < n_head) ? w[size_t(tok0 + r) * n_head + h1] * wscale : 0.f;
        }
    }

    // Each of 128 threads loads 4 float4s = 16 floats -> 16 * 128 = 2048 floats = 16 pools x 128 dims
    const float4* pool4 = reinterpret_cast<const float4*>(pool);
    auto fetch_pool = [&](int tile_idx, float4 (&pf)[4]) {
        const int p_base = tile_idx * kIdxDecodeBP;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 5;       // 0..15 (32 float4s per pool row)
            const int pc = idx & 31;       // 0..31
            const int gp = p_base + pr;
            pf[i] = (gp < n_pool_all) ? ldcs_f4(pool4 + size_t(gp) * 32 + pc)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_pool = [&](int stage, const float4 (&pf)[4]) {
        uint8_t* dst_base = pool_s[stage];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 5;
            const int pc = idx & 31;
            uint2 packed = make_uint2(pack_f16(pf[i].x, pf[i].y), pack_f16(pf[i].z, pf[i].w));
            *reinterpret_cast<uint2*>(dst_base + pr * kIdxDecodeHRowF16 + pc * 8) = packed;
        }
    };

    float4 pf[4];
    fetch_pool(t0, pf);
    store_pool(0, pf);
    __syncthreads();
    if (t0 + 1 < t1) fetch_pool(t0 + 1, pf);

    const int n_hblk = (n_head + 7) / 8;
    for (int ti = t0; ti < t1; ++ti) {
        const int cur = (ti - t0) & 1;
        const int p0 = ti * kIdxDecodeBP;
        const uint8_t* kr = pool_s[cur] + (lane & 15) * kIdxDecodeHRowF16 + (lane >> 4) * 16;

        // Preload A fragments (16 pools x 128 dims = 8 k-steps of 4 regs = 32 regs) ONCE and reuse across all MAX_R rows!
        uint32_t af[8][4];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ldsm_x4(af[c], kr + c * 32);
        }

        if (n_head <= 32) {
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    mma_f16(d, af[c], qb[r][c][0], qb[r][c][1]);
                }
                float acc_lo = fmaxf(d[0], 0.f) * w0[r] + fmaxf(d[1], 0.f) * w1[r];
                float acc_hi = fmaxf(d[2], 0.f) * w0[r] + fmaxf(d[3], 0.f) * w1[r];
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
                if (t == 0) {
                    warp_out[cur][r][warp][g] = acc_lo;
                    warp_out[cur][r][warp][g + 8] = acc_hi;
                }
            }
        } else {
            // General n_head > 32 path
            for (int r = 0; r < r_cnt; ++r) {
                float acc_lo = 0.f, acc_hi = 0.f;
                for (int hb = warp; hb < n_hblk; hb += 4) {
                    const int hb_base = hb * 8;
                    const int cur_hq = hb_base + g;
                    const int cur_h0 = hb_base + 2 * t;
                    const int cur_h1 = hb_base + 2 * t + 1;
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
                    if (cur_hq < n_head) {
                        const float* qrow = q + (size_t(tok0 + r) * n_head + cur_hq) * kIdxDim;
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const float2 v0 = *reinterpret_cast<const float2*>(qrow + c * 16 + 2 * t);
                            const float2 v1 = *reinterpret_cast<const float2*>(qrow + c * 16 + 8 + 2 * t);
                            mma_f16(d, af[c], pack_f16(v0.x, v0.y), pack_f16(v1.x, v1.y));
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 8; ++c) mma_f16(d, af[c], 0u, 0u);
                    }
                    const float lw0 = cur_h0 < n_head ? w[size_t(tok0 + r) * n_head + cur_h0] * wscale : 0.f;
                    const float lw1 = cur_h1 < n_head ? w[size_t(tok0 + r) * n_head + cur_h1] * wscale : 0.f;
                    acc_lo += fmaxf(d[0], 0.f) * lw0 + fmaxf(d[1], 0.f) * lw1;
                    acc_hi += fmaxf(d[2], 0.f) * lw0 + fmaxf(d[3], 0.f) * lw1;
                }
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
                if (t == 0) {
                    warp_out[cur][r][warp][g] = acc_lo;
                    warp_out[cur][r][warp][g + 8] = acc_hi;
                }
            }
        }

        // Publish prefetched next tile into the opposite SMEM stage before the single tile barrier
        if (ti + 1 < t1) store_pool(cur ^ 1, pf);
        __syncthreads();

        // Sum across 4 warps and write final pool scores for tile `ti`
        for (int idx = tid; idx < r_cnt * kIdxDecodeBP; idx += 128) {
            const int r = idx >> 4;
            const int p = idx & 15;
            if (p0 + p < n_pool_tok[r]) {
                const float total = warp_out[cur][r][0][p] + warp_out[cur][r][1][p] +
                                    warp_out[cur][r][2][p] + warp_out[cur][r][3][p];
                score[size_t(tok0 + r) * score_stride + p0 + p] = total;
            }
        }
        if (ti + 2 < t1) fetch_pool(ti + 2, pf);
    }
    dsa_pdl_trigger();
}

// Native FP16-pool decode/verify Tensor-Core indexer scorer:
// Reads 16 pools x 128 halfs = 4096 bytes per tile via ONLY 2 ld.global.cs.v4.u32 (uint4) per thread!
// Halves HBM3 bandwidth vs FP32 pool (33.5 MB vs 67.1 MB at 1M context) and eliminates all FP32->FP16 cvt!
template <int MAX_R>
__global__ void __launch_bounds__(128) idx_score_at_pool16_kernel(
    const float* q, const float* w, const uint16_t* pool16, float* score, int score_stride,
    int n_head, int kpool, int top_rows, const long long* at, int rows, float wscale) {
    __shared__ __align__(16) uint8_t pool_s[2][kIdxDecodeBP * kIdxDecodeHRowF16];
    __shared__ float warp_out[2][MAX_R][4][kIdxDecodeBP];

    dsa_pdl_wait();
    const long long pos = *at;
    if (top_rows > 0 && pos + rows <= (long long) top_rows + kpool - 1) {
        dsa_pdl_trigger();
        return;
    }
    const int n_pool_all = int((pos + rows) / kpool);
    if (n_pool_all <= 0) {
        dsa_pdl_trigger();
        return;
    }
    const int tok0 = int(blockIdx.y) * MAX_R;
    const int r_cnt = min(MAX_R, rows - tok0);
    if (r_cnt <= 0) return;
    if (top_rows > 0 && pos + tok0 + r_cnt <= (long long) top_rows + kpool - 1) return;

    const int tiles_total = (n_pool_all + kIdxDecodeBP - 1) / kIdxDecodeBP;
    const int base_t = tiles_total / int(gridDim.x);
    const int rem_t = tiles_total % int(gridDim.x);
    const int t0 = int(blockIdx.x) * base_t + min(int(blockIdx.x), rem_t);
    const int t1 = t0 + base_t + (int(blockIdx.x) < rem_t ? 1 : 0);
    if (t0 >= t1) return;

    int n_pool_tok[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        const long long n_tok = pos + tok0 + r + 1;
        const bool live = (r < r_cnt) && (top_rows <= 0 || n_tok > (long long) top_rows + kpool - 1);
        n_pool_tok[r] = live ? int(n_tok / kpool) : 0;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    uint32_t qb[MAX_R][8][2];
    float w0[MAX_R], w1[MAX_R];
    const int h_base = warp * 8;
    const int hq = h_base + g;
    const int h0 = h_base + 2 * t;
    const int h1 = h_base + 2 * t + 1;

    if (n_head <= 32) {
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r < r_cnt && hq < n_head) {
                const float* qrow = q + (size_t(tok0 + r) * n_head + hq) * kIdxDim;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float2 v0 = *reinterpret_cast<const float2*>(qrow + c * 16 + 2 * t);
                    const float2 v1 = *reinterpret_cast<const float2*>(qrow + c * 16 + 8 + 2 * t);
                    qb[r][c][0] = pack_f16(v0.x, v0.y);
                    qb[r][c][1] = pack_f16(v1.x, v1.y);
                }
            } else {
#pragma unroll
                for (int c = 0; c < 8; ++c) { qb[r][c][0] = 0u; qb[r][c][1] = 0u; }
            }
            w0[r] = (r < r_cnt && h0 < n_head) ? w[size_t(tok0 + r) * n_head + h0] * wscale : 0.f;
            w1[r] = (r < r_cnt && h1 < n_head) ? w[size_t(tok0 + r) * n_head + h1] * wscale : 0.f;
        }
    }

    // 16 pools x 128 halfs = 256 uint4s (16 uint4s per pool row) -> 2 uint4s per thread!
    const uint4* pool_u4 = reinterpret_cast<const uint4*>(pool16);
    auto fetch_pool = [&](int tile_idx, uint4 (&pf)[2]) {
        const int p_base = tile_idx * kIdxDecodeBP;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 4;   // 0..15
            const int pc = idx & 15;   // 0..15 (16B chunks)
            const int gp = p_base + pr;
            pf[i] = (gp < n_pool_all) ? ldcs_u4(pool_u4 + size_t(gp) * 16 + pc)
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_pool = [&](int stage, const uint4 (&pf)[2]) {
        uint8_t* dst_base = pool_s[stage];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 4;
            const int pc = idx & 15;
            *reinterpret_cast<uint4*>(dst_base + pr * kIdxDecodeHRowF16 + pc * 16) = pf[i];
        }
    };

    uint4 pf[2];
    fetch_pool(t0, pf);
    store_pool(0, pf);
    __syncthreads();
    if (t0 + 1 < t1) fetch_pool(t0 + 1, pf);

    const int n_hblk = (n_head + 7) / 8;
    for (int ti = t0; ti < t1; ++ti) {
        const int cur = (ti - t0) & 1;
        const int p0 = ti * kIdxDecodeBP;
        const uint8_t* kr = pool_s[cur] + (lane & 15) * kIdxDecodeHRowF16 + (lane >> 4) * 16;

        uint32_t af[8][4];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            ldsm_x4(af[c], kr + c * 32);
        }

        if (n_head <= 32) {
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    mma_f16(d, af[c], qb[r][c][0], qb[r][c][1]);
                }
                float acc_lo = fmaxf(d[0], 0.f) * w0[r] + fmaxf(d[1], 0.f) * w1[r];
                float acc_hi = fmaxf(d[2], 0.f) * w0[r] + fmaxf(d[3], 0.f) * w1[r];
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
                if (t == 0) {
                    warp_out[cur][r][warp][g] = acc_lo;
                    warp_out[cur][r][warp][g + 8] = acc_hi;
                }
            }
        } else {
            for (int r = 0; r < r_cnt; ++r) {
                float acc_lo = 0.f, acc_hi = 0.f;
                for (int hb = warp; hb < n_hblk; hb += 4) {
                    const int hb_base = hb * 8;
                    const int cur_hq = hb_base + g;
                    const int cur_h0 = hb_base + 2 * t;
                    const int cur_h1 = hb_base + 2 * t + 1;
                    float d[4] = {0.f, 0.f, 0.f, 0.f};
                    if (cur_hq < n_head) {
                        const float* qrow = q + (size_t(tok0 + r) * n_head + cur_hq) * kIdxDim;
#pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const float2 v0 = *reinterpret_cast<const float2*>(qrow + c * 16 + 2 * t);
                            const float2 v1 = *reinterpret_cast<const float2*>(qrow + c * 16 + 8 + 2 * t);
                            mma_f16(d, af[c], pack_f16(v0.x, v0.y), pack_f16(v1.x, v1.y));
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 8; ++c) mma_f16(d, af[c], 0u, 0u);
                    }
                    const float lw0 = cur_h0 < n_head ? w[size_t(tok0 + r) * n_head + cur_h0] * wscale : 0.f;
                    const float lw1 = cur_h1 < n_head ? w[size_t(tok0 + r) * n_head + cur_h1] * wscale : 0.f;
                    acc_lo += fmaxf(d[0], 0.f) * lw0 + fmaxf(d[1], 0.f) * lw1;
                    acc_hi += fmaxf(d[2], 0.f) * lw0 + fmaxf(d[3], 0.f) * lw1;
                }
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
                acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
                acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
                if (t == 0) {
                    warp_out[cur][r][warp][g] = acc_lo;
                    warp_out[cur][r][warp][g + 8] = acc_hi;
                }
            }
        }

        if (ti + 1 < t1) store_pool(cur ^ 1, pf);
        __syncthreads();

        for (int idx = tid; idx < r_cnt * kIdxDecodeBP; idx += 128) {
            const int r = idx >> 4;
            const int p = idx & 15;
            if (p0 + p < n_pool_tok[r]) {
                const float total = warp_out[cur][r][0][p] + warp_out[cur][r][1][p] +
                                    warp_out[cur][r][2][p] + warp_out[cur][r][3][p];
                score[size_t(tok0 + r) * score_stride + p0 + p] = total;
            }
        }
        if (ti + 2 < t1) fetch_pool(ti + 2, pf);
    }
    dsa_pdl_trigger();
}

// Mode 2: TF32 Tensor-Core decode/verify indexer scoring (same FP32 dynamic range, 10-bit mantissa)
constexpr int kIdxDecodePitchF32 = kIdxDim + 4;  // 132 floats = 528 bytes (conflict-free)

template <int MAX_R>
__global__ void __launch_bounds__(128) idx_score_at_tf32_kernel(
    const float* q, const float* w, const float* pool, float* score, int score_stride,
    int n_head, int kpool, int top_rows, const long long* at, int rows, float wscale) {
    __shared__ __align__(16) uint32_t pool_s[2][kIdxDecodeBP * kIdxDecodePitchF32];
    __shared__ float warp_out[2][MAX_R][4][kIdxDecodeBP];

    dsa_pdl_wait();
    const long long pos = *at;
    if (top_rows > 0 && pos + rows <= (long long) top_rows + kpool - 1) {
        dsa_pdl_trigger();
        return;
    }
    const int n_pool_all = int((pos + rows) / kpool);
    if (n_pool_all <= 0) {
        dsa_pdl_trigger();
        return;
    }
    const int tok0 = int(blockIdx.y) * MAX_R;
    const int r_cnt = min(MAX_R, rows - tok0);
    if (r_cnt <= 0) return;
    if (top_rows > 0 && pos + tok0 + r_cnt <= (long long) top_rows + kpool - 1) return;

    const int tiles_total = (n_pool_all + kIdxDecodeBP - 1) / kIdxDecodeBP;
    const int base_t = tiles_total / int(gridDim.x);
    const int rem_t = tiles_total % int(gridDim.x);
    const int t0 = int(blockIdx.x) * base_t + min(int(blockIdx.x), rem_t);
    const int t1 = t0 + base_t + (int(blockIdx.x) < rem_t ? 1 : 0);
    if (t0 >= t1) return;

    int n_pool_tok[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        const long long n_tok = pos + tok0 + r + 1;
        const bool live = (r < r_cnt) && (top_rows <= 0 || n_tok > (long long) top_rows + kpool - 1);
        n_pool_tok[r] = live ? int(n_tok / kpool) : 0;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h_base = warp * 8;
    const int hq = h_base + g;
    const int h0 = h_base + 2 * t;
    const int h1 = h_base + 2 * t + 1;

    uint32_t qb[MAX_R][16][2];
    float w0[MAX_R], w1[MAX_R];
#pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        if (r < r_cnt && hq < n_head) {
            const float* qrow = q + (size_t(tok0 + r) * n_head + hq) * kIdxDim;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                qb[r][c][0] = to_tf32(qrow[c * 8 + t]);
                qb[r][c][1] = to_tf32(qrow[c * 8 + 4 + t]);
            }
        } else {
#pragma unroll
            for (int c = 0; c < 16; ++c) { qb[r][c][0] = 0u; qb[r][c][1] = 0u; }
        }
        w0[r] = (r < r_cnt && h0 < n_head) ? w[size_t(tok0 + r) * n_head + h0] * wscale : 0.f;
        w1[r] = (r < r_cnt && h1 < n_head) ? w[size_t(tok0 + r) * n_head + h1] * wscale : 0.f;
    }

    const float4* pool4 = reinterpret_cast<const float4*>(pool);
    auto fetch_pool = [&](int tile_idx, float4 (&pf)[4]) {
        const int p_base = tile_idx * kIdxDecodeBP;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 5;
            const int pc = idx & 31;
            const int gp = p_base + pr;
            pf[i] = (gp < n_pool_all) ? ldcs_f4(pool4 + size_t(gp) * 32 + pc)
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_pool = [&](int stage, const float4 (&pf)[4]) {
        uint32_t* dst = pool_s[stage];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int pr = idx >> 5;
            const int pc = idx & 31;
            uint4 u = make_uint4(to_tf32(pf[i].x), to_tf32(pf[i].y), to_tf32(pf[i].z), to_tf32(pf[i].w));
            *reinterpret_cast<uint4*>(dst + pr * kIdxDecodePitchF32 + pc * 4) = u;
        }
    };

    float4 pf[4];
    fetch_pool(t0, pf);
    store_pool(0, pf);
    __syncthreads();
    if (t0 + 1 < t1) fetch_pool(t0 + 1, pf);

    for (int ti = t0; ti < t1; ++ti) {
        const int cur = (ti - t0) & 1;
        const int p0 = ti * kIdxDecodeBP;
        const uint32_t* ps0 = pool_s[cur] + g * kIdxDecodePitchF32;
        const uint32_t* ps1 = pool_s[cur] + (g + 8) * kIdxDecodePitchF32;

        float d[MAX_R][4];
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.f;

#pragma unroll
        for (int c = 0; c < 16; ++c) {
            uint32_t a[4] = {ps0[c * 8 + t], ps1[c * 8 + t], ps0[c * 8 + 4 + t], ps1[c * 8 + 4 + t]};
#pragma unroll
            for (int r = 0; r < MAX_R; ++r) {
                mma_tf32(d[r], a, qb[r][c][0], qb[r][c][1]);
            }
        }
#pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            float acc_lo = fmaxf(d[r][0], 0.f) * w0[r] + fmaxf(d[r][1], 0.f) * w1[r];
            float acc_hi = fmaxf(d[r][2], 0.f) * w0[r] + fmaxf(d[r][3], 0.f) * w1[r];
            acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 1);
            acc_lo += __shfl_xor_sync(0xffffffffu, acc_lo, 2);
            acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 1);
            acc_hi += __shfl_xor_sync(0xffffffffu, acc_hi, 2);
            if (t == 0) {
                warp_out[cur][r][warp][g] = acc_lo;
                warp_out[cur][r][warp][g + 8] = acc_hi;
            }
        }
        if (ti + 1 < t1) store_pool(cur ^ 1, pf);
        __syncthreads();
        for (int idx = tid; idx < r_cnt * kIdxDecodeBP; idx += 128) {
            const int r = idx >> 4;
            const int p = idx & 15;
            if (p0 + p < n_pool_tok[r]) {
                const float total = warp_out[cur][r][0][p] + warp_out[cur][r][1][p] +
                                    warp_out[cur][r][2][p] + warp_out[cur][r][3][p];
                score[size_t(tok0 + r) * score_stride + p0 + p] = total;
            }
        }
        if (ti + 2 < t1) fetch_pool(ti + 2, pf);
    }
    dsa_pdl_trigger();
}

// =================================================================================================
// 2B. H100 Tensor-Core Indexer Scoring for Prefill (idx_score_batch_h100)
// =================================================================================================
// Fused 64x128 FP16/BF16 Tensor-Core kernel:
//   - Loads 128 pools x 128 dims ONCE into SMEM (34 KB), reused across ALL 32 heads x 64 rows!
//   - Streams 64 rows x 128 dims of Q per head via double-buffered cp.async (34 KB).
//   - Accumulates sum_h relu(Q[r,h] . Pool[p]) * w_scaled[r,h] strictly in registers!
//   - ZERO intermediate dot matrix in HBM!
//   - Causal early-exit skips upper-triangular (row_tile, pool_tile) blocks automatically!

template <bool USE_BF16>
__global__ void f32_to_16_vec4_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    uint2 u;
    if constexpr (USE_BF16) {
        u = make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
    } else {
        u = make_uint2(pack_f16(v.x, v.y), pack_f16(v.z, v.w));
    }
    reinterpret_cast<uint2*>(dst)[i] = u;
}

// Convert Q [rows, n_head, 128] FP32 -> transposed Q16 [n_head, rows, 128] FP16/BF16 so each head's
// [64, 128] slice is 100% contiguous in L1/L2 for coalesced cp.async.ca loads across all pool CTAs!
template <bool USE_BF16>
__global__ void f32_to_16_q_head_major_kernel(const float* __restrict__ q, uint16_t* __restrict__ q16_hm,
                                              int rows, int n_head) {
    const size_t total_vec = size_t(rows) * n_head * (kIdxDim / 4);
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total_vec) return;
    const int d4 = int(i & 31u);              // 0..31 (128 / 4)
    const size_t rh = i >> 5;
    const int h = int(rh % size_t(n_head));
    const int r = int(rh / size_t(n_head));
    const float4 v = reinterpret_cast<const float4*>(q)[i];
    uint2 u;
    if constexpr (USE_BF16) {
        u = make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
    } else {
        u = make_uint2(pack_f16(v.x, v.y), pack_f16(v.z, v.w));
    }
    const size_t dst_i = (size_t(h) * rows + r) * 32 + d4;
    reinterpret_cast<uint2*>(q16_hm)[dst_i] = u;
}

constexpr int kIdxPrefBM = 64;
constexpr int kIdxPrefBN = 128;
constexpr int kIdxPrefHRow = kIdxDim * 2 + 16;  // 272 bytes (conflict-free for ldsm_x4)
constexpr int kIdxPrefSmem =
    kIdxPrefBN * kIdxPrefHRow + 2 * kIdxPrefBM * kIdxPrefHRow + kIdxPrefBM * 64 * sizeof(float);  // ~86 KB

template <bool USE_BF16, bool Q_HEAD_MAJOR = false>
__global__ void __launch_bounds__(256, 2) idx_score_prefill_tc_kernel(
    const uint16_t* __restrict__ q16, const float* __restrict__ w, const uint16_t* __restrict__ pool16,
    float* __restrict__ score, int score_stride, int n_pool_max, int n_head, int kpool,
    long long pos, int rows, float wscale) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* pool_s = smem;                                       // [128][272] = 34,816 B
    uint8_t* q_s0 = pool_s + kIdxPrefBN * kIdxPrefHRow;           // [64][272]  = 17,408 B
    uint8_t* q_s1 = q_s0 + kIdxPrefBM * kIdxPrefHRow;             // [64][272]  = 17,408 B
    float* ws_s = reinterpret_cast<float*>(q_s1 + kIdxPrefBM * kIdxPrefHRow);  // [64][n_head]

    const int p0 = int(blockIdx.x) * kIdxPrefBN;
    const int r0 = int(blockIdx.y) * kIdxPrefBM;
    const int r_cnt = min(kIdxPrefBM, rows - r0);
    if (r_cnt <= 0) return;

    // Causal early-exit: last row of tile sees at most (pos + r0 + r_cnt) / kpool pools
    const int max_pool_tile = min(n_pool_max, int((pos + r0 + r_cnt) / kpool));
    if (p0 >= max_pool_tile) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wy = warp >> 2;   // 0..1 -> 32 rows each
    const int wx = warp & 3;    // 0..3 -> 32 pools each

    // 1. Load w_scaled[64][n_head] into SMEM (for n_head <= 64; if > 64, load per head)
    const bool cache_w = (n_head <= 64);
    if (cache_w) {
        for (int idx = tid; idx < r_cnt * n_head; idx += 256) {
            const int r = idx / n_head;
            const int h = idx % n_head;
            ws_s[r * n_head + h] = w[size_t(r0 + r) * n_head + h] * wscale;
        }
    }

    // 2. Load Pool_tile [128][128] (16 chunks of 16B per row -> 2048 chunks / 256 threads = 8 cp.async/thread)
    //    AND head 0 of Q_tile [64][128] via L1+L2 cached cp.async.ca (reused across all pool CTAs!).
    auto load_q_head = [&](uint8_t* dst, int h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 4;         // 0..63
            const int c16 = idx & 15;       // 0..15 (16B = 8 halfs)
            const bool ok = (r < r_cnt);
            const uint16_t* src = Q_HEAD_MAJOR
                ? (q16 + (size_t(h) * rows + r0 + (ok ? r : 0)) * kIdxDim + c16 * 8)
                : (q16 + (size_t(r0 + (ok ? r : 0)) * n_head + h) * kIdxDim + c16 * 8);
            cp_async16_ca(dst + r * kIdxPrefHRow + c16 * 16, src, ok);
        }
    };

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 256;
        const int p = idx >> 4;             // 0..127
        const int c16 = idx & 15;           // 0..15
        const bool ok = (p0 + p < max_pool_tile);
        const uint16_t* src = pool16 + size_t(ok ? (p0 + p) : 0) * kIdxDim + c16 * 8;
        cp_async16(pool_s + p * kIdxPrefHRow + c16 * 16, src, ok);
    }
    load_q_head(q_s0, 0);
    cp_commit();

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;

    // Precompute SMEM addresses for this warp's A (Q) and B (Pool) tiles
    const int a_row0 = wy * 32 + (lane & 15);
    const int a_col = (lane >> 4) * 16;
    const int b_row0 = wx * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_col = ((lane >> 3) & 1) * 16;
    const uint8_t* b_ptr0 = pool_s + b_row0 * kIdxPrefHRow + b_col;
    const uint8_t* b_ptr1 = pool_s + (b_row0 + 16) * kIdxPrefHRow + b_col;

    for (int h = 0; h < n_head; ++h) {
        cp_wait<0>();
        __syncthreads();
        uint8_t* q_cur = (h & 1) ? q_s1 : q_s0;
        uint8_t* q_nxt = (h & 1) ? q_s0 : q_s1;
        if (h + 1 < n_head) {
            load_q_head(q_nxt, h + 1);
            cp_commit();
        }

        const uint8_t* a_ptr0 = q_cur + a_row0 * kIdxPrefHRow + a_col;
        const uint8_t* a_ptr1 = q_cur + (a_row0 + 16) * kIdxPrefHRow + a_col;

        float d[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n)
                d[m][n][0] = d[m][n][1] = d[m][n][2] = d[m][n][3] = 0.f;

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            uint32_t a0[4], a1[4], b0[4], b1[4];
            ldsm_x4(a0, a_ptr0 + c * 32);
            ldsm_x4(a1, a_ptr1 + c * 32);
            ldsm_x4(b0, b_ptr0 + c * 32);
            ldsm_x4(b1, b_ptr1 + c * 32);
            if constexpr (USE_BF16) {
                mma_bf16(d[0][0], a0, b0[0], b0[1]);
                mma_bf16(d[0][1], a0, b0[2], b0[3]);
                mma_bf16(d[0][2], a0, b1[0], b1[1]);
                mma_bf16(d[0][3], a0, b1[2], b1[3]);
                mma_bf16(d[1][0], a1, b0[0], b0[1]);
                mma_bf16(d[1][1], a1, b0[2], b0[3]);
                mma_bf16(d[1][2], a1, b1[0], b1[1]);
                mma_bf16(d[1][3], a1, b1[2], b1[3]);
            } else {
                mma_f16(d[0][0], a0, b0[0], b0[1]);
                mma_f16(d[0][1], a0, b0[2], b0[3]);
                mma_f16(d[0][2], a0, b1[0], b1[1]);
                mma_f16(d[0][3], a0, b1[2], b1[3]);
                mma_f16(d[1][0], a1, b0[0], b0[1]);
                mma_f16(d[1][1], a1, b0[2], b0[3]);
                mma_f16(d[1][2], a1, b1[0], b1[1]);
                mma_f16(d[1][3], a1, b1[2], b1[3]);
            }
        }

#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int rl = wy * 32 + m * 16 + g;
            const int rh = rl + 8;
            const float wlo = cache_w ? (rl < r_cnt ? ws_s[rl * n_head + h] : 0.f)
                                      : (rl < r_cnt ? w[size_t(r0 + rl) * n_head + h] * wscale : 0.f);
            const float whi = cache_w ? (rh < r_cnt ? ws_s[rh * n_head + h] : 0.f)
                                      : (rh < r_cnt ? w[size_t(r0 + rh) * n_head + h] * wscale : 0.f);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[m][n][0] = fmaf(fmaxf(d[m][n][0], 0.f), wlo, acc[m][n][0]);
                acc[m][n][1] = fmaf(fmaxf(d[m][n][1], 0.f), wlo, acc[m][n][1]);
                acc[m][n][2] = fmaf(fmaxf(d[m][n][2], 0.f), whi, acc[m][n][2]);
                acc[m][n][3] = fmaf(fmaxf(d[m][n][3], 0.f), whi, acc[m][n][3]);
            }
        }
    }

    // Write final scores respecting causal per-row pool boundary
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rl = wy * 32 + m * 16 + g;
        const int rh = rl + 8;
        const int lim_l = rl < r_cnt ? int((pos + r0 + rl + 1) / kpool) : 0;
        const int lim_h = rh < r_cnt ? int((pos + r0 + rh + 1) / kpool) : 0;
        float* out_l = score + size_t(r0 + rl) * score_stride;
        float* out_h = score + size_t(r0 + rh) * score_stride;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int p = p0 + wx * 32 + n * 8 + 2 * t;
            if (rl < r_cnt) {
                if (p + 1 < lim_l) {
                    out_l[p] = acc[m][n][0];
                    out_l[p + 1] = acc[m][n][1];
                } else if (p < lim_l) {
                    out_l[p] = acc[m][n][0];
                }
            }
            if (rh < r_cnt) {
                if (p + 1 < lim_h) {
                    out_h[p] = acc[m][n][2];
                    out_h[p + 1] = acc[m][n][3];
                } else if (p < lim_h) {
                    out_h[p] = acc[m][n][2];
                }
            }
        }
    }
}

// =================================================================================================
// 2C. H100 Hopper FP8 E4M3 Tensor-Core Prefill Indexer (1,979 TFLOPS, 128x128 Tile, 512 Threads)
// =================================================================================================
// Dynamic per-pool scale `s_p[p]` + per-(row, head) scale `s_q[r, h]` folded into `w_eff[r, h]`:
//   relu((q / s_q) . (pool / s_p)) * (w * wscale * s_q) * s_p == relu(q . pool) * w * wscale
// Exact E4M3 full dynamic range (zero overflow/underflow), 4 k-steps of m16n8k32, 70.5 KB SMEM -> 3 CTAs/SM!

__global__ void quant_pool_f16_to_fp8_kernel(const uint16_t* __restrict__ pool16,
                                             uint8_t* __restrict__ pool8,
                                             float* __restrict__ pool_scale, int n_pool) {
    // 1 warp (32 lanes) per pool row of 128 halfs -> 4 halfs (2 half2 = 8B) per lane
    const int warp_id = (int(blockIdx.x) * blockDim.x + int(threadIdx.x)) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (warp_id >= n_pool) return;

    const __half2* row_h2 = reinterpret_cast<const __half2*>(pool16 + size_t(warp_id) * kIdxDim);
    const __half2 h0 = row_h2[lane * 2];
    const __half2 h1 = row_h2[lane * 2 + 1];
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    mx = warp_max(mx);
    const float scale = (mx > 1e-12f) ? (mx * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (mx > 1e-12f) ? (448.0f / mx) : 0.0f;
    if (lane == 0) pool_scale[warp_id] = scale;
    const uint32_t packed = pack_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
    reinterpret_cast<uint32_t*>(pool8 + size_t(warp_id) * kIdxDim)[lane] = packed;
}

__global__ void quant_q_f32_to_fp8_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                          uint8_t* __restrict__ q8, float* __restrict__ w_eff,
                                          int total_rh, float wscale) {
    // 1 warp (32 lanes) per (row, head) vector of 128 floats -> 1 float4 per lane
    const int rh = (int(blockIdx.x) * blockDim.x + int(threadIdx.x)) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (rh >= total_rh) return;

    const float4 v = reinterpret_cast<const float4*>(q + size_t(rh) * kIdxDim)[lane];
    float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    mx = warp_max(mx);
    const float scale = (mx > 1e-12f) ? (mx * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (mx > 1e-12f) ? (448.0f / mx) : 0.0f;
    if (lane == 0) w_eff[rh] = w[rh] * wscale * scale;
    const uint32_t packed = pack_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    reinterpret_cast<uint32_t*>(q8 + size_t(rh) * kIdxDim)[lane] = packed;
}

constexpr int kIdxFp8BM = 64;
constexpr int kIdxFp8BN = 128;
constexpr int kIdxFp8Row = kIdxDim + 16;  // 144 bytes (conflict-free for ldsm_x4 and 16B aligned for cp.async)
constexpr int kIdxFp8Smem =
    kIdxFp8BN * kIdxFp8Row + 2 * kIdxFp8BM * kIdxFp8Row + kIdxFp8BM * 64 * sizeof(float) +
    kIdxFp8BN * sizeof(float);  // 18,432 + 18,432 + 16,384 + 512 = 53,760 B (52.5 KB -> 4 CTAs/SM, 0 spills!)

__global__ void __launch_bounds__(256, 2) idx_score_prefill_fp8_tc_kernel(
    const uint8_t* __restrict__ q8, const float* __restrict__ w_eff,
    const uint8_t* __restrict__ pool8, const float* __restrict__ pool_scale,
    float* __restrict__ score, int score_stride, int n_pool_max, int n_head, int kpool,
    long long pos, int rows) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* pool_s = smem;                                       // [128][144] = 18,432 B
    uint8_t* q_s0 = pool_s + kIdxFp8BN * kIdxFp8Row;              // [64][144]  = 9,216 B
    uint8_t* q_s1 = q_s0 + kIdxFp8BM * kIdxFp8Row;                // [64][144]  = 9,216 B
    float* ws_s = reinterpret_cast<float*>(q_s1 + kIdxFp8BM * kIdxFp8Row);  // [64][64] = 16,384 B
    float* ps_s = ws_s + kIdxFp8BM * 64;                          // [128] = 512 B

    const int p0 = int(blockIdx.x) * kIdxFp8BN;
    const int r0 = int(blockIdx.y) * kIdxFp8BM;
    const int r_cnt = min(kIdxFp8BM, rows - r0);
    if (r_cnt <= 0) return;

    const int max_pool_tile = min(n_pool_max, int((pos + r0 + r_cnt) / kpool));
    if (p0 >= max_pool_tile) return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wy = warp >> 2;    // 0..1 -> 32 rows each
    const int wx = warp & 3;     // 0..3 -> 32 pools each

    // 1. Load pool_scale[128] & w_eff[64][n_head]
    if (tid < kIdxFp8BN) {
        ps_s[tid] = (p0 + tid < max_pool_tile) ? pool_scale[p0 + tid] : 0.f;
    }
    const bool cache_w = (n_head <= 64);
    if (cache_w) {
        for (int idx = tid; idx < r_cnt * n_head; idx += 256) {
            const int r = idx / n_head;
            const int h = idx % n_head;
            ws_s[r * n_head + h] = w_eff[size_t(r0 + r) * n_head + h];
        }
    }

    // 2. Load Pool_tile [128][128B] = 1024 chunks of 16B -> 4 cp.async/thread; Q_tile [64][128B] = 512 chunks -> 2 cp.async/thread!
    auto load_q_head = [&](uint8_t* dst, int h) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 3;     // 0..63 (8 chunks of 16B per 128B row)
            const int c16 = idx & 7;    // 0..7
            const bool ok = (r < r_cnt);
            const uint8_t* src = q8 + (size_t(r0 + (ok ? r : 0)) * n_head + h) * kIdxDim + c16 * 16;
            cp_async16(dst + r * kIdxFp8Row + c16 * 16, src, ok);
        }
    };

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int p = idx >> 3;         // 0..127
        const int c16 = idx & 7;        // 0..7
        const bool ok = (p0 + p < max_pool_tile);
        const uint8_t* src = pool8 + size_t(ok ? (p0 + p) : 0) * kIdxDim + c16 * 16;
        cp_async16(pool_s + p * kIdxFp8Row + c16 * 16, src, ok);
    }
    load_q_head(q_s0, 0);
    cp_commit();

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;

    const int a_row0 = wy * 32 + (lane & 15);
    const int a_col = (lane >> 4) * 16;
    const int b_row0 = wx * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int b_col = ((lane >> 3) & 1) * 16;
    const uint8_t* b_ptr0 = pool_s + b_row0 * kIdxFp8Row + b_col;
    const uint8_t* b_ptr1 = pool_s + (b_row0 + 16) * kIdxFp8Row + b_col;

    for (int h = 0; h < n_head; ++h) {
        cp_wait<0>();
        __syncthreads();
        uint8_t* q_cur = (h & 1) ? q_s1 : q_s0;
        uint8_t* q_nxt = (h & 1) ? q_s0 : q_s1;
        if (h + 1 < n_head) {
            load_q_head(q_nxt, h + 1);
            cp_commit();
        }

        const uint8_t* a_ptr0 = q_cur + a_row0 * kIdxFp8Row + a_col;
        const uint8_t* a_ptr1 = q_cur + (a_row0 + 16) * kIdxFp8Row + a_col;

        float d[2][4][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n)
                d[m][n][0] = d[m][n][1] = d[m][n][2] = d[m][n][3] = 0.f;

        // Only 4 k-steps of k=32 for dim=128!
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t a0[4], a1[4], b0[4], b1[4];
            ldsm_x4(a0, a_ptr0 + c * 32);
            ldsm_x4(a1, a_ptr1 + c * 32);
            ldsm_x4(b0, b_ptr0 + c * 32);
            ldsm_x4(b1, b_ptr1 + c * 32);
            mma_fp8_e4m3(d[0][0], a0, b0[0], b0[1]);
            mma_fp8_e4m3(d[0][1], a0, b0[2], b0[3]);
            mma_fp8_e4m3(d[0][2], a0, b1[0], b1[1]);
            mma_fp8_e4m3(d[0][3], a0, b1[2], b1[3]);
            mma_fp8_e4m3(d[1][0], a1, b0[0], b0[1]);
            mma_fp8_e4m3(d[1][1], a1, b0[2], b0[3]);
            mma_fp8_e4m3(d[1][2], a1, b1[0], b1[1]);
            mma_fp8_e4m3(d[1][3], a1, b1[2], b1[3]);
        }

#pragma unroll
        for (int m = 0; m < 2; ++m) {
            const int rl = wy * 32 + m * 16 + g;
            const int rh = rl + 8;
            const float wlo = cache_w ? (rl < r_cnt ? ws_s[rl * n_head + h] : 0.f)
                                      : (rl < r_cnt ? w_eff[size_t(r0 + rl) * n_head + h] : 0.f);
            const float whi = cache_w ? (rh < r_cnt ? ws_s[rh * n_head + h] : 0.f)
                                      : (rh < r_cnt ? w_eff[size_t(r0 + rh) * n_head + h] : 0.f);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[m][n][0] = fmaf(fmaxf(d[m][n][0], 0.f), wlo, acc[m][n][0]);
                acc[m][n][1] = fmaf(fmaxf(d[m][n][1], 0.f), wlo, acc[m][n][1]);
                acc[m][n][2] = fmaf(fmaxf(d[m][n][2], 0.f), whi, acc[m][n][2]);
                acc[m][n][3] = fmaf(fmaxf(d[m][n][3], 0.f), whi, acc[m][n][3]);
            }
        }
    }

    // Multiply by per-pool scale ONCE at epilogue and write respecting causal boundary
    float ps0[4], ps1[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int p_loc = wx * 32 + n * 8 + 2 * t;
        ps0[n] = ps_s[p_loc];
        ps1[n] = ps_s[p_loc + 1];
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int rl = wy * 32 + m * 16 + g;
        const int rh = rl + 8;
        const int lim_l = rl < r_cnt ? int((pos + r0 + rl + 1) / kpool) : 0;
        const int lim_h = rh < r_cnt ? int((pos + r0 + rh + 1) / kpool) : 0;
        float* out_l = score + size_t(r0 + rl) * score_stride;
        float* out_h = score + size_t(r0 + rh) * score_stride;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int p = p0 + wx * 32 + n * 8 + 2 * t;
            if (rl < r_cnt) {
                if (p + 1 < lim_l) {
                    out_l[p] = acc[m][n][0] * ps0[n];
                    out_l[p + 1] = acc[m][n][1] * ps1[n];
                } else if (p < lim_l) {
                    out_l[p] = acc[m][n][0] * ps0[n];
                }
            }
            if (rh < r_cnt) {
                if (p + 1 < lim_h) {
                    out_h[p] = acc[m][n][2] * ps0[n];
                    out_h[p + 1] = acc[m][n][3] * ps1[n];
                } else if (p < lim_h) {
                    out_h[p] = acc[m][n][2] * ps0[n];
                }
            }
        }
    }
}

// Vectorized idx_weigh_h100_kernel for cuBLAS prefill modes (3, 4, 5):
// Caches token's w_scaled[0..n_head-1] in SMEM; processes 4 consecutive pools per thread when aligned.
__global__ void idx_weigh_h100_kernel(const float* __restrict__ dot, const float* __restrict__ w,
                                      float* __restrict__ score, int score_stride, int n_pool,
                                      int n_head, int kpool, long long pos, float wscale) {
    __shared__ float ws[128];
    const size_t tok = blockIdx.y;
    const int n_vis = int((pos + static_cast<long long>(tok) + 1) / kpool);
    if (n_head <= 128) {
        for (int h = threadIdx.x; h < n_head; h += blockDim.x) {
            ws[h] = w[tok * n_head + h] * wscale;
        }
        __syncthreads();
    }
    const int p0 = (int(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (p0 >= n_vis) return;

    const float* d_base = dot + tok * size_t(n_head) * n_pool;
    float* out = score + tok * score_stride;

    if (p0 + 4 <= n_vis && (n_pool & 3) == 0) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int h = 0; h < n_head; ++h) {
            const float wh = n_head <= 128 ? ws[h] : w[tok * n_head + h] * wscale;
            const float4 dv = *reinterpret_cast<const float4*>(d_base + size_t(h) * n_pool + p0);
            acc.x = fmaf(fmaxf(dv.x, 0.f), wh, acc.x);
            acc.y = fmaf(fmaxf(dv.y, 0.f), wh, acc.y);
            acc.z = fmaf(fmaxf(dv.z, 0.f), wh, acc.z);
            acc.w = fmaf(fmaxf(dv.w, 0.f), wh, acc.w);
        }
        out[p0] = acc.x;
        out[p0 + 1] = acc.y;
        out[p0 + 2] = acc.z;
        out[p0 + 3] = acc.w;
    } else {
        const int lim = min(4, n_vis - p0);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int h = 0; h < n_head; ++h) {
            const float wh = n_head <= 128 ? ws[h] : w[tok * n_head + h] * wscale;
            const float* dh = d_base + size_t(h) * n_pool + p0;
            for (int u = 0; u < lim; ++u) acc[u] = fmaf(fmaxf(dh[u], 0.f), wh, acc[u]);
        }
        for (int u = 0; u < lim; ++u) out[p0 + u] = acc[u];
    }
}

// =================================================================================================
// 3. Graphable 2-Pass Radix Top-K + Parallel Bitonic Sort Indexer Select (idx_select_at)
// =================================================================================================
// Exact tie-breaking parity with baseline kernels.cu:1159-1229:
//   - idx_key(s): monotonic uint32 mapping of float (normalizes -0.0f -> +0.0f)
//   - Selects n_top highest-scoring pools; lower pool index wins ties
//   - Sorts winners descending by (key, ~pool_idx) via parallel bitonic sort
//   - Expands each pool to kpool rows and appends partial-pool tail rows [n_pool*kpool .. at]

constexpr int kSelThreads = 512;
constexpr int kSelBins = 2048;     // 11-bit top radix pass
constexpr int kSelStripes = 4;     // 4-way striped Pass-1 histogram -> 4x less SMEM atomic contention!
constexpr int kSelCap = 4096;      // staged threshold-bin capacity in SMEM
constexpr int kSelUnroll = 4;

inline size_t idx_select_smem_bytes(int sort_n) {
    return size_t(sort_n) * sizeof(uint64_t) + size_t(kSelStripes) * kSelBins * sizeof(uint32_t) +
           size_t(kSelCap) * (sizeof(uint32_t) + sizeof(int32_t));
}

__device__ __forceinline__ uint32_t idx_key_h100(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_winner(uint32_t key, int pool_idx) {
    return (uint64_t(key) << 32) | uint64_t(0xffffffffu - uint32_t(pool_idx));
}

__device__ __forceinline__ void hist11_range_vec4(const float* srow, int p_lo, int p_hi, uint32_t* my_hist) {
    const int t = int(threadIdx.x);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(srow + p_lo);
    const int mis = int((base_addr >> 2) & 3u);
    const int head = (mis == 0) ? 0 : min(p_hi - p_lo, 4 - mis);
    if (t < head) {
        atomicAdd(my_hist + (idx_key_h100(srow[p_lo + t]) >> 21), 1u);
    }
    const int aligned_lo = p_lo + head;
    const int n_vec4 = (p_hi - aligned_lo) >> 2;
    const float4* ptr4 = reinterpret_cast<const float4*>(srow + aligned_lo);
    for (int vi = t; vi < n_vec4; vi += kSelThreads) {
        const float4 v = ptr4[vi];
        atomicAdd(my_hist + (idx_key_h100(v.x) >> 21), 1u);
        atomicAdd(my_hist + (idx_key_h100(v.y) >> 21), 1u);
        atomicAdd(my_hist + (idx_key_h100(v.z) >> 21), 1u);
        atomicAdd(my_hist + (idx_key_h100(v.w) >> 21), 1u);
    }
    const int tail_lo = aligned_lo + (n_vec4 << 2);
    const int tail = p_hi - tail_lo;
    if (t < tail) {
        atomicAdd(my_hist + (idx_key_h100(srow[tail_lo + t]) >> 21), 1u);
    }
}

template <typename F>
__device__ __forceinline__ void for_pool_keys_range(const float* row, int p_lo, int p_hi, F f) {
    for (int first = p_lo + int(threadIdx.x); first < p_hi; first += kSelThreads * kSelUnroll) {
        float v[kSelUnroll];
#pragma unroll
        for (int u = 0; u < kSelUnroll; ++u) {
            const int g = first + u * kSelThreads;
            v[u] = g < p_hi ? row[g] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < kSelUnroll; ++u) {
            const int g = first + u * kSelThreads;
            if (g < p_hi) f(g, idx_key_h100(v[u]));
        }
    }
}

template <typename F>
__device__ __forceinline__ void for_pool_keys(const float* row, int n_pool, F f) {
    for_pool_keys_range(row, 0, n_pool, f);
}

// Device helper: runs 2-pass 11-bit + 21-bit radix top-`n_top` over `srow[p_lo .. p_hi)` into `winners[0..n_top-1]`.
__device__ __forceinline__ void select_range_to_winners(
    const float* srow, int p_lo, int p_hi, int n_top, int sort_n,
    uint64_t* winners, uint32_t* hist_all, uint32_t* cand_key, int32_t* cand_idx,
    uint32_t warp_sum_s[kSelThreads / kWarp],
    uint32_t& top_bin_s, uint32_t& prefix_s, uint32_t& mask_s,
    int& cursor_s, int& n_cand_s, int& greater_s, int& remaining_s, int& threshold_ties_s, int& ties_seen_s) {
    const int t = int(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int stripe = warp & (kSelStripes - 1);
    uint32_t* my_hist = hist_all + stripe * kSelBins;
    uint32_t* hist = hist_all;

    for (int i = t; i < kSelStripes * kSelBins; i += kSelThreads) hist_all[i] = 0u;
    for (int i = t; i < sort_n; i += kSelThreads) winners[i] = 0ULL;
    if (t == 0) {
        cursor_s = 0;
        n_cand_s = 0;
        greater_s = 0;
        remaining_s = 0;
        threshold_ties_s = 0;
        ties_seen_s = 0;
    }
    __syncthreads();

    // Pass 1: Vectorized float4 + warp-aggregated 11-bit MSB radix histogram
    hist11_range_vec4(srow, p_lo, p_hi, my_hist);
    __syncthreads();

    uint32_t own = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int idx = 4 * t + b;
        const uint32_t s = hist_all[idx] + hist_all[kSelBins + idx] +
                           hist_all[2 * kSelBins + idx] + hist_all[3 * kSelBins + idx];
        hist[idx] = s;
        own += s;
    }
    uint32_t suffix = own;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_down_sync(0xffffffffu, suffix, d);
        if (lane + d < 32) suffix += v;
    }
    if (lane == 0) warp_sum_s[warp] = suffix;
    __syncthreads();

    uint32_t above = suffix - own;
    for (int w = warp + 1; w < kSelThreads / kWarp; ++w) above += warp_sum_s[w];
    if (above < uint32_t(n_top) && above + own >= uint32_t(n_top)) {
        for (int b = 3; b >= 0; --b) {
            const uint32_t cnt = hist[4 * t + b];
            if (above + cnt >= uint32_t(n_top)) {
                top_bin_s = uint32_t(4 * t + b);
                greater_s = int(above);
                break;
            }
            above += cnt;
        }
    }
    __syncthreads();

    const uint32_t bin = top_bin_s;
    const int rem_after_11 = n_top - greater_s;
    const uint32_t bin_cnt = hist[bin];
    const bool take_whole_bin = (bin_cnt == uint32_t(rem_after_11));
    const bool staged = !take_whole_bin && (bin_cnt <= uint32_t(kSelCap));

    // Pass 2: Vectorized float4 scan collecting strictly greater bins & staging top_bin
    auto emit_item = [&](bool valid, uint32_t key, int g) {
        const uint32_t b11 = key >> 21;
        const bool hit = valid && (b11 >= bin);
        if (__any_sync(0xffffffffu, hit)) {
            const bool take_w = valid && (b11 > bin || (take_whole_bin && b11 == bin));
            const uint32_t mask_w = __ballot_sync(0xffffffffu, take_w);
            if (mask_w) {
                int base_w = 0;
                if (lane == 0) base_w = atomicAdd(&cursor_s, __popc(mask_w));
                base_w = __shfl_sync(0xffffffffu, base_w, 0);
                if (take_w) {
                    winners[base_w + __popc(mask_w & ((1u << lane) - 1u))] = pack_winner(key, g);
                }
            }
            const bool take_c = valid && !take_w && staged && (b11 == bin);
            const uint32_t mask_c = __ballot_sync(0xffffffffu, take_c);
            if (mask_c) {
                int base_c = 0;
                if (lane == 0) base_c = atomicAdd(&n_cand_s, __popc(mask_c));
                base_c = __shfl_sync(0xffffffffu, base_c, 0);
                if (take_c) {
                    const int idx = base_c + __popc(mask_c & ((1u << lane) - 1u));
                    cand_key[idx] = key;
                    cand_idx[idx] = g;
                }
            }
        }
    };

    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(srow + p_lo);
    const int mis = int((base_addr >> 2) & 3u);
    const int head = (mis == 0) ? 0 : min(p_hi - p_lo, 4 - mis);
    if (head > 0) {
        const bool ok = (t < head);
        emit_item(ok, ok ? idx_key_h100(srow[p_lo + t]) : 0u, p_lo + t);
    }
    const int aligned_lo = p_lo + head;
    const int n_vec4 = (p_hi - aligned_lo) >> 2;
    const float4* ptr4 = reinterpret_cast<const float4*>(srow + aligned_lo);
    for (int base = 0; base < n_vec4; base += kSelThreads) {
        const int vi = base + t;
        const bool ok = (vi < n_vec4);
        const float4 v = ok ? ptr4[vi] : make_float4(0.f, 0.f, 0.f, 0.f);
        const int g0 = aligned_lo + (vi << 2);
        emit_item(ok, ok ? idx_key_h100(v.x) : 0u, g0);
        emit_item(ok, ok ? idx_key_h100(v.y) : 0u, g0 + 1);
        emit_item(ok, ok ? idx_key_h100(v.z) : 0u, g0 + 2);
        emit_item(ok, ok ? idx_key_h100(v.w) : 0u, g0 + 3);
    }
    const int tail_lo = aligned_lo + (n_vec4 << 2);
    const int tail = p_hi - tail_lo;
    if (tail > 0) {
        const bool ok = (t < tail);
        emit_item(ok, ok ? idx_key_h100(srow[tail_lo + t]) : 0u, tail_lo + t);
    }

    if (t == 0) {
        remaining_s = rem_after_11;
        prefix_s = bin << 21;
        mask_s = 0xffe00000u;
    }
    __syncthreads();

    if (!take_whole_bin) {
        const int n_cand = n_cand_s;
        const int shifts[3] = {13, 5, 0};
        const uint32_t bmasks[3] = {255u, 255u, 31u};
        const int nbins_arr[3] = {256, 256, 32};

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = shifts[pass];
            const uint32_t bmask = bmasks[pass];
            const int nb = nbins_arr[pass];
            if (t < nb) hist[t] = 0u;
            __syncthreads();

            const uint32_t p = prefix_s;
            const uint32_t m = mask_s;
            if (staged) {
                for (int i = t; i < n_cand; i += kSelThreads) {
                    const uint32_t k = cand_key[i];
                    if ((k & m) == p) atomicAdd(hist + ((k >> shift) & bmask), 1u);
                }
            } else {
                for_pool_keys_range(srow, p_lo, p_hi, [&](int, uint32_t k) {
                    if ((k & m) == p) atomicAdd(hist + ((k >> shift) & bmask), 1u);
                });
            }
            __syncthreads();

            const uint32_t want = uint32_t(remaining_s);
            const uint32_t c_bin = (t < nb) ? hist[t] : 0u;
            uint32_t suf = c_bin;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t v = __shfl_down_sync(0xffffffffu, suf, d);
                if (lane + d < 32) suf += v;
            }
            if (lane == 0) warp_sum_s[warp] = suf;
            __syncthreads();
            if (t < nb) {
                const int n_warps_nb = nb >> 5;
                uint32_t ab = suf - c_bin;
                for (int w = warp + 1; w < n_warps_nb; ++w) ab += warp_sum_s[w];
                if (ab < want && ab + c_bin >= want) {
                    prefix_s |= uint32_t(t) << shift;
                    mask_s |= bmask << shift;
                    remaining_s = int(want - ab);
                    if (pass == 2) threshold_ties_s = int(c_bin);
                }
            }
            __syncthreads();
        }

        const uint32_t threshold = prefix_s;
        const int need_ties = remaining_s;
        const bool cut = (threshold_ties_s > need_ties);

        auto push_winners_warp = [&](bool take_w, uint32_t key, int g) {
            const uint32_t mask_w = __ballot_sync(0xffffffffu, take_w);
            if (mask_w) {
                int base_w = 0;
                if (lane == 0) base_w = atomicAdd(&cursor_s, __popc(mask_w));
                base_w = __shfl_sync(0xffffffffu, base_w, 0);
                if (take_w) {
                    winners[base_w + __popc(mask_w & ((1u << lane) - 1u))] = pack_winner(key, g);
                }
            }
        };

        if (staged) {
            for (int base_i = 0; base_i < n_cand; base_i += kSelThreads) {
                const int i = base_i + t;
                const bool valid = i < n_cand;
                const uint32_t k = valid ? cand_key[i] : 0u;
                const bool take_w = valid && (k > threshold || (!cut && k == threshold));
                push_winners_warp(take_w, k, valid ? cand_idx[i] : 0);
            }
        } else {
            for (int first = p_lo; first < p_hi; first += kSelThreads) {
                const int g = first + t;
                const bool valid = g < p_hi;
                const uint32_t k = valid ? idx_key_h100(srow[g]) : 0u;
                const bool take_w = valid && (k >> 21) == bin && (k > threshold || (!cut && k == threshold));
                push_winners_warp(take_w, k, g);
            }
        }

        if (cut) {
            const int tie_base = n_top - need_ties;
            for (int first = p_lo; first < p_hi; first += kSelThreads) {
                const int g = first + t;
                const bool eq = (g < p_hi) && (idx_key_h100(srow[g]) == threshold);
                const uint32_t ballot = __ballot_sync(0xffffffffu, eq);
                if (lane == 0) warp_sum_s[warp] = uint32_t(__popc(ballot));
                __syncthreads();
                if (t == 0) {
                    int sum = ties_seen_s;
                    for (int w = 0; w < kSelThreads / kWarp; ++w) {
                        const int c = int(warp_sum_s[w]);
                        warp_sum_s[w] = uint32_t(sum);
                        sum += c;
                    }
                    ties_seen_s = sum;
                }
                __syncthreads();
                const int rank = int(warp_sum_s[warp]) + __popc(ballot & ((1u << lane) - 1u));
                if (eq && rank < need_ties) winners[tie_base + rank] = pack_winner(threshold, g);
                __syncthreads();
                if (ties_seen_s >= need_ties) break;
            }
        }
    }
    __syncthreads();
}

template <bool FAST_512>
__device__ __forceinline__ void sort_and_expand_winners(
    uint64_t* winners, int32_t* out, int n_top, int sort_n, int kpool, int n_pool, long long cur_pos) {
    const int t = int(threadIdx.x);
    if constexpr (FAST_512) {
        uint64_t val = winners[t];
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool desc = (t & size) == 0;
#pragma unroll
            for (int dist = size >> 1; dist > 0; dist >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xffffffffu, val, dist);
                const bool keep_max = desc ^ ((t & dist) != 0);
                val = keep_max ? (val >= other ? val : other) : (val <= other ? val : other);
            }
        }
#pragma unroll
        for (int size = 64; size <= 512; size <<= 1) {
            const bool desc = (t & size) == 0;
            for (int dist = size >> 1; dist >= 32; dist >>= 1) {
                winners[t] = val;
                __syncthreads();
                const uint64_t other = winners[t ^ dist];
                const bool keep_max = desc ^ ((t & dist) != 0);
                val = keep_max ? (val >= other ? val : other) : (val <= other ? val : other);
                __syncthreads();
            }
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1) {
                const uint64_t other = __shfl_xor_sync(0xffffffffu, val, dist);
                const bool keep_max = desc ^ ((t & dist) != 0);
                val = keep_max ? (val >= other ? val : other) : (val <= other ? val : other);
            }
        }
        winners[t] = val;
        __syncthreads();
    } else {
        for (int size = 2; size <= sort_n; size <<= 1) {
            for (int dist = size >> 1; dist > 0; dist >>= 1) {
                for (int i = t; i < sort_n; i += kSelThreads) {
                    const int j = i ^ dist;
                    if (j > i) {
                        const uint64_t a = winners[i];
                        const uint64_t b = winners[j];
                        const bool desc = (i & size) == 0;
                        if (desc ? (a < b) : (a > b)) {
                            winners[i] = b;
                            winners[j] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    const int total_top = n_top * kpool;
    for (int i = t; i < total_top; i += kSelThreads) {
        const uint32_t pool_id = 0xffffffffu - uint32_t(winners[i / kpool]);
        out[i] = int32_t(pool_id) * kpool + (i % kpool);
    }
    const int tail = int((cur_pos + 1) % kpool);
    if (t < tail) {
        out[total_top + t] = int32_t(n_pool * kpool + t);
    }
}

template <bool FAST_512, bool GRAPH_AT>
__global__ void __launch_bounds__(kSelThreads) idx_select_at_kernel(
    const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int sort_n,
    int kpool, long long pos_host, const long long* at) {
    extern __shared__ uint64_t smem_u64[];
    uint64_t* winners = smem_u64;
    uint32_t* hist_all = reinterpret_cast<uint32_t*>(winners + sort_n);
    uint32_t* cand_key = hist_all + kSelStripes * kSelBins;
    int32_t* cand_idx = reinterpret_cast<int32_t*>(cand_key + kSelCap);

    __shared__ uint32_t warp_sum_s[kSelThreads / kWarp];
    __shared__ uint32_t top_bin_s, prefix_s, mask_s;
    __shared__ int cursor_s, n_cand_s, greater_s, remaining_s, threshold_ties_s, ties_seen_s;

    dsa_pdl_wait();
    const long long cur_pos = (GRAPH_AT ? *at : pos_host) + blockIdx.x;
    const int n_pool = int((cur_pos + 1) / kpool);
    if (n_pool <= n_top) {
        dsa_pdl_trigger();
        return;
    }

    const float* srow = score + size_t(blockIdx.x) * score_stride;
    select_range_to_winners(srow, 0, n_pool, n_top, sort_n, winners, hist_all, cand_key, cand_idx,
                            warp_sum_s, top_bin_s, prefix_s, mask_s, cursor_s, n_cand_s, greater_s,
                            remaining_s, threshold_ties_s, ties_seen_s);
    sort_and_expand_winners<FAST_512>(winners, sel + size_t(blockIdx.x) * sel_stride, n_top, sort_n,
                                      kpool, n_pool, cur_pos);
    dsa_pdl_trigger();
}

// 2-Stage Multi-CTA Split-Pool Top-K for 1M-Context Decode/Verify (rows <= 8, 100% Graph-safe & Bit-identical!):
//   Stage 1 (grid = dim3(splits, rows)): splits [0, n_pool) across 32-128 SMs; each CTA writes its exact top-n_top.
//   Stage 2 (grid = dim3(rows)): merges <= 16,384 L2-resident uint64 candidates -> exact top-n_top + bitonic sort!
__global__ void __launch_bounds__(kSelThreads) idx_select_split_stage1_kernel(
    const float* score, int score_stride, uint64_t* cand_out, int n_top, int kpool, int splits,
    const long long* at) {
    extern __shared__ uint64_t smem_u64[];
    uint64_t* winners = smem_u64;
    uint32_t* hist_all = reinterpret_cast<uint32_t*>(winners + 512);
    uint32_t* cand_key = hist_all + kSelStripes * kSelBins;
    int32_t* cand_idx = reinterpret_cast<int32_t*>(cand_key + kSelCap);

    __shared__ uint32_t warp_sum_s[kSelThreads / kWarp];
    __shared__ uint32_t top_bin_s, prefix_s, mask_s;
    __shared__ int cursor_s, n_cand_s, greater_s, remaining_s, threshold_ties_s, ties_seen_s;

    dsa_pdl_wait();
    const int row = int(blockIdx.y);
    const int s = int(blockIdx.x);
    const long long cur_pos = *at + row;
    const int n_pool = int((cur_pos + 1) / kpool);
    if (n_pool <= n_top) {
        dsa_pdl_trigger();
        return;
    }

    const int chunk = (n_pool + splits - 1) / splits;
    const int p_lo = min(n_pool, s * chunk);
    const int p_hi = min(n_pool, p_lo + chunk);
    const int len = p_hi - p_lo;
    const float* srow = score + size_t(row) * score_stride;
    uint64_t* dst = cand_out + (size_t(row) * splits + s) * n_top;

    const int t = int(threadIdx.x);
    if (len <= n_top) {
        for (int i = t; i < n_top; i += kSelThreads) {
            dst[i] = (i < len) ? pack_winner(idx_key_h100(srow[p_lo + i]), p_lo + i) : 0ULL;
        }
        dsa_pdl_trigger();
        return;
    }

    select_range_to_winners(srow, p_lo, p_hi, n_top, 512, winners, hist_all, cand_key, cand_idx,
                            warp_sum_s, top_bin_s, prefix_s, mask_s, cursor_s, n_cand_s, greater_s,
                            remaining_s, threshold_ties_s, ties_seen_s);
    for (int i = t; i < n_top; i += kSelThreads) {
        dst[i] = winners[i];
    }
    dsa_pdl_trigger();
}

__global__ void __launch_bounds__(kSelThreads) idx_select_split_stage2_kernel(
    const uint64_t* cand_in, int32_t* sel, int sel_stride, int n_top, int kpool, int splits,
    const long long* at) {
    extern __shared__ uint64_t smem_u64[];
    uint64_t* winners = smem_u64;
    uint32_t* hist_all = reinterpret_cast<uint32_t*>(winners + 512);
    uint64_t* staged_val = reinterpret_cast<uint64_t*>(hist_all + kSelStripes * kSelBins);  // [4096] = 32 KB

    __shared__ uint32_t warp_sum_s[kSelThreads / kWarp];
    __shared__ uint32_t top_bin_s, prefix_s, mask_s;
    __shared__ int cursor_s, n_cand_s, greater_s, remaining_s, threshold_ties_s;

    dsa_pdl_wait();
    const int row = int(blockIdx.x);
    const long long cur_pos = *at + row;
    const int n_pool = int((cur_pos + 1) / kpool);
    if (n_pool <= n_top) {
        dsa_pdl_trigger();
        return;
    }

    const int t = int(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int stripe = warp & (kSelStripes - 1);
    uint32_t* my_hist = hist_all + stripe * kSelBins;
    uint32_t* hist = hist_all;
    const uint64_t* crow = cand_in + size_t(row) * splits * n_top;
    const int n_in = splits * n_top;

    for (int i = t; i < kSelStripes * kSelBins; i += kSelThreads) hist_all[i] = 0u;
    winners[t] = 0ULL;
    if (t == 0) {
        cursor_s = 0;
        n_cand_s = 0;
        greater_s = 0;
        remaining_s = 0;
        threshold_ties_s = 0;
    }
    __syncthreads();

    // Pass 1: 11-bit MSB histogram on high 32-bit key (ignoring 0ULL padding)
    for (int i = t; i < n_in; i += kSelThreads) {
        const uint64_t v = crow[i];
        if (v != 0ULL) atomicAdd(my_hist + uint32_t(v >> 53), 1u);
    }
    __syncthreads();

    uint32_t own = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int idx = 4 * t + b;
        const uint32_t s = hist_all[idx] + hist_all[kSelBins + idx] +
                           hist_all[2 * kSelBins + idx] + hist_all[3 * kSelBins + idx];
        hist[idx] = s;
        own += s;
    }
    uint32_t suffix = own;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t v = __shfl_down_sync(0xffffffffu, suffix, d);
        if (lane + d < 32) suffix += v;
    }
    if (lane == 0) warp_sum_s[warp] = suffix;
    __syncthreads();

    uint32_t above = suffix - own;
    for (int w = warp + 1; w < kSelThreads / kWarp; ++w) above += warp_sum_s[w];
    if (above < uint32_t(n_top) && above + own >= uint32_t(n_top)) {
        for (int b = 3; b >= 0; --b) {
            const uint32_t cnt = hist[4 * t + b];
            if (above + cnt >= uint32_t(n_top)) {
                top_bin_s = uint32_t(4 * t + b);
                greater_s = int(above);
                break;
            }
            above += cnt;
        }
    }
    __syncthreads();

    const uint32_t bin = top_bin_s;
    const int rem_after_11 = n_top - greater_s;
    const uint32_t bin_cnt = hist[bin];
    const bool take_whole_bin = (bin_cnt == uint32_t(rem_after_11));
    const bool staged = !take_whole_bin && (bin_cnt <= uint32_t(kSelCap));

    // Pass 2: collect strictly greater bins into winners; stage top_bin in SMEM
    for (int base = 0; base < n_in; base += kSelThreads) {
        const int i = base + t;
        const uint64_t v = (i < n_in) ? crow[i] : 0ULL;
        const bool valid = (v != 0ULL);
        const uint32_t b11 = uint32_t(v >> 53);
        const bool hit = valid && (b11 >= bin);
        if (__any_sync(0xffffffffu, hit)) {
            const bool take_w = valid && (b11 > bin || (take_whole_bin && b11 == bin));
            const uint32_t mask_w = __ballot_sync(0xffffffffu, take_w);
            if (mask_w) {
                int base_w = 0;
                if (lane == 0) base_w = atomicAdd(&cursor_s, __popc(mask_w));
                base_w = __shfl_sync(0xffffffffu, base_w, 0);
                if (take_w) winners[base_w + __popc(mask_w & ((1u << lane) - 1u))] = v;
            }
            const bool take_c = valid && !take_w && staged && (b11 == bin);
            const uint32_t mask_c = __ballot_sync(0xffffffffu, take_c);
            if (mask_c) {
                int base_c = 0;
                if (lane == 0) base_c = atomicAdd(&n_cand_s, __popc(mask_c));
                base_c = __shfl_sync(0xffffffffu, base_c, 0);
                if (take_c) staged_val[base_c + __popc(mask_c & ((1u << lane) - 1u))] = v;
            }
        }
    }

    if (t == 0) {
        remaining_s = rem_after_11;
        prefix_s = bin << 21;
        mask_s = 0xffe00000u;
    }
    __syncthreads();

    if (!take_whole_bin) {
        const int n_cand = n_cand_s;
        const int shifts[3] = {13, 5, 0};
        const uint32_t bmasks[3] = {255u, 255u, 31u};
        const int nbins_arr[3] = {256, 256, 32};

        for (int pass = 0; pass < 3; ++pass) {
            const int shift = shifts[pass];
            const uint32_t bmask = bmasks[pass];
            const int nb = nbins_arr[pass];
            if (t < nb) hist[t] = 0u;
            __syncthreads();

            const uint32_t p = prefix_s;
            const uint32_t m = mask_s;
            if (staged) {
                for (int i = t; i < n_cand; i += kSelThreads) {
                    const uint32_t k = uint32_t(staged_val[i] >> 32);
                    if ((k & m) == p) atomicAdd(hist + ((k >> shift) & bmask), 1u);
                }
            } else {
                for (int i = t; i < n_in; i += kSelThreads) {
                    const uint64_t v = crow[i];
                    if (v != 0ULL) {
                        const uint32_t k = uint32_t(v >> 32);
                        if ((k & m) == p) atomicAdd(hist + ((k >> shift) & bmask), 1u);
                    }
                }
            }
            __syncthreads();

            const uint32_t want = uint32_t(remaining_s);
            const uint32_t c_bin = (t < nb) ? hist[t] : 0u;
            uint32_t suf = c_bin;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t v = __shfl_down_sync(0xffffffffu, suf, d);
                if (lane + d < 32) suf += v;
            }
            if (lane == 0) warp_sum_s[warp] = suf;
            __syncthreads();
            if (t < nb) {
                const int n_warps_nb = nb >> 5;
                uint32_t ab = suf - c_bin;
                for (int w = warp + 1; w < n_warps_nb; ++w) ab += warp_sum_s[w];
                if (ab < want && ab + c_bin >= want) {
                    prefix_s |= uint32_t(t) << shift;
                    mask_s |= bmask << shift;
                    remaining_s = int(want - ab);
                    if (pass == 2) threshold_ties_s = int(c_bin);
                }
            }
            __syncthreads();
        }

        const uint32_t threshold = prefix_s;
        const int need_ties = remaining_s;
        const bool cut = (threshold_ties_s > need_ties);

        auto push_val_warp = [&](bool take_w, uint64_t v) {
            const uint32_t mask_w = __ballot_sync(0xffffffffu, take_w);
            if (mask_w) {
                int base_w = 0;
                if (lane == 0) base_w = atomicAdd(&cursor_s, __popc(mask_w));
                base_w = __shfl_sync(0xffffffffu, base_w, 0);
                if (take_w) winners[base_w + __popc(mask_w & ((1u << lane) - 1u))] = v;
            }
        };

        if (staged) {
            for (int base_i = 0; base_i < n_cand; base_i += kSelThreads) {
                const int i = base_i + t;
                const bool valid = i < n_cand;
                const uint64_t v = valid ? staged_val[i] : 0ULL;
                const uint32_t k = uint32_t(v >> 32);
                const bool take_w = valid && (k > threshold || (!cut && k == threshold));
                push_val_warp(take_w, v);
            }
        } else {
            for (int base_i = 0; base_i < n_in; base_i += kSelThreads) {
                const int i = base_i + t;
                const bool valid = (i < n_in) && (crow[i] != 0ULL);
                const uint64_t v = valid ? crow[i] : 0ULL;
                const uint32_t k = uint32_t(v >> 32);
                const bool take_w = valid && (k >> 21) == bin && (k > threshold || (!cut && k == threshold));
                push_val_warp(take_w, v);
            }
        }

        if (cut) {
            // Exact order-independent tie-breaker: pick `need_ties` elements with highest lo32 (~pool_idx),
            // which equals lowest pool_idx! All pool_idx values are strictly distinct -> zero ambiguity!
            if (t == 0) {
                prefix_s = 0u;
                mask_s = 0u;
                remaining_s = need_ties;
            }
            __syncthreads();

            for (int shift = 24; shift >= 0; shift -= 8) {
                if (t < 256) hist[t] = 0u;
                __syncthreads();
                const uint32_t p = prefix_s;
                const uint32_t m = mask_s;
                if (staged) {
                    for (int i = t; i < n_cand; i += kSelThreads) {
                        const uint64_t v = staged_val[i];
                        if (uint32_t(v >> 32) == threshold) {
                            const uint32_t lo = uint32_t(v);
                            if ((lo & m) == p) atomicAdd(hist + ((lo >> shift) & 255u), 1u);
                        }
                    }
                } else {
                    for (int i = t; i < n_in; i += kSelThreads) {
                        const uint64_t v = crow[i];
                        if (v != 0ULL && uint32_t(v >> 32) == threshold) {
                            const uint32_t lo = uint32_t(v);
                            if ((lo & m) == p) atomicAdd(hist + ((lo >> shift) & 255u), 1u);
                        }
                    }
                }
                __syncthreads();

                const uint32_t want = uint32_t(remaining_s);
                const uint32_t c_bin = (t < 256) ? hist[t] : 0u;
                uint32_t suf = c_bin;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const uint32_t v = __shfl_down_sync(0xffffffffu, suf, d);
                    if (lane + d < 32) suf += v;
                }
                if (lane == 0) warp_sum_s[warp] = suf;
                __syncthreads();
                if (t < 256) {
                    uint32_t ab = suf - c_bin;
                    for (int w = warp + 1; w < 8; ++w) ab += warp_sum_s[w];
                    if (ab < want && ab + c_bin >= want) {
                        prefix_s |= uint32_t(t) << shift;
                        mask_s |= 255u << shift;
                        remaining_s = int(want - ab);
                    }
                }
                __syncthreads();
            }

            const uint32_t lo_thresh = prefix_s;
            if (staged) {
                for (int base_i = 0; base_i < n_cand; base_i += kSelThreads) {
                    const int i = base_i + t;
                    const bool valid = i < n_cand;
                    const uint64_t v = valid ? staged_val[i] : 0ULL;
                    const bool take_w = valid && uint32_t(v >> 32) == threshold && uint32_t(v) >= lo_thresh;
                    push_val_warp(take_w, v);
                }
            } else {
                for (int base_i = 0; base_i < n_in; base_i += kSelThreads) {
                    const int i = base_i + t;
                    const bool valid = (i < n_in) && (crow[i] != 0ULL);
                    const uint64_t v = valid ? crow[i] : 0ULL;
                    const bool take_w = valid && uint32_t(v >> 32) == threshold && uint32_t(v) >= lo_thresh;
                    push_val_warp(take_w, v);
                }
            }
        }
    }
    __syncthreads();

    sort_and_expand_winners<true>(winners, sel + size_t(row) * sel_stride, n_top, 512, kpool, n_pool, cur_pos);
    dsa_pdl_trigger();
}

// =================================================================================================
// 4. Fused Online-Softmax Tensor-Core FlashMLA Sparse Attention
// =================================================================================================
// Transposed products (Hibana verify_attn.cu):
//   S^T = K @ Q^T  (K: [BN, D] FP16 in SMEM via ldmatrix; Q^T: [D, 8] FP16 in registers per warp)
//   Online base-2 softmax with __any_sync rescale skip
//   P^T packed to FP16 & transposed in-register via movmatrix.sync.aligned.m8n8.trans.b16
//   O^T += V^T @ P^T (V == K in MLA! Single SMEM tile reused for BOTH S^T and O^T via ldmatrix.trans)
//   3-stage cp.async pipeline (1 __syncthreads() per tile, 2 tiles in flight!)
//
// For GLM 5.3 Flash (n_head = 64, kv_rank = 512):
//   WARPS = 8 (256 threads) -> 1 CTA handles ALL 64 heads at once!
//   Every 1024-byte FP16 latent vector is loaded ONCE and feeds all 64 heads!

template <int D, int WARPS, int BN, int STAGES, bool GRAPH_AT, bool SINGLE_SPLIT>
__global__ void __launch_bounds__(WARPS * 32, 1) dsa_flashmla_kernel(
    const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
    int top_rows, int kpool, long long pos_host, const long long* at_dev, int dense_rows_host,
    int n_head, int splits, float scale_log2, float* partial_o, float* partial_lse, float* out) {
    static_assert(STAGES == 3, "3-stage cp.async pipeline");
    static_assert(D % 16 == 0, "kv_rank must be a multiple of 16");
    static_assert(BN % 16 == 0, "BN must be a multiple of 16");
    constexpr int THREADS = WARPS * 32;
    constexpr int HROW = 2 * D + 16;          // 16B pad -> conflict-free ldsm_x4 and ldsm_x4_trans
    constexpr int CHUNKS_PER_ROW = D / 8;     // 16B (8 halfs) chunks per row
    constexpr int TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;
    constexpr int ITEMS = (TOTAL_CHUNKS + THREADS - 1) / THREADS;

    extern __shared__ __align__(16) uint8_t smem[];

    dsa_pdl_wait();

    const int tok = int(blockIdx.x);
    const int split = SINGLE_SPLIT ? 0 : int(blockIdx.y);
    const int head_base_cta = int(blockIdx.z) * (WARPS * 8);

    const long long pos = GRAPH_AT ? *at_dev : pos_host;
    const long long n_tok = pos + tok + 1;
    const bool is_sparse = GRAPH_AT ? (n_tok > (long long) top_rows + kpool - 1) : (tok >= dense_rows_host);
    const int n_sel = is_sparse ? (top_rows + int(n_tok % kpool)) : int(n_tok);
    const int32_t* sel_row =
        is_sparse ? (sel + size_t(GRAPH_AT ? tok : (tok - dense_rows_host)) * sel_stride) : nullptr;

    int lo = 0, hi = n_sel;
    if constexpr (!SINGLE_SPLIT) {
        const int total_tiles = (n_sel + BN - 1) / BN;
        const int base_t = total_tiles / splits;
        const int rem_t = total_tiles % splits;
        const int t0 = split * base_t + min(split, rem_t);
        const int t1 = t0 + base_t + (split < rem_t ? 1 : 0);
        lo = t0 * BN;
        hi = min(t1 * BN, n_sel);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int h_base = head_base_cta + warp * 8;

    // Fast exit for empty splits (never loads Q or touches partial_o!)
    if (lo >= hi) {
        if constexpr (!SINGLE_SPLIT) {
            if (g == 0) {
                for (int e = 0; e < 2; ++e) {
                    const int head = h_base + 2 * t + e;
                    if (head < n_head) {
                        partial_lse[(size_t(tok) * n_head + head) * splits + split] = -INFINITY;
                    }
                }
            }
        } else {
            for (int e = 0; e < 2; ++e) {
                const int head = h_base + 2 * t + e;
                if (head < n_head) {
                    float* dst = out + (size_t(tok) * n_head + head) * D;
                    for (int i = 0; i < D / 16; ++i) {
                        dst[16 * i + g] = 0.f;
                        dst[16 * i + g + 8] = 0.f;
                    }
                }
            }
        }
        dsa_pdl_trigger();
        return;
    }

    // Load Q^T into FP16 B fragments: qb[c][0..1] holds dims 16*c + 2*t,+1 and +8,+9 of head (h_base + g)
    const int hq = h_base + g;
    const bool live_q = (hq < n_head);
    uint32_t qb[D / 16][2];
    {
        const float* qsrc = q + (size_t(tok) * n_head + (live_q ? hq : 0)) * D;
#pragma unroll
        for (int c = 0; c < D / 16; ++c) {
            if (live_q) {
                const float2 v0 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 2 * t);
                const float2 v1 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 8 + 2 * t);
                qb[c][0] = pack_f16(v0.x, v0.y);
                qb[c][1] = pack_f16(v1.x, v1.y);
            } else {
                qb[c][0] = 0u;
                qb[c][1] = 0u;
            }
        }
    }

    // O^T accumulators: [D / 16][4] floats (128 regs for D = 512)
    float acc[D / 16][4];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.f, 0.f};

    // Double-buffered SMEM row-index cache (1-warp coalesced load, zero register spills, 1 barrier/tile!)
    __shared__ int tile_rows_s[2][BN];
    auto load_tile_smem = [&](int stage, int start, int rbuf) {
        uint8_t* dst_stage = smem + stage * BN * HROW;
#pragma unroll
        for (int n = 0; n < ITEMS; ++n) {
            const int idx = threadIdx.x + n * THREADS;
            if (TOTAL_CHUNKS % THREADS == 0 || idx < TOTAL_CHUNKS) {
                const int r = idx / CHUNKS_PER_ROW;
                const int c16 = idx % CHUNKS_PER_ROW;
                const bool ok = (start + r < hi);
                const uint16_t* src = cache + size_t(tile_rows_s[rbuf][r]) * D + c16 * 8;
                cp_async16(dst_stage + r * HROW + c16 * 16, src, ok);
            }
        }
    };

    const int tiles = (hi - lo + BN - 1) / BN;

    // 3-stage cp.async prologue: issue tiles 0 and 1
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < tiles) {
            if (threadIdx.x < BN) {
                const int k = lo + s * BN + int(threadIdx.x);
                tile_rows_s[s & 1][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
            }
            __syncthreads();
            load_tile_smem(s, lo + s * BN, s & 1);
        }
        cp_commit();
    }

    const int kr_off = (lane & 15) * HROW + (lane >> 4) * 16;
    const int vr_off = (((lane >> 4) << 3) + (lane & 7)) * HROW + ((lane >> 3) & 1) * 16;

    for (int it = 0; it < tiles; ++it) {
        const int rbuf = it & 1;
        // Stage tile `it + 2`'s row indices while waiting on tile `it` (safe: previous read of `rbuf` was iter it-2)
        if (it + STAGES - 1 < tiles && threadIdx.x < BN) {
            const int k = lo + (it + STAGES - 1) * BN + int(threadIdx.x);
            tile_rows_s[rbuf][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
        }
        // Wait for tile `it` to land in stage `it % 3`
        cp_wait<STAGES - 2>();
        __syncthreads();

        // Issue tile `it + 2` into stage `(it + 2) % 3` (which finished compute before the barrier!)
        if (it + STAGES - 1 < tiles) {
            load_tile_smem((it + STAGES - 1) % STAGES, lo + (it + STAGES - 1) * BN, rbuf);
        }
        cp_commit();

        const uint8_t* tile_ptr = smem + (it % STAGES) * BN * HROW;
        const int start = lo + it * BN;

        // 1. S^T = K @ Q^T
        float s[BN / 16][4];
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
            const uint8_t* kr = tile_ptr + j * 16 * HROW + kr_off;
#pragma unroll
            for (int c = 0; c < D / 16; ++c) {
                uint32_t a[4];
                ldsm_x4(a, kr + c * 32);
                mma_f16(s[j], a, qb[c][0], qb[c][1]);
            }
        }

        // 2. Online softmax (base 2) with exact tail masking
        float mnew[2] = {mrow[0], mrow[1]};
        const bool is_tail = (start + BN > hi);
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e & 1;
                const int k_idx = start + j * 16 + g + 8 * (e >> 1);
                const float val = s[j][e] * scale_log2;
                s[j][e] = (!is_tail || k_idx < hi) ? val : -INFINITY;
                mnew[h] = fmaxf(mnew[h], s[j][e]);
            }
        }

        float alpha[2], rsum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 4));
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 8));
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 16));
            const float base = (mnew[h] == -INFINITY) ? 0.f : mnew[h];
            alpha[h] = exp2f(mrow[h] - base);
            mrow[h] = mnew[h];
            mnew[h] = base;
        }
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e & 1;
                s[j][e] = exp2f(s[j][e] - mnew[h]);
                rsum[h] += s[j][e];
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 4);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 8);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 16);
            lrow[h] = lrow[h] * alpha[h] + rsum[h];
        }

        // Skip O rescale when no head in the warp increased its running max (or on first tile)
        if (it > 0 && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
            for (int i = 0; i < D / 16; ++i) {
                acc[i][0] *= alpha[0];
                acc[i][1] *= alpha[1];
                acc[i][2] *= alpha[0];
                acc[i][3] *= alpha[1];
            }
        }

        // 3. O^T += V^T @ P^T (reusing the EXACT SAME SMEM tile since V == K in MLA!)
#pragma unroll
        for (int j = 0; j < BN / 16; ++j) {
            const uint32_t b0 = movt(pack_f16(s[j][0], s[j][1]));
            const uint32_t b1 = movt(pack_f16(s[j][2], s[j][3]));
            const uint8_t* vr = tile_ptr + j * 16 * HROW + vr_off;
#pragma unroll
            for (int i = 0; i < D / 16; ++i) {
                uint32_t a[4];
                ldsm_x4_trans(a, vr + i * 32);
                mma_f16(acc[i], a, b0, b1);
            }
        }
    }

    // Drain any dummy commits cleanly
    cp_wait<0>();

    // Epilogue: normalize and store split output + base-2 LSE (or direct final output if SINGLE_SPLIT)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int head = h_base + 2 * t + e;
        if (head >= n_head) continue;
        const float inv = (lrow[e] > 0.f) ? (1.f / lrow[e]) : 0.f;
        float* dst;
        if constexpr (SINGLE_SPLIT) {
            dst = out + (size_t(tok) * n_head + head) * D;
        } else {
            const size_t idx = (size_t(tok) * n_head + head) * splits + split;
            dst = partial_o + idx * D;
            if (g == 0) {
                partial_lse[idx] = (lrow[e] > 0.f) ? (mrow[e] + log2f(lrow[e])) : -INFINITY;
            }
        }
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            dst[16 * i + g] = acc[i][e] * inv;
            dst[16 * i + g + 8] = acc[i][2 + e] * inv;
        }
    }
    dsa_pdl_trigger();
}

// =================================================================================================
// 4A-2. High-Throughput Untransposed 16-Heads x 256-Dims FlashMLA Kernel (D = 512, 2x SMEM Efficiency!)
// =================================================================================================
// Why 2x faster on H100 than transposed 8-heads x 512-dims:
//   - Each warp owns 16 query heads x 256 dims (WARPS = 8 -> 4 head-groups x 2 D-halves = ALL 64 heads x 512 dims!).
//   - Every ldmatrix.x4 loads 2 k-steps (Q@K^T) or 2 n-tiles (P@V) -> 2 MMAs per ldmatrix -> 2x LESS SMEM reads!
//   - Cross-D-half S addition uses a 2-warp hardware named barrier (`bar.sync (hg+1), 64`) on float4 SMEM (~25 cycles).
//   - Zero movmatrix instructions, 2-shuffle softmax, 100% coalesced float2 epilogue, exact balanced Split-K tiles!

template <int D, int WARPS, int BN, int STAGES, bool GRAPH_AT, bool SINGLE_SPLIT, bool Q_IN_SMEM = false>
__global__ void __launch_bounds__(WARPS * 32, 1) dsa_flashmla_2x_kernel(
    const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
    int top_rows, int kpool, long long pos_host, const long long* at_dev, int dense_rows_host,
    int n_head, int splits, float scale_log2, float* partial_o, float* partial_lse, float* out) {
    static_assert(D % 32 == 0, "D must be a multiple of 32");
    static_assert(WARPS % 2 == 0, "WARPS must be even (pairs of D-halves)");
    static_assert(BN % 16 == 0, "BN must be a multiple of 16");
    static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");

    constexpr int D_HALF = D / 2;
    constexpr int HEAD_GROUPS = WARPS / 2;
    constexpr int HEADS_PER_CTA = HEAD_GROUPS * 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int HROW = 2 * D + 16;
    constexpr int CHUNKS_PER_ROW = D / 8;
    constexpr int TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;
    constexpr int ITEMS = (TOTAL_CHUNKS + THREADS - 1) / THREADS;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* kv_smem = smem;
    float4* s_buf = reinterpret_cast<float4*>(smem + STAGES * BN * HROW);
    uint8_t* q_smem = reinterpret_cast<uint8_t*>(s_buf + HEAD_GROUPS * (BN / 8) * 32);

    dsa_pdl_wait();

    const int tok = int(blockIdx.x);
    const int split = SINGLE_SPLIT ? 0 : int(blockIdx.y);
    const int head_base_cta = int(blockIdx.z) * HEADS_PER_CTA;

    const long long pos = GRAPH_AT ? *at_dev : pos_host;
    const long long n_tok = pos + tok + 1;
    const bool is_sparse = GRAPH_AT ? (n_tok > (long long) top_rows + kpool - 1) : (tok >= dense_rows_host);
    const int n_sel = is_sparse ? (top_rows + int(n_tok % kpool)) : int(n_tok);
    const int32_t* sel_row =
        is_sparse ? (sel + size_t(GRAPH_AT ? tok : (tok - dense_rows_host)) * sel_stride) : nullptr;

    int lo = 0, hi = n_sel;
    if constexpr (!SINGLE_SPLIT) {
        const int total_tiles = (n_sel + BN - 1) / BN;
        const int base_t = total_tiles / splits;
        const int rem_t = total_tiles % splits;
        const int t0 = split * base_t + min(split, rem_t);
        const int t1 = t0 + base_t + (split < rem_t ? 1 : 0);
        lo = t0 * BN;
        hi = min(t1 * BN, n_sel);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int hg = warp >> 1;          // 0..HEAD_GROUPS-1 (16 heads each)
    const int dh = warp & 1;           // 0..1 (D_HALF dims each)
    const int h_base = head_base_cta + hg * 16;
    const int d_base = dh * D_HALF;

    // Fast exit for empty splits
    if (lo >= hi) {
        if constexpr (!SINGLE_SPLIT) {
            if (dh == 0 && t == 0) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int head = h_base + g + 8 * h;
                    if (head < n_head) {
                        partial_lse[(size_t(tok) * n_head + head) * splits + split] = -INFINITY;
                    }
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = h_base + g + 8 * h;
                if (head < n_head) {
                    float* dst = out + (size_t(tok) * n_head + head) * D + d_base;
#pragma unroll
                    for (int n = 0; n < D_HALF / 8; ++n) {
                        *reinterpret_cast<float2*>(dst + n * 8 + 2 * t) = make_float2(0.f, 0.f);
                    }
                }
            }
        }
        dsa_pdl_trigger();
        return;
    }

    // Load Q into FP16 (either in SMEM for zero-spill BN=64 prefill, or in registers for BN=32 decode)
    uint32_t qa[Q_IN_SMEM ? 1 : (D_HALF / 16)][4];
    if constexpr (Q_IN_SMEM) {
        constexpr int D4 = D / 4;
        const float4* q4_base = reinterpret_cast<const float4*>(q + size_t(tok) * n_head * D);
        for (int idx = threadIdx.x; idx < HEADS_PER_CTA * D4; idx += THREADS) {
            const int hr = idx / D4;
            const int c4 = idx % D4;
            const int head = head_base_cta + hr;
            uint2 u = make_uint2(0u, 0u);
            if (head < n_head) {
                const float4 v = q4_base[size_t(head) * D4 + c4];
                u = make_uint2(pack_f16(v.x, v.y), pack_f16(v.z, v.w));
            }
            *reinterpret_cast<uint2*>(q_smem + hr * HROW + c4 * 8) = u;
        }
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = h_base + g + 8 * h;
            const bool live = (head < n_head);
            const float* qsrc = q + (size_t(tok) * n_head + (live ? head : 0)) * D + d_base;
#pragma unroll
            for (int c = 0; c < D_HALF / 16; ++c) {
                if (live) {
                    const float2 v0 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 2 * t);
                    const float2 v1 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 8 + 2 * t);
                    qa[c][h] = pack_f16(v0.x, v0.y);
                    qa[c][h + 2] = pack_f16(v1.x, v1.y);
                } else {
                    qa[c][h] = 0u;
                    qa[c][h + 2] = 0u;
                }
            }
        }
    }

    // O accumulators: [D_HALF / 8][4] (128 floats for D_HALF = 256)
    float acc[D_HALF / 8][4];
#pragma unroll
    for (int n = 0; n < D_HALF / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.f, 0.f};

    __shared__ int tile_rows_s[2][BN];
    auto load_tile_smem = [&](int stage, int start, int rbuf) {
        uint8_t* dst_stage = kv_smem + stage * BN * HROW;
#pragma unroll
        for (int n = 0; n < ITEMS; ++n) {
            const int idx = threadIdx.x + n * THREADS;
            if (TOTAL_CHUNKS % THREADS == 0 || idx < TOTAL_CHUNKS) {
                const int r = idx / CHUNKS_PER_ROW;
                const int c16 = idx % CHUNKS_PER_ROW;
                const bool ok = (start + r < hi);
                const uint16_t* src = cache + size_t(tile_rows_s[rbuf][r]) * D + c16 * 8;
                cp_async16(dst_stage + r * HROW + c16 * 16, src, ok);
            }
        }
    };

    const int tiles = (hi - lo + BN - 1) / BN;

    // Prologue: issue STAGES - 1 tiles in flight (the prologue __syncthreads() also publishes q_smem!)
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < tiles) {
            if (threadIdx.x < BN) {
                const int k = lo + s * BN + int(threadIdx.x);
                tile_rows_s[s & 1][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
            }
            __syncthreads();
            load_tile_smem(s, lo + s * BN, s & 1);
        }
        cp_commit();
    }

    const int kr_off = (lane & 7) * HROW + d_base * 2 + (lane >> 3) * 16;
    const int mtx = lane >> 3, r8 = lane & 7;
    const int vp_off = ((mtx & 1) * 8 + r8) * HROW + (d_base + (mtx >> 1) * 8) * 2;
    const uint8_t* qp_base = q_smem + (hg * 16 + (lane & 15)) * HROW + d_base * 2 + (lane >> 4) * 16;
    float4* s_pair = s_buf + hg * (BN / 8) * 32;
    const int bar_id = hg + 1;

    for (int it = 0; it < tiles; ++it) {
        const int rbuf = (it + STAGES - 1) & 1;
        if (it + STAGES - 1 < tiles && threadIdx.x < BN) {
            const int k = lo + (it + STAGES - 1) * BN + int(threadIdx.x);
            tile_rows_s[rbuf][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
        }
        cp_wait<STAGES - 2>();
        __syncthreads();

        if (it + STAGES - 1 < tiles) {
            load_tile_smem((it + STAGES - 1) % STAGES, lo + (it + STAGES - 1) * BN, rbuf);
        }
        cp_commit();

        const uint8_t* tile_ptr = kv_smem + (it % STAGES) * BN * HROW;
        const int start = lo + it * BN;

        // 1. S_half = Q_half @ K_half^T (c outer, j inner -> zero accumulator stalls, 2 MMAs per ldmatrix!)
        float s[BN / 8][4];
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;

#pragma unroll
        for (int c = 0; c < D_HALF / 16; c += 2) {
            const uint8_t* kp = tile_ptr + kr_off + c * 32;
            if constexpr (Q_IN_SMEM) {
                uint32_t qa0[4], qa1[4];
                ldsm_x4(qa0, qp_base + c * 32);
                ldsm_x4(qa1, qp_base + (c + 1) * 32);
#pragma unroll
                for (int j = 0; j < BN / 8; ++j) {
                    uint32_t b[4];
                    ldsm_x4(b, kp + j * 8 * HROW);
                    mma_f16(s[j], qa0, b[0], b[1]);
                    mma_f16(s[j], qa1, b[2], b[3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < BN / 8; ++j) {
                    uint32_t b[4];
                    ldsm_x4(b, kp + j * 8 * HROW);
                    mma_f16(s[j], qa[c], b[0], b[1]);
                    mma_f16(s[j], qa[c + 1], b[2], b[3]);
                }
            }
        }

        // 2. Sum the two D-halves across warp pair (hg, dh=0) & (hg, dh=1) via 2-warp named barrier!
        if (dh == 1) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                s_pair[j * 32 + lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");
        if (dh == 0) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                const float4 o = s_pair[j * 32 + lane];
                s[j][0] += o.x;
                s[j][1] += o.y;
                s[j][2] += o.z;
                s[j][3] += o.w;
                s_pair[j * 32 + lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");
        if (dh == 1) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                const float4 o = s_pair[j * 32 + lane];
                s[j][0] = o.x;
                s[j][1] = o.y;
                s[j][2] = o.z;
                s[j][3] = o.w;
            }
        }

        // 3. Online base-2 softmax (2-step warp shuffle, __any_sync rescale skip)
        float mnew[2] = {mrow[0], mrow[1]};
        const bool is_tail = (start + BN > hi);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int k_idx = start + j * 8 + 2 * t + (e & 1);
                const float val = s[j][e] * scale_log2;
                s[j][e] = (!is_tail || k_idx < hi) ? val : -INFINITY;
                mnew[h] = fmaxf(mnew[h], s[j][e]);
            }
        }

        float alpha[2], rsum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 1));
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 2));
            const float base = (mnew[h] == -INFINITY) ? 0.f : mnew[h];
            alpha[h] = exp2f(mrow[h] - base);
            mrow[h] = mnew[h];
            mnew[h] = base;
        }
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                s[j][e] = exp2f(s[j][e] - mnew[h]);
                rsum[h] += s[j][e];
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
            lrow[h] = lrow[h] * alpha[h] + rsum[h];
        }

        if (it > 0 && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
            for (int n = 0; n < D_HALF / 8; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }

        // 4. O_half += P @ V_half (2 MMAs per ldmatrix.trans, ZERO movmatrix!)
#pragma unroll
        for (int kk = 0; kk < BN / 16; ++kk) {
            uint32_t pa[4];
            pa[0] = pack_f16(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_f16(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            const uint8_t* vp = tile_ptr + kk * 16 * HROW + vp_off;
#pragma unroll
            for (int n2 = 0; n2 < D_HALF / 16; ++n2) {
                uint32_t b[4];
                ldsm_x4_trans(b, vp + n2 * 32);
                mma_f16(acc[2 * n2], pa, b[0], b[1]);
                mma_f16(acc[2 * n2 + 1], pa, b[2], b[3]);
            }
        }
    }

    cp_wait<0>();

    // Epilogue: 100% coalesced float2 stores!
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = h_base + g + 8 * h;
        if (head >= n_head) continue;
        const float inv = (lrow[h] > 0.f) ? (1.f / lrow[h]) : 0.f;
        float* dst;
        if constexpr (SINGLE_SPLIT) {
            dst = out + (size_t(tok) * n_head + head) * D + d_base;
        } else {
            const size_t idx = (size_t(tok) * n_head + head) * splits + split;
            dst = partial_o + idx * D + d_base;
            if (dh == 0 && t == 0) {
                partial_lse[idx] = (lrow[h] > 0.f) ? (mrow[h] + log2f(lrow[h])) : -INFINITY;
            }
        }
#pragma unroll
        for (int n = 0; n < D_HALF / 8; ++n) {
            *reinterpret_cast<float2*>(dst + n * 8 + 2 * t) =
                make_float2(acc[n][2 * h] * inv, acc[n][2 * h + 1] * inv);
        }
    }
    dsa_pdl_trigger();
}

// =================================================================================================
// 4A-3. High-Precision Q8_B8 Split-Planar MLA Store & FlashMLA Kernels (D = 512 + Generic Fallback)
// =================================================================================================
// Layout per row:
//   cache_q8   : int8_t[D]       (512 B/row for D=512, 32 x 16B cp.async chunks)
//   cache_scale: uint16_t[D / 8] (128 B/row for D=512,  8 x 16B cp.async chunks; 1 FP16 scale per 8 elems)
// Total: 640 B/row = 62.5% of FP16 (saves 4.50 GiB VRAM at 1M context across 12 DSA layers, 48.03 dB SNR).

template <bool GRAPH_AT>
__global__ void store_q8_lat_kernel(const float* __restrict__ src, int8_t* __restrict__ dst_q8,
                                    uint16_t* __restrict__ dst_scale, int rank, long long pos_host,
                                    const long long* __restrict__ at_dev) {
    dsa_pdl_wait();
    const int tok = int(blockIdx.x);
    const long long pos = GRAPH_AT ? *at_dev : pos_host;
    const long long dst_row = pos + tok;
    const int n_blocks = rank >> 3;

    const float* srow = src + size_t(tok) * rank;
    int8_t* qrow = dst_q8 + size_t(dst_row) * rank;
    uint16_t* scrow = dst_scale + size_t(dst_row) * n_blocks;

    for (int b = int(threadIdx.x); b < n_blocks; b += int(blockDim.x)) {
        const float4 v0 = *reinterpret_cast<const float4*>(srow + (b << 3));
        const float4 v1 = *reinterpret_cast<const float4*>(srow + (b << 3) + 4);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const __half d_h = __float2half_rn(amax / 127.0f);
        const float d = __half2float(d_h);
        const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;

        auto pack1 = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * inv_d);
            q = max(-127, min(127, q));
            return uint32_t(static_cast<uint8_t>(static_cast<int8_t>(q)));
        };
        uint2 packed;
        packed.x = pack1(v0.x) | (pack1(v0.y) << 8) | (pack1(v0.z) << 16) | (pack1(v0.w) << 24);
        packed.y = pack1(v1.x) | (pack1(v1.y) << 8) | (pack1(v1.z) << 16) | (pack1(v1.w) << 24);
        *reinterpret_cast<uint2*>(qrow + (b << 3)) = packed;
        scrow[b] = *reinterpret_cast<const uint16_t*>(&d_h);
    }
    dsa_pdl_trigger();
}

// Exact bit-level int8[4] -> half2[2] * scale_h2 (100% IEEE-754 exact for all int8 in [-128,127] and all finite FP16 scales)
__device__ __forceinline__ void dequant_i8x4_to_h2x2(uint32_t w, __half2 scale_h2, uint32_t& out0, uint32_t& out1) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(u, 0x64646464u, 0x5140u);
    const uint32_t p1 = __byte_perm(u, 0x64646464u, 0x5342u);
    const uint32_t bias_bits = 0x64806480u;  // half2(1152.0h, 1152.0h)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    const __half2 q0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    const __half2 q1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
    const __half2 r0 = __hmul2(q0, scale_h2);
    const __half2 r1 = __hmul2(q1, scale_h2);
    out0 = *reinterpret_cast<const uint32_t*>(&r0);
    out1 = *reinterpret_cast<const uint32_t*>(&r1);
}

__device__ __forceinline__ void dequant_i8x8_to_h2x4(uint32_t w0, uint32_t w1, __half2 scale_h2, uint4& out) {
    dequant_i8x4_to_h2x2(w0, scale_h2, out.x, out.y);
    dequant_i8x4_to_h2x2(w1, scale_h2, out.z, out.w);
}

template <int D, int WARPS, int BN, int STAGES, bool Q_IN_SMEM = false>
constexpr int flashmla_2x_q8_smem() {
    constexpr int HROW = 2 * D + 16;
    constexpr int Q8_ROW = D + (D / kDsaQ8Block) * 2;
    return BN * HROW + STAGES * BN * Q8_ROW + (WARPS / 2) * (BN / 8) * 32 * int(sizeof(float4)) +
           (Q_IN_SMEM ? (WARPS / 2) * 16 * HROW : 0);
}

template <int D, int WARPS, int BN, int STAGES, bool GRAPH_AT, bool SINGLE_SPLIT, bool Q_IN_SMEM = false>
__global__ void __launch_bounds__(WARPS * 32, 1) dsa_flashmla_2x_q8_kernel(
    const float* q, const int8_t* cache_q8, const uint16_t* cache_scale, const int32_t* sel, int sel_stride,
    int top_rows, int kpool, long long pos_host, const long long* at_dev, int dense_rows_host,
    int n_head, int splits, float scale_log2, float* partial_o, float* partial_lse, float* out) {
    static_assert(D % 64 == 0, "D must be a multiple of 64 for 16B-aligned Q8_B8 scales");
    static_assert(WARPS % 2 == 0, "WARPS must be even (pairs of D-halves)");
    static_assert(BN % 16 == 0, "BN must be a multiple of 16");
    static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");

    constexpr int D_HALF = D / 2;
    constexpr int HEAD_GROUPS = WARPS / 2;
    constexpr int HEADS_PER_CTA = HEAD_GROUPS * 16;
    constexpr int THREADS = WARPS * 32;
    constexpr int HROW = 2 * D + 16;
    constexpr int Q8_SCALES_PER_ROW = D / kDsaQ8Block;
    constexpr int Q8_SCALE_BYTES = Q8_SCALES_PER_ROW * 2;
    constexpr int Q8_ROW = D + Q8_SCALE_BYTES;

    constexpr int CODE_CHUNKS = D / 16;
    constexpr int SCALE_CHUNKS = Q8_SCALE_BYTES / 16;
    constexpr int TOTAL_CODE_CHUNKS = BN * CODE_CHUNKS;
    constexpr int TOTAL_SCALE_CHUNKS = BN * SCALE_CHUNKS;
    constexpr int CODE_ITEMS = (TOTAL_CODE_CHUNKS + THREADS - 1) / THREADS;
    constexpr int SCALE_ITEMS = (TOTAL_SCALE_CHUNKS + THREADS - 1) / THREADS;

    constexpr int PAIRS_PER_ROW = D / 16;  // 1 pair = two 8-element blocks = 16 int8s + 2 FP16 scales
    constexpr int TOTAL_PAIRS = BN * PAIRS_PER_ROW;
    constexpr int DQ_ITEMS = (TOTAL_PAIRS + THREADS - 1) / THREADS;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* kv_smem = smem;
    uint8_t* q8_smem = kv_smem + BN * HROW;
    float4* s_buf = reinterpret_cast<float4*>(q8_smem + STAGES * BN * Q8_ROW);
    uint8_t* q_smem = reinterpret_cast<uint8_t*>(s_buf + HEAD_GROUPS * (BN / 8) * 32);

    dsa_pdl_wait();

    const int tok = int(blockIdx.x);
    const int split = SINGLE_SPLIT ? 0 : int(blockIdx.y);
    const int head_base_cta = int(blockIdx.z) * HEADS_PER_CTA;

    const long long pos = GRAPH_AT ? *at_dev : pos_host;
    const long long n_tok = pos + tok + 1;
    const bool is_sparse = GRAPH_AT ? (n_tok > (long long) top_rows + kpool - 1) : (tok >= dense_rows_host);
    const int n_sel = is_sparse ? (top_rows + int(n_tok % kpool)) : int(n_tok);
    const int32_t* sel_row =
        is_sparse ? (sel + size_t(GRAPH_AT ? tok : (tok - dense_rows_host)) * sel_stride) : nullptr;

    int lo = 0, hi = n_sel;
    if constexpr (!SINGLE_SPLIT) {
        const int total_tiles = (n_sel + BN - 1) / BN;
        const int base_t = total_tiles / splits;
        const int rem_t = total_tiles % splits;
        const int t0 = split * base_t + min(split, rem_t);
        const int t1 = t0 + base_t + (split < rem_t ? 1 : 0);
        lo = t0 * BN;
        hi = min(t1 * BN, n_sel);
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int hg = warp >> 1;
    const int dh = warp & 1;
    const int h_base = head_base_cta + hg * 16;
    const int d_base = dh * D_HALF;

    if (lo >= hi) {
        if constexpr (!SINGLE_SPLIT) {
            if (dh == 0 && t == 0) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int head = h_base + g + 8 * h;
                    if (head < n_head) {
                        partial_lse[(size_t(tok) * n_head + head) * splits + split] = -INFINITY;
                    }
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int head = h_base + g + 8 * h;
                if (head < n_head) {
                    float* dst = out + (size_t(tok) * n_head + head) * D + d_base;
#pragma unroll
                    for (int n = 0; n < D_HALF / 8; ++n) {
                        *reinterpret_cast<float2*>(dst + n * 8 + 2 * t) = make_float2(0.f, 0.f);
                    }
                }
            }
        }
        dsa_pdl_trigger();
        return;
    }

    uint32_t qa[Q_IN_SMEM ? 1 : (D_HALF / 16)][4];
    if constexpr (Q_IN_SMEM) {
        constexpr int D4 = D / 4;
        const float4* q4_base = reinterpret_cast<const float4*>(q + size_t(tok) * n_head * D);
        for (int idx = threadIdx.x; idx < HEADS_PER_CTA * D4; idx += THREADS) {
            const int hr = idx / D4;
            const int c4 = idx % D4;
            const int head = head_base_cta + hr;
            uint2 u = make_uint2(0u, 0u);
            if (head < n_head) {
                const float4 v = q4_base[size_t(head) * D4 + c4];
                u = make_uint2(pack_f16(v.x, v.y), pack_f16(v.z, v.w));
            }
            *reinterpret_cast<uint2*>(q_smem + hr * HROW + c4 * 8) = u;
        }
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int head = h_base + g + 8 * h;
            const bool live = (head < n_head);
            const float* qsrc = q + (size_t(tok) * n_head + (live ? head : 0)) * D + d_base;
#pragma unroll
            for (int c = 0; c < D_HALF / 16; ++c) {
                if (live) {
                    const float2 v0 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 2 * t);
                    const float2 v1 = *reinterpret_cast<const float2*>(qsrc + c * 16 + 8 + 2 * t);
                    qa[c][h] = pack_f16(v0.x, v0.y);
                    qa[c][h + 2] = pack_f16(v1.x, v1.y);
                } else {
                    qa[c][h] = 0u;
                    qa[c][h + 2] = 0u;
                }
            }
        }
    }

    float acc[D_HALF / 8][4];
#pragma unroll
    for (int n = 0; n < D_HALF / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lrow[2] = {0.f, 0.f};

    __shared__ int tile_rows_s[2][BN];
    auto load_tile_q8_smem = [&](int stage, int start, int rbuf) {
        uint8_t* dst_stage = q8_smem + stage * BN * Q8_ROW;
#pragma unroll
        for (int n = 0; n < CODE_ITEMS; ++n) {
            const int idx = threadIdx.x + n * THREADS;
            if (TOTAL_CODE_CHUNKS % THREADS == 0 || idx < TOTAL_CODE_CHUNKS) {
                const int r = idx / CODE_CHUNKS;
                const int c16 = idx % CODE_CHUNKS;
                const bool ok = (start + r < hi);
                const int8_t* src = cache_q8 + size_t(tile_rows_s[rbuf][r]) * D + c16 * 16;
                cp_async16(dst_stage + r * Q8_ROW + c16 * 16, src, ok);
            }
        }
#pragma unroll
        for (int n = 0; n < SCALE_ITEMS; ++n) {
            const int idx = threadIdx.x + n * THREADS;
            if (TOTAL_SCALE_CHUNKS % THREADS == 0 || idx < TOTAL_SCALE_CHUNKS) {
                const int r = idx / SCALE_CHUNKS;
                const int c16 = idx % SCALE_CHUNKS;
                const bool ok = (start + r < hi);
                const uint16_t* src = cache_scale + size_t(tile_rows_s[rbuf][r]) * Q8_SCALES_PER_ROW + c16 * 8;
                cp_async16(dst_stage + r * Q8_ROW + D + c16 * 16, src, ok);
            }
        }
    };

    auto dequant_tile_to_kv = [&](int stage) {
        const uint8_t* src_stage = q8_smem + stage * BN * Q8_ROW;
#pragma unroll
        for (int n = 0; n < DQ_ITEMS; ++n) {
            const int idx = threadIdx.x + n * THREADS;
            if (TOTAL_PAIRS % THREADS == 0 || idx < TOTAL_PAIRS) {
                const int r = idx / PAIRS_PER_ROW;
                const int p = idx % PAIRS_PER_ROW;
                const uint8_t* srow = src_stage + r * Q8_ROW;
                const uint4 codes = *reinterpret_cast<const uint4*>(srow + p * 16);
                const uint32_t scales = *reinterpret_cast<const uint32_t*>(srow + D + p * 4);
                const uint32_t s0_bits = __byte_perm(scales, scales, 0x1010u);
                const uint32_t s1_bits = __byte_perm(scales, scales, 0x3232u);
                const __half2 s0 = *reinterpret_cast<const __half2*>(&s0_bits);
                const __half2 s1 = *reinterpret_cast<const __half2*>(&s1_bits);

                uint4 out0, out1;
                dequant_i8x8_to_h2x4(codes.x, codes.y, s0, out0);
                dequant_i8x8_to_h2x4(codes.z, codes.w, s1, out1);

                uint8_t* drow = kv_smem + r * HROW + p * 32;
                *reinterpret_cast<uint4*>(drow) = out0;
                *reinterpret_cast<uint4*>(drow + 16) = out1;
            }
        }
    };

    const int tiles = (hi - lo + BN - 1) / BN;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < tiles) {
            if (threadIdx.x < BN) {
                const int k = lo + s * BN + int(threadIdx.x);
                tile_rows_s[s & 1][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
            }
            __syncthreads();
            load_tile_q8_smem(s, lo + s * BN, s & 1);
        }
        cp_commit();
    }

    const int kr_off = (lane & 7) * HROW + d_base * 2 + (lane >> 3) * 16;
    const int mtx = lane >> 3, r8 = lane & 7;
    const int vp_off = ((mtx & 1) * 8 + r8) * HROW + (d_base + (mtx >> 1) * 8) * 2;
    const uint8_t* qp_base = q_smem + (hg * 16 + (lane & 15)) * HROW + d_base * 2 + (lane >> 4) * 16;
    float4* s_pair = s_buf + hg * (BN / 8) * 32;
    const int bar_id = hg + 1;

    for (int it = 0; it < tiles; ++it) {
        const int rbuf = (it + STAGES - 1) & 1;
        if (it + STAGES - 1 < tiles && threadIdx.x < BN) {
            const int k = lo + (it + STAGES - 1) * BN + int(threadIdx.x);
            tile_rows_s[rbuf][threadIdx.x] = (k < hi) ? (sel_row ? sel_row[k] : k) : 0;
        }
        cp_wait<STAGES - 2>();
        __syncthreads();

        // Issue next tile's compact Q8 cp.async into a distinct stage while we dequantize the current tile
        if (it + STAGES - 1 < tiles) {
            load_tile_q8_smem((it + STAGES - 1) % STAGES, lo + (it + STAGES - 1) * BN, rbuf);
        }
        cp_commit();

        dequant_tile_to_kv(it % STAGES);
        __syncthreads();

        const uint8_t* tile_ptr = kv_smem;
        const int start = lo + it * BN;

        // 1. S_half = Q_half @ K_half^T
        float s[BN / 8][4];
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;

#pragma unroll
        for (int c = 0; c < D_HALF / 16; c += 2) {
            const uint8_t* kp = tile_ptr + kr_off + c * 32;
            if constexpr (Q_IN_SMEM) {
                uint32_t qa0[4], qa1[4];
                ldsm_x4(qa0, qp_base + c * 32);
                ldsm_x4(qa1, qp_base + (c + 1) * 32);
#pragma unroll
                for (int j = 0; j < BN / 8; ++j) {
                    uint32_t b[4];
                    ldsm_x4(b, kp + j * 8 * HROW);
                    mma_f16(s[j], qa0, b[0], b[1]);
                    mma_f16(s[j], qa1, b[2], b[3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < BN / 8; ++j) {
                    uint32_t b[4];
                    ldsm_x4(b, kp + j * 8 * HROW);
                    mma_f16(s[j], qa[c], b[0], b[1]);
                    mma_f16(s[j], qa[c + 1], b[2], b[3]);
                }
            }
        }

        // 2. Sum the two D-halves across warp pair (hg, dh=0) & (hg, dh=1)
        if (dh == 1) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                s_pair[j * 32 + lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");
        if (dh == 0) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                const float4 o = s_pair[j * 32 + lane];
                s[j][0] += o.x;
                s[j][1] += o.y;
                s[j][2] += o.z;
                s[j][3] += o.w;
                s_pair[j * 32 + lane] = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
            }
        }
        asm volatile("bar.sync %0, 64;" ::"r"(bar_id) : "memory");
        if (dh == 1) {
#pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                const float4 o = s_pair[j * 32 + lane];
                s[j][0] = o.x;
                s[j][1] = o.y;
                s[j][2] = o.z;
                s[j][3] = o.w;
            }
        }

        // 3. Online base-2 softmax
        float mnew[2] = {mrow[0], mrow[1]};
        const bool is_tail = (start + BN > hi);
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const int k_idx = start + j * 8 + 2 * t + (e & 1);
                const float val = s[j][e] * scale_log2;
                s[j][e] = (!is_tail || k_idx < hi) ? val : -INFINITY;
                mnew[h] = fmaxf(mnew[h], s[j][e]);
            }
        }

        float alpha[2], rsum[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 1));
            mnew[h] = fmaxf(mnew[h], __shfl_xor_sync(0xffffffffu, mnew[h], 2));
            const float base = (mnew[h] == -INFINITY) ? 0.f : mnew[h];
            alpha[h] = exp2f(mrow[h] - base);
            mrow[h] = mnew[h];
            mnew[h] = base;
        }
#pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                s[j][e] = exp2f(s[j][e] - mnew[h]);
                rsum[h] += s[j][e];
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 1);
            rsum[h] += __shfl_xor_sync(0xffffffffu, rsum[h], 2);
            lrow[h] = lrow[h] * alpha[h] + rsum[h];
        }

        if (it > 0 && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
            for (int n = 0; n < D_HALF / 8; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }
        }

        // 4. O_half += P @ V_half
#pragma unroll
        for (int kk = 0; kk < BN / 16; ++kk) {
            uint32_t pa[4];
            pa[0] = pack_f16(s[2 * kk][0], s[2 * kk][1]);
            pa[1] = pack_f16(s[2 * kk][2], s[2 * kk][3]);
            pa[2] = pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            pa[3] = pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            const uint8_t* vp = tile_ptr + kk * 16 * HROW + vp_off;
#pragma unroll
            for (int n2 = 0; n2 < D_HALF / 16; ++n2) {
                uint32_t b[4];
                ldsm_x4_trans(b, vp + n2 * 32);
                mma_f16(acc[2 * n2], pa, b[0], b[1]);
                mma_f16(acc[2 * n2 + 1], pa, b[2], b[3]);
            }
        }
    }

    cp_wait<0>();

    // Epilogue: 100% coalesced float2 stores
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int head = h_base + g + 8 * h;
        if (head >= n_head) continue;
        const float inv = (lrow[h] > 0.f) ? (1.f / lrow[h]) : 0.f;
        float* dst;
        if constexpr (SINGLE_SPLIT) {
            dst = out + (size_t(tok) * n_head + head) * D + d_base;
        } else {
            const size_t idx = (size_t(tok) * n_head + head) * splits + split;
            dst = partial_o + idx * D + d_base;
            if (dh == 0 && t == 0) {
                partial_lse[idx] = (lrow[h] > 0.f) ? (mrow[h] + log2f(lrow[h])) : -INFINITY;
            }
        }
#pragma unroll
        for (int n = 0; n < D_HALF / 8; ++n) {
            *reinterpret_cast<float2*>(dst + n * 8 + 2 * t) =
                make_float2(acc[n][2 * h] * inv, acc[n][2 * h + 1] * inv);
        }
    }
    dsa_pdl_trigger();
}

// Generic Q8_B8 fallback FlashMLA kernel for arbitrary kv_rank % 8 == 0
__global__ void dsa_flashmla_generic_q8_kernel(
    const float* q, const int8_t* cache_q8, const uint16_t* cache_scale, const int32_t* sel, int sel_stride,
    int top_rows, int kpool, long long pos_host, const long long* at_dev, int dense_rows_host,
    int rank, int n_head, float scale, float* out, bool graph_at) {
    __shared__ float red[8];
    const int tok = int(blockIdx.y);
    const int head = int(blockIdx.x);
    const long long pos = graph_at ? *at_dev : pos_host;
    const long long n_tok = pos + tok + 1;
    const bool is_sparse = graph_at ? (n_tok > (long long) top_rows + kpool - 1) : (tok >= dense_rows_host);
    const int n_sel = is_sparse ? (top_rows + int(n_tok % kpool)) : int(n_tok);
    const int32_t* sel_row =
        is_sparse ? (sel + size_t(graph_at ? tok : (tok - dense_rows_host)) * sel_stride) : nullptr;
    const float* qrow = q + (size_t(tok) * n_head + head) * rank;
    float* orow = out + (size_t(tok) * n_head + head) * rank;
    const int n_blocks = rank >> 3;

    float m_run = -INFINITY, l_run = 0.f;
    for (int d = threadIdx.x; d < rank; d += blockDim.x) orow[d] = 0.f;
    __syncthreads();

    for (int j = 0; j < n_sel; ++j) {
        const int row_id = sel_row ? sel_row[j] : j;
        const int8_t* qv = cache_q8 + size_t(row_id) * rank;
        const __half* sv = reinterpret_cast<const __half*>(cache_scale) + size_t(row_id) * n_blocks;
        float dot = 0.f;
        for (int d = threadIdx.x; d < rank; d += blockDim.x) {
            const float kv = float(qv[d]) * __half2float(sv[d >> 3]);
            dot = fmaf(qrow[d], kv, dot);
        }
        dot = warp_sum(dot);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = dot;
        __syncthreads();
        float s = 0.f;
        for (int w = 0; w < int(blockDim.x) / 32; ++w) s += red[w];
        __syncthreads();
        s *= scale;
        const float m_new = fmaxf(m_run, s);
        const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
        const float p = expf(s - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
        for (int d = threadIdx.x; d < rank; d += blockDim.x) {
            const float kv = float(qv[d]) * __half2float(sv[d >> 3]);
            orow[d] = fmaf(p, kv, orow[d] * alpha);
        }
    }
    const float inv = (l_run > 0.f) ? (1.f / l_run) : 0.f;
    for (int d = threadIdx.x; d < rank; d += blockDim.x) orow[d] *= inv;
}

// Generic fallback FlashMLA kernel for arbitrary kv_rank not in {256, 512, 576}
__global__ void dsa_flashmla_generic_kernel(
    const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
    int top_rows, int kpool, long long pos_host, const long long* at_dev, int dense_rows_host,
    int rank, int n_head, float scale, float* out, bool graph_at) {
    __shared__ float red[8];
    const int tok = int(blockIdx.y);
    const int head = int(blockIdx.x);
    const long long pos = graph_at ? *at_dev : pos_host;
    const long long n_tok = pos + tok + 1;
    const bool is_sparse = graph_at ? (n_tok > (long long) top_rows + kpool - 1) : (tok >= dense_rows_host);
    const int n_sel = is_sparse ? (top_rows + int(n_tok % kpool)) : int(n_tok);
    const int32_t* sel_row =
        is_sparse ? (sel + size_t(graph_at ? tok : (tok - dense_rows_host)) * sel_stride) : nullptr;
    const float* qrow = q + (size_t(tok) * n_head + head) * rank;
    float* orow = out + (size_t(tok) * n_head + head) * rank;

    float m_run = -INFINITY, l_run = 0.f;
    for (int d = threadIdx.x; d < rank; d += blockDim.x) orow[d] = 0.f;
    __syncthreads();

    for (int j = 0; j < n_sel; ++j) {
        const int row_id = sel_row ? sel_row[j] : j;
        const half* kv = reinterpret_cast<const half*>(cache) + size_t(row_id) * rank;
        float dot = 0.f;
        for (int d = threadIdx.x; d < rank; d += blockDim.x) dot = fmaf(qrow[d], __half2float(kv[d]), dot);
        dot = warp_sum(dot);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = dot;
        __syncthreads();
        float s = 0.f;
        for (int w = 0; w < int(blockDim.x) / 32; ++w) s += red[w];
        __syncthreads();
        s *= scale;
        const float m_new = fmaxf(m_run, s);
        const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
        const float p = expf(s - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
        for (int d = threadIdx.x; d < rank; d += blockDim.x) {
            orow[d] = fmaf(p, __half2float(kv[d]), orow[d] * alpha);
        }
    }
    const float inv = (l_run > 0.f) ? (1.f / l_run) : 0.f;
    for (int d = threadIdx.x; d < rank; d += blockDim.x) orow[d] *= inv;
}

// Fast vectorized Split-K reduction kernel (grid: (n_head, rows), block: 128 threads = float4/thread for D=512).
// Compacts active splits so short-context replay inside a captured CUDA Graph skips empty splits completely!
constexpr int kMaxSplits = 128;

__global__ void __launch_bounds__(128) dsa_split_merge_kernel(
    const float* partial_o, const float* partial_lse, float* out, int splits, int n_head, int rank) {
    __shared__ float norm_w[kMaxSplits];
    __shared__ int active_idx[kMaxSplits];
    __shared__ float red[4];
    __shared__ int n_active_s;

    dsa_pdl_wait();

    const int head = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    const int t = threadIdx.x;
    const size_t base = size_t(tok) * n_head + head;
    const float* lse_row = partial_lse + base * splits;

    const float lse_v = (t < splits) ? lse_row[t] : -INFINITY;
    float mx = warp_max(lse_v);
    if ((t & 31) == 0) red[t >> 5] = mx;
    __syncthreads();
    float top = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));

    const float w_raw = (t < splits && lse_v > -INFINITY) ? exp2f(lse_v - top) : 0.f;
    float sum = warp_sum(w_raw);
    if ((t & 31) == 0) red[t >> 5] = sum;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float inv_total = (total > 0.f) ? (1.f / total) : 0.f;

    if (t < splits) norm_w[t] = w_raw * inv_total;
    if (t == 0) n_active_s = 0;
    __syncthreads();

    // Compact active splits in thread 0 (splits <= 128 -> <100 cycles, avoids branchy inner loop)
    if (t == 0) {
        int cnt = 0;
        for (int s = 0; s < splits; ++s) {
            if (norm_w[s] > 0.f) active_idx[cnt++] = s;
        }
        n_active_s = cnt;
    }
    __syncthreads();

    const int n_act = n_active_s;
    const int rank4 = rank / 4;
    if ((rank & 3) == 0) {
        const int z_cnt = int(gridDim.z);
        const int per_z = (rank4 + z_cnt - 1) / z_cnt;
        const int z0 = int(blockIdx.z) * per_z;
        const int z1 = min(z0 + per_z, rank4);
        const float4* po4 = reinterpret_cast<const float4*>(partial_o + base * splits * rank);
        float4* out4 = reinterpret_cast<float4*>(out + base * rank);
        for (int d4 = z0 + t; d4 < z1; d4 += 128) {
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            int k = 0;
            for (; k + 4 <= n_act; k += 4) {
                const int s0 = active_idx[k], s1 = active_idx[k + 1];
                const int s2 = active_idx[k + 2], s3 = active_idx[k + 3];
                const float w0 = norm_w[s0], w1 = norm_w[s1], w2 = norm_w[s2], w3 = norm_w[s3];
                const float4 v0 = po4[size_t(s0) * rank4 + d4];
                const float4 v1 = po4[size_t(s1) * rank4 + d4];
                const float4 v2 = po4[size_t(s2) * rank4 + d4];
                const float4 v3 = po4[size_t(s3) * rank4 + d4];
                acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, fmaf(w2, v2.x, fmaf(w3, v3.x, acc.x))));
                acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, fmaf(w2, v2.y, fmaf(w3, v3.y, acc.y))));
                acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, fmaf(w2, v2.z, fmaf(w3, v3.z, acc.z))));
                acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, fmaf(w2, v2.w, fmaf(w3, v3.w, acc.w))));
            }
            for (; k < n_act; ++k) {
                const int s = active_idx[k];
                const float ws = norm_w[s];
                const float4 v = po4[size_t(s) * rank4 + d4];
                acc.x = fmaf(ws, v.x, acc.x);
                acc.y = fmaf(ws, v.y, acc.y);
                acc.z = fmaf(ws, v.z, acc.z);
                acc.w = fmaf(ws, v.w, acc.w);
            }
            out4[d4] = acc;
        }
    } else {
        const float* po = partial_o + base * splits * rank;
        float* dst = out + base * rank;
        if (blockIdx.z == 0) {
            for (int d = t; d < rank; d += 128) {
                float acc = 0.f;
                for (int k = 0; k < n_act; ++k) {
                    const int s = active_idx[k];
                    acc = fmaf(norm_w[s], po[size_t(s) * rank + d], acc);
                }
                dst[d] = acc;
            }
        }
    }
    dsa_pdl_trigger();
}

// =================================================================================================
// 4B. FP16-TC Batched cuBLAS Prefill Helpers (dsa_keys_f16_kernel + dsa_softmax_f16_kernel)
// =================================================================================================

__host__ __device__ inline int dsa_keys_count(int tok, long long pos, int dense_rows, int top_rows, int kpool) {
    const long long n = pos + tok + 1;
    return tok >= dense_rows ? top_rows + int(n % kpool) : int(n);
}

// Vectorized uint4 (16B = 8 halfs) copy directly from FP16 cache -> FP16 keys_f16 (2x less bandwidth than FP32!)
constexpr int kKeyF16Block = 16;

__global__ void dsa_keys_f16_kernel(const uint16_t* __restrict__ cache, const int32_t* __restrict__ sel_all,
                                    int sel_stride, int top_rows, int kpool, long long pos, int first,
                                    int dense_rows, uint16_t* __restrict__ keys_f16, int rank, int n_keys) {
    const int tok = first + int(blockIdx.y);
    const int n_sel = dsa_keys_count(tok, pos, dense_rows, top_rows, kpool);
    const int32_t* sel = tok >= dense_rows ? sel_all + size_t(tok - dense_rows) * sel_stride : nullptr;
    const int j0 = int(blockIdx.x) * kKeyF16Block;

    if ((rank & 7) == 0) {
        const int r8 = rank >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(cache);
        uint4* dst8 = reinterpret_cast<uint4*>(keys_f16) + size_t(blockIdx.y) * n_keys * r8;
        const int total = kKeyF16Block * r8;
        for (int i = threadIdx.x; i < total; i += blockDim.x) {
            const int j = j0 + i / r8;
            const int c = i % r8;
            if (j >= n_keys) return;
            dst8[size_t(j) * r8 + c] =
                (j < n_sel) ? src8[size_t(sel ? sel[j] : j) * r8 + c] : make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        uint16_t* dst = keys_f16 + size_t(blockIdx.y) * n_keys * rank;
        for (int i = threadIdx.x; i < kKeyF16Block * rank; i += blockDim.x) {
            const int j = j0 + i / rank;
            const int c = i % rank;
            if (j >= n_keys) return;
            dst[size_t(j) * rank + c] = (j < n_sel) ? cache[size_t(sel ? sel[j] : j) * rank + c] : 0u;
        }
    }
}

// Single-pass register-buffered FP32 score -> FP16 probability softmax (zero redundant HBM passes!)
__global__ void __launch_bounds__(256) dsa_softmax_f16_kernel(
    const float* __restrict__ score_f32, uint16_t* __restrict__ prob_f16, int n_keys, int top_rows,
    int kpool, long long pos, int first, int dense_rows) {
    __shared__ float red[8];
    const int tok = first + int(blockIdx.y);
    const int n_sel = dsa_keys_count(tok, pos, dense_rows, top_rows, kpool);
    const size_t row_off = (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * n_keys;
    const float* srow = score_f32 + row_off;
    half* prow = reinterpret_cast<half*>(prob_f16) + row_off;

    if (n_keys <= 2048 + 256) {
        // Up to 9 floats per thread in registers -> single read pass over score_f32!
        float vals[9];
        float mx = -INFINITY;
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int j = threadIdx.x + u * 256;
            const float v = (j < n_sel) ? srow[j] : -INFINITY;
            vals[u] = v;
            mx = fmaxf(mx, v);
        }
        mx = warp_max(mx);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
        __syncthreads();
        float gmax = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, red[w]);

        float sum = 0.f;
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int j = threadIdx.x + u * 256;
            const float e = (j < n_sel) ? expf(vals[u] - gmax) : 0.f;
            vals[u] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
        __syncthreads();
        float gsum = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gsum += red[w];
        const float inv = (gsum > 0.f) ? (1.f / gsum) : 0.f;
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int j = threadIdx.x + u * 256;
            if (j < n_keys) prow[j] = (j < n_sel) ? __float2half_rn(vals[u] * inv) : __float2half(0.f);
        }
    } else {
        float mx = -INFINITY;
        for (int j = threadIdx.x; j < n_sel; j += 256) mx = fmaxf(mx, srow[j]);
        mx = warp_max(mx);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
        __syncthreads();
        float gmax = -INFINITY;
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, red[w]);

        float sum = 0.f;
        for (int j = threadIdx.x; j < n_sel; j += 256) sum += expf(srow[j] - gmax);
        sum = warp_sum(sum);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
        __syncthreads();
        float gsum = 0.f;
        for (int w = 0; w < 8; ++w) gsum += red[w];
        const float inv = (gsum > 0.f) ? (1.f / gsum) : 0.f;
        for (int j = threadIdx.x; j < n_keys; j += 256) {
            prow[j] = (j < n_sel) ? __float2half_rn(expf(srow[j] - gmax) * inv) : __float2half(0.f);
        }
    }
}

// ---- Dynamic shared memory setup (one-time per process, safe ahead of graph capture) ----

template <typename KernelT>
inline void set_max_smem(KernelT kernel, int smem_bytes) {
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
}

template <int D, int WARPS, int BN, int STAGES, bool Q_IN_SMEM = false>
constexpr int flashmla_2x_smem() {
    return STAGES * BN * (2 * D + 16) + (WARPS / 2) * (BN / 8) * 32 * int(sizeof(float4)) +
           (Q_IN_SMEM ? (WARPS / 2) * 16 * (2 * D + 16) : 0);
}

void ensure_smem_attrs() {
    static const bool done = [] {
        set_max_smem(idx_score_prefill_tc_kernel<false, false>, kIdxPrefSmem);
        set_max_smem(idx_score_prefill_tc_kernel<true, false>, kIdxPrefSmem);
        set_max_smem(idx_score_prefill_tc_kernel<false, true>, kIdxPrefSmem);
        set_max_smem(idx_score_prefill_fp8_tc_kernel, kIdxFp8Smem);
        set_max_smem(idx_select_at_kernel<true, true>, int(idx_select_smem_bytes(512)));
        set_max_smem(idx_select_at_kernel<true, false>, int(idx_select_smem_bytes(512)));
        set_max_smem(idx_select_at_kernel<false, true>, int(idx_select_smem_bytes(2048)));
        set_max_smem(idx_select_at_kernel<false, false>, int(idx_select_smem_bytes(2048)));
        set_max_smem(idx_select_split_stage1_kernel, int(idx_select_smem_bytes(512)));
        set_max_smem(idx_select_split_stage2_kernel, int(idx_select_smem_bytes(512)));

        // 2x-SMEM-Efficiency Untransposed FlashMLA (D = 512)
        set_max_smem(dsa_flashmla_2x_kernel<512, 8, 32, 3, true, false, false>, flashmla_2x_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 8, 32, 3, true, true, false>, flashmla_2x_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 8, 32, 3, false, false, false>, flashmla_2x_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 8, 32, 3, false, true, false>, flashmla_2x_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 8, 64, 2, false, true, true>, flashmla_2x_smem<512, 8, 64, 2, true>());

        set_max_smem(dsa_flashmla_2x_kernel<512, 4, 32, 3, true, false, false>, flashmla_2x_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 4, 32, 3, true, true, false>, flashmla_2x_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 4, 32, 3, false, false, false>, flashmla_2x_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 4, 32, 3, false, true, false>, flashmla_2x_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_kernel<512, 4, 64, 2, false, true, true>, flashmla_2x_smem<512, 4, 64, 2, true>());

        // High-Precision Q8_B8 2x-SMEM-Efficiency Untransposed FlashMLA (D = 512)
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 8, 32, 3, true, false, false>, flashmla_2x_q8_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 8, 32, 3, true, true, false>, flashmla_2x_q8_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 8, 32, 3, false, false, false>, flashmla_2x_q8_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 8, 32, 3, false, true, false>, flashmla_2x_q8_smem<512, 8, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 8, 48, 2, false, true, true>, flashmla_2x_q8_smem<512, 8, 48, 2, true>());

        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 4, 32, 3, true, false, false>, flashmla_2x_q8_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 4, 32, 3, true, true, false>, flashmla_2x_q8_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 4, 32, 3, false, false, false>, flashmla_2x_q8_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 4, 32, 3, false, true, false>, flashmla_2x_q8_smem<512, 4, 32, 3, false>());
        set_max_smem(dsa_flashmla_2x_q8_kernel<512, 4, 48, 2, false, true, true>, flashmla_2x_q8_smem<512, 4, 48, 2, true>());

        // Transposed FlashMLA (D = 576, 256)
        set_max_smem(dsa_flashmla_kernel<576, 8, 16, 3, true, false>, 3 * 16 * (2 * 576 + 16));
        set_max_smem(dsa_flashmla_kernel<576, 8, 16, 3, true, true>, 3 * 16 * (2 * 576 + 16));
        set_max_smem(dsa_flashmla_kernel<576, 8, 32, 3, false, true>, 3 * 32 * (2 * 576 + 16));
        set_max_smem(dsa_flashmla_kernel<576, 4, 16, 3, true, false>, 3 * 16 * (2 * 576 + 16));
        set_max_smem(dsa_flashmla_kernel<576, 4, 32, 3, false, true>, 3 * 32 * (2 * 576 + 16));

        set_max_smem(dsa_flashmla_kernel<256, 8, 32, 3, true, false>, 3 * 32 * (2 * 256 + 16));
        set_max_smem(dsa_flashmla_kernel<256, 8, 32, 3, false, true>, 3 * 32 * (2 * 256 + 16));
        set_max_smem(dsa_flashmla_kernel<256, 4, 32, 3, true, false>, 3 * 32 * (2 * 256 + 16));
        set_max_smem(dsa_flashmla_kernel<256, 4, 32, 3, false, true>, 3 * 32 * (2 * 256 + 16));
        cudaGetLastError();
        return true;
    }();
    (void) done;
}

template <int D, int WARPS, int BN, int STAGES, bool GRAPH_AT, bool Q_IN_SMEM = false>
void launch_flashmla_2x_typed(const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
                              int top_rows, int kpool, long long pos_host, const long long* at_dev,
                              int dense_rows_host, int rows, int n_head, int splits, float scale,
                              float* partial_o, float* partial_lse, float* out, cudaStream_t stream) {
    constexpr int HEADS_PER_CTA = (WARPS / 2) * 16;
    const int head_blocks = (n_head + HEADS_PER_CTA - 1) / HEADS_PER_CTA;
    const size_t smem = size_t(flashmla_2x_smem<D, WARPS, BN, STAGES, Q_IN_SMEM>());
    const float scale_log2 = scale * kLog2E;
    if (splits <= 1) {
        dsa_launch(dsa_flashmla_2x_kernel<D, WARPS, BN, STAGES, GRAPH_AT, true, Q_IN_SMEM>,
                   dim3(unsigned(rows), 1u, unsigned(head_blocks)), dim3(WARPS * 32), smem, stream,
                   q, cache, sel, sel_stride, top_rows, kpool, pos_host, at_dev, dense_rows_host,
                   n_head, 1, scale_log2, nullptr, nullptr, out);
    } else {
        dsa_launch(dsa_flashmla_2x_kernel<D, WARPS, BN, STAGES, GRAPH_AT, false, Q_IN_SMEM>,
                   dim3(unsigned(rows), unsigned(splits), unsigned(head_blocks)), dim3(WARPS * 32), smem,
                   stream, q, cache, sel, sel_stride, top_rows, kpool, pos_host, at_dev, dense_rows_host,
                   n_head, splits, scale_log2, partial_o, partial_lse, out);
        const unsigned z_merge = (rows * n_head <= 64 && (D & 3) == 0) ? 2u : 1u;
        dsa_launch(dsa_split_merge_kernel, dim3(unsigned(n_head), unsigned(rows), z_merge), dim3(128), 0,
                   stream, partial_o, partial_lse, out, splits, n_head, D);
    }
}

template <int D, int WARPS, int BN, int STAGES, bool GRAPH_AT, bool Q_IN_SMEM = false>
void launch_flashmla_2x_q8_typed(const float* q, const int8_t* cache_q8, const uint16_t* cache_scale,
                                 const int32_t* sel, int sel_stride, int top_rows, int kpool,
                                 long long pos_host, const long long* at_dev, int dense_rows_host,
                                 int rows, int n_head, int splits, float scale,
                                 float* partial_o, float* partial_lse, float* out, cudaStream_t stream) {
    constexpr int HEADS_PER_CTA = (WARPS / 2) * 16;
    const int head_blocks = (n_head + HEADS_PER_CTA - 1) / HEADS_PER_CTA;
    const size_t smem = size_t(flashmla_2x_q8_smem<D, WARPS, BN, STAGES, Q_IN_SMEM>());
    const float scale_log2 = scale * kLog2E;
    if (splits <= 1) {
        dsa_launch(dsa_flashmla_2x_q8_kernel<D, WARPS, BN, STAGES, GRAPH_AT, true, Q_IN_SMEM>,
                   dim3(unsigned(rows), 1u, unsigned(head_blocks)), dim3(WARPS * 32), smem, stream,
                   q, cache_q8, cache_scale, sel, sel_stride, top_rows, kpool, pos_host, at_dev,
                   dense_rows_host, n_head, 1, scale_log2, nullptr, nullptr, out);
    } else {
        dsa_launch(dsa_flashmla_2x_q8_kernel<D, WARPS, BN, STAGES, GRAPH_AT, false, Q_IN_SMEM>,
                   dim3(unsigned(rows), unsigned(splits), unsigned(head_blocks)), dim3(WARPS * 32), smem,
                   stream, q, cache_q8, cache_scale, sel, sel_stride, top_rows, kpool, pos_host, at_dev,
                   dense_rows_host, n_head, splits, scale_log2, partial_o, partial_lse, out);
        const unsigned z_merge = (rows * n_head <= 64 && (D & 3) == 0) ? 2u : 1u;
        dsa_launch(dsa_split_merge_kernel, dim3(unsigned(n_head), unsigned(rows), z_merge), dim3(128), 0,
                   stream, partial_o, partial_lse, out, splits, n_head, D);
    }
}

template <int D, int WARPS, int BN, bool GRAPH_AT>
void launch_flashmla_typed(const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
                           int top_rows, int kpool, long long pos_host, const long long* at_dev,
                           int dense_rows_host, int rows, int n_head, int splits, float scale,
                           float* partial_o, float* partial_lse, float* out, cudaStream_t stream) {
    const int head_blocks = (n_head + WARPS * 8 - 1) / (WARPS * 8);
    const size_t smem = size_t(3) * BN * (2 * D + 16);
    const float scale_log2 = scale * kLog2E;
    if (splits <= 1) {
        dsa_launch(dsa_flashmla_kernel<D, WARPS, BN, 3, GRAPH_AT, true>,
                   dim3(unsigned(rows), 1u, unsigned(head_blocks)), dim3(WARPS * 32), smem, stream,
                   q, cache, sel, sel_stride, top_rows, kpool, pos_host, at_dev, dense_rows_host,
                   n_head, 1, scale_log2, nullptr, nullptr, out);
    } else {
        dsa_launch(dsa_flashmla_kernel<D, WARPS, BN, 3, GRAPH_AT, false>,
                   dim3(unsigned(rows), unsigned(splits), unsigned(head_blocks)), dim3(WARPS * 32), smem,
                   stream, q, cache, sel, sel_stride, top_rows, kpool, pos_host, at_dev, dense_rows_host,
                   n_head, splits, scale_log2, partial_o, partial_lse, out);
        const unsigned z_merge = (rows * n_head <= 64 && (D & 3) == 0) ? 2u : 1u;
        dsa_launch(dsa_split_merge_kernel, dim3(unsigned(n_head), unsigned(rows), z_merge), dim3(128), 0,
                   stream, partial_o, partial_lse, out, splits, n_head, D);
    }
}

}  // namespace

// =================================================================================================
// Public API Implementations
// =================================================================================================

void dsa_h100_init() { ensure_smem_attrs(); }

void idx_store_at(const float* key, const float* gate, float* ring, int ring_rows, int dim,
                  const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int threads = std::min(256, std::max(32, ((dim4 + 31) / 32) * 32));
        dsa_launch(idx_store_at_vec4_kernel, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   key, gate, ring, ring_rows, dim4, at);
    } else {
        const int threads = std::min(256, std::max(32, ((dim + 31) / 32) * 32));
        dsa_launch(idx_store_at_scalar_kernel, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   key, gate, ring, ring_rows, dim, at);
    }
}

void idx_pool_at(const float* ring, int ring_rows, float* pool, const float* ape, int dim, int kpool,
                 const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int threads = std::min(256, std::max(32, ((dim4 + 31) / 32) * 32));
        dsa_launch(idx_pool_at_vec4_kernel, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool, ape, dim4, kpool, at);
    } else {
        const int threads = std::min(256, std::max(32, ((dim + 31) / 32) * 32));
        dsa_launch(idx_pool_at_scalar_kernel, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool, ape, dim, kpool, at);
    }
}

void idx_pool_at_f16(const float* ring, int ring_rows, uint16_t* pool16, const float* ape, int dim, int kpool,
                     const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int threads = std::min(256, std::max(32, ((dim4 + 31) / 32) * 32));
        dsa_launch(idx_pool_f16_vec4_kernel<true>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool16, ape, dim4, kpool, 0LL, at);
    } else {
        const int threads = std::min(256, std::max(32, ((dim + 31) / 32) * 32));
        dsa_launch(idx_pool_f16_scalar_kernel<true>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool16, ape, dim, kpool, 0LL, at);
    }
}

void idx_pool_f16(const float* ring, int ring_rows, uint16_t* pool16, const float* ape, int dim, int kpool,
                  int64_t pos, int rows, void* stream) {
    if (rows <= 0) return;
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const int threads = std::min(256, std::max(32, ((dim4 + 31) / 32) * 32));
        dsa_launch(idx_pool_f16_vec4_kernel<false>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool16, ape, dim4, kpool, (long long) pos, nullptr);
    } else {
        const int threads = std::min(256, std::max(32, ((dim + 31) / 32) * 32));
        dsa_launch(idx_pool_f16_scalar_kernel<false>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
                   ring, ring_rows, pool16, ape, dim, kpool, (long long) pos, nullptr);
    }
}

void idx_score_at_f16(const float* q, const float* w, const uint16_t* pool16, float* score, int score_stride,
                      int dim, int n_head, int kpool, int top_rows, const long long* at, int rows,
                      void* stream, int max_pools, int mode) {
    (void) mode;
    if (rows <= 0) return;
    if (dim != kIdxDim) {
        throw std::invalid_argument("idx_score_at_f16: dim must be 128");
    }
    const float wscale = 1.0f / std::sqrt(float(dim) * float(n_head));
    const int kPersistBlocks = (rows == 1) ? 528 : 264;
    const int gx = (max_pools > 0)
                       ? std::max(1, std::min(kPersistBlocks, (max_pools + kIdxDecodeBP - 1) / kIdxDecodeBP))
                       : kPersistBlocks;
    if (rows == 1) {
        dsa_launch(idx_score_at_pool16_kernel<1>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                   q, w, pool16, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
    } else if (rows <= 4) {
        dsa_launch(idx_score_at_pool16_kernel<4>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                   q, w, pool16, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
    } else {
        const unsigned gy = div_up(size_t(rows), 8);
        dsa_launch(idx_score_at_pool16_kernel<8>, dim3(unsigned(gx), gy), dim3(128), 0, cs(stream),
                   q, w, pool16, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
    }
}

void idx_score_at(const float* q, const float* w, const float* pool, float* score, int score_stride,
                  int dim, int n_head, int kpool, int top_rows, const long long* at, int rows,
                  void* stream, int max_pools, int mode) {
    if (rows <= 0) return;
    if (dim != kIdxDim) {
        throw std::invalid_argument("idx_score_at: dim must be 128");
    }
    const float wscale = 1.0f / std::sqrt(float(dim) * float(n_head));
    // Persistent wave-aligned H100 grid (264 CTAs = 2 CTAs/SM across 132 SMs), optionally capped by max_pools
    const int kPersistBlocks = 264;
    const int gx = (max_pools > 0)
                       ? std::max(1, std::min(kPersistBlocks, (max_pools + kIdxDecodeBP - 1) / kIdxDecodeBP))
                       : kPersistBlocks;
    static const int env_idx_mode = [] {
        const char* v = std::getenv("STRATA_DSA_IDX_MODE");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    const int eff_dec_mode = (mode > 0) ? mode : env_idx_mode;
    const bool use_tf32 = (eff_dec_mode == 2 || eff_dec_mode == 5) && (n_head <= 32);

    if (use_tf32) {
        if (rows == 1) {
            dsa_launch(idx_score_at_tf32_kernel<1>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        } else if (rows <= 4) {
            dsa_launch(idx_score_at_tf32_kernel<4>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        } else {
            const unsigned gy = div_up(size_t(rows), 4);
            dsa_launch(idx_score_at_tf32_kernel<4>, dim3(unsigned(gx), gy), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        }
    } else {
        if (rows == 1) {
            dsa_launch(idx_score_at_f16_kernel<1>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        } else if (rows <= 4) {
            dsa_launch(idx_score_at_f16_kernel<4>, dim3(unsigned(gx), 1u), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        } else {
            const unsigned gy = div_up(size_t(rows), 8);
            dsa_launch(idx_score_at_f16_kernel<8>, dim3(unsigned(gx), gy), dim3(128), 0, cs(stream),
                       q, w, pool, score, score_stride, n_head, kpool, top_rows, at, rows, wscale);
        }
    }
}

void idx_score_batch_h100(void* blas, const float* q, const float* w, const float* pool, float* score,
                          int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows,
                          float* work, size_t work_floats, void* stream, int mode) {
    if (rows <= 0) return;
    const int n_pool = int((pos + rows) / kpool);
    if (n_pool <= 0) return;
    ensure_smem_attrs();

    const float wscale = 1.0f / std::sqrt(float(dim) * float(n_head));
    cudaStream_t st = cs(stream);

    // mode 0 = auto -> fused FP16 TC (mode 1) when dim == 128 and work can stage pool_f16 + >=64 rows of q_f16
    static const int env_batch_mode = [] {
        const char* v = std::getenv("STRATA_DSA_IDX_MODE");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    int eff_mode = (mode > 0) ? mode : env_batch_mode;
    if (eff_mode == 0) {
        eff_mode = (dim == kIdxDim) ? 1 : 5;
    }

    if ((eff_mode == 1 || eff_mode == 2) && dim == kIdxDim) {
        const bool use_bf16 = (eff_mode == 2);
        const size_t pool_floats = ((size_t(n_pool) * dim + 1) / 2 + 3) & ~size_t(3);
        const size_t q_row_floats = (size_t(n_head) * dim + 1) / 2;
        const size_t min_rows = size_t(std::min(rows, 64));
        if (work != nullptr && work_floats >= pool_floats + min_rows * q_row_floats) {
            uint16_t* pool16 = reinterpret_cast<uint16_t*>(work);
            uint16_t* q16 = reinterpret_cast<uint16_t*>(work + pool_floats);
            const size_t cap_rows = (work_floats - pool_floats) / q_row_floats;
            const int max_chunk =
                (cap_rows >= size_t(rows)) ? rows : int((cap_rows / 64) * 64);
            const int chunk_rows = std::max(int(min_rows), max_chunk);

            // Convert pool FP32 -> FP16/BF16 once
            const size_t pool_n4 = (size_t(n_pool) * dim) / 4;
            if (use_bf16) {
                f32_to_16_vec4_kernel<true><<<div_up(pool_n4, 256), 256, 0, st>>>(pool, pool16, pool_n4);
            } else {
                f32_to_16_vec4_kernel<false><<<div_up(pool_n4, 256), 256, 0, st>>>(pool, pool16, pool_n4);
            }

            for (int first = 0; first < rows; first += chunk_rows) {
                const int c = std::min(chunk_rows, rows - first);
                const size_t q_n4 = (size_t(c) * n_head * dim) / 4;
                if (use_bf16) {
                    f32_to_16_vec4_kernel<true><<<div_up(q_n4, 256), 256, 0, st>>>(
                        q + size_t(first) * n_head * dim, q16, q_n4);
                } else {
                    f32_to_16_vec4_kernel<false><<<div_up(q_n4, 256), 256, 0, st>>>(
                        q + size_t(first) * n_head * dim, q16, q_n4);
                }
                const int chunk_n_pool = int((pos + first + c) / kpool);
                const dim3 grid(div_up(size_t(chunk_n_pool), kIdxPrefBN), div_up(size_t(c), kIdxPrefBM));
                if (use_bf16) {
                    idx_score_prefill_tc_kernel<true><<<grid, 256, kIdxPrefSmem, st>>>(
                        q16, w + size_t(first) * n_head, pool16, score + size_t(first) * score_stride,
                        score_stride, chunk_n_pool, n_head, kpool, (long long) pos + first, c, wscale);
                } else {
                    idx_score_prefill_tc_kernel<false><<<grid, 256, kIdxPrefSmem, st>>>(
                        q16, w + size_t(first) * n_head, pool16, score + size_t(first) * score_stride,
                        score_stride, chunk_n_pool, n_head, kpool, (long long) pos + first, c, wscale);
                }
            }
            return;
        }
        // Fallback to cuBLAS TF32 if work buffer is unexpectedly tiny
        eff_mode = 5;
    }

    // Modes 3 (FP16 TC), 4 (BF16 TC), 5 (TF32 TC): cuBLAS GemmEx + vectorized idx_weigh_h100_kernel
    const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    const float one = 1.0f, zero = 0.0f;

    if (eff_mode == 3 || eff_mode == 4) {
        const bool use_bf16 = (eff_mode == 4);
        const cudaDataType_t dtype = use_bf16 ? CUDA_R_16BF : CUDA_R_16F;
        const size_t pool_floats = ((size_t(n_pool) * dim + 1) / 2 + 3) & ~size_t(3);
        if (work_floats <= pool_floats + 16) {
            throw std::invalid_argument("idx_score_batch_h100: insufficient work buffer");
        }
        uint16_t* pool16 = reinterpret_cast<uint16_t*>(work);
        const size_t pool_n4 = (size_t(n_pool) * dim) / 4;
        if (use_bf16) {
            f32_to_16_vec4_kernel<true><<<div_up(pool_n4, 256), 256, 0, st>>>(pool, pool16, pool_n4);
        } else {
            f32_to_16_vec4_kernel<false><<<div_up(pool_n4, 256), 256, 0, st>>>(pool, pool16, pool_n4);
        }
        const size_t rem_floats = work_floats - pool_floats - 4;
        const size_t per_tok_floats = size_t(n_pool) * n_head + (size_t(n_head) * dim + 1) / 2;
        const int chunk = int(std::min<size_t>(65535, rem_floats / per_tok_floats));
        if (chunk < 1) throw std::invalid_argument("idx_score_batch_h100: no room for a token");

        for (int first = 0; first < rows; first += chunk) {
            const int c = std::min(chunk, rows - first);
            const size_t q_floats = ((size_t(c) * n_head * dim + 1) / 2 + 3) & ~size_t(3);
            uint16_t* q16 = reinterpret_cast<uint16_t*>(work + pool_floats);
            float* dot = work + pool_floats + q_floats;
            const size_t q_n4 = (size_t(c) * n_head * dim) / 4;
            if (use_bf16) {
                f32_to_16_vec4_kernel<true><<<div_up(q_n4, 256), 256, 0, st>>>(
                    q + size_t(first) * n_head * dim, q16, q_n4);
            } else {
                f32_to_16_vec4_kernel<false><<<div_up(q_n4, 256), 256, 0, st>>>(
                    q + size_t(first) * n_head * dim, q16, q_n4);
            }
            const int c_pool = int((pos + first + c) / kpool);
            blas_ck(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c_pool, c * n_head, dim, &one, pool16, dtype,
                                 dim, q16, dtype, dim, &zero, dot, CUDA_R_32F, c_pool, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "idx_score_batch_h100 gemm16");
            idx_weigh_h100_kernel<<<dim3(div_up(size_t(c_pool), 256 * 4), unsigned(c)), 256, 0, st>>>(
                dot, w + size_t(first) * n_head, score + size_t(first) * score_stride, score_stride, c_pool,
                n_head, kpool, (long long) pos + first, wscale);
        }
        return;
    }

    // Mode 5: cuBLAS TF32 TC + vectorized weigh
    const int chunk = int(std::min<size_t>(65535, work_floats / (size_t(n_pool) * n_head)));
    if (chunk < 1) throw std::invalid_argument("idx_score_batch_h100: no room for a token");
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        const int c_pool = int((pos + first + c) / kpool);
        blas_ck(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c_pool, c * n_head, dim, &one, pool, CUDA_R_32F,
                             dim, q + size_t(first) * n_head * dim, CUDA_R_32F, dim, &zero, work, CUDA_R_32F,
                             c_pool, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "idx_score_batch_h100 tf32");
        idx_weigh_h100_kernel<<<dim3(div_up(size_t(c_pool), 256 * 4), unsigned(c)), 256, 0, st>>>(
            work, w + size_t(first) * n_head, score + size_t(first) * score_stride, score_stride, c_pool,
            n_head, kpool, (long long) pos + first, wscale);
    }
}

size_t idx_pool_f16_to_fp8(const uint16_t* pool16, int n_pool, int dim, void* work, size_t work_bytes, void* stream) {
    if (n_pool <= 0 || dim != kIdxDim || !work) return 0;
    const size_t pool8_bytes = (size_t(n_pool) * dim + 15) & ~size_t(15);
    const size_t scale_bytes = (size_t(n_pool) * sizeof(float) + 15) & ~size_t(15);
    const size_t total = pool8_bytes + scale_bytes;
    if (work_bytes < total) return 0;
    uint8_t* pool8 = reinterpret_cast<uint8_t*>(work);
    float* pool_scale = reinterpret_cast<float*>(pool8 + pool8_bytes);
    // 8 warps (256 threads) per CTA -> 8 pools per CTA
    const unsigned blocks = div_up(size_t(n_pool), 8);
    quant_pool_f16_to_fp8_kernel<<<blocks, 256, 0, cs(stream)>>>(pool16, pool8, pool_scale, n_pool);
    return total;
}

void idx_score_batch_h100_f16(void* blas, const float* q, const float* w, const uint16_t* pool16, float* score,
                              int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows,
                              float* work, size_t work_floats, void* stream, int mode,
                              bool pool_fp8_ready, int pool_fp8_n) {
    (void) blas;
    if (rows <= 0) return;
    const int n_pool = int((pos + rows) / kpool);
    if (n_pool <= 0) return;
    if (dim != kIdxDim) {
        throw std::invalid_argument("idx_score_batch_h100_f16: dim must be 128");
    }
    ensure_smem_attrs();
    const float wscale = 1.0f / std::sqrt(float(dim) * float(n_head));
    cudaStream_t st = cs(stream);
    const size_t work_bytes = work_floats * sizeof(float);

    static const int env_batch_mode = [] {
        const char* v = std::getenv("STRATA_DSA_IDX_MODE");
        return (v && *v) ? std::atoi(v) : 0;
    }();
    int eff_mode = (mode > 0) ? mode : env_batch_mode;
    if (eff_mode == 0) {
        // Native FP16 TC (mode 1) directly on FP16 pool16: faster than FP8 here AND 100% FP16 exact!
        eff_mode = 1;
    }

    if (eff_mode == 6 && work != nullptr) {
        const int eff_pool_n = (pool_fp8_ready && pool_fp8_n >= n_pool) ? pool_fp8_n : n_pool;
        const size_t pool8_bytes = (size_t(eff_pool_n) * dim + 15) & ~size_t(15);
        const size_t scale_bytes = (size_t(eff_pool_n) * sizeof(float) + 15) & ~size_t(15);
        const size_t p_bytes = pool8_bytes + scale_bytes;
        const size_t q_row_bytes = size_t(n_head) * (size_t(dim) + sizeof(float));
        const size_t min_rows = size_t(std::min(rows, kIdxFp8BM));
        if (work_bytes >= p_bytes + min_rows * q_row_bytes + 64) {
            uint8_t* base = reinterpret_cast<uint8_t*>(work);
            uint8_t* pool8 = base;
            float* pool_scale = reinterpret_cast<float*>(base + pool8_bytes);
            if (!(pool_fp8_ready && pool_fp8_n >= n_pool)) {
                const unsigned blocks = div_up(size_t(n_pool), 8);
                quant_pool_f16_to_fp8_kernel<<<blocks, 256, 0, st>>>(pool16, pool8, pool_scale, n_pool);
            }
            const size_t rem_bytes = work_bytes - p_bytes - 32;
            const size_t cap_rows = rem_bytes / q_row_bytes;
            const int max_chunk = (cap_rows >= size_t(rows)) ? rows : int((cap_rows / kIdxFp8BM) * kIdxFp8BM);
            const int chunk_rows = std::max(int(min_rows), max_chunk);

            for (int first = 0; first < rows; first += chunk_rows) {
                const int c = std::min(chunk_rows, rows - first);
                const size_t q8_bytes = (size_t(c) * n_head * dim + 15) & ~size_t(15);
                uint8_t* q8 = base + p_bytes;
                float* w_eff = reinterpret_cast<float*>(q8 + q8_bytes);
                const int total_rh = c * n_head;
                quant_q_f32_to_fp8_kernel<<<div_up(size_t(total_rh), 8), 256, 0, st>>>(
                    q + size_t(first) * n_head * dim, w + size_t(first) * n_head, q8, w_eff, total_rh, wscale);
                const int chunk_n_pool = int((pos + first + c) / kpool);
                const dim3 grid(div_up(size_t(chunk_n_pool), kIdxFp8BN), div_up(size_t(c), kIdxFp8BM));
                idx_score_prefill_fp8_tc_kernel<<<grid, 256, kIdxFp8Smem, st>>>(
                    q8, w_eff, pool8, pool_scale, score + size_t(first) * score_stride,
                    score_stride, chunk_n_pool, n_head, kpool, (long long) pos + first, c);
            }
            return;
        }
    }

    // Native FP16 TC path (mode 1): ZERO pool conversion (reads pool16 directly!), converts only Q!
    const size_t q_row_floats = (size_t(n_head) * dim + 1) / 2;
    const size_t min_rows = size_t(std::min(rows, 64));
    if (work == nullptr || work_floats < min_rows * q_row_floats) {
        throw std::invalid_argument("idx_score_batch_h100_f16: insufficient work buffer for q16");
    }
    uint16_t* q16 = reinterpret_cast<uint16_t*>(work);
    const size_t cap_rows = work_floats / q_row_floats;
    const int max_chunk = (cap_rows >= size_t(rows)) ? rows : int((cap_rows / 64) * 64);
    const int chunk_rows = std::max(int(min_rows), max_chunk);

    for (int first = 0; first < rows; first += chunk_rows) {
        const int c = std::min(chunk_rows, rows - first);
        const size_t q_n4 = (size_t(c) * n_head * dim) / 4;
        f32_to_16_vec4_kernel<false><<<div_up(q_n4, 256), 256, 0, st>>>(
            q + size_t(first) * n_head * dim, q16, q_n4);
        const int chunk_n_pool = int((pos + first + c) / kpool);
        const dim3 grid(div_up(size_t(chunk_n_pool), kIdxPrefBN), div_up(size_t(c), kIdxPrefBM));
        idx_score_prefill_tc_kernel<false, false><<<grid, 256, kIdxPrefSmem, st>>>(
            q16, w + size_t(first) * n_head, pool16, score + size_t(first) * score_stride,
            score_stride, chunk_n_pool, n_head, kpool, (long long) pos + first, c, wscale);
    }
}

void idx_select_at(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top,
                   int kpool, const long long* at, int rows, void* stream,
                   void* scratch, size_t scratch_bytes) {
    if (rows <= 0 || n_top <= 0) return;
    if (n_top > 2048) throw std::invalid_argument("idx_select_at: n_top > 2048 unsupported");
    ensure_smem_attrs();
    int sort_n = 1;
    while (sort_n < n_top) sort_n <<= 1;
    const size_t smem = idx_select_smem_bytes(sort_n);

    // 2-Stage Multi-CTA Split-Pool Top-K for Decode/Verify (rows <= 8, sort_n == 512, large context):
    // Spreads the pool scan across 32-128 Hopper SMs instead of 1-8 SMs -> 6-8x faster at 1M context!
    if (rows <= 8 && sort_n == 512 && score_stride >= 8192 && scratch != nullptr) {
        const int splits = 16;
        const size_t need_bytes = size_t(rows) * size_t(splits) * size_t(n_top) * sizeof(uint64_t);
        if (scratch_bytes >= need_bytes) {
            uint64_t* cand_buf = reinterpret_cast<uint64_t*>(scratch);
            dsa_launch(idx_select_split_stage1_kernel, dim3(unsigned(splits), unsigned(rows)),
                       dim3(kSelThreads), smem, cs(stream),
                       score, score_stride, cand_buf, n_top, kpool, splits, at);
            dsa_launch(idx_select_split_stage2_kernel, dim3(unsigned(rows)),
                       dim3(kSelThreads), smem, cs(stream),
                       cand_buf, sel, sel_stride, n_top, kpool, splits, at);
            return;
        }
    }

    if (sort_n == 512) {
        dsa_launch(idx_select_at_kernel<true, true>, dim3(unsigned(rows)), dim3(kSelThreads), smem, cs(stream),
                   score, score_stride, sel, sel_stride, n_top, sort_n, kpool, 0LL, at);
    } else {
        dsa_launch(idx_select_at_kernel<false, true>, dim3(unsigned(rows)), dim3(kSelThreads), smem, cs(stream),
                   score, score_stride, sel, sel_stride, n_top, sort_n, kpool, 0LL, at);
    }
}

void idx_select_pos(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top,
                    int kpool, int64_t pos, int rows, void* stream) {
    if (rows <= 0 || n_top <= 0) return;
    if (n_top > 2048) throw std::invalid_argument("idx_select_pos: n_top > 2048 unsupported");
    ensure_smem_attrs();
    int sort_n = 1;
    while (sort_n < n_top) sort_n <<= 1;
    const size_t smem = idx_select_smem_bytes(sort_n);
    if (sort_n == 512) {
        dsa_launch(idx_select_at_kernel<true, false>, dim3(unsigned(rows)), dim3(kSelThreads), smem, cs(stream),
                   score, score_stride, sel, sel_stride, n_top, sort_n, kpool, (long long) pos, nullptr);
    } else {
        dsa_launch(idx_select_at_kernel<false, false>, dim3(unsigned(rows)), dim3(kSelThreads), smem, cs(stream),
                   score, score_stride, sel, sel_stride, n_top, sort_n, kpool, (long long) pos, nullptr);
    }
}

int dsa_attend_decode_splits(int rows, int n_head, int kv_rank) {
    (void) kv_rank;
    const int head_blocks = (n_head <= 32) ? 1 : (n_head + 63) / 64;
    const int base_ctas = std::max(1, rows * head_blocks);
    // Wave-aligned to H100's 132 SMs AND tile-balanced for 65 tiles of BN=32 (2051 keys)!
    //   rows=1: 33 splits (max 2 tiles/split -> zero 3-tile straggler, 4.3 MB partial_o in L2!)
    //   rows=4: 33 splits (4*33 = 132 CTAs = exact 1.0 wave of H100, max 2 tiles/split!)
    //   rows=8: 16 splits (8*16 = 128 CTAs = 1 wave of H100)
    //   rows=16: 8 splits (16*8 = 128 CTAs = 1 wave of H100)
    if (rows == 1 && head_blocks == 1) return 33;
    if (rows == 2 && head_blocks == 1) return 33;
    if (rows == 4 && head_blocks == 1) return 22;
    if (rows == 8 && head_blocks == 1) return 16;
    if (rows == 16 && head_blocks == 1) return 8;
    int target = 132 / base_ctas;
    target = std::min(target, rows == 1 ? 65 : 33);
    return std::max(1, std::min(kMaxSplits, target));
}

size_t dsa_attend_decode_scratch_floats(int rows, int n_head, int kv_rank, int splits) {
    const int s = (splits > 0) ? splits : dsa_attend_decode_splits(rows, n_head, kv_rank);
    if (s <= 1) return 0;
    const size_t po = size_t(rows) * n_head * s * kv_rank;
    const size_t pl = size_t(rows) * n_head * s;
    return po + pl + 32;
}

void dsa_attend_decode_at(const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
                          int top_rows, int kpool, const long long* at, int rows,
                          float* scratch, size_t scratch_floats, float* out,
                          int rank, int n_head, float scale, void* stream, int splits) {
    if (rows <= 0) return;
    ensure_smem_attrs();
    cudaStream_t st = cs(stream);

    int eff_splits = (splits > 0) ? splits : dsa_attend_decode_splits(rows, n_head, rank);
    eff_splits = std::min(eff_splits, kMaxSplits);
    if (eff_splits > 1) {
        const size_t need = dsa_attend_decode_scratch_floats(rows, n_head, rank, eff_splits);
        if (scratch == nullptr || scratch_floats < need) {
            // Shrink splits to fit available scratch cleanly
            const size_t per_split = size_t(rows) * n_head * (size_t(rank) + 1);
            eff_splits = (scratch != nullptr && per_split > 0)
                             ? int(std::min<size_t>(size_t(eff_splits), scratch_floats / per_split))
                             : 1;
            eff_splits = std::max(1, eff_splits);
        }
    }

    float* partial_o = (eff_splits > 1) ? scratch : nullptr;
    float* partial_lse =
        (eff_splits > 1) ? (scratch + size_t(rows) * n_head * eff_splits * rank) : nullptr;

    if (rank == 512) {
        if (n_head <= 32) {
            launch_flashmla_2x_typed<512, 4, 32, 3, true>(q, cache, sel, sel_stride, top_rows, kpool, 0,
                                                          at, 0, rows, n_head, eff_splits, scale,
                                                          partial_o, partial_lse, out, st);
        } else {
            launch_flashmla_2x_typed<512, 8, 32, 3, true>(q, cache, sel, sel_stride, top_rows, kpool, 0,
                                                          at, 0, rows, n_head, eff_splits, scale,
                                                          partial_o, partial_lse, out, st);
        }
        return;
    }
    if (rank == 576) {
        if (n_head <= 32) {
            launch_flashmla_typed<576, 4, 16, true>(q, cache, sel, sel_stride, top_rows, kpool, 0, at, 0,
                                                    rows, n_head, eff_splits, scale, partial_o, partial_lse,
                                                    out, st);
        } else {
            launch_flashmla_typed<576, 8, 16, true>(q, cache, sel, sel_stride, top_rows, kpool, 0, at, 0,
                                                    rows, n_head, eff_splits, scale, partial_o, partial_lse,
                                                    out, st);
        }
        return;
    }
    if (rank == 256) {
        if (n_head <= 32) {
            launch_flashmla_typed<256, 4, 32, true>(q, cache, sel, sel_stride, top_rows, kpool, 0, at, 0,
                                                    rows, n_head, eff_splits, scale, partial_o, partial_lse,
                                                    out, st);
        } else {
            launch_flashmla_typed<256, 8, 32, true>(q, cache, sel, sel_stride, top_rows, kpool, 0, at, 0,
                                                    rows, n_head, eff_splits, scale, partial_o, partial_lse,
                                                    out, st);
        }
        return;
    }
    // Generic fallback for any other kv_rank
    dsa_flashmla_generic_kernel<<<dim3(unsigned(n_head), unsigned(rows)), 256, 0, st>>>(
        q, cache, sel, sel_stride, top_rows, kpool, 0, at, 0, rank, n_head, scale, out, true);
}

void dsa_attend_prefill_h100(void* blas, const float* q, const uint16_t* cache, const int32_t* sel,
                             int sel_stride, int top_rows, int kpool, int64_t pos, int rows,
                             int dense_rows, float* keys_scratch, size_t keys_scratch_floats,
                             float* score_scratch, size_t score_scratch_floats, float* out,
                             int rank, int n_head, float scale, void* stream, int mode) {
    if (rows <= 0) return;
    ensure_smem_attrs();
    cudaStream_t st = cs(stream);

    // mode 0 = auto -> fused FlashMLA TC (mode 1) for rank in {256, 512, 576}
    int eff_mode = mode;
    if (eff_mode == 0) {
        eff_mode = (rank == 512 || rank == 576 || rank == 256) ? 1 : 2;
    }

    if (eff_mode == 1 && (rank == 512 || rank == 576 || rank == 256)) {
        // Wave-aligned splits for smaller prefill chunks (rows < 132); splits = 1 for rows >= 132!
        int splits = 1;
        if (rows < 132 && keys_scratch != nullptr) {
            const int head_blocks = (n_head <= 32) ? 1 : (n_head + 63) / 64;
            const int want = std::max(1, std::min(16, 132 / std::max(1, rows * head_blocks)));
            if (want > 1 &&
                keys_scratch_floats >= dsa_attend_decode_scratch_floats(rows, n_head, rank, want)) {
                splits = want;
            }
        }
        float* partial_o = (splits > 1) ? keys_scratch : nullptr;
        float* partial_lse =
            (splits > 1) ? (keys_scratch + size_t(rows) * n_head * splits * rank) : nullptr;
        if (rank == 512) {
            if (n_head <= 32) {
                if (splits > 1) {
                    launch_flashmla_2x_typed<512, 4, 32, 3, false, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                                          (long long) pos, nullptr, dense_rows, rows,
                                                                          n_head, splits, scale, partial_o,
                                                                          partial_lse, out, st);
                } else {
                    launch_flashmla_2x_typed<512, 4, 64, 2, false, true>(q, cache, sel, sel_stride, top_rows, kpool,
                                                                         (long long) pos, nullptr, dense_rows, rows,
                                                                         n_head, 1, scale, nullptr, nullptr, out,
                                                                         st);
                }
            } else {
                if (splits > 1) {
                    launch_flashmla_2x_typed<512, 8, 32, 3, false, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                                          (long long) pos, nullptr, dense_rows, rows,
                                                                          n_head, splits, scale, partial_o,
                                                                          partial_lse, out, st);
                } else {
                    launch_flashmla_2x_typed<512, 8, 64, 2, false, true>(q, cache, sel, sel_stride, top_rows, kpool,
                                                                         (long long) pos, nullptr, dense_rows, rows,
                                                                         n_head, 1, scale, nullptr, nullptr, out,
                                                                         st);
                }
            }
        } else if (rank == 576) {
            if (n_head <= 32) {
                launch_flashmla_typed<576, 4, 32, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                         (long long) pos, nullptr, dense_rows, rows, n_head,
                                                         1, scale, nullptr, nullptr, out, st);
            } else {
                launch_flashmla_typed<576, 8, 32, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                         (long long) pos, nullptr, dense_rows, rows, n_head,
                                                         1, scale, nullptr, nullptr, out, st);
            }
        } else {
            if (n_head <= 32) {
                launch_flashmla_typed<256, 4, 32, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                         (long long) pos, nullptr, dense_rows, rows, n_head,
                                                         1, scale, nullptr, nullptr, out, st);
            } else {
                launch_flashmla_typed<256, 8, 32, false>(q, cache, sel, sel_stride, top_rows, kpool,
                                                         (long long) pos, nullptr, dense_rows, rows, n_head,
                                                         1, scale, nullptr, nullptr, out, st);
            }
        }
        return;
    }

    // Mode 2: FP16-TC batched cuBLAS (dsa_keys_f16 -> Q_f16 @ K_f16^T -> dsa_softmax_f16 -> P_f16 @ V_f16)
    const cublasHandle_t h = static_cast<cublasHandle_t>(blas);
    const float one = 1.0f, zero = 0.0f;
    const int max_n_keys = std::min<int>(int(pos + rows), top_rows + kpool - 1);
    const size_t key_tok_floats = (size_t(max_n_keys) * rank + size_t(n_head) * rank + 3) / 2;
    const size_t score_tok_floats = size_t(n_head) * max_n_keys + (size_t(n_head) * max_n_keys + 1) / 2;
    int chunk = 16;  // ~34 MB keys_f16 + ~12 MB scores -> L2-resident on H100's 50 MB L2!
    if (key_tok_floats > 0) chunk = std::min(chunk, int(keys_scratch_floats / key_tok_floats));
    if (score_tok_floats > 0) chunk = std::min(chunk, int(score_scratch_floats / score_tok_floats));
    chunk = std::max(1, std::min(chunk, rows));

    const long long head_elems = (long long) n_head * rank;
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        int n_keys = 0;
        for (int t = first; t < first + c; ++t) {
            n_keys = std::max(n_keys, dsa_keys_count(t, (long long) pos, dense_rows, top_rows, kpool));
        }
        const long long key_n = (long long) n_keys * rank;
        const long long score_n = (long long) n_head * n_keys;

        uint16_t* keys_f16 = reinterpret_cast<uint16_t*>(keys_scratch);
        uint16_t* q_f16 = keys_f16 + size_t(c) * key_n;
        float* score_f32 = score_scratch;
        uint16_t* prob_f16 = reinterpret_cast<uint16_t*>(score_scratch + size_t(c) * score_n);

        dsa_keys_f16_kernel<<<dim3(div_up(size_t(n_keys), kKeyF16Block), unsigned(c)), 256, 0, st>>>(
            cache, sel, sel_stride, top_rows, kpool, (long long) pos, first, dense_rows, keys_f16, rank,
            n_keys);

        const size_t q_n4 = (size_t(c) * head_elems) / 4;
        f32_to_16_vec4_kernel<false><<<div_up(q_n4, 256), 256, 0, st>>>(
            q + size_t(first) * head_elems, q_f16, q_n4);

        // score_f32[head][key] = scale * (q_f16[head] . keys_f16[key])
        blas_ck(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n_keys, n_head, rank, &scale,
                                           keys_f16, CUDA_R_16F, rank, key_n, q_f16, CUDA_R_16F, rank,
                                           head_elems, &zero, score_f32, CUDA_R_32F, n_keys, score_n, c,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "dsa_attend_prefill_h100 qk");

        dsa_softmax_f16_kernel<<<dim3(unsigned(n_head), unsigned(c)), 256, 0, st>>>(
            score_f32, prob_f16, n_keys, top_rows, kpool, (long long) pos, first, dense_rows);

        // out[head] = sum_j prob_f16[head][j] * keys_f16[j]
        blas_ck(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, rank, n_head, n_keys, &one,
                                           keys_f16, CUDA_R_16F, rank, key_n, prob_f16, CUDA_R_16F, n_keys,
                                           score_n, &zero, out + size_t(first) * head_elems, CUDA_R_32F, rank,
                                           head_elems, c, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "dsa_attend_prefill_h100 pv");
    }
}

void store_q8_lat_at(const float* src, int8_t* dst_q8, uint16_t* dst_scale, int rank,
                     const long long* at, int rows, void* stream) {
    if (rows <= 0) return;
    if (rank <= 0 || (rank & (kDsaQ8Block - 1)) != 0) {
        throw std::invalid_argument("store_q8_lat_at: rank must be a positive multiple of 8");
    }
    const int n_blocks = rank / kDsaQ8Block;
    const int threads = std::min(256, std::max(32, ((n_blocks + 31) / 32) * 32));
    dsa_launch(store_q8_lat_kernel<true>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
               src, dst_q8, dst_scale, rank, 0LL, at);
}

void store_q8_lat(const float* src, int8_t* dst_q8, uint16_t* dst_scale, int rank,
                  int64_t pos, int rows, void* stream) {
    if (rows <= 0) return;
    if (rank <= 0 || (rank & (kDsaQ8Block - 1)) != 0) {
        throw std::invalid_argument("store_q8_lat: rank must be a positive multiple of 8");
    }
    const int n_blocks = rank / kDsaQ8Block;
    const int threads = std::min(256, std::max(32, ((n_blocks + 31) / 32) * 32));
    dsa_launch(store_q8_lat_kernel<false>, dim3(unsigned(rows)), dim3(unsigned(threads)), 0, cs(stream),
               src, dst_q8, dst_scale, rank, (long long) pos, nullptr);
}

void dsa_attend_decode_at_q8(const float* q, const int8_t* cache_q8, const uint16_t* cache_scale,
                             const int32_t* sel, int sel_stride, int top_rows, int kpool,
                             const long long* at, int rows, float* scratch, size_t scratch_floats,
                             float* out, int rank, int n_head, float scale, void* stream, int splits) {
    if (rows <= 0) return;
    ensure_smem_attrs();
    cudaStream_t st = cs(stream);

    int eff_splits = (splits > 0) ? splits : dsa_attend_decode_splits(rows, n_head, rank);
    eff_splits = std::min(eff_splits, kMaxSplits);
    if (eff_splits > 1) {
        const size_t need = dsa_attend_decode_scratch_floats(rows, n_head, rank, eff_splits);
        if (scratch == nullptr || scratch_floats < need) {
            const size_t per_split = size_t(rows) * n_head * (size_t(rank) + 1);
            eff_splits = (scratch != nullptr && per_split > 0)
                             ? int(std::min<size_t>(size_t(eff_splits), scratch_floats / per_split))
                             : 1;
            eff_splits = std::max(1, eff_splits);
        }
    }

    float* partial_o = (eff_splits > 1) ? scratch : nullptr;
    float* partial_lse =
        (eff_splits > 1) ? (scratch + size_t(rows) * n_head * eff_splits * rank) : nullptr;

    if (rank == 512) {
        if (n_head <= 32) {
            launch_flashmla_2x_q8_typed<512, 4, 32, 3, true>(q, cache_q8, cache_scale, sel, sel_stride,
                                                             top_rows, kpool, 0, at, 0, rows, n_head,
                                                             eff_splits, scale, partial_o, partial_lse, out, st);
        } else {
            launch_flashmla_2x_q8_typed<512, 8, 32, 3, true>(q, cache_q8, cache_scale, sel, sel_stride,
                                                             top_rows, kpool, 0, at, 0, rows, n_head,
                                                             eff_splits, scale, partial_o, partial_lse, out, st);
        }
        return;
    }
    dsa_flashmla_generic_q8_kernel<<<dim3(unsigned(n_head), unsigned(rows)), 256, 0, st>>>(
        q, cache_q8, cache_scale, sel, sel_stride, top_rows, kpool, 0, at, 0, rank, n_head, scale, out, true);
}

void dsa_attend_prefill_h100_q8(void* blas, const float* q, const int8_t* cache_q8, const uint16_t* cache_scale,
                                const int32_t* sel, int sel_stride, int top_rows, int kpool, int64_t pos,
                                int rows, int dense_rows, float* keys_scratch, size_t keys_scratch_floats,
                                float* score_scratch, size_t score_scratch_floats, float* out,
                                int rank, int n_head, float scale, void* stream, int mode) {
    (void) blas;
    (void) score_scratch;
    (void) score_scratch_floats;
    (void) mode;
    if (rows <= 0) return;
    ensure_smem_attrs();
    cudaStream_t st = cs(stream);

    if (rank == 512) {
        int splits = 1;
        if (rows < 132 && keys_scratch != nullptr) {
            const int head_blocks = (n_head <= 32) ? 1 : (n_head + 63) / 64;
            const int want = std::max(1, std::min(16, 132 / std::max(1, rows * head_blocks)));
            if (want > 1 &&
                keys_scratch_floats >= dsa_attend_decode_scratch_floats(rows, n_head, rank, want)) {
                splits = want;
            }
        }
        float* partial_o = (splits > 1) ? keys_scratch : nullptr;
        float* partial_lse =
            (splits > 1) ? (keys_scratch + size_t(rows) * n_head * splits * rank) : nullptr;
        if (n_head <= 32) {
            if (splits > 1) {
                launch_flashmla_2x_q8_typed<512, 4, 32, 3, false, false>(q, cache_q8, cache_scale, sel, sel_stride,
                                                                         top_rows, kpool, (long long) pos, nullptr,
                                                                         dense_rows, rows, n_head, splits, scale,
                                                                         partial_o, partial_lse, out, st);
            } else {
                launch_flashmla_2x_q8_typed<512, 4, 48, 2, false, true>(q, cache_q8, cache_scale, sel, sel_stride,
                                                                        top_rows, kpool, (long long) pos, nullptr,
                                                                        dense_rows, rows, n_head, 1, scale, nullptr,
                                                                        nullptr, out, st);
            }
        } else {
            if (splits > 1) {
                launch_flashmla_2x_q8_typed<512, 8, 32, 3, false, false>(q, cache_q8, cache_scale, sel, sel_stride,
                                                                         top_rows, kpool, (long long) pos, nullptr,
                                                                         dense_rows, rows, n_head, splits, scale,
                                                                         partial_o, partial_lse, out, st);
            } else {
                launch_flashmla_2x_q8_typed<512, 8, 48, 2, false, true>(q, cache_q8, cache_scale, sel, sel_stride,
                                                                        top_rows, kpool, (long long) pos, nullptr,
                                                                        dense_rows, rows, n_head, 1, scale, nullptr,
                                                                        nullptr, out, st);
            }
        }
        return;
    }
    dsa_flashmla_generic_q8_kernel<<<dim3(unsigned(n_head), unsigned(rows)), 256, 0, st>>>(
        q, cache_q8, cache_scale, sel, sel_stride, top_rows, kpool, (long long) pos, nullptr, dense_rows,
        rank, n_head, scale, out, false);
}

}  // namespace strata::poly
