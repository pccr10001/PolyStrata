// src/poly/kda_mma.cu - H100-optimized Key-gated Delta Attention (KDA) kernels for GLM 5.3 Flash.
//
// Exact KDA recurrence (matching src/poly/kernels.cu:684-812):
//   qn = q / sqrt(sum(q^2) + 1e-6f) * (1 / sqrt(hd))
//   kn = k / sqrt(sum(k^2) + 1e-6f)
//   g_t[i] = lower_bound / (1 + exp(g1[t, i] * a[h]))          (<= 0 when lower_bound <= 0)
//   decay_t[i] = exp(g_t[i])                                   (in (0, 1])
//   beta_t = sigmoid(beta[t, h])
//   sk[j] = sum_i (s[h, j, i] * decay_t[i]) * kn[i]
//   d[j]  = (v[j] - sk[j]) * beta_t
//   s_new[h, j, i] = s[h, j, i] * decay_t[i] + kn[i] * d[j]
//   o[j]  = sum_i s_new[h, j, i] * qn[i]
//   out[t, h, j] = o[j] / sqrt(mean(o^2) + norm_eps) * o_norm[j] * sigmoid(g2[t, h, j])
//
// Layout:
//   qkv : [3, rows, n_head, hd]   (q plane, k plane, v plane)
//   g1  : [rows, n_head, hd]
//   a   : [n_head]
//   beta: [rows, n_head]
//   s   : [n_head, hd, hd]        (row-major [V, K]: s[(h * hd + j) * hd + i])
//   g2  : [rows, n_head, hd]
//   o_norm: [hd]
//   out : [rows, n_head, hd]
#include "kda_mma.hpp"

#include "../kernels/cuda/gdn_mma_helpers.cuh"
#include "strata/kernels/pdl.hpp"

#if !defined(__HIPCC__) && defined(__CUDACC__)
#include <cooperative_groups.h>
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int KDA_D = 128;
constexpr int WARP = 32;

__device__ __forceinline__ float kda_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

template <int LANES>
__device__ __forceinline__ float subwarp_sum(float x) {
#pragma unroll
    for (int o = LANES / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

// Sparse 64-bit snapshot addressing: if bit `row` of `snap_bits` is set, returns
// `snap + popcount(lower bits) * stride`; otherwise nullptr.
__device__ __forceinline__ float* snap_of64(float* snap, size_t stride, uint64_t snap_bits, int row) {
    if (!snap || row >= 64) return nullptr;
    const uint64_t bit = 1ull << row;
    if ((snap_bits & bit) == 0ull) return nullptr;
    return snap + size_t(__popcll(snap_bits & (bit - 1ull))) * stride;
}

// ============================================================================
// Device capability cache
// ============================================================================

struct KdaDeviceInfo {
    int major = 0;
    int minor = 0;
    int multiprocessors = 0;
    size_t shared_bytes = 0;
    bool valid = false;
};

const KdaDeviceInfo& kda_device_info(int device) {
    static KdaDeviceInfo info[GGML_CUDA_MAX_DEVICES];
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[device], [device] {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        info[device] = {prop.major, prop.minor, prop.multiProcessorCount,
                        size_t(prop.sharedMemPerBlockOptin), true};
    });
    return info[device];
}

// Check if a kernel binary supports sm_90+ hardware features (clusters / PDL) on the current device.
bool kernel_sm90_ok(const void* kernel, int device) {
    const auto& info = kda_device_info(device);
    if (!info.valid || info.major < 9) return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, kernel) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
}

// ============================================================================
// Part 1: Overflow-Free Chunked Tensor-Core WY KDA Prefill
// ============================================================================

#if defined(AMPERE_MMA_AVAILABLE)
using namespace ggml_cuda_mma;
using bf16 = nv_bfloat16;
using acc = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#else
using bf16 = nv_bfloat16;
#endif

// BF16 hi+lo swizzled SMEM matrix (matches strata/src/kernels/cuda/gdn_mma.cu).
template <int R, int Col>
struct KdaMatrix {
    bf16 hi[R * Col];
    bf16 lo[R * Col];

    static __device__ __forceinline__ int index(int r, int c) {
        return 2 * ggml_cuda_mma::swizzle<Col / 2, nv_bfloat162>(r * (Col / 2) + (c >> 1), r) + (c & 1);
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const int i = index(r, c);
        const nv_bfloat162 h = __float22bfloat162_rn(x);
        const float2 rounded = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162*>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162*>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i] = h;
        lo[i] = __float2bfloat16(x - __bfloat162float(h));
    }
};

#if defined(AMPERE_MMA_AVAILABLE)
template <class tile_t, bool TRANS, int R, int Col>
__device__ __forceinline__ tile_t kda_load(const KdaMatrix<R, Col>& m, int row, int col, bool low) {
    tile_t t;
    const auto* packed = reinterpret_cast<const nv_bfloat162*>(low ? m.lo : m.hi);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<Col / 2>(t, packed, col * (Col / 2) + (row >> 1));
    } else {
        load_ldmatrix_swizzled<Col / 2>(t, packed, row * (Col / 2) + (col >> 1));
    }
    return t;
}

// BF16 hi+lo exact product: preserves both first-order residual terms (al*bh + ah*bl + ah*bh).
// Convention (matches gdn_mma.cu):
//   TA=false, TB=false: C += A * B^T
//   TA=false, TB=true : C += A * B
//   TA=true,  TB=true : C += A^T * B
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void kda_product(acc& c, const KdaMatrix<AR, AC>& a, const KdaMatrix<BR, BC>& b,
                                            int row, int col) {
#pragma unroll 2
    for (int k = 0; k < K; k += 16) {
        const auto ah = kda_load<a_tile, TA>(a, row, k, false);
        const auto al = kda_load<a_tile, TA>(a, row, k, true);
        const auto bh = kda_load<b_tile, TB>(b, col, k, false);
        const auto bl = kda_load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int Col>
__device__ __forceinline__ void kda_store_tile(KdaMatrix<R, Col>& m, const acc& x, int r, int c) {
#pragma unroll
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
}
#endif

// Shared-memory workspace for chunked WY KDA prefill.
// Non-overlapping phases are unioned to fit H100 opt-in SMEM (227 KB/SM):
//   C=32, V=32 -> ~104.6 KB (2 blocks/SM)
//   C=32, V=64 -> ~120.6 KB (1 block/SM)
//   C=64, V=32 -> ~208.8 KB (1 block/SM)
//   C=64, V=64 -> ~224.8 KB (1 block/SM, 230144 <= 232448 bytes)
template <int C, int V>
struct alignas(128) KdaChunkShared {
    static_assert(V <= KDA_D / 2, "V must be <= D/2 for qn/(delta,solved) union");
    // qn is live in Phases 1..3b-prep; replaced by (delta, solved) in Phases 3b-mma..5.
    union {
        float qn[C * KDA_D];
        struct {
            KdaMatrix<C, V> delta;
            KdaMatrix<C, V> solved;
        } ds;
    } qn_ds;

    float kn[C * KDA_D];
    float G[C * KDA_D];

    KdaMatrix<C, C> p;
    KdaMatrix<C, C> inverse;

    union {
        // Phases 1..3a: lower A matrix + temporary gamma (Phase 2a) or offdiag MMA tiles (Phase 2b)
        struct {
            float lower[C * C];
            union {
                float gamma[C * KDA_D];
                // Phase 2b-1: all (C/16) intra-16 off-diagonal 8x8 blocks simultaneously via stacked [q;k] 16x8 MMA!
                struct {
                    KdaMatrix<16, KDA_D> qk8[C / 16];      // C=32: 16 KB | C=64: 32 KB
                    KdaMatrix<C / 2, KDA_D> kref8;         // C=32:  8 KB | C=64: 16 KB
                } diag8;                                   // C=32: 24 KB | C=64: 48 KB
                // Phase 2b-2: inter-16 off-diagonal 16x16 sub-blocks
                struct {
                    KdaMatrix<16, KDA_D> q_sub;
                    KdaMatrix<16, KDA_D> k_sub;
                    KdaMatrix<C - 16, KDA_D> k_ref;
                } offdiag;                                 // C=32: 24 KB | C=64: 40 KB
                // Combined C=32 single-pass offdiag + diag8 (warps 0..3: 16x16, warps 4..5: two 8x8s)
                struct {
                    KdaMatrix<16, KDA_D> q_sub;            //  8 KB
                    KdaMatrix<16, KDA_D> k_sub;            //  8 KB
                    KdaMatrix<16, KDA_D> k_ref;            //  8 KB
                    KdaMatrix<16, KDA_D> qk8[2];           // 16 KB
                    KdaMatrix<16, KDA_D> kref8;            //  8 KB
                } off32;                                   // 48 KB (fits in 52 KB + 108.6 KB total for C32_V32!)
            } p2;
        } intra;
        // Phase 3b: dual Q_tilde + K_tilde + S^T for fused QS+KS sharing state ldmatrix loads!
        struct {
            KdaMatrix<KDA_D, V> state;
            KdaMatrix<C, KDA_D> q_tilde;
            KdaMatrix<C, KDA_D> k_tilde;
        } proj;
        // Phase 5: K_hat for S^T += K_hat^T @ U
        KdaMatrix<C, KDA_D> k_hat;
    } work;

    float beta[C];
    float chunk_decay[KDA_D];
};

#if defined(AMPERE_MMA_AVAILABLE)
// Fused dual product: loads B (state) ONCE per K=16 step and multiplies against BOTH A1 (Q_tilde) and A2 (K_tilde).
template <int K, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void kda_product_dual_btrans(
    acc& c1, acc& c2,
    const KdaMatrix<AR, AC>& a1, const KdaMatrix<AR, AC>& a2,
    const KdaMatrix<BR, BC>& b, int row, int col) {
#pragma unroll 2
    for (int k = 0; k < K; k += 16) {
        const auto bh = kda_load<b_tile, true>(b, col, k, false);
        const auto bl = kda_load<b_tile, true>(b, col, k, true);
        const auto a1h = kda_load<a_tile, false>(a1, row, k, false);
        const auto a1l = kda_load<a_tile, false>(a1, row, k, true);
        mma(c1, a1l, bh);
        mma(c1, a1h, bl);
        mma(c1, a1h, bh);
        const auto a2h = kda_load<a_tile, false>(a2, row, k, false);
        const auto a2l = kda_load<a_tile, false>(a2, row, k, true);
        mma(c2, a2l, bh);
        mma(c2, a2h, bl);
        mma(c2, a2h, bh);
    }
}
#endif

// Overflow-free chunked Tensor-Core WY KDA prefill kernel.
// Grid: n_head * (128 / V) blocks, Block: dim3(32, WARPS) (256 or 512 threads).
// Writes pre-norm outputs `o` into `out` and updates recurrent state `s` in place.
template <int C, int V, int WARPS = 8, int MIN_BLOCKS = 1>
static __global__ __launch_bounds__(32 * WARPS, MIN_BLOCKS) void kda_chunk_mma_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ g1,
    const float* __restrict__ a,
    const float* __restrict__ beta,
    float* __restrict__ s_global,
    float* __restrict__ out,
    int n_head,
    int rows,
    float lower_bound) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int D = KDA_D;
    constexpr int THREADS = 32 * WARPS;
    constexpr int N = 8;
    static_assert(C == 32 || C == 64, "C must be 32 or 64");
    static_assert(V == 32 || V == 64, "V must be 32 or 64");
    static_assert(WARPS == 8 || WARPS == 16, "WARPS must be 8 or 16");
    static_assert((D % V) == 0 && (V % N) == 0, "invalid V tile");

    extern __shared__ __align__(128) unsigned char smem_bytes[];
    auto& sm = *reinterpret_cast<KdaChunkShared<C, V>*>(smem_bytes);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * WARP + lane;

    constexpr int SLICES = D / V;
    const int slice = blockIdx.x % SLICES;
    const int h = blockIdx.x / SLICES;
    const int v0 = slice * V;

    const size_t d_inner = size_t(n_head) * D;
    const size_t plane = d_inner * size_t(rows);
    const size_t head_off = size_t(h) * D;
    const size_t soff = size_t(h) * D * D;

    const float* q_base = qkv + head_off;
    const float* k_base = qkv + plane + head_off;
    const float* v_base = qkv + 2 * plane + head_off + v0;
    const float* g1_base = g1 + head_off;
    const float* beta_base = beta + h;
    float* out_base = out + head_off + v0;
    const float a_h = a[h];
    constexpr float INV_SQRT_D = 0.08838834764831844f;  // 1 / sqrt(128)

    // Load initial recurrent state S^T [D, V] into FP32 MMA register tiles.
    // Global layout is s[(h * D + j) * D + i], where j = value dim, i = key dim.
    constexpr int STATE_TILES = (D / 16) * (V / N);
    constexpr int PER_WARP = STATE_TILES / WARPS;
    static_assert(STATE_TILES % WARPS == 0, "state tiles must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = s_global[soff + size_t(v0 + c + acc::get_j(i)) * D + (r + acc::get_i(i))];
        }
    }

    constexpr int OUT_TILES = (C / 16) * (V / N);
    constexpr int OUT_PER_WARP = (OUT_TILES + WARPS - 1) / WARPS;

    for (int t0 = 0; t0 < rows; t0 += C) {
        const int valid = min(C, rows - t0);

        // ====================================================================
        // Phase 1: Batched global loads of q, k, g1, beta; L2-norm; compute g & gamma;
        //          2-way parallel prefix sum G along token axis.
        // ====================================================================
        float4* qn_f4 = reinterpret_cast<float4*>(sm.qn_ds.qn);
        float4* kn_f4 = reinterpret_cast<float4*>(sm.kn);
        float4* G_f4 = reinterpret_cast<float4*>(sm.G);
        float4* gamma_f4 = reinterpret_cast<float4*>(sm.work.intra.p2.gamma);

        // Batch global loads 2 tokens at a time to overlap HBM3/L2 latency with norm+expf!
        constexpr int STEPS = C / WARPS;
        for (int step = 0; step < STEPS; step += 2) {
            const int ta = warp + step * WARPS;
            const int tb = ta + WARPS;
            float4 qa = make_float4(0, 0, 0, 0), ka = make_float4(0, 0, 0, 0), ga = make_float4(0, 0, 0, 0);
            float4 qb = make_float4(0, 0, 0, 0), kb = make_float4(0, 0, 0, 0), gb = make_float4(0, 0, 0, 0);
            float ba = 0.0f, bb = 0.0f;
            if (ta < valid) {
                const size_t off_a = size_t(t0 + ta) * d_inner;
                qa = *reinterpret_cast<const float4*>(q_base + off_a + 4 * lane);
                ka = *reinterpret_cast<const float4*>(k_base + off_a + 4 * lane);
                ga = *reinterpret_cast<const float4*>(g1_base + off_a + 4 * lane);
                if (lane == 0) ba = beta_base[size_t(t0 + ta) * n_head];
            }
            if (tb < valid) {
                const size_t off_b = size_t(t0 + tb) * d_inner;
                qb = *reinterpret_cast<const float4*>(q_base + off_b + 4 * lane);
                kb = *reinterpret_cast<const float4*>(k_base + off_b + 4 * lane);
                gb = *reinterpret_cast<const float4*>(g1_base + off_b + 4 * lane);
                if (lane == 0) bb = beta_base[size_t(t0 + tb) * n_head];
            }

            // Interleaved warp_sum of qa, ka, qb, kb (hides SHFL latency 4x!).
            float qsa = qa.x * qa.x + qa.y * qa.y + qa.z * qa.z + qa.w * qa.w;
            float ksa = ka.x * ka.x + ka.y * ka.y + ka.z * ka.z + ka.w * ka.w;
            float qsb = qb.x * qb.x + qb.y * qb.y + qb.z * qb.z + qb.w * qb.w;
            float ksb = kb.x * kb.x + kb.y * kb.y + kb.z * kb.z + kb.w * kb.w;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qsa += __shfl_xor_sync(0xffffffffu, qsa, off, 32);
                ksa += __shfl_xor_sync(0xffffffffu, ksa, off, 32);
                qsb += __shfl_xor_sync(0xffffffffu, qsb, off, 32);
                ksb += __shfl_xor_sync(0xffffffffu, ksb, off, 32);
            }

            const int da = ta * 32 + lane;
            const int db = tb * 32 + lane;
            if (ta < valid) {
                const float qsc = rsqrtf(qsa + 1e-6f) * INV_SQRT_D;
                const float ksc = rsqrtf(ksa + 1e-6f);
                qn_f4[da] = make_float4(qa.x * qsc, qa.y * qsc, qa.z * qsc, qa.w * qsc);
                kn_f4[da] = make_float4(ka.x * ksc, ka.y * ksc, ka.z * ksc, ka.w * ksc);
                const float gx = __fdividef(lower_bound, 1.0f + __expf(ga.x * a_h));
                const float gy = __fdividef(lower_bound, 1.0f + __expf(ga.y * a_h));
                const float gz = __fdividef(lower_bound, 1.0f + __expf(ga.z * a_h));
                const float gw = __fdividef(lower_bound, 1.0f + __expf(ga.w * a_h));
                G_f4[da] = make_float4(gx, gy, gz, gw);
                gamma_f4[da] = make_float4(__expf(gx), __expf(gy), __expf(gz), __expf(gw));
                if (lane == 0) sm.beta[ta] = kda_sigmoid(ba);
            } else {
                qn_f4[da] = make_float4(0, 0, 0, 0);
                kn_f4[da] = make_float4(0, 0, 0, 0);
                G_f4[da] = make_float4(0, 0, 0, 0);
                gamma_f4[da] = make_float4(1, 1, 1, 1);
                if (lane == 0) sm.beta[ta] = 0.0f;
            }
            if (tb < valid) {
                const float qsc = rsqrtf(qsb + 1e-6f) * INV_SQRT_D;
                const float ksc = rsqrtf(ksb + 1e-6f);
                qn_f4[db] = make_float4(qb.x * qsc, qb.y * qsc, qb.z * qsc, qb.w * qsc);
                kn_f4[db] = make_float4(kb.x * ksc, kb.y * ksc, kb.z * ksc, kb.w * ksc);
                const float gx = __fdividef(lower_bound, 1.0f + __expf(gb.x * a_h));
                const float gy = __fdividef(lower_bound, 1.0f + __expf(gb.y * a_h));
                const float gz = __fdividef(lower_bound, 1.0f + __expf(gb.z * a_h));
                const float gw = __fdividef(lower_bound, 1.0f + __expf(gb.w * a_h));
                G_f4[db] = make_float4(gx, gy, gz, gw);
                gamma_f4[db] = make_float4(__expf(gx), __expf(gy), __expf(gz), __expf(gw));
                if (lane == 0) sm.beta[tb] = kda_sigmoid(bb);
            } else {
                qn_f4[db] = make_float4(0, 0, 0, 0);
                kn_f4[db] = make_float4(0, 0, 0, 0);
                G_f4[db] = make_float4(0, 0, 0, 0);
                gamma_f4[db] = make_float4(1, 1, 1, 1);
                if (lane == 0) sm.beta[tb] = 0.0f;
            }
        }
        // Simultaneously zero P (hi+lo) and lower (strictly-lower A).
        {
            uint32_t* p_u32 = reinterpret_cast<uint32_t*>(&sm.p);
            constexpr int P_WORDS = (sizeof(sm.p)) / sizeof(uint32_t);
#pragma unroll
            for (int i = tid; i < P_WORDS; i += THREADS) p_u32[i] = 0u;
#pragma unroll
            for (int i = tid; i < C * C; i += THREADS) sm.work.intra.lower[i] = 0.0f;
        }
        __syncthreads();

        // Parallel inclusive prefix sum G[t][d] across all THREADS threads!
        if constexpr (WARPS == 8) {
            constexpr int HALF_C = C / 2;
            const int d = tid & 127;
            const int half = tid >> 7;
            const int t_start = half * HALF_C;
            float acc_g = 0.0f;
#pragma unroll 4
            for (int t = 0; t < HALF_C; ++t) {
                acc_g += sm.G[(t_start + t) * D + d];
                sm.G[(t_start + t) * D + d] = acc_g;
            }
            __syncthreads();
            if (half == 1) {
                const float carry = sm.G[(HALF_C - 1) * D + d];
#pragma unroll 4
                for (int t = HALF_C; t < C; ++t) {
                    sm.G[t * D + d] += carry;
                }
            }
            __syncthreads();
            if (tid < D) {
                sm.chunk_decay[tid] = __expf(sm.G[(valid - 1) * D + tid]);
            }
            __syncthreads();
        } else {  // WARPS == 16: 4-way parallel scan (512 = 4 * 128)!
            // sm.inverse is unused during Phase 1 -> stash the 3 segment totals there (zero extra SMEM!).
            float* seg_sum = reinterpret_cast<float*>(&sm.inverse);
            constexpr int SEG = C / 4;
            const int d = tid & 127;
            const int q = tid >> 7;  // 0..3
            const int t_start = q * SEG;
            float acc_g = 0.0f;
#pragma unroll 4
            for (int t = 0; t < SEG; ++t) {
                acc_g += sm.G[(t_start + t) * D + d];
                sm.G[(t_start + t) * D + d] = acc_g;
            }
            if (q < 3) seg_sum[q * D + d] = acc_g;
            __syncthreads();
            if (q > 0) {
                float carry = seg_sum[0 * D + d];
                if (q >= 2) carry += seg_sum[1 * D + d];
                if (q >= 3) carry += seg_sum[2 * D + d];
#pragma unroll 4
                for (int t = 0; t < SEG; ++t) {
                    sm.G[(t_start + t) * D + d] += carry;
                }
            }
            __syncthreads();
            if (tid < D) {
                sm.chunk_decay[tid] = __expf(sm.G[(valid - 1) * D + tid]);
            }
            __syncthreads();
        }

        // ====================================================================
        // Phase 2a: Diagonal 8x8 triangles of A and P (ZERO expf, ZERO overflow)!
        // ====================================================================
        if constexpr (WARPS == 16 && C == 32) {
            // 16 warps = 32 half-warps of 16 lanes -> ALL 32 rows in ONE pass with 2 float4s/lane!
            const int hw = lane >> 4;
            const int l16 = lane & 15;
            const int b_base = ((warp >> 3) * 2 + hw) * 8;
            const int r_loc = warp & 7;
            const int R = b_base + r_loc;

            const float4 qr0 = qn_f4[R * 32 + l16];
            const float4 qr1 = qn_f4[R * 32 + l16 + 16];
            const float4 kr0 = kn_f4[R * 32 + l16];
            const float4 kr1 = kn_f4[R * 32 + l16 + 16];
            const float beta_R = sm.beta[R];
            float4 e0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 e1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            for (int c_hi = r_loc; c_hi >= 0; c_hi -= 4) {
                const int cnt = min(4, c_hi + 1);
                float p_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < cnt) {
                        const int c_loc = c_hi - u;
                        const int Ct = b_base + c_loc;
                        const float4 kc0 = kn_f4[Ct * 32 + l16];
                        const float4 kc1 = kn_f4[Ct * 32 + l16 + 16];
                        float pv = fmaf(qr0.x * e0.x, kc0.x, fmaf(qr0.y * e0.y, kc0.y,
                                   fmaf(qr0.z * e0.z, kc0.z, (qr0.w * e0.w) * kc0.w)));
                        pv = fmaf(qr1.x * e1.x, kc1.x, fmaf(qr1.y * e1.y, kc1.y,
                             fmaf(qr1.z * e1.z, kc1.z, fmaf(qr1.w * e1.w, kc1.w, pv))));
                        p_loc[u] = pv;
                        if (c_loc < r_loc) {
                            float av = fmaf(kr0.x * e0.x, kc0.x, fmaf(kr0.y * e0.y, kc0.y,
                                       fmaf(kr0.z * e0.z, kc0.z, (kr0.w * e0.w) * kc0.w)));
                            av = fmaf(kr1.x * e1.x, kc1.x, fmaf(kr1.y * e1.y, kc1.y,
                                 fmaf(kr1.z * e1.z, kc1.z, fmaf(kr1.w * e1.w, kc1.w, av))));
                            a_loc[u] = av;
                        }
                        if (c_loc > 0) {
                            const float4 gm0 = gamma_f4[Ct * 32 + l16];
                            const float4 gm1 = gamma_f4[Ct * 32 + l16 + 16];
                            e0.x *= gm0.x; e0.y *= gm0.y; e0.z *= gm0.z; e0.w *= gm0.w;
                            e1.x *= gm1.x; e1.y *= gm1.y; e1.z *= gm1.z; e1.w *= gm1.w;
                        }
                    }
                }
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        p_loc[u] += __shfl_xor_sync(0xffffffffu, p_loc[u], off, 32);
                        a_loc[u] += __shfl_xor_sync(0xffffffffu, a_loc[u], off, 32);
                    }
                }
                if (l16 == 0 && R < valid) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < cnt) {
                            const int c_loc = c_hi - u;
                            const int Ct = b_base + c_loc;
                            sm.p.store(R, Ct, p_loc[u]);
                            if (c_loc < r_loc) sm.work.intra.lower[R * C + Ct] = a_loc[u] * beta_R;
                        }
                    }
                }
            }
        } else {
            // 8-lane quarter-warp per row:
            //   WARPS=8,  C=32: 1 pass (4 triangles simultaneously per warp)
            //   WARPS=8,  C=64: 2 passes (4 triangles per pass)
            //   WARPS=16, C=64: 1 pass (all 8 triangles simultaneously across 16 warps!)
            const int qw = lane >> 3;
            const int l8 = lane & 7;
            constexpr int N_PASSES = (C / 32) / (WARPS / 8);
            const int warp_half = (WARPS == 16) ? (warp >> 3) : 0;
            const int warp_row = warp & 7;
#pragma unroll 1
            for (int pass = 0; pass < N_PASSES; ++pass) {
                const int group32 = (WARPS == 16) ? warp_half : pass;
                if (WARPS == 8 && pass * 32 >= valid) break;
                const int b_base = (group32 * 4 + qw) * 8;
                const int r_loc = (pass == 0) ? warp_row : (7 - warp_row);
                const int R = b_base + r_loc;

                const float4 qr0 = qn_f4[R * 32 + l8];
                const float4 qr1 = qn_f4[R * 32 + l8 + 8];
                const float4 qr2 = qn_f4[R * 32 + l8 + 16];
                const float4 qr3 = qn_f4[R * 32 + l8 + 24];
                const float4 kr0 = kn_f4[R * 32 + l8];
                const float4 kr1 = kn_f4[R * 32 + l8 + 8];
                const float4 kr2 = kn_f4[R * 32 + l8 + 16];
                const float4 kr3 = kn_f4[R * 32 + l8 + 24];
                const float beta_R = sm.beta[R];
                float4 e0 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                float4 e1 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                float4 e2 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                float4 e3 = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

                for (int c_hi = r_loc; c_hi >= 0; c_hi -= 4) {
                    const int cnt = min(4, c_hi + 1);
                    float p_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float a_loc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if (u < cnt) {
                            const int c_loc = c_hi - u;
                            const int Ct = b_base + c_loc;
                            const float4 kc0 = kn_f4[Ct * 32 + l8];
                            const float4 kc1 = kn_f4[Ct * 32 + l8 + 8];
                            const float4 kc2 = kn_f4[Ct * 32 + l8 + 16];
                            const float4 kc3 = kn_f4[Ct * 32 + l8 + 24];

                            float pv = fmaf(qr0.x * e0.x, kc0.x, fmaf(qr0.y * e0.y, kc0.y,
                                       fmaf(qr0.z * e0.z, kc0.z, (qr0.w * e0.w) * kc0.w)));
                            pv = fmaf(qr1.x * e1.x, kc1.x, fmaf(qr1.y * e1.y, kc1.y,
                                 fmaf(qr1.z * e1.z, kc1.z, fmaf(qr1.w * e1.w, kc1.w, pv))));
                            pv = fmaf(qr2.x * e2.x, kc2.x, fmaf(qr2.y * e2.y, kc2.y,
                                 fmaf(qr2.z * e2.z, kc2.z, fmaf(qr2.w * e2.w, kc2.w, pv))));
                            pv = fmaf(qr3.x * e3.x, kc3.x, fmaf(qr3.y * e3.y, kc3.y,
                                 fmaf(qr3.z * e3.z, kc3.z, fmaf(qr3.w * e3.w, kc3.w, pv))));
                            p_loc[u] = pv;

                            if (c_loc < r_loc) {
                                float av = fmaf(kr0.x * e0.x, kc0.x, fmaf(kr0.y * e0.y, kc0.y,
                                           fmaf(kr0.z * e0.z, kc0.z, (kr0.w * e0.w) * kc0.w)));
                                av = fmaf(kr1.x * e1.x, kc1.x, fmaf(kr1.y * e1.y, kc1.y,
                                     fmaf(kr1.z * e1.z, kc1.z, fmaf(kr1.w * e1.w, kc1.w, av))));
                                av = fmaf(kr2.x * e2.x, kc2.x, fmaf(kr2.y * e2.y, kc2.y,
                                     fmaf(kr2.z * e2.z, kc2.z, fmaf(kr2.w * e2.w, kc2.w, av))));
                                av = fmaf(kr3.x * e3.x, kc3.x, fmaf(kr3.y * e3.y, kc3.y,
                                     fmaf(kr3.z * e3.z, kc3.z, fmaf(kr3.w * e3.w, kc3.w, av))));
                                a_loc[u] = av;
                            }
                            if (c_loc > 0) {
                                const float4 gm0 = gamma_f4[Ct * 32 + l8];
                                const float4 gm1 = gamma_f4[Ct * 32 + l8 + 8];
                                const float4 gm2 = gamma_f4[Ct * 32 + l8 + 16];
                                const float4 gm3 = gamma_f4[Ct * 32 + l8 + 24];
                                e0.x *= gm0.x; e0.y *= gm0.y; e0.z *= gm0.z; e0.w *= gm0.w;
                                e1.x *= gm1.x; e1.y *= gm1.y; e1.z *= gm1.z; e1.w *= gm1.w;
                                e2.x *= gm2.x; e2.y *= gm2.y; e2.z *= gm2.z; e2.w *= gm2.w;
                                e3.x *= gm3.x; e3.y *= gm3.y; e3.z *= gm3.z; e3.w *= gm3.w;
                            }
                        }
                    }
#pragma unroll
                    for (int off = 4; off > 0; off >>= 1) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            p_loc[u] += __shfl_xor_sync(0xffffffffu, p_loc[u], off, 32);
                            a_loc[u] += __shfl_xor_sync(0xffffffffu, a_loc[u], off, 32);
                        }
                    }
                    if (l8 == 0 && R < valid) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (u < cnt) {
                                const int c_loc = c_hi - u;
                                const int Ct = b_base + c_loc;
                                sm.p.store(R, Ct, p_loc[u]);
                                if (c_loc < r_loc) {
                                    sm.work.intra.lower[R * C + Ct] = a_loc[u] * beta_R;
                                }
                            }
                        }
                    }
                }
            }
        }
        // Done reading work.intra.p2.gamma; sync before reusing work.intra.p2.{off32,diag8,offdiag}.
        __syncthreads();

        // ====================================================================
        // Phase 2b: ALL off-diagonal 8x8 AND 16x16 sub-blocks via pivot-factored
        //           BF16 hi+lo Tensor-Core MMA (ZERO overflow)!
        // ====================================================================
        const float2* qn_f2 = reinterpret_cast<const float2*>(sm.qn_ds.qn);
        const float2* kn_f2 = reinterpret_cast<const float2*>(sm.kn);
        const float2* G_f2 = reinterpret_cast<const float2*>(sm.G);

        if constexpr (C == 32) {
            // Single fused pass for C=32:
            //   - warps 0..3: 16x16 block [16..31] x [0..15] (pivot 15)
            //   - warp 4    :  8x8  block  [8..15] x  [0..7] (pivot  7, stacked [q;k]!)
            //   - warp 5    :  8x8  block [24..31] x [16..23] (pivot 23, stacked [q;k]!)
            if (valid > 8) {
                // Pack 8x8 off-diagonal operands for b=0 (pivot 7) and b=1 (pivot 23).
#pragma unroll 2
                for (int idx = tid; idx < 16 * 64; idx += THREADS) {
                    const int row16 = idx >> 6;          // 0..15 (0..7 -> b=0, 8..15 -> b=1)
                    const int b = row16 >> 3;            // 0 or 1
                    const int r8 = row16 & 7;            // 0..7
                    const int d2 = idx & 63;
                    const int pivot = b * 16 + 7;
                    const int R = b * 16 + 8 + r8;
                    const int Cref = b * 16 + r8;
                    if (R < valid) {
                        const float2 gR = G_f2[R * 64 + d2];
                        const float2 gp = G_f2[pivot * 64 + d2];
                        const float e0 = __expf(gR.x - gp.x);
                        const float e1 = __expf(gR.y - gp.y);
                        const float2 qv = qn_f2[R * 64 + d2];
                        const float2 kv = kn_f2[R * 64 + d2];
                        sm.work.intra.p2.off32.qk8[b].store2(r8,     d2 << 1, make_float2(qv.x * e0, qv.y * e1));
                        sm.work.intra.p2.off32.qk8[b].store2(r8 + 8, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    } else {
                        sm.work.intra.p2.off32.qk8[b].store2(r8,     d2 << 1, make_float2(0.0f, 0.0f));
                        sm.work.intra.p2.off32.qk8[b].store2(r8 + 8, d2 << 1, make_float2(0.0f, 0.0f));
                    }
                    if (pivot < valid) {
                        const float2 gp = G_f2[pivot * 64 + d2];
                        const float2 gc = G_f2[Cref * 64 + d2];
                        const float e0 = __expf(gp.x - gc.x);
                        const float e1 = __expf(gp.y - gc.y);
                        const float2 kv = kn_f2[Cref * 64 + d2];
                        sm.work.intra.p2.off32.kref8.store2(row16, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    } else {
                        sm.work.intra.p2.off32.kref8.store2(row16, d2 << 1, make_float2(0.0f, 0.0f));
                    }
                }
                // Pack 16x16 off-diagonal operands [16..31] x [0..15] (pivot 15) if valid > 16.
                if (valid > 16) {
#pragma unroll 2
                    for (int idx = tid; idx < 16 * 64; idx += THREADS) {
                        const int r = idx >> 6;
                        const int d2 = idx & 63;
                        const int R = 16 + r;
                        const float2 gp = G_f2[15 * 64 + d2];
                        if (R < valid) {
                            const float2 gR = G_f2[R * 64 + d2];
                            const float e0 = __expf(gR.x - gp.x);
                            const float e1 = __expf(gR.y - gp.y);
                            const float2 qv = qn_f2[R * 64 + d2];
                            const float2 kv = kn_f2[R * 64 + d2];
                            sm.work.intra.p2.off32.q_sub.store2(r, d2 << 1, make_float2(qv.x * e0, qv.y * e1));
                            sm.work.intra.p2.off32.k_sub.store2(r, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                        } else {
                            sm.work.intra.p2.off32.q_sub.store2(r, d2 << 1, make_float2(0.0f, 0.0f));
                            sm.work.intra.p2.off32.k_sub.store2(r, d2 << 1, make_float2(0.0f, 0.0f));
                        }
                        const float2 gc = G_f2[r * 64 + d2];
                        const float e0 = __expf(gp.x - gc.x);
                        const float e1 = __expf(gp.y - gc.y);
                        const float2 kv = kn_f2[r * 64 + d2];
                        sm.work.intra.p2.off32.k_ref.store2(r, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    }
                }
                __syncthreads();

                // Execute all 6 MMA tiles in parallel across warps 0..5!
                if (warp < 4 && valid > 16) {
                    const bool is_a = (warp < 2);
                    const int c = (warp & 1) * N;
                    acc x;
                    if (is_a) {
                        kda_product<D, false, false>(x, sm.work.intra.p2.off32.k_sub, sm.work.intra.p2.off32.k_ref, 0, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int rr = 16 + acc::get_i(i);
                            const int cc = c + acc::get_j(i);
                            if (rr < valid) sm.work.intra.lower[rr * C + cc] = x.x[i] * sm.beta[rr];
                        }
                    } else {
                        kda_product<D, false, false>(x, sm.work.intra.p2.off32.q_sub, sm.work.intra.p2.off32.k_ref, 0, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; i += 2) {
                            const int rr = 16 + acc::get_i(i);
                            const int cc = c + acc::get_j(i);
                            if (rr < valid) sm.p.store2(rr, cc, make_float2(x.x[i], x.x[i + 1]));
                        }
                    }
                } else if (warp == 4 || (warp == 5 && valid > 24)) {
                    const int b = warp - 4;
                    acc x;
                    kda_product<D, false, false>(x, sm.work.intra.p2.off32.qk8[b], sm.work.intra.p2.off32.kref8, 0, b * 8);
                    const int r_row = b * 16 + 8 + acc::get_i(0);  // rows 0..7 -> P, rows 8..15 -> A_raw!
                    const int c_col = b * 16 + acc::get_j(0);
                    if (r_row < valid) {
                        sm.p.store2(r_row, c_col, make_float2(x.x[0], x.x[1]));
                        const float bt = sm.beta[r_row];
                        sm.work.intra.lower[r_row * C + c_col]     = x.x[2] * bt;
                        sm.work.intra.lower[r_row * C + c_col + 1] = x.x[3] * bt;
                    }
                }
                __syncthreads();
            }
        } else {  // C == 64
            // Step 1: All four 8x8 off-diagonal blocks simultaneously via stacked [q;k] 16x8 MMA (warps 0..3)!
            if (valid > 8) {
#pragma unroll 2
                for (int idx = tid; idx < 32 * 64; idx += THREADS) {
                    const int row32 = idx >> 6;          // 0..31 (4 blocks of 8 rows)
                    const int b = row32 >> 3;            // 0..3
                    const int r8 = row32 & 7;            // 0..7
                    const int d2 = idx & 63;
                    const int pivot = b * 16 + 7;
                    const int R = b * 16 + 8 + r8;
                    const int Cref = b * 16 + r8;
                    if (R < valid) {
                        const float2 gR = G_f2[R * 64 + d2];
                        const float2 gp = G_f2[pivot * 64 + d2];
                        const float e0 = __expf(gR.x - gp.x);
                        const float e1 = __expf(gR.y - gp.y);
                        const float2 qv = qn_f2[R * 64 + d2];
                        const float2 kv = kn_f2[R * 64 + d2];
                        sm.work.intra.p2.diag8.qk8[b].store2(r8,     d2 << 1, make_float2(qv.x * e0, qv.y * e1));
                        sm.work.intra.p2.diag8.qk8[b].store2(r8 + 8, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    } else {
                        sm.work.intra.p2.diag8.qk8[b].store2(r8,     d2 << 1, make_float2(0.0f, 0.0f));
                        sm.work.intra.p2.diag8.qk8[b].store2(r8 + 8, d2 << 1, make_float2(0.0f, 0.0f));
                    }
                    if (pivot < valid) {
                        const float2 gp = G_f2[pivot * 64 + d2];
                        const float2 gc = G_f2[Cref * 64 + d2];
                        const float e0 = __expf(gp.x - gc.x);
                        const float e1 = __expf(gp.y - gc.y);
                        const float2 kv = kn_f2[Cref * 64 + d2];
                        sm.work.intra.p2.diag8.kref8.store2(row32, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    } else {
                        sm.work.intra.p2.diag8.kref8.store2(row32, d2 << 1, make_float2(0.0f, 0.0f));
                    }
                }
                __syncthreads();
                if (warp < 4 && (warp * 16 + 8) < valid) {
                    const int b = warp;
                    acc x;
                    kda_product<D, false, false>(x, sm.work.intra.p2.diag8.qk8[b], sm.work.intra.p2.diag8.kref8, 0, b * 8);
                    const int r_row = b * 16 + 8 + acc::get_i(0);
                    const int c_col = b * 16 + acc::get_j(0);
                    if (r_row < valid) {
                        sm.p.store2(r_row, c_col, make_float2(x.x[0], x.x[1]));
                        const float bt = sm.beta[r_row];
                        sm.work.intra.lower[r_row * C + c_col]     = x.x[2] * bt;
                        sm.work.intra.lower[r_row * C + c_col + 1] = x.x[3] * bt;
                    }
                }
                __syncthreads();
            }

            // Step 2: Inter-16 off-diagonal 16x16 sub-blocks (b_r = 1, 2, 3).
            for (int b_r = 1; b_r < C / 16; ++b_r) {
                const int r_base = b_r * 16;
                if (r_base >= valid) break;
                const int pivot = r_base - 1;

#pragma unroll 2
                for (int idx = tid; idx < 16 * 64; idx += THREADS) {
                    const int r = idx >> 6;
                    const int d2 = idx & 63;
                    const int R = r_base + r;
                    if (R < valid) {
                        const float2 gR = G_f2[R * 64 + d2];
                        const float2 gp = G_f2[pivot * 64 + d2];
                        const float e0 = __expf(gR.x - gp.x);
                        const float e1 = __expf(gR.y - gp.y);
                        const float2 qv = qn_f2[R * 64 + d2];
                        const float2 kv = kn_f2[R * 64 + d2];
                        sm.work.intra.p2.offdiag.q_sub.store2(r, d2 << 1, make_float2(qv.x * e0, qv.y * e1));
                        sm.work.intra.p2.offdiag.k_sub.store2(r, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                    } else {
                        sm.work.intra.p2.offdiag.q_sub.store2(r, d2 << 1, make_float2(0.0f, 0.0f));
                        sm.work.intra.p2.offdiag.k_sub.store2(r, d2 << 1, make_float2(0.0f, 0.0f));
                    }
                }
                for (int idx = tid; idx < r_base * 64; idx += THREADS) {
                    const int c = idx >> 6;
                    const int d2 = idx & 63;
                    const float2 gp = G_f2[pivot * 64 + d2];
                    const float2 gc = G_f2[c * 64 + d2];
                    const float e0 = __expf(gp.x - gc.x);
                    const float e1 = __expf(gp.y - gc.y);
                    const float2 kv = kn_f2[c * 64 + d2];
                    sm.work.intra.p2.offdiag.k_ref.store2(c, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
                }
                __syncthreads();

                const int n_col_tiles = r_base / N;
                for (int ti = warp; ti < 2 * n_col_tiles; ti += WARPS) {
                    const bool is_a = (ti < n_col_tiles);
                    const int c = (ti % n_col_tiles) * N;
                    acc x;
                    if (is_a) {
                        kda_product<D, false, false>(x, sm.work.intra.p2.offdiag.k_sub, sm.work.intra.p2.offdiag.k_ref, 0, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; ++i) {
                            const int rr = r_base + acc::get_i(i);
                            const int cc = c + acc::get_j(i);
                            if (rr < valid) sm.work.intra.lower[rr * C + cc] = x.x[i] * sm.beta[rr];
                        }
                    } else {
                        kda_product<D, false, false>(x, sm.work.intra.p2.offdiag.q_sub, sm.work.intra.p2.offdiag.k_ref, 0, c);
#pragma unroll
                        for (int i = 0; i < acc::ne; i += 2) {
                            const int rr = r_base + acc::get_i(i);
                            const int cc = c + acc::get_j(i);
                            if (rr < valid) sm.p.store2(rr, cc, make_float2(x.x[i], x.x[i + 1]));
                        }
                    }
                }
                __syncthreads();
            }
        }

        // ====================================================================
        // Phase 3a: Multi-row fused warp forward substitution for (I + A)^-1!
        //   WARPS=8 : 4 rows/warp fused (C=32: 1 pass; C=64: 2 passes)
        //   WARPS=16: 2 rows/warp fused (C=32: 1 pass; C=64: 2 passes) -> HALF work & regs!
        // ====================================================================
        if constexpr (C == 32 && WARPS == 16) {
            const int r0 = warp;
            const int r1 = 31 - warp;
            float x0 = (lane == r0) ? 1.0f : (lane < r0 ? -sm.work.intra.lower[r0 * 32 + lane] : 0.0f);
            float x1 = (lane == r1) ? 1.0f : (lane < r1 ? -sm.work.intra.lower[r1 * 32 + lane] : 0.0f);
            const int p_top = min(r1, valid) - 1;
            for (int pivot = p_top; pivot > 0; --pivot) {
                const float ap = (lane < pivot) ? sm.work.intra.lower[pivot * 32 + lane] : 0.0f;
                const float xp1 = __shfl_sync(0xffffffffu, x1, pivot, 32);
                const float xp0 = __shfl_sync(0xffffffffu, x0, pivot, 32);
                if (pivot < r1) x1 = fmaf(-xp1, ap, x1);
                if (pivot < r0) x0 = fmaf(-xp0, ap, x0);
            }
            sm.inverse.store(r0, lane, x0);
            sm.inverse.store(r1, lane, x1);
        } else if constexpr (C == 32 && WARPS == 8) {
            const int r0 = warp;
            const int r1 = 15 - warp;
            const int r2 = 16 + warp;
            const int r3 = 31 - warp;
            float x0 = (lane == r0) ? 1.0f : (lane < r0 ? -sm.work.intra.lower[r0 * 32 + lane] : 0.0f);
            float x1 = (lane == r1) ? 1.0f : (lane < r1 ? -sm.work.intra.lower[r1 * 32 + lane] : 0.0f);
            float x2 = (lane == r2) ? 1.0f : (lane < r2 ? -sm.work.intra.lower[r2 * 32 + lane] : 0.0f);
            float x3 = (lane == r3) ? 1.0f : (lane < r3 ? -sm.work.intra.lower[r3 * 32 + lane] : 0.0f);
            const int p_top = min(r3, valid) - 1;
            for (int pivot = p_top; pivot > 0; --pivot) {
                const float ap = (lane < pivot) ? sm.work.intra.lower[pivot * 32 + lane] : 0.0f;
                const float xp3 = __shfl_sync(0xffffffffu, x3, pivot, 32);
                const float xp2 = __shfl_sync(0xffffffffu, x2, pivot, 32);
                const float xp1 = __shfl_sync(0xffffffffu, x1, pivot, 32);
                const float xp0 = __shfl_sync(0xffffffffu, x0, pivot, 32);
                if (pivot < r3) x3 = fmaf(-xp3, ap, x3);
                if (pivot < r2) x2 = fmaf(-xp2, ap, x2);
                if (pivot < r1) x1 = fmaf(-xp1, ap, x1);
                if (pivot < r0) x0 = fmaf(-xp0, ap, x0);
            }
            sm.inverse.store(r0, lane, x0);
            sm.inverse.store(r1, lane, x1);
            sm.inverse.store(r2, lane, x2);
            sm.inverse.store(r3, lane, x3);
        } else if constexpr (C == 64 && WARPS == 16) {
            const int c0 = lane;
            const int c1 = lane + 32;
            // Pass 0: rows 0..31 (2 rows/warp, c1 >= 32 identically 0!)
            {
                const int r0 = warp, r1 = 31 - warp;
                float x0 = (c0 == r0) ? 1.0f : (c0 < r0 ? -sm.work.intra.lower[r0 * 64 + c0] : 0.0f);
                float x1 = (c0 == r1) ? 1.0f : (c0 < r1 ? -sm.work.intra.lower[r1 * 64 + c0] : 0.0f);
                const int p_top = min(r1, valid) - 1;
                for (int pivot = p_top; pivot > 0; --pivot) {
                    const float ap = (c0 < pivot) ? sm.work.intra.lower[pivot * 64 + c0] : 0.0f;
                    const float xp1 = __shfl_sync(0xffffffffu, x1, pivot, 32);
                    const float xp0 = __shfl_sync(0xffffffffu, x0, pivot, 32);
                    if (pivot < r1) x1 = fmaf(-xp1, ap, x1);
                    if (pivot < r0) x0 = fmaf(-xp0, ap, x0);
                }
                sm.inverse.store(r0, c0, x0); sm.inverse.store(r0, c1, 0.0f);
                sm.inverse.store(r1, c0, x1); sm.inverse.store(r1, c1, 0.0f);
            }
            // Pass 1: rows 32..63 (2 rows/warp fused!)
            {
                const int r0 = 32 + warp, r1 = 63 - warp;
                float a0 = -sm.work.intra.lower[r0 * 64 + c0], b0 = (c1 == r0) ? 1.0f : (c1 < r0 ? -sm.work.intra.lower[r0 * 64 + c1] : 0.0f);
                float a1 = -sm.work.intra.lower[r1 * 64 + c0], b1 = (c1 == r1) ? 1.0f : (c1 < r1 ? -sm.work.intra.lower[r1 * 64 + c1] : 0.0f);
                const int p_top = min(r1, valid) - 1;
                for (int pivot = p_top; pivot > 0; --pivot) {
                    const float ap0 = (c0 < pivot) ? sm.work.intra.lower[pivot * 64 + c0] : 0.0f;
                    const float ap1 = (c1 < pivot) ? sm.work.intra.lower[pivot * 64 + c1] : 0.0f;
                    float xp0, xp1;
                    if (pivot < 32) {
                        xp1 = __shfl_sync(0xffffffffu, a1, pivot, 32);
                        xp0 = __shfl_sync(0xffffffffu, a0, pivot, 32);
                    } else {
                        const int pl = pivot - 32;
                        xp1 = __shfl_sync(0xffffffffu, b1, pl, 32);
                        xp0 = __shfl_sync(0xffffffffu, b0, pl, 32);
                    }
                    if (pivot < r1) { a1 = fmaf(-xp1, ap0, a1); b1 = fmaf(-xp1, ap1, b1); }
                    if (pivot < r0) { a0 = fmaf(-xp0, ap0, a0); b0 = fmaf(-xp0, ap1, b0); }
                }
                sm.inverse.store(r0, c0, a0); sm.inverse.store(r0, c1, b0);
                sm.inverse.store(r1, c0, a1); sm.inverse.store(r1, c1, b1);
            }
        } else {  // C == 64 && WARPS == 8
            const int c0 = lane;
            const int c1 = lane + 32;
            // Pass 0: rows 0..31 (c1 >= 32 > row, so x_hi is identically 0!)
            {
                const int r0 = warp, r1 = 15 - warp, r2 = 16 + warp, r3 = 31 - warp;
                float x0 = (c0 == r0) ? 1.0f : (c0 < r0 ? -sm.work.intra.lower[r0 * 64 + c0] : 0.0f);
                float x1 = (c0 == r1) ? 1.0f : (c0 < r1 ? -sm.work.intra.lower[r1 * 64 + c0] : 0.0f);
                float x2 = (c0 == r2) ? 1.0f : (c0 < r2 ? -sm.work.intra.lower[r2 * 64 + c0] : 0.0f);
                float x3 = (c0 == r3) ? 1.0f : (c0 < r3 ? -sm.work.intra.lower[r3 * 64 + c0] : 0.0f);
                const int p_top = min(r3, valid) - 1;
                for (int pivot = p_top; pivot > 0; --pivot) {
                    const float ap = (c0 < pivot) ? sm.work.intra.lower[pivot * 64 + c0] : 0.0f;
                    const float xp3 = __shfl_sync(0xffffffffu, x3, pivot, 32);
                    const float xp2 = __shfl_sync(0xffffffffu, x2, pivot, 32);
                    const float xp1 = __shfl_sync(0xffffffffu, x1, pivot, 32);
                    const float xp0 = __shfl_sync(0xffffffffu, x0, pivot, 32);
                    if (pivot < r3) x3 = fmaf(-xp3, ap, x3);
                    if (pivot < r2) x2 = fmaf(-xp2, ap, x2);
                    if (pivot < r1) x1 = fmaf(-xp1, ap, x1);
                    if (pivot < r0) x0 = fmaf(-xp0, ap, x0);
                }
                sm.inverse.store(r0, c0, x0); sm.inverse.store(r0, c1, 0.0f);
                sm.inverse.store(r1, c0, x1); sm.inverse.store(r1, c1, 0.0f);
                sm.inverse.store(r2, c0, x2); sm.inverse.store(r2, c1, 0.0f);
                sm.inverse.store(r3, c0, x3); sm.inverse.store(r3, c1, 0.0f);
            }
            // Pass 1: rows 32..63 (4 rows fused!)
            {
                const int r0 = 32 + warp, r1 = 47 - warp, r2 = 48 + warp, r3 = 63 - warp;
                float a0 = -sm.work.intra.lower[r0 * 64 + c0], b0 = (c1 == r0) ? 1.0f : (c1 < r0 ? -sm.work.intra.lower[r0 * 64 + c1] : 0.0f);
                float a1 = -sm.work.intra.lower[r1 * 64 + c0], b1 = (c1 == r1) ? 1.0f : (c1 < r1 ? -sm.work.intra.lower[r1 * 64 + c1] : 0.0f);
                float a2 = -sm.work.intra.lower[r2 * 64 + c0], b2 = (c1 == r2) ? 1.0f : (c1 < r2 ? -sm.work.intra.lower[r2 * 64 + c1] : 0.0f);
                float a3 = -sm.work.intra.lower[r3 * 64 + c0], b3 = (c1 == r3) ? 1.0f : (c1 < r3 ? -sm.work.intra.lower[r3 * 64 + c1] : 0.0f);
                const int p_top = min(r3, valid) - 1;
                for (int pivot = p_top; pivot > 0; --pivot) {
                    const float ap0 = (c0 < pivot) ? sm.work.intra.lower[pivot * 64 + c0] : 0.0f;
                    const float ap1 = (c1 < pivot) ? sm.work.intra.lower[pivot * 64 + c1] : 0.0f;
                    float xp0, xp1, xp2, xp3;
                    if (pivot < 32) {
                        xp3 = __shfl_sync(0xffffffffu, a3, pivot, 32);
                        xp2 = __shfl_sync(0xffffffffu, a2, pivot, 32);
                        xp1 = __shfl_sync(0xffffffffu, a1, pivot, 32);
                        xp0 = __shfl_sync(0xffffffffu, a0, pivot, 32);
                    } else {
                        const int pl = pivot - 32;
                        xp3 = __shfl_sync(0xffffffffu, b3, pl, 32);
                        xp2 = __shfl_sync(0xffffffffu, b2, pl, 32);
                        xp1 = __shfl_sync(0xffffffffu, b1, pl, 32);
                        xp0 = __shfl_sync(0xffffffffu, b0, pl, 32);
                    }
                    if (pivot < r3) { a3 = fmaf(-xp3, ap0, a3); b3 = fmaf(-xp3, ap1, b3); }
                    if (pivot < r2) { a2 = fmaf(-xp2, ap0, a2); b2 = fmaf(-xp2, ap1, b2); }
                    if (pivot < r1) { a1 = fmaf(-xp1, ap0, a1); b1 = fmaf(-xp1, ap1, b1); }
                    if (pivot < r0) { a0 = fmaf(-xp0, ap0, a0); b0 = fmaf(-xp0, ap1, b0); }
                }
                sm.inverse.store(r0, c0, a0); sm.inverse.store(r0, c1, b0);
                sm.inverse.store(r1, c0, a1); sm.inverse.store(r1, c1, b1);
                sm.inverse.store(r2, c0, a2); sm.inverse.store(r2, c1, b2);
                sm.inverse.store(r3, c0, a3); sm.inverse.store(r3, c1, b3);
            }
        }
        // Done reading work.intra.lower -> safe to reuse work.proj!
        __syncthreads();

        // Pack state S^T [D, V] AND BOTH Q_tilde & K_tilde in ONE pass (single exp(G)!)
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            kda_store_tile(sm.work.proj.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
#pragma unroll 2
        for (int idx = tid; idx < C * 64; idx += THREADS) {
            const int t = idx >> 6;
            const int d2 = idx & 63;
            if (t < valid) {
                const float2 gv = G_f2[idx];
                const float e0 = __expf(gv.x);
                const float e1 = __expf(gv.y);
                const float2 qv = qn_f2[idx];
                const float2 kv = kn_f2[idx];
                sm.work.proj.q_tilde.store2(t, d2 << 1, make_float2(qv.x * e0, qv.y * e1));
                sm.work.proj.k_tilde.store2(t, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
            } else {
                sm.work.proj.q_tilde.store2(t, d2 << 1, make_float2(0.0f, 0.0f));
                sm.work.proj.k_tilde.store2(t, d2 << 1, make_float2(0.0f, 0.0f));
            }
        }
        __syncthreads();

        // ====================================================================
        // Phase 3b: FUSED QS = Q_tilde @ S^T and KS = K_tilde @ S^T sharing state loads,
        //           with V global loads prefetched BEFORE the Tensor-Core K-loop!
        //           (qn_ds.qn is now dead -> writes directly to qn_ds.ds.delta!)
        // ====================================================================
        acc base_output[OUT_PER_WARP];
#pragma unroll
        for (int k = 0; k < OUT_PER_WARP; ++k) {
            const int ti = warp + k * WARPS;
            if (ti < OUT_TILES) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                // Prefetch V for this 16x8 tile BEFORE MMA so HBM3/L2 latency hides behind Tensor Cores!
                const int t_row0 = r + acc::get_i(0);
                const int t_row1 = r + acc::get_i(2);
                const int v_col = c + acc::get_j(0);
                float2 v01 = (t_row0 < valid) ? *reinterpret_cast<const float2*>(v_base + size_t(t0 + t_row0) * d_inner + v_col)
                                              : make_float2(0.0f, 0.0f);
                float2 v23 = (t_row1 < valid) ? *reinterpret_cast<const float2*>(v_base + size_t(t0 + t_row1) * d_inner + v_col)
                                              : make_float2(0.0f, 0.0f);

                acc ks;
                kda_product_dual_btrans<D>(base_output[k], ks, sm.work.proj.q_tilde, sm.work.proj.k_tilde,
                                           sm.work.proj.state, r, c);

                const float bt0 = (t_row0 < valid) ? sm.beta[t_row0] : 0.0f;
                const float bt1 = (t_row1 < valid) ? sm.beta[t_row1] : 0.0f;
                sm.qn_ds.ds.delta.store2(t_row0, v_col, make_float2(bt0 * (v01.x - ks.x[0]), bt0 * (v01.y - ks.x[1])));
                sm.qn_ds.ds.delta.store2(t_row1, v_col, make_float2(bt1 * (v23.x - ks.x[2]), bt1 * (v23.y - ks.x[3])));
            }
        }
        __syncthreads();

        // ====================================================================
        // Phase 4: U = (I + A)^-1 @ delta -> qn_ds.ds.solved
        // ====================================================================
#pragma unroll 1
        for (int k = 0; k < OUT_PER_WARP; ++k) {
            const int ti = warp + k * WARPS;
            if (ti < OUT_TILES) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc u;
                kda_product<C, false, true>(u, sm.inverse, sm.qn_ds.ds.delta, r, c);
                kda_store_tile(sm.qn_ds.ds.solved, u, r, c);
            }
        }
        __syncthreads();

        // ====================================================================
        // Phase 5: Build K_hat, compute O = QS + P @ U -> out,
        //          and update state S^T = diag(chunk_decay) * S^T + K_hat^T @ U.
        // ====================================================================
        // Build K_hat[t, i] = kn[t, i] * exp(G[valid - 1, i] - G[t, i]) (<= 0 -> <= 1).
#pragma unroll 2
        for (int idx = tid; idx < C * 64; idx += THREADS) {
            const int t = idx >> 6;
            const int d2 = idx & 63;
            if (t < valid) {
                const float2 g_end = G_f2[(valid - 1) * 64 + d2];
                const float2 g_t = G_f2[idx];
                const float e0 = __expf(g_end.x - g_t.x);
                const float e1 = __expf(g_end.y - g_t.y);
                const float2 kv = kn_f2[idx];
                sm.work.k_hat.store2(t, d2 << 1, make_float2(kv.x * e0, kv.y * e1));
            } else {
                sm.work.k_hat.store2(t, d2 << 1, make_float2(0.0f, 0.0f));
            }
        }

        // Compute O = base_output + P @ U and write to global memory (unrolled so base_output stays in regs!).
#pragma unroll
        for (int k = 0; k < OUT_PER_WARP; ++k) {
            const int ti = warp + k * WARPS;
            if (ti < OUT_TILES) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc pu;
                kda_product<C, false, true>(pu, sm.p, sm.qn_ds.ds.solved, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; i += 2) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    if (t < valid) {
                        float* dst = out_base + size_t(t0 + t) * d_inner + v;
                        dst[0] = base_output[k].x[i] + pu.x[i];
                        dst[1] = base_output[k].x[i + 1] + pu.x[i + 1];
                    }
                }
            }
        }
        __syncthreads();

        // Update state S^T = diag(chunk_decay) * S^T + K_hat^T @ U (unrolled so state stays in regs!).
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * WARPS;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            const float d0 = sm.chunk_decay[r + (lane >> 2)];
            const float d1 = sm.chunk_decay[r + 8 + (lane >> 2)];
            state[j].x[0] *= d0;
            state[j].x[1] *= d0;
            state[j].x[2] *= d1;
            state[j].x[3] *= d1;
            kda_product<C, true, true>(state[j], sm.work.k_hat, sm.qn_ds.ds.solved, r, c);
        }
        __syncthreads();
    }

    // Store final recurrent state S^T back to global s[(h * D + j) * D + i].
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * WARPS;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            s_global[soff + size_t(v0 + c + acc::get_j(i)) * D + (r + acc::get_i(i))] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(qkv, g1, a, beta, s_global, out, n_head, rows, lower_bound);
    NO_DEVICE_CODE;
#endif
}

// Fast vectorized output RMSNorm + o_norm + sigmoid(g2) for hd == 128.
// One warp per (row, head), 8 warps (256 threads) per block, zero SMEM, zero __syncthreads().
// PDL-aware: preloads constant o_norm before pdl_wait().
static __global__ __launch_bounds__(256) void kda_out_h100_kernel(
    float* out_,
    const float* g2_,
    const float* __restrict__ o_norm,
    int total_heads,
    float norm_eps) {
    float* STRATA_PDL_RESTRICT out = out_;
    const float* STRATA_PDL_RESTRICT g2 = g2_;

    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * 8 + (threadIdx.x >> 5);

    // Preload constant weight o_norm before PDL wait.
    const float4 wn = reinterpret_cast<const float4*>(o_norm)[lane];
    strata::kernels::pdl_wait();

    if (warp_id >= total_heads) {
        strata::kernels::pdl_trigger();
        return;
    }

    const size_t base = size_t(warp_id) * 32 + lane;
    float4* out_f4 = reinterpret_cast<float4*>(out);
    const float4* g2_f4 = reinterpret_cast<const float4*>(g2);

    const float4 ov = out_f4[base];
    const float4 gv = g2_f4[base];

    float ss = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
    ss = warp_sum(ss);
    const float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + norm_eps);

    out_f4[base] = make_float4(
        ov.x * inv * wn.x * kda_sigmoid(gv.x),
        ov.y * inv * wn.y * kda_sigmoid(gv.y),
        ov.z * inv * wn.z * kda_sigmoid(gv.z),
        ov.w * inv * wn.w * kda_sigmoid(gv.w));

    strata::kernels::pdl_trigger();
}

template <int C, int V, int WARPS = 8, int MIN_BLOCKS = 1>
bool prepare_chunk_kernel(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool ok[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        const auto& info = kda_device_info(device);
        const size_t need = sizeof(KdaChunkShared<C, V>);
        if (!info.valid || info.major < 8 || need > info.shared_bytes) {
            ok[device] = false;
            return;
        }
        const auto err = cudaFuncSetAttribute(kda_chunk_mma_kernel<C, V, WARPS, MIN_BLOCKS>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, int(need));
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok[device] = false;
            return;
        }
        ok[device] = true;
    });
    return ok[device];
}

// ============================================================================
// Part 2: High-Occupancy H100 KDA Decode / Speculative Verify (hd == 128)
// ============================================================================

constexpr int DEC_TB = 8;  // tokens staged per batch (matches speculative window <= 8)

// Shared helper: stage up to DEC_TB tokens of (qn, kn, decay, beta) in SMEM using 8 warps.
__device__ __forceinline__ void stage_decode_tokens(
    const float* STRATA_PDL_RESTRICT q_base,
    const float* STRATA_PDL_RESTRICT k_base,
    const float* STRATA_PDL_RESTRICT g1_base,
    const float* STRATA_PDL_RESTRICT beta_base,
    float a_h,
    float lower_bound,
    int n_head,
    size_t d_inner,
    int t0,
    int tn,
    int warp,
    int lane,
    float4 (*sq)[32],
    float4 (*sk)[32],
    float4 (*sd)[32],
    float* sbeta) {
    constexpr float INV_SQRT_D = 0.08838834764831844f;
    if (tn == 1) {
        // Single-token decode: warps 0, 1, 2 run q-norm, k-norm, decay in parallel!
        const size_t row_off = size_t(t0) * d_inner;
        if (warp == 0) {
            const float4 qv = *reinterpret_cast<const float4*>(q_base + row_off + 4 * lane);
            float qs = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float sc = (1.0f / sqrtf(qs + 1e-6f)) * INV_SQRT_D;
            sq[0][lane] = make_float4(qv.x * sc, qv.y * sc, qv.z * sc, qv.w * sc);
        } else if (warp == 1) {
            const float4 kv = *reinterpret_cast<const float4*>(k_base + row_off + 4 * lane);
            float ks = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float sc = 1.0f / sqrtf(ks + 1e-6f);
            sk[0][lane] = make_float4(kv.x * sc, kv.y * sc, kv.z * sc, kv.w * sc);
        } else if (warp == 2) {
            const float4 gv = *reinterpret_cast<const float4*>(g1_base + row_off + 4 * lane);
            sd[0][lane] = make_float4(
                expf(lower_bound / (1.0f + expf(gv.x * a_h))),
                expf(lower_bound / (1.0f + expf(gv.y * a_h))),
                expf(lower_bound / (1.0f + expf(gv.z * a_h))),
                expf(lower_bound / (1.0f + expf(gv.w * a_h))));
        } else if (warp == 3 && lane == 0) {
            sbeta[0] = kda_sigmoid(beta_base[size_t(t0) * n_head]);
        }
    } else if (warp < tn) {
        // Multi-token verify (rows = 2..8): one warp per token in parallel!
        const int t = t0 + warp;
        const size_t row_off = size_t(t) * d_inner;
        const float4 qv = *reinterpret_cast<const float4*>(q_base + row_off + 4 * lane);
        const float4 kv = *reinterpret_cast<const float4*>(k_base + row_off + 4 * lane);
        const float4 gv = *reinterpret_cast<const float4*>(g1_base + row_off + 4 * lane);

        const float qs = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float ks = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float qsc = (1.0f / sqrtf(qs + 1e-6f)) * INV_SQRT_D;
        const float ksc = 1.0f / sqrtf(ks + 1e-6f);

        sq[warp][lane] = make_float4(qv.x * qsc, qv.y * qsc, qv.z * qsc, qv.w * qsc);
        sk[warp][lane] = make_float4(kv.x * ksc, kv.y * ksc, kv.z * ksc, kv.w * ksc);
        sd[warp][lane] = make_float4(
            expf(lower_bound / (1.0f + expf(gv.x * a_h))),
            expf(lower_bound / (1.0f + expf(gv.y * a_h))),
            expf(lower_bound / (1.0f + expf(gv.z * a_h))),
            expf(lower_bound / (1.0f + expf(gv.w * a_h))));
        if (lane == 0) {
            sbeta[warp] = kda_sigmoid(beta_base[size_t(t) * n_head]);
        }
    }
}

// ----------------------------------------------------------------------------
// Decode Kernel A: 2-launch high-occupancy split-head state recurrence
// (followed by kda_out_h100_kernel, PDL-chained).
// S_SPLIT blocks per head -> V_BLK = 128 / S_SPLIT columns per block,
// LANES = 256 / V_BLK threads per column, M_F4 = 32 / LANES float4s per thread.
// ----------------------------------------------------------------------------
template <int S_SPLIT>
static __global__ __launch_bounds__(256) void kda_decode_state_h100_kernel(
    const float* qkv_,
    const float* g1_,
    const float* __restrict__ a,
    const float* beta_,
    float* s_,
    float* out_,
    int n_head,
    int rows,
    float lower_bound,
    float* snap_,
    size_t stride,
    uint64_t snap_bits) {
    constexpr int D = KDA_D;
    constexpr int V_BLK = D / S_SPLIT;
    constexpr int LANES = 256 / V_BLK;
    constexpr int M_F4 = 32 / LANES;
    static_assert(D % S_SPLIT == 0 && (256 % V_BLK) == 0 && (32 % LANES) == 0, "invalid decode split");

    const float* STRATA_PDL_RESTRICT qkv = qkv_;
    const float* STRATA_PDL_RESTRICT g1 = g1_;
    const float* STRATA_PDL_RESTRICT beta = beta_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ __align__(16) float4 sq[DEC_TB][32];
    __shared__ __align__(16) float4 sk[DEC_TB][32];
    __shared__ __align__(16) float4 sd[DEC_TB][32];
    __shared__ float sbeta[DEC_TB];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_loc = tid / LANES;
    const int lane_c = tid & (LANES - 1);

    const int h = blockIdx.x / S_SPLIT;
    const int slice = blockIdx.x % S_SPLIT;
    const int j = slice * V_BLK + col_loc;

    const size_t d_inner = size_t(n_head) * D;
    const size_t plane = d_inner * size_t(rows);
    const size_t head_off = size_t(h) * D;
    const size_t mine = (size_t(h) * D + j) * D;

    // Preload constant weight a[h] and recurrent state row s[h, j, :] BEFORE pdl_wait()!
    // (s is not written by the preceding projection/conv kernels in this layer.)
    const float a_h = a[h];
    float4* col_f4 = reinterpret_cast<float4*>(s_ + mine);
    float4 c[M_F4];
#pragma unroll
    for (int m = 0; m < M_F4; ++m) {
        c[m] = __ldcs(col_f4 + lane_c + m * LANES);
    }

    strata::kernels::pdl_wait();

    const float* STRATA_PDL_RESTRICT q_base = qkv + head_off;
    const float* STRATA_PDL_RESTRICT k_base = qkv + plane + head_off;
    const float* STRATA_PDL_RESTRICT v_base = qkv + 2 * plane + head_off;
    const float* STRATA_PDL_RESTRICT g1_base = g1 + head_off;
    const float* STRATA_PDL_RESTRICT beta_base = beta + h;

    for (int t0 = 0; t0 < rows; t0 += DEC_TB) {
        const int tn = min(DEC_TB, rows - t0);
        stage_decode_tokens(q_base, k_base, g1_base, beta_base, a_h, lower_bound,
                            n_head, d_inner, t0, tn, warp, lane, sq, sk, sd, sbeta);
        __syncthreads();

        for (int idx = 0; idx < tn; ++idx) {
            const int row = t0 + idx;
            const size_t row_off = size_t(row) * d_inner;
            const float v_val = v_base[row_off + j];
            const float bt = sbeta[idx];

            float sk_acc = 0.0f;
#pragma unroll
            for (int m = 0; m < M_F4; ++m) {
                const int f4_i = lane_c + m * LANES;
                const float4 dv = sd[idx][f4_i];
                const float4 kv = sk[idx][f4_i];
                c[m].x *= dv.x;
                c[m].y *= dv.y;
                c[m].z *= dv.z;
                c[m].w *= dv.w;
                sk_acc = fmaf(c[m].x, kv.x, sk_acc);
                sk_acc = fmaf(c[m].y, kv.y, sk_acc);
                sk_acc = fmaf(c[m].z, kv.z, sk_acc);
                sk_acc = fmaf(c[m].w, kv.w, sk_acc);
            }
            sk_acc = subwarp_sum<LANES>(sk_acc);
            const float d = (v_val - sk_acc) * bt;

            float o_acc = 0.0f;
            float* snap_row = snap_of64(snap_, stride, snap_bits, row);
            float4* snap_f4 = snap_row ? reinterpret_cast<float4*>(snap_row + mine) : nullptr;
#pragma unroll
            for (int m = 0; m < M_F4; ++m) {
                const int f4_i = lane_c + m * LANES;
                const float4 kv = sk[idx][f4_i];
                const float4 qv = sq[idx][f4_i];
                c[m].x = fmaf(kv.x, d, c[m].x);
                c[m].y = fmaf(kv.y, d, c[m].y);
                c[m].z = fmaf(kv.z, d, c[m].z);
                c[m].w = fmaf(kv.w, d, c[m].w);
                if (snap_f4) __stcs(snap_f4 + f4_i, c[m]);
                o_acc = fmaf(c[m].x, qv.x, o_acc);
                o_acc = fmaf(c[m].y, qv.y, o_acc);
                o_acc = fmaf(c[m].z, qv.z, o_acc);
                o_acc = fmaf(c[m].w, qv.w, o_acc);
            }
            o_acc = subwarp_sum<LANES>(o_acc);
            if (lane_c == 0) {
                out[row_off + head_off + j] = o_acc;
            }
        }
        if (t0 + DEC_TB < rows) __syncthreads();
    }

    // Signal dependents (kda_out_h100_kernel) to launch early while final state flushes.
    strata::kernels::pdl_trigger();

#pragma unroll
    for (int m = 0; m < M_F4; ++m) {
        col_f4[lane_c + m * LANES] = c[m];
    }
}

// ----------------------------------------------------------------------------
// Decode Kernel B: 1-launch Hopper Thread-Block-Cluster Fused Decode / Verify!
// S_SPLIT blocks per cluster (one head per cluster) exchange partial sum-of-squares
// via Distributed Shared Memory (DSMEM) with a single cluster.sync() per 8 tokens,
// fusing RMSNorm + o_norm + sigmoid(g2) with ZERO second launch!
// ----------------------------------------------------------------------------
template <int S_SPLIT>
static __global__ __launch_bounds__(256) void kda_decode_cluster_h100_kernel(
    const float* qkv_,
    const float* g1_,
    const float* __restrict__ a,
    const float* beta_,
    float* s_,
    const float* g2_,
    const float* __restrict__ o_norm,
    float* out_,
    int n_head,
    int rows,
    float lower_bound,
    float norm_eps,
    float* snap_,
    size_t stride,
    uint64_t snap_bits) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int D = KDA_D;
    constexpr int V_BLK = D / S_SPLIT;
    constexpr int LANES = 256 / V_BLK;
    constexpr int M_F4 = 32 / LANES;
    static_assert(D % S_SPLIT == 0 && (256 % V_BLK) == 0 && (32 % LANES) == 0, "invalid cluster split");

    const float* STRATA_PDL_RESTRICT qkv = qkv_;
    const float* STRATA_PDL_RESTRICT g1 = g1_;
    const float* STRATA_PDL_RESTRICT beta = beta_;
    const float* STRATA_PDL_RESTRICT g2 = g2_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ __align__(16) float4 sq[DEC_TB][32];
    __shared__ __align__(16) float4 sk[DEC_TB][32];
    __shared__ __align__(16) float4 sd[DEC_TB][32];
    __shared__ float sbeta[DEC_TB];
    __shared__ float s_o[DEC_TB][V_BLK];
    __shared__ float s_part_sq[DEC_TB];
    __shared__ float s_inv_rms[DEC_TB];

    auto cluster = cooperative_groups::this_cluster();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_loc = tid / LANES;
    const int lane_c = tid & (LANES - 1);

    const int h = blockIdx.x / S_SPLIT;
    const int slice = blockIdx.x % S_SPLIT;
    const int v0 = slice * V_BLK;
    const int j = v0 + col_loc;

    const size_t d_inner = size_t(n_head) * D;
    const size_t plane = d_inner * size_t(rows);
    const size_t head_off = size_t(h) * D;
    const size_t mine = (size_t(h) * D + j) * D;

    // Preload constant weights and recurrent state BEFORE pdl_wait().
    const float a_h = a[h];
    const float wn_j = o_norm[j];
    float4* col_f4 = reinterpret_cast<float4*>(s_ + mine);
    float4 c[M_F4];
#pragma unroll
    for (int m = 0; m < M_F4; ++m) {
        c[m] = __ldcs(col_f4 + lane_c + m * LANES);
    }

    strata::kernels::pdl_wait();

    const float* STRATA_PDL_RESTRICT q_base = qkv + head_off;
    const float* STRATA_PDL_RESTRICT k_base = qkv + plane + head_off;
    const float* STRATA_PDL_RESTRICT v_base = qkv + 2 * plane + head_off;
    const float* STRATA_PDL_RESTRICT g1_base = g1 + head_off;
    const float* STRATA_PDL_RESTRICT beta_base = beta + h;

    for (int t0 = 0; t0 < rows; t0 += DEC_TB) {
        const int tn = min(DEC_TB, rows - t0);
        stage_decode_tokens(q_base, k_base, g1_base, beta_base, a_h, lower_bound,
                            n_head, d_inner, t0, tn, warp, lane, sq, sk, sd, sbeta);
        __syncthreads();

        for (int idx = 0; idx < tn; ++idx) {
            const int row = t0 + idx;
            const size_t row_off = size_t(row) * d_inner;
            const float v_val = v_base[row_off + j];
            const float bt = sbeta[idx];

            float sk_acc = 0.0f;
#pragma unroll
            for (int m = 0; m < M_F4; ++m) {
                const int f4_i = lane_c + m * LANES;
                const float4 dv = sd[idx][f4_i];
                const float4 kv = sk[idx][f4_i];
                c[m].x *= dv.x;
                c[m].y *= dv.y;
                c[m].z *= dv.z;
                c[m].w *= dv.w;
                sk_acc = fmaf(c[m].x, kv.x, sk_acc);
                sk_acc = fmaf(c[m].y, kv.y, sk_acc);
                sk_acc = fmaf(c[m].z, kv.z, sk_acc);
                sk_acc = fmaf(c[m].w, kv.w, sk_acc);
            }
            sk_acc = subwarp_sum<LANES>(sk_acc);
            const float d = (v_val - sk_acc) * bt;

            float o_acc = 0.0f;
            float* snap_row = snap_of64(snap_, stride, snap_bits, row);
            float4* snap_f4 = snap_row ? reinterpret_cast<float4*>(snap_row + mine) : nullptr;
#pragma unroll
            for (int m = 0; m < M_F4; ++m) {
                const int f4_i = lane_c + m * LANES;
                const float4 kv = sk[idx][f4_i];
                const float4 qv = sq[idx][f4_i];
                c[m].x = fmaf(kv.x, d, c[m].x);
                c[m].y = fmaf(kv.y, d, c[m].y);
                c[m].z = fmaf(kv.z, d, c[m].z);
                c[m].w = fmaf(kv.w, d, c[m].w);
                if (snap_f4) __stcs(snap_f4 + f4_i, c[m]);
                o_acc = fmaf(c[m].x, qv.x, o_acc);
                o_acc = fmaf(c[m].y, qv.y, o_acc);
                o_acc = fmaf(c[m].z, qv.z, o_acc);
                o_acc = fmaf(c[m].w, qv.w, o_acc);
            }
            o_acc = subwarp_sum<LANES>(o_acc);
            if (lane_c == 0) {
                s_o[idx][col_loc] = o_acc;
            }
        }
        __syncthreads();

        // Compute this block's partial sum of squares for each token in batch (1 warp per token).
        if (warp < tn) {
            float psq = 0.0f;
#pragma unroll
            for (int ci = lane; ci < V_BLK; ci += 32) {
                const float ov = s_o[warp][ci];
                psq = fmaf(ov, ov, psq);
            }
            psq = warp_sum(psq);
            if (lane == 0) s_part_sq[warp] = psq;
        }
        __syncthreads();

        // Exchange partial sum-of-squares across the S_SPLIT cluster blocks via DSMEM!
        cluster.sync();
        if (warp < tn) {
            float peer_sq = 0.0f;
            if (lane < S_SPLIT) {
                const float* peer_ptr = cluster.map_shared_rank(s_part_sq, lane);
                peer_sq = peer_ptr[warp];
            }
            const float os = warp_sum(peer_sq);
            if (lane == 0) {
                s_inv_rms[warp] = 1.0f / sqrtf(os * (1.0f / 128.0f) + norm_eps);
            }
        }
        // Unconditional cluster barrier: ensures every peer finished DSMEM reads of s_part_sq
        // before any block can exit (SMEM teardown) or overwrite s_part_sq in the next batch,
        // and synchronizes s_inv_rms within this block.
        cluster.sync();

        // Write fused normed & gated output.
        if (lane_c == 0) {
            for (int idx = 0; idx < tn; ++idx) {
                const size_t at = size_t(t0 + idx) * d_inner + head_off + j;
                out[at] = s_o[idx][col_loc] * s_inv_rms[idx] * wn_j * kda_sigmoid(g2[at]);
            }
        }
        if (t0 + DEC_TB < rows) {
            __syncthreads();
        }
    }

    // Trigger next layer's wo GEMV early while flushing final state s to HBM3.
    strata::kernels::pdl_trigger();

#pragma unroll
    for (int m = 0; m < M_F4; ++m) {
        col_f4[lane_c + m * LANES] = c[m];
    }
#else
    GGML_UNUSED_VARS(qkv_, g1_, a, beta_, s_, g2_, o_norm, out_, n_head, rows,
                     lower_bound, norm_eps, snap_, stride, snap_bits);
    NO_DEVICE_CODE;
#endif
}

// ----------------------------------------------------------------------------
// Decode Kernel C: Hibana-style padded-SMEM __ldcs load_rows/store_rows (LANES=1,
// V_BLK=64, 64 threads = 2 warps per block, S_SPLIT=2 -> 128 blocks for n_head=64)
// included for direct H100 benchmarking against the subwarp LANES=8/16 kernels!
// ----------------------------------------------------------------------------
constexpr int HIB_PITCH = KDA_D + 4;

__device__ __forceinline__ void hibana_load_rows(float (&h)[KDA_D], const float* rows_ptr, float* tile, int lane) {
    float4 next[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) next[i] = __ldcs(reinterpret_cast<const float4*>(rows_ptr + i * KDA_D) + lane);
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
        for (int i = 0; i < 8; ++i) *reinterpret_cast<float4*>(tile + i * HIB_PITCH + 4 * lane) = next[i];
        if (pass < 3) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                next[i] = __ldcs(reinterpret_cast<const float4*>(rows_ptr + ((pass + 1) * 8 + i) * KDA_D) + lane);
        }
        __syncwarp();
        if ((lane >> 3) == pass) {
            const float* r = tile + (lane & 7) * HIB_PITCH;
#pragma unroll
            for (int j = 0; j < KDA_D / 4; ++j) {
                const float4 x = reinterpret_cast<const float4*>(r)[j];
                h[4 * j] = x.x; h[4 * j + 1] = x.y; h[4 * j + 2] = x.z; h[4 * j + 3] = x.w;
            }
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void hibana_store_rows(float* rows_ptr, const float (&h)[KDA_D], float* tile, int lane) {
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        if ((lane >> 3) == pass) {
            float* r = tile + (lane & 7) * HIB_PITCH;
#pragma unroll
            for (int j = 0; j < KDA_D / 4; ++j)
                reinterpret_cast<float4*>(r)[j] = make_float4(h[4 * j], h[4 * j + 1], h[4 * j + 2], h[4 * j + 3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            reinterpret_cast<float4*>(rows_ptr + (pass * 8 + i) * KDA_D)[lane] =
                *reinterpret_cast<const float4*>(tile + i * HIB_PITCH + 4 * lane);
        __syncwarp();
    }
}

static __global__ __launch_bounds__(64) void kda_decode_hibana_h100_kernel(
    const float* qkv_,
    const float* g1_,
    const float* __restrict__ a,
    const float* beta_,
    float* s_,
    float* out_,
    int n_head,
    int rows,
    float lower_bound,
    float* snap_,
    size_t stride,
    uint64_t snap_bits) {
    constexpr int D = KDA_D;
    constexpr int V_BLK = 64;
    constexpr float INV_SQRT_D = 0.08838834764831844f;

    const float* STRATA_PDL_RESTRICT qkv = qkv_;
    const float* STRATA_PDL_RESTRICT g1 = g1_;
    const float* STRATA_PDL_RESTRICT beta = beta_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ __align__(16) float4 sq[DEC_TB][32];
    __shared__ __align__(16) float4 sk[DEC_TB][32];
    __shared__ __align__(16) float4 sd[DEC_TB][32];
    __shared__ __align__(16) float tiles[2][8 * HIB_PITCH];
    __shared__ float sbeta[DEC_TB];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x >> 1;
    const int slice = blockIdx.x & 1;
    const int j = slice * V_BLK + threadIdx.x;

    const size_t d_inner = size_t(n_head) * D;
    const size_t plane = d_inner * size_t(rows);
    const size_t head_off = size_t(h) * D;
    const float a_h = a[h];

    float st[D];
    float* warp_s = s_ + (size_t(h) * D + slice * V_BLK + 32 * warp) * D;
    hibana_load_rows(st, warp_s, tiles[warp], lane);

    strata::kernels::pdl_wait();

    const float* STRATA_PDL_RESTRICT q_base = qkv + head_off;
    const float* STRATA_PDL_RESTRICT k_base = qkv + plane + head_off;
    const float* STRATA_PDL_RESTRICT v_base = qkv + 2 * plane + head_off;
    const float* STRATA_PDL_RESTRICT g1_base = g1 + head_off;
    const float* STRATA_PDL_RESTRICT beta_base = beta + h;

    for (int t0 = 0; t0 < rows; t0 += DEC_TB) {
        const int tn = min(DEC_TB, rows - t0);
        for (int idx = warp; idx < tn; idx += 2) {
            const int t = t0 + idx;
            const size_t row_off = size_t(t) * d_inner;
            const float4 qv = *reinterpret_cast<const float4*>(q_base + row_off + 4 * lane);
            const float4 kv = *reinterpret_cast<const float4*>(k_base + row_off + 4 * lane);
            const float4 gv = *reinterpret_cast<const float4*>(g1_base + row_off + 4 * lane);
            const float qs = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float ks = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float qsc = (1.0f / sqrtf(qs + 1e-6f)) * INV_SQRT_D;
            const float ksc = 1.0f / sqrtf(ks + 1e-6f);
            sq[idx][lane] = make_float4(qv.x * qsc, qv.y * qsc, qv.z * qsc, qv.w * qsc);
            sk[idx][lane] = make_float4(kv.x * ksc, kv.y * ksc, kv.z * ksc, kv.w * ksc);
            sd[idx][lane] = make_float4(
                expf(lower_bound / (1.0f + expf(gv.x * a_h))),
                expf(lower_bound / (1.0f + expf(gv.y * a_h))),
                expf(lower_bound / (1.0f + expf(gv.z * a_h))),
                expf(lower_bound / (1.0f + expf(gv.w * a_h))));
            if (lane == 0) sbeta[idx] = kda_sigmoid(beta_base[size_t(t) * n_head]);
        }
        __syncthreads();

        for (int idx = 0; idx < tn; ++idx) {
            const int row = t0 + idx;
            const size_t row_off = size_t(row) * d_inner;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int i = 0; i < D / 4; ++i) {
                const float4 dv = sd[idx][i];
                const float4 kv = sk[idx][i];
                st[4 * i]     *= dv.x;
                st[4 * i + 1] *= dv.y;
                st[4 * i + 2] *= dv.z;
                st[4 * i + 3] *= dv.w;
                a0 = fmaf(st[4 * i],     kv.x, a0);
                a1 = fmaf(st[4 * i + 1], kv.y, a1);
                a2 = fmaf(st[4 * i + 2], kv.z, a2);
                a3 = fmaf(st[4 * i + 3], kv.w, a3);
            }
            const float vp = (v_base[row_off + j] - ((a0 + a1) + (a2 + a3))) * sbeta[idx];
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
            for (int i = 0; i < D / 4; ++i) {
                const float4 kv = sk[idx][i];
                const float4 qv = sq[idx][i];
                st[4 * i]     = fmaf(kv.x, vp, st[4 * i]);
                st[4 * i + 1] = fmaf(kv.y, vp, st[4 * i + 1]);
                st[4 * i + 2] = fmaf(kv.z, vp, st[4 * i + 2]);
                st[4 * i + 3] = fmaf(kv.w, vp, st[4 * i + 3]);
                o0 = fmaf(st[4 * i],     qv.x, o0);
                o1 = fmaf(st[4 * i + 1], qv.y, o1);
                o2 = fmaf(st[4 * i + 2], qv.z, o2);
                o3 = fmaf(st[4 * i + 3], qv.w, o3);
            }
            out[row_off + head_off + j] = (o0 + o1) + (o2 + o3);
            if (float* snap_row = snap_of64(snap_, stride, snap_bits, row)) {
                hibana_store_rows(snap_row + (size_t(h) * D + slice * V_BLK + 32 * warp) * D, st, tiles[warp], lane);
            }
        }
        if (t0 + DEC_TB < rows) __syncthreads();
    }

    strata::kernels::pdl_trigger();
    hibana_store_rows(warp_s, st, tiles[warp], lane);
}

// Helper to launch a cluster kernel with optional PDL attribute.
template <int S_SPLIT, typename KernelFn, typename... Args>
void launch_cluster_pdl(KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
#if !defined(__HIPCC__)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2];
    int n_attrs = 0;
    attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
    attrs[n_attrs].val.clusterDim.x = S_SPLIT;
    attrs[n_attrs].val.clusterDim.y = 1;
    attrs[n_attrs].val.clusterDim.z = 1;
    ++n_attrs;
    if (strata::kernels::pdl_scope() && strata::kernels::pdl_launch_ok((const void*) kernel, stream)) {
        attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
        ++n_attrs;
    }
    cfg.attrs = attrs;
    cfg.numAttrs = n_attrs;
    (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#else
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
#endif
}

// ============================================================================
// Part 3: Spread-Snapshot H100 Causal Conv1D (d_conv == 4) + SiLU with PDL
// ============================================================================

// Decode / speculative-verify conv1d kernel with uint64_t snap_bits and Hopper PDL.
// Preloads constant conv weights (float4) and old conv state before pdl_wait().
static __global__ __launch_bounds__(128) void kda_conv_decode_h100_kernel(
    const float* proj_,
    float* state_,
    const float* __restrict__ wq,
    const float* __restrict__ wk,
    const float* __restrict__ wv,
    float* out_,
    int d_inner,
    int rows,
    float* snap_,
    size_t stride,
    uint64_t snap_bits) {
    const float* STRATA_PDL_RESTRICT proj = proj_;
    float* STRATA_PDL_RESTRICT out = out_;

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;

    const int m = t / d_inner;
    const int c = t % d_inner;
    const float4 w = reinterpret_cast<const float4*>(m == 0 ? wq : (m == 1 ? wk : wv))[c];

    float* st = state_ + size_t(t) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    // Wait for wq / wk / wv projection GEMVs to finish writing proj.
    strata::kernels::pdl_wait();

    const size_t first = size_t(m) * size_t(rows) * size_t(d_inner) + size_t(c);
    for (int row = 0; row < rows; ++row) {
        const size_t at = first + size_t(row) * size_t(d_inner);
        const float x = proj[at];
        const float y = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
        s0 = s1;
        s1 = s2;
        s2 = x;
        out[at] = y * kda_sigmoid(y);
        if (float* dst_snap = snap_of64(snap_, stride, snap_bits, row)) {
            float* ms = dst_snap + size_t(t) * 3;
            ms[0] = s0;
            ms[1] = s1;
            ms[2] = s2;
        }
    }

    // Trigger dependent gate/KDA kernels early while writing updated conv state.
    strata::kernels::pdl_trigger();
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Prefill conv1d (rows >= 16 and no snapshots): each thread walks 8 consecutive rows in registers,
// cutting proj global loads by 4x and weight loads by 8x vs 1-row-per-thread!
constexpr int CONV_TILE_ROWS = 8;

static __global__ __launch_bounds__(256) void kda_conv_rows_h100_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ state,
    const float* __restrict__ wq,
    const float* __restrict__ wk,
    const float* __restrict__ wv,
    float* __restrict__ out,
    int d_inner,
    int rows) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;
    const int m = t / d_inner;
    const int c = t % d_inner;
    const int row0 = blockIdx.y * CONV_TILE_ROWS;
    if (row0 >= rows) return;

    const float4 w = reinterpret_cast<const float4*>(m == 0 ? wq : (m == 1 ? wk : wv))[c];
    const float* st = state + size_t(t) * 3;
    const size_t first = size_t(m) * size_t(rows) * size_t(d_inner) + size_t(c);

    auto load_in = [&](int r) -> float {
        return r >= 0 ? proj[first + size_t(r) * size_t(d_inner)] : st[3 + r];
    };
    float s0 = load_in(row0 - 3);
    float s1 = load_in(row0 - 2);
    float s2 = load_in(row0 - 1);

    const int row_end = min(rows, row0 + CONV_TILE_ROWS);
    for (int r = row0; r < row_end; ++r) {
        const size_t at = first + size_t(r) * size_t(d_inner);
        const float x = proj[at];
        const float y = s0 * w.x + s1 * w.y + s2 * w.z + x * w.w;
        s0 = s1;
        s1 = s2;
        s2 = x;
        out[at] = y * kda_sigmoid(y);
    }
}

static __global__ __launch_bounds__(256) void kda_conv_state_h100_kernel(
    const float* __restrict__ proj,
    float* __restrict__ state,
    int d_inner,
    int rows) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;
    const int m = t / d_inner;
    const int c = t % d_inner;
    float* st = state + size_t(t) * 3;
    const size_t first = size_t(m) * size_t(rows) * size_t(d_inner) + size_t(c);
    auto in = [&](int r) -> float {
        return r >= 0 ? proj[first + size_t(r) * size_t(d_inner)] : st[3 + r];
    };
    const float a = in(rows - 3);
    const float b = in(rows - 2);
    const float d = in(rows - 1);
    st[0] = a;
    st[1] = b;
    st[2] = d;
}

void check_cuda_launch(const char* what) {
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

}  // namespace

// ============================================================================
// Public API implementations
// ============================================================================

bool kda_mma_available(int head_dim, int n_head, int rows, float gate_lower_bound, bool has_snap) {
    if (head_dim != KDA_D || n_head <= 0 || rows < 32 || has_snap || gate_lower_bound > 0.0f) return false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        (void) cudaGetLastError();
        return false;
    }
    const auto& info = kda_device_info(device);
    if (!info.valid || info.major < 8) return false;
    return prepare_chunk_kernel<32, 32, 8, 2>(device) || prepare_chunk_kernel<32, 32, 8, 1>(device);
}

bool kda_step_chunk_mma_cfg(const float* qkv, const float* g1, const float* a, const float* beta,
                            float* s, const float* g2, const float* o_norm, float* out,
                            int head_dim, int n_head, int rows, float gate_lower_bound,
                            float norm_eps, void* stream, KdaChunkConfig cfg) {
    if (head_dim != KDA_D || n_head <= 0 || rows < 1 || gate_lower_bound > 0.0f) return false;
    if (!qkv || !g1 || !a || !beta || !s || !g2 || !o_norm || !out) return false;

    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        (void) cudaGetLastError();
        return false;
    }
    const auto& info = kda_device_info(device);
    if (!info.valid || info.major < 8) return false;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (cfg == KdaChunkConfig::Auto) {
        // Proven H100 optimum: C32_V64_W16 (512 threads = 16 warps, 120 regs, 0 spill)
        // dominates across both H=64 (63k tok/s @ 8192) and H=32 (64k tok/s @ 4096) for rows >= 256.
        if (info.shared_bytes >= sizeof(KdaChunkShared<32, 64>) && (n_head >= 64 || rows >= 256)) {
            cfg = KdaChunkConfig::C32_V64_W16;
        } else {
            cfg = KdaChunkConfig::C32_V32;
        }
    }

    auto launch_chunk = [&](auto c_tag, auto v_tag, auto w_tag) -> bool {
        constexpr int C = decltype(c_tag)::value;
        constexpr int V = decltype(v_tag)::value;
        constexpr int W = decltype(w_tag)::value;
        constexpr int SLICES = KDA_D / V;
        const int blocks = n_head * SLICES;
        const size_t smem = sizeof(KdaChunkShared<C, V>);
        // Only force MIN_BLOCKS=2 when W==8, grid exceeds one block per SM, AND SMEM fits two blocks.
        if constexpr (W == 8 && sizeof(KdaChunkShared<C, V>) <= 112 * 1024) {
            if (blocks > info.multiprocessors && prepare_chunk_kernel<C, V, W, 2>(device)) {
                kda_chunk_mma_kernel<C, V, W, 2><<<blocks, dim3(32, W), smem, cu_stream>>>(
                    qkv, g1, a, beta, s, out, n_head, rows, gate_lower_bound);
                check_cuda_launch("kda_chunk_mma_kernel");
                return true;
            }
        }
        if (prepare_chunk_kernel<C, V, W, 1>(device)) {
            kda_chunk_mma_kernel<C, V, W, 1><<<blocks, dim3(32, W), smem, cu_stream>>>(
                qkv, g1, a, beta, s, out, n_head, rows, gate_lower_bound);
            check_cuda_launch("kda_chunk_mma_kernel");
            return true;
        }
        return false;
    };

    bool ran = false;
    switch (cfg) {
        case KdaChunkConfig::C32_V32:
            ran = launch_chunk(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
                               std::integral_constant<int, 8>{});
            break;
        case KdaChunkConfig::C32_V64:
            ran = launch_chunk(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                               std::integral_constant<int, 8>{});
            break;
        case KdaChunkConfig::C64_V32:
            ran = launch_chunk(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
                               std::integral_constant<int, 8>{});
            break;
        case KdaChunkConfig::C64_V64:
            ran = launch_chunk(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                               std::integral_constant<int, 8>{});
            break;
        case KdaChunkConfig::C32_V64_W16:
            ran = launch_chunk(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                               std::integral_constant<int, 16>{});
            break;
        case KdaChunkConfig::C64_V64_W16:
            ran = launch_chunk(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                               std::integral_constant<int, 16>{});
            break;
        default:
            return false;
    }
    if (!ran) return false;

    // Fused vectorized output RMSNorm + o_norm + sigmoid(g2) (1 warp per (row, head), 8 warps/block).
    const int total_heads = rows * n_head;
    const int out_blocks = (total_heads + 7) / 8;
    strata::kernels::launch_pdl(kda_out_h100_kernel, dim3(out_blocks), dim3(256), 0, cu_stream,
                                out, g2, o_norm, total_heads, norm_eps);
    check_cuda_launch("kda_out_h100_kernel");
    return true;
}

bool kda_step_chunk_mma(const float* qkv, const float* g1, const float* a, const float* beta,
                        float* s, const float* g2, const float* o_norm, float* out,
                        int head_dim, int n_head, int rows, float gate_lower_bound,
                        float norm_eps, void* stream,
                        float* snap, size_t stride, uint64_t snap_bits) {
    (void) stride;
    if (rows < 32 || (snap != nullptr && snap_bits != 0ull)) return false;
    return kda_step_chunk_mma_cfg(qkv, g1, a, beta, s, g2, o_norm, out,
                                  head_dim, n_head, rows, gate_lower_bound, norm_eps,
                                  stream, KdaChunkConfig::Auto);
}

bool kda_step_decode_h100_cfg(const float* qkv, const float* g1, const float* a, const float* beta,
                              float* s, const float* g2, const float* o_norm, float* out,
                              int head_dim, int n_head, int rows, float gate_lower_bound,
                              float norm_eps, void* stream,
                              float* snap, size_t stride, uint64_t snap_bits, KdaDecodeConfig cfg) {
    if (head_dim != KDA_D || n_head <= 0 || rows <= 0) return false;
    if (!qkv || !g1 || !a || !beta || !s || !g2 || !o_norm || !out) return false;

    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        (void) cudaGetLastError();
        return false;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const uint64_t effective_bits = snap ? snap_bits : 0ull;
    const bool has_cluster4 = kernel_sm90_ok((const void*) kda_decode_cluster_h100_kernel<4>, device);

    if (cfg == KdaDecodeConfig::Auto) {
        if (n_head >= 64) {
            if (has_cluster4 && rows <= 4) {
                cfg = KdaDecodeConfig::Split2_Cluster;    // 6.2 us @ rows=1, 8.8 us @ rows=4
            } else if (effective_bits == 0ull) {
                cfg = KdaDecodeConfig::Split4_TwoLaunch;  // 12.0 us @ rows=8
            } else {
                cfg = KdaDecodeConfig::Split8_TwoLaunch;  // 13.7 us @ rows=8 snap=4, 16.2 us @ snap=7
            }
        } else {
            if (has_cluster4 && rows == 1) {
                cfg = KdaDecodeConfig::Split8_Cluster;    // 5.8 us @ rows=1
            } else {
                cfg = KdaDecodeConfig::Split8_TwoLaunch;  // 7.9 us @ rows=4, 10.3 us @ rows=8 snap=4
            }
        }
    }

    // Downgrade cluster configs on pre-Hopper GPUs cleanly.
    if (!has_cluster4) {
        if (cfg == KdaDecodeConfig::Split4_Cluster || cfg == KdaDecodeConfig::Split2_Cluster) {
            cfg = KdaDecodeConfig::Split4_TwoLaunch;
        } else if (cfg == KdaDecodeConfig::Split8_Cluster) {
            cfg = KdaDecodeConfig::Split8_TwoLaunch;
        }
    }

    const int total_heads = rows * n_head;
    const int out_blocks = (total_heads + 7) / 8;

    switch (cfg) {
        case KdaDecodeConfig::Split2_Cluster:
            launch_cluster_pdl<2>(kda_decode_cluster_h100_kernel<2>, dim3(n_head * 2), dim3(256), 0, cu_stream,
                                  qkv, g1, a, beta, s, g2, o_norm, out, n_head, rows,
                                  gate_lower_bound, norm_eps, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_cluster_h100_kernel<2>");
            return true;

        case KdaDecodeConfig::Split4_Cluster:
            launch_cluster_pdl<4>(kda_decode_cluster_h100_kernel<4>, dim3(n_head * 4), dim3(256), 0, cu_stream,
                                  qkv, g1, a, beta, s, g2, o_norm, out, n_head, rows,
                                  gate_lower_bound, norm_eps, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_cluster_h100_kernel<4>");
            return true;

        case KdaDecodeConfig::Split8_Cluster:
            launch_cluster_pdl<8>(kda_decode_cluster_h100_kernel<8>, dim3(n_head * 8), dim3(256), 0, cu_stream,
                                  qkv, g1, a, beta, s, g2, o_norm, out, n_head, rows,
                                  gate_lower_bound, norm_eps, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_cluster_h100_kernel<8>");
            return true;

        case KdaDecodeConfig::Split4_TwoLaunch:
            strata::kernels::launch_pdl(kda_decode_state_h100_kernel<4>, dim3(n_head * 4), dim3(256), 0, cu_stream,
                                        qkv, g1, a, beta, s, out, n_head, rows,
                                        gate_lower_bound, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_state_h100_kernel<4>");
            strata::kernels::launch_pdl(kda_out_h100_kernel, dim3(out_blocks), dim3(256), 0, cu_stream,
                                        out, g2, o_norm, total_heads, norm_eps);
            check_cuda_launch("kda_out_h100_kernel");
            return true;

        case KdaDecodeConfig::Split8_TwoLaunch:
            strata::kernels::launch_pdl(kda_decode_state_h100_kernel<8>, dim3(n_head * 8), dim3(256), 0, cu_stream,
                                        qkv, g1, a, beta, s, out, n_head, rows,
                                        gate_lower_bound, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_state_h100_kernel<8>");
            strata::kernels::launch_pdl(kda_out_h100_kernel, dim3(out_blocks), dim3(256), 0, cu_stream,
                                        out, g2, o_norm, total_heads, norm_eps);
            check_cuda_launch("kda_out_h100_kernel");
            return true;

        case KdaDecodeConfig::Split2_Hibana:
            strata::kernels::launch_pdl(kda_decode_hibana_h100_kernel, dim3(n_head * 2), dim3(64), 0, cu_stream,
                                        qkv, g1, a, beta, s, out, n_head, rows,
                                        gate_lower_bound, snap, stride, effective_bits);
            check_cuda_launch("kda_decode_hibana_h100_kernel");
            strata::kernels::launch_pdl(kda_out_h100_kernel, dim3(out_blocks), dim3(256), 0, cu_stream,
                                        out, g2, o_norm, total_heads, norm_eps);
            check_cuda_launch("kda_out_h100_kernel");
            return true;

        default:
            return false;
    }
}

bool kda_step_decode_h100(const float* qkv, const float* g1, const float* a, const float* beta,
                          float* s, const float* g2, const float* o_norm, float* out,
                          int head_dim, int n_head, int rows, float gate_lower_bound,
                          float norm_eps, void* stream,
                          float* snap, size_t stride, uint64_t snap_bits) {
    return kda_step_decode_h100_cfg(qkv, g1, a, beta, s, g2, o_norm, out,
                                    head_dim, n_head, rows, gate_lower_bound, norm_eps, stream,
                                    snap, stride, snap_bits, KdaDecodeConfig::Auto);
}

void kda_conv_decode_h100(const float* proj, float* state,
                          const float* wq, const float* wk, const float* wv,
                          float* out, int d_inner, int rows, void* stream,
                          float* snap, size_t stride, uint64_t snap_bits) {
    if (rows <= 0 || d_inner <= 0) return;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int n_chan = 3 * d_inner;
    const uint64_t effective_bits = snap ? snap_bits : 0ull;

    if (rows >= 16 && effective_bits == 0ull) {
        const int blocks_x = (n_chan + 255) / 256;
        const int blocks_y = (rows + CONV_TILE_ROWS - 1) / CONV_TILE_ROWS;
        kda_conv_rows_h100_kernel<<<dim3(blocks_x, blocks_y), 256, 0, cu_stream>>>(
            proj, state, wq, wk, wv, out, d_inner, rows);
        check_cuda_launch("kda_conv_rows_h100_kernel");
        kda_conv_state_h100_kernel<<<blocks_x, 256, 0, cu_stream>>>(proj, state, d_inner, rows);
        check_cuda_launch("kda_conv_state_h100_kernel");
        return;
    }

    // 128 threads/block -> 192 blocks for d_inner=8192 (3*8192=24576), 96 blocks for d_inner=4096.
    const int blocks = (n_chan + 127) / 128;
    strata::kernels::launch_pdl(kda_conv_decode_h100_kernel, dim3(blocks), dim3(128), 0, cu_stream,
                                proj, state, wq, wk, wv, out, d_inner, rows,
                                snap, stride, effective_bits);
    check_cuda_launch("kda_conv_decode_h100_kernel");
}

bool kda_step_h100(const float* qkv, const float* g1, const float* a, const float* beta,
                   float* s, const float* g2, const float* o_norm, float* out,
                   int head_dim, int n_head, int rows, float gate_lower_bound,
                   float norm_eps, void* stream,
                   float* snap, size_t stride, uint64_t snap_bits) {
    if (head_dim != KDA_D || n_head <= 0 || rows <= 0) return false;
    const bool has_snap = (snap != nullptr && snap_bits != 0ull);
    if (rows >= 32 && !has_snap && gate_lower_bound <= 0.0f) {
        if (kda_step_chunk_mma(qkv, g1, a, beta, s, g2, o_norm, out,
                               head_dim, n_head, rows, gate_lower_bound, norm_eps,
                               stream, nullptr, 0, 0)) {
            return true;
        }
    }
    return kda_step_decode_h100(qkv, g1, a, beta, s, g2, o_norm, out,
                                head_dim, n_head, rows, gate_lower_bound, norm_eps,
                                stream, snap, stride, snap_bits);
}

}  // namespace strata::poly
