// bench_h100/test_kda_mma.cu - Standalone verification & H100 benchmark for PolyStrata KDA kernels.
//
// Build on H100:
//   /usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_90 \
//     -I/home/ubuntu/PolyStrata/engine/include -I/home/ubuntu/PolyStrata/engine/src/poly \
//     /home/ubuntu/PolyStrata/engine/src/poly/kda_mma.cu \
//     /home/ubuntu/PolyStrata/engine/bench_h100/test_kda_mma.cu \
//     -o /home/ubuntu/PolyStrata/engine/bench_h100/test_kda_mma
#include "kda_mma.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Minimal standalone definitions for strata::kernels PDL hooks (normally in verify_kernels.cu)
// ============================================================================
namespace strata::kernels {
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}
bool pdl_supported() {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 9;
}
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, kernel) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (fa.ptxVersion < 90 || fa.binaryVersion < 90) return false;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) return false;
    if (status == cudaStreamCaptureStatusActive) {
        // Inside graph capture, allow PDL only if all predecessor nodes are kernels.
        cudaGraph_t graph = nullptr;
        const cudaGraphNode_t* deps = nullptr;
        size_t n_deps = 0;
        if (cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &deps, &n_deps) != cudaSuccess)
            return false;
        if (n_deps == 0) return false;
        for (size_t i = 0; i < n_deps; ++i) {
            cudaGraphNodeType type{};
            if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess || type != cudaGraphNodeTypeKernel)
                return false;
        }
        return true;
    }
    // Eager stream: safe on sm_90+ (CUDA runtime handles programmatic serialization on stream).
    return true;
}
}  // namespace strata::kernels

// ============================================================================
// Exact Reference Baseline Kernels (verbatim from src/poly/kernels.cu:615-812)
// ============================================================================
namespace ref_kda {

constexpr int WARP = 32;
constexpr int KDA_TERMS = 16;
constexpr int KDA_COLUMNS = 16;
constexpr int CONV_ROWS = 16;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / WARP; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float lanes_sum(float x, int lanes) {
    for (int o = lanes / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, WARP);
    return x;
}

__device__ __forceinline__ float kda_head_sum(float x, float* part, int group) {
    x = lanes_sum(x, group);
    if (threadIdx.x % group == 0) part[threadIdx.x / group] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < int(blockDim.x) / group; ++k) s += part[k];
    __syncthreads();
    return s;
}

__global__ void kda_conv_kernel(const float* __restrict__ proj, float* __restrict__ state,
                                const float* __restrict__ wq, const float* __restrict__ wk,
                                const float* __restrict__ wv, float* __restrict__ out, int d_inner, int rows,
                                float* __restrict__ snap, size_t stride, int n_snap) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;
    const int m = t / d_inner, c = t % d_inner;
    const float* w = (m == 0 ? wq : m == 1 ? wk : wv) + 4 * size_t(c);
    float* st = state + size_t(t) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const size_t first = size_t(m) * rows * d_inner + c;
    for (int row = 0; row < rows; ++row) {
        const size_t at = first + size_t(row) * d_inner;
        const float x = proj[at];
        const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
        s0 = s1;
        s1 = s2;
        s2 = x;
        out[at] = y * sigmoid(y);
        if (row < n_snap) {
            float* ms = snap + size_t(row) * stride + size_t(t) * 3;
            ms[0] = s0;
            ms[1] = s1;
            ms[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void kda_conv_rows_kernel(const float* __restrict__ proj, const float* __restrict__ state,
                                     const float* __restrict__ wq, const float* __restrict__ wk,
                                     const float* __restrict__ wv, float* __restrict__ out, int d_inner, int rows) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;
    const int m = t / d_inner, c = t % d_inner, row = blockIdx.y;
    const float* w = (m == 0 ? wq : m == 1 ? wk : wv) + 4 * size_t(c);
    const float* st = state + size_t(t) * 3;
    const size_t first = size_t(m) * rows * d_inner + c;
    auto in = [&](int r) { return r >= 0 ? proj[first + size_t(r) * d_inner] : st[3 + r]; };
    const float s0 = in(row - 3), s1 = in(row - 2), s2 = in(row - 1), x = proj[first + size_t(row) * d_inner];
    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + x * w[3];
    out[first + size_t(row) * d_inner] = y * sigmoid(y);
}

__global__ void kda_conv_state_kernel(const float* __restrict__ proj, float* __restrict__ state, int d_inner,
                                      int rows) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 3 * d_inner) return;
    const int m = t / d_inner, c = t % d_inner;
    float* st = state + size_t(t) * 3;
    const size_t first = size_t(m) * rows * d_inner + c;
    auto in = [&](int r) { return r >= 0 ? proj[first + size_t(r) * d_inner] : st[3 + r]; };
    const float a = in(rows - 3), b = in(rows - 2), d = in(rows - 1);
    st[0] = a;
    st[1] = b;
    st[2] = d;
}

__global__ void __launch_bounds__(1024)
kda_step_kernel(const float* __restrict__ qkv, const float* __restrict__ g1, const float* __restrict__ a,
                const float* __restrict__ beta, float* __restrict__ s, const float* __restrict__ g2,
                const float* __restrict__ o_norm, float* __restrict__ out, int hd, int n_head, int rows,
                float lower_bound, float norm_eps, float* __restrict__ snap, size_t stride, int n_snap) {
    __shared__ float part[32];
    __shared__ float qn[256], kn[256], decay[256];
    const int lanes = int(blockDim.x) / hd;
    const int h = blockIdx.x, j = threadIdx.x / lanes, lane = threadIdx.x % lanes;
    const bool first = lane == 0;
    const size_t d_inner = size_t(hd) * n_head, plane = d_inner * rows;
    float* col = s + (size_t(h) * hd + j) * hd;
    for (int row = 0; row < rows; ++row) {
        const size_t at = size_t(row) * d_inner + size_t(h) * hd + j;
        const float q = qkv[at], k = qkv[plane + at], v = qkv[2 * plane + at];
        const float qs = block_sum(first ? q * q : 0.0f, part);
        const float ks = block_sum(first ? k * k : 0.0f, part);
        if (first) {
            qn[j] = q / sqrtf(qs + 1e-6f) * (1.0f / sqrtf(float(hd)));
            kn[j] = k / sqrtf(ks + 1e-6f);
            decay[j] = expf(lower_bound / (1.0f + expf(g1[at] * a[h])));
        }
        __syncthreads();
        float sk = 0.0f;
        for (int i = lane; i < hd; i += lanes) sk = fmaf(__fmul_rn(col[i], decay[i]), kn[i], sk);
        sk = lanes_sum(sk, lanes);
        const float d = (v - sk) * sigmoid(beta[size_t(row) * n_head + h]);
        float o = 0.0f;
        float* m = row < n_snap ? snap + size_t(row) * stride + (size_t(h) * hd + j) * hd : nullptr;
        for (int i = lane; i < hd; i += lanes) {
            const float n = fmaf(col[i], decay[i], __fmul_rn(kn[i], d));
            col[i] = n;
            if (m) m[i] = n;
            o = fmaf(n, qn[i], o);
        }
        o = lanes_sum(o, lanes);
        const float os = block_sum(first ? o * o : 0.0f, part);
        if (first) out[at] = o / sqrtf(os / float(hd) + norm_eps) * o_norm[j] * sigmoid(g2[at]);
    }
}

__global__ void kda_gates_kernel(float* __restrict__ qkv, float* __restrict__ g1, const float* __restrict__ a,
                                 int n_head, int rows, float lower_bound, int group) {
    __shared__ float part[32];
    const int hd = blockDim.x;
    const size_t at = size_t(blockIdx.x) * hd + threadIdx.x, plane = size_t(hd) * n_head * rows;
    const float q = qkv[at], k = qkv[plane + at];
    const float qs = kda_head_sum(__fmul_rn(q, q), part, group);
    const float ks = kda_head_sum(__fmul_rn(k, k), part, group);
    qkv[at] = q / sqrtf(qs + 1e-6f) * (1.0f / sqrtf(float(hd)));
    qkv[plane + at] = k / sqrtf(ks + 1e-6f);
    g1[at] = expf(lower_bound / (1.0f + expf(g1[at] * a[blockIdx.x % n_head])));
}

__global__ void kda_state_kernel(const float* __restrict__ qkv, const float* __restrict__ decay,
                                 const float* __restrict__ beta, float* __restrict__ s, float* __restrict__ out,
                                 int n_head, int rows) {
    const int lanes = int(blockDim.x) / KDA_COLUMNS, hd = lanes * KDA_TERMS;
    const int per_head = hd / KDA_COLUMNS;
    const int h = blockIdx.x / per_head, j = (blockIdx.x % per_head) * KDA_COLUMNS + threadIdx.x / lanes;
    const int lane = threadIdx.x % lanes;
    const size_t d_inner = size_t(hd) * n_head, plane = d_inner * rows;
    float* col = s + (size_t(h) * hd + j) * hd + lane;
    float c[KDA_TERMS];
#pragma unroll
    for (int t = 0; t < KDA_TERMS; ++t) c[t] = col[t * lanes];
    for (int row = 0; row < rows; ++row) {
        const size_t head = size_t(row) * d_inner + size_t(h) * hd;
        const float* qn = qkv + head + lane;
        const float* kn = qkv + plane + head + lane;
        const float* dc = decay + head + lane;
        const float v = qkv[2 * plane + head + j];
        float sk = 0.0f;
#pragma unroll
        for (int t = 0; t < KDA_TERMS; ++t) sk = fmaf(__fmul_rn(c[t], dc[t * lanes]), kn[t * lanes], sk);
        sk = lanes_sum(sk, lanes);
        const float d = (v - sk) * sigmoid(beta[size_t(row) * n_head + h]);
        float o = 0.0f;
#pragma unroll
        for (int t = 0; t < KDA_TERMS; ++t) {
            const float n = fmaf(c[t], dc[t * lanes], __fmul_rn(kn[t * lanes], d));
            c[t] = n;
            o = fmaf(n, qn[t * lanes], o);
        }
        o = lanes_sum(o, lanes);
        if (lane == 0) out[head + j] = o;
    }
#pragma unroll
    for (int t = 0; t < KDA_TERMS; ++t) col[t * lanes] = c[t];
}

__global__ void kda_out_kernel(float* __restrict__ out, const float* __restrict__ g2,
                               const float* __restrict__ o_norm, float norm_eps, int group) {
    __shared__ float part[32];
    const int hd = blockDim.x;
    const size_t at = size_t(blockIdx.x) * hd + threadIdx.x;
    const float o = out[at];
    const float os = kda_head_sum(__fmul_rn(o, o), part, group);
    out[at] = o / sqrtf(os / float(hd) + norm_eps) * o_norm[threadIdx.x] * sigmoid(g2[at]);
}

void kda_conv_ref(const float* proj, float* state, const float* wq, const float* wk, const float* wv, float* out,
                  int d_inner, int rows, cudaStream_t stream, float* snap = nullptr, size_t stride = 0, int n_snap = 0) {
    const int g = (3 * d_inner + 255) / 256;
    if (rows >= CONV_ROWS && (!snap || n_snap <= 0)) {
        kda_conv_rows_kernel<<<dim3(g, rows), 256, 0, stream>>>(proj, state, wq, wk, wv, out, d_inner, rows);
        kda_conv_state_kernel<<<g, 256, 0, stream>>>(proj, state, d_inner, rows);
        return;
    }
    kda_conv_kernel<<<g, 256, 0, stream>>>(proj, state, wq, wk, wv, out, d_inner, rows, snap, stride, n_snap);
}

void kda_step_ref(float* qkv, float* g1, const float* a, const float* beta, float* s, const float* g2,
                  const float* o_norm, float* out, int head_dim, int n_head, int rows, float lower_bound,
                  float norm_eps, cudaStream_t stream, float* snap = nullptr, size_t stride = 0, int n_snap = 0) {
    int lanes = WARP;
    while (head_dim * lanes > 1024) lanes /= 2;
    if (rows < 32 || snap || head_dim != KDA_TERMS * lanes) {
        kda_step_kernel<<<n_head, head_dim * lanes, 0, stream>>>(qkv, g1, a, beta, s, g2, o_norm, out, head_dim,
                                                                 n_head, rows, lower_bound, norm_eps, snap,
                                                                 stride, snap ? n_snap : 0);
        return;
    }
    const int group = WARP / lanes;
    kda_gates_kernel<<<rows * n_head, head_dim, 0, stream>>>(qkv, g1, a, n_head, rows, lower_bound, group);
    kda_state_kernel<<<n_head * (head_dim / KDA_COLUMNS), KDA_COLUMNS * lanes, 0, stream>>>(qkv, g1, beta, s, out,
                                                                                            n_head, rows);
    kda_out_kernel<<<rows * n_head, head_dim, 0, stream>>>(out, g2, o_norm, norm_eps, group);
}

}  // namespace ref_kda

// ============================================================================
// Test & Benchmark Helpers
// ============================================================================

#define CK(call)                                                                            \
    do {                                                                                    \
        cudaError_t err__ = (call);                                                         \
        if (err__ != cudaSuccess) {                                                         \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(err__));                                        \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct ErrMetrics {
    double max_abs = 0.0;
    double max_rel = 0.0;   // max_abs / max(|ref|)
    double l2_rel = 0.0;    // ||got - ref||_2 / ||ref||_2
    int n_nan = 0;
};

ErrMetrics compare_vecs(const std::vector<float>& ref, const std::vector<float>& got) {
    ErrMetrics m;
    double num = 0.0, den = 0.0;
    double max_ref = 0.0;
    for (float v : ref) max_ref = std::max(max_ref, std::fabs((double) v));
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = got[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++m.n_nan;
            continue;
        }
        const double diff = std::fabs(g - r);
        m.max_abs = std::max(m.max_abs, diff);
        num += diff * diff;
        den += r * r;
    }
    m.max_rel = max_ref > 0.0 ? (m.max_abs / max_ref) : m.max_abs;
    m.l2_rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return m;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) : count(n) {
        if (n > 0) CK(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& v) {
        CK(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(std::vector<T>& v) const {
        v.resize(count);
        CK(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void copy_from(const DevBuf<T>& other) {
        CK(cudaMemcpy(ptr, other.ptr, count * sizeof(T), cudaMemcpyDeviceToDevice));
    }
};

struct KdaCaseData {
    int n_head, hd, rows;
    float lower_bound, norm_eps;
    std::vector<float> qkv, g1, a, beta, s0, g2, o_norm;

    KdaCaseData(int nh, int d, int r, float lb, float eps, uint32_t seed, bool aggressive = false)
        : n_head(nh), hd(d), rows(r), lower_bound(lb), norm_eps(eps) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> norm(0.0f, 1.0f);
        std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
        const size_t d_inner = size_t(nh) * d;
        const size_t plane = d_inner * r;
        qkv.resize(3 * plane);
        g1.resize(plane);
        a.resize(nh);
        beta.resize(size_t(r) * nh);
        s0.resize(size_t(nh) * d * d);
        g2.resize(plane);
        o_norm.resize(d);

        for (auto& x : qkv) x = norm(rng);
        for (size_t i = 0; i < g1.size(); ++i) {
            if (aggressive) {
                // Mix of strong negative, near-zero, and large positive values to stress expf/prefix sums
                float u = uni(rng);
                g1[i] = (i % 17 == 0) ? (u * 25.0f) : (u * 4.0f - 1.5f);
            } else {
                g1[i] = norm(rng) * 2.0f;
            }
        }
        for (int h = 0; h < nh; ++h) {
            a[h] = aggressive ? (-0.5f - std::fabs(norm(rng)) * 1.5f) : (-0.3f - std::fabs(norm(rng)) * 0.7f);
        }
        for (auto& x : beta) x = norm(rng) * 1.5f;
        for (auto& x : s0) x = norm(rng) * 0.25f;
        for (auto& x : g2) x = norm(rng);
        for (auto& x : o_norm) x = 0.8f + 0.4f * uni(rng);
    }
};

// ============================================================================
// Correctness Test Suites
// ============================================================================

int test_prefill_correctness() {
    std::printf("\n=== [1] Chunked Tensor-Core WY Prefill Correctness ===\n");
    int failures = 0;

    struct Case {
        int n_head;
        int rows;
        float lb;
        bool aggressive;
    };
    const std::vector<Case> cases = {
        {32, 32,   -5.0f, false},
        {32, 33,   -5.0f, false},
        {32, 63,   -8.0f, true},
        {32, 64,   -8.0f, true},
        {32, 65,   -5.0f, false},
        {32, 512,  -8.0f, true},
        {64, 64,   -5.0f, false},
        {64, 100,  -8.0f, true},
        {64, 512,  -5.0f, false},
        {64, 1024, -5.0f, false},
        {64, 1024, -8.0f, true},
        {64, 4096, -5.0f, false},
        {64, 4096, -8.0f, true},
    };

    const std::pair<strata::poly::KdaChunkConfig, const char*> configs[] = {
        {strata::poly::KdaChunkConfig::C32_V32,     "C32_V32"},
        {strata::poly::KdaChunkConfig::C32_V64,     "C32_V64"},
        {strata::poly::KdaChunkConfig::C32_V64_W16, "C32_W16"},
        {strata::poly::KdaChunkConfig::C64_V32,     "C64_V32"},
        {strata::poly::KdaChunkConfig::C64_V64,     "C64_V64"},
        {strata::poly::KdaChunkConfig::C64_V64_W16, "C64_W16"},
    };

    uint32_t seed = 1001;
    for (const auto& tc : cases) {
        const int hd = 128;
        KdaCaseData data(tc.n_head, hd, tc.rows, tc.lb, 1e-6f, seed++, tc.aggressive);
        const size_t plane = size_t(tc.rows) * tc.n_head * hd;
        const size_t s_elems = size_t(tc.n_head) * hd * hd;

        DevBuf<float> d_qkv_ref(data.qkv.size()), d_g1_ref(data.g1.size());
        DevBuf<float> d_qkv_orig(data.qkv.size()), d_g1_orig(data.g1.size());
        DevBuf<float> d_a(data.a.size()), d_beta(data.beta.size()), d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s0(s_elems), d_s_ref(s_elems), d_s_got(s_elems);
        DevBuf<float> d_out_ref(plane), d_out_got(plane);

        d_qkv_orig.upload(data.qkv);
        d_g1_orig.upload(data.g1);
        d_qkv_ref.copy_from(d_qkv_orig);
        d_g1_ref.copy_from(d_g1_orig);
        d_a.upload(data.a);
        d_beta.upload(data.beta);
        d_g2.upload(data.g2);
        d_onorm.upload(data.o_norm);
        d_s0.upload(data.s0);
        d_s_ref.copy_from(d_s0);

        ref_kda::kda_step_ref(d_qkv_ref.ptr, d_g1_ref.ptr, d_a.ptr, d_beta.ptr, d_s_ref.ptr,
                              d_g2.ptr, d_onorm.ptr, d_out_ref.ptr, hd, tc.n_head, tc.rows,
                              tc.lb, data.norm_eps, nullptr);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_out_ref, h_s_ref, h_out_got, h_s_got;
        d_out_ref.download(h_out_ref);
        d_s_ref.download(h_s_ref);

        for (const auto& [cfg, name] : configs) {
            d_s_got.copy_from(d_s0);
            CK(cudaMemset(d_out_got.ptr, 0, plane * sizeof(float)));
            bool ok = strata::poly::kda_step_chunk_mma_cfg(
                d_qkv_orig.ptr, d_g1_orig.ptr, d_a.ptr, d_beta.ptr, d_s_got.ptr,
                d_g2.ptr, d_onorm.ptr, d_out_got.ptr, hd, tc.n_head, tc.rows,
                tc.lb, data.norm_eps, nullptr, cfg);
            CK(cudaDeviceSynchronize());

            d_out_got.download(h_out_got);
            d_s_got.download(h_s_got);
            auto mo = compare_vecs(h_out_ref, h_out_got);
            auto ms = compare_vecs(h_s_ref, h_s_got);
            const bool pass = ok && mo.n_nan == 0 && ms.n_nan == 0 &&
                              mo.max_rel < 5e-4 && ms.max_rel < 5e-4;
            if (!pass) ++failures;
            std::printf("  [%-4s] H=%2d rows=%4d lb=%4.1f %s %-7s | out: maxRel=%.2e l2=%.2e maxAbs=%.2e | s: maxRel=%.2e l2=%.2e\n",
                        pass ? "PASS" : "FAIL", tc.n_head, tc.rows, tc.lb,
                        tc.aggressive ? "aggr" : "norm", name,
                        mo.max_rel, mo.l2_rel, mo.max_abs, ms.max_rel, ms.l2_rel);
        }
    }

    // Check unified dispatcher kda_step_h100 (both prefill rows=1024 and decode rows=8 + snap_bits) + fallback guards
    {
        const int nh = 64, hd = 128, r_pf = 1024;
        KdaCaseData data(nh, hd, r_pf, -5.0f, 1e-6f, 1999, true);
        const size_t plane = size_t(r_pf) * nh * hd, s_elems = size_t(nh) * hd * hd;
        DevBuf<float> d_qkv_r(data.qkv.size()), d_g1_r(data.g1.size()), d_qkv(data.qkv.size()), d_g1(data.g1.size());
        DevBuf<float> d_a(data.a.size()), d_beta(data.beta.size()), d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s0(s_elems), d_s_ref(s_elems), d_s_got(s_elems), d_out_ref(plane), d_out_got(plane);
        d_qkv.upload(data.qkv); d_g1.upload(data.g1); d_qkv_r.copy_from(d_qkv); d_g1_r.copy_from(d_g1);
        d_a.upload(data.a); d_beta.upload(data.beta); d_g2.upload(data.g2); d_onorm.upload(data.o_norm);
        d_s0.upload(data.s0); d_s_ref.copy_from(d_s0); d_s_got.copy_from(d_s0);

        ref_kda::kda_step_ref(d_qkv_r.ptr, d_g1_r.ptr, d_a.ptr, d_beta.ptr, d_s_ref.ptr,
                              d_g2.ptr, d_onorm.ptr, d_out_ref.ptr, hd, nh, r_pf, -5.0f, 1e-6f, nullptr);
        bool ran = strata::poly::kda_step_h100(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s_got.ptr,
                                               d_g2.ptr, d_onorm.ptr, d_out_got.ptr, hd, nh, r_pf, -5.0f, 1e-6f, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> ho_r, ho_g, hs_r, hs_g, hqkv_after, hg1_after;
        d_out_ref.download(ho_r); d_out_got.download(ho_g);
        d_s_ref.download(hs_r); d_s_got.download(hs_g);
        d_qkv.download(hqkv_after); d_g1.download(hg1_after);
        auto mo = compare_vecs(ho_r, ho_g);
        auto ms = compare_vecs(hs_r, hs_g);
        bool untouched = (hqkv_after == data.qkv) && (hg1_after == data.g1);
        bool ok_auto = ran && untouched && mo.max_rel < 5e-4 && ms.max_rel < 5e-4;
        if (!ok_auto) ++failures;
        std::printf("  [%-4s] kda_step_h100 Auto (H=64 rows=1024 aggr, inputs untouched=%d) | outRel=%.2e sRel=%.2e\n",
                    ok_auto ? "PASS" : "FAIL", int(untouched), mo.max_rel, ms.max_rel);

        float dummy = 0.0f;
        bool fb1 = strata::poly::kda_step_chunk_mma(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                                                    64, 32, 64, -5.0f, 1e-6f, nullptr);
        bool fb2 = strata::poly::kda_step_chunk_mma(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                                                    128, 32, 16, -5.0f, 1e-6f, nullptr);
        bool fb3 = strata::poly::kda_step_chunk_mma(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                                                    128, 32, 64, -5.0f, 1e-6f, nullptr, &dummy, 1024, 1ull);
        bool fb4 = strata::poly::kda_step_chunk_mma(&dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy,
                                                    128, 32, 64, 1.0f, 1e-6f, nullptr);
        bool ok = (!fb1 && !fb2 && !fb3 && !fb4);
        if (!ok) ++failures;
        std::printf("  [%-4s] Fallback guards (hd!=128, rows<32, snap!=null, lb>0)\n", ok ? "PASS" : "FAIL");
    }
    return failures;
}

int test_decode_and_snap_correctness() {
    std::printf("\n=== [2] Decode / Verify & Sparse uint64_t snap_bits Correctness ===\n");
    int failures = 0;

    const std::pair<strata::poly::KdaDecodeConfig, const char*> dcfgs[] = {
        {strata::poly::KdaDecodeConfig::Split4_TwoLaunch, "S4_2L"},
        {strata::poly::KdaDecodeConfig::Split8_TwoLaunch, "S8_2L"},
        {strata::poly::KdaDecodeConfig::Split2_Cluster,   "S2_Cl"},
        {strata::poly::KdaDecodeConfig::Split4_Cluster,   "S4_Cl"},
        {strata::poly::KdaDecodeConfig::Split8_Cluster,   "S8_Cl"},
        {strata::poly::KdaDecodeConfig::Split2_Hibana,    "S2_Hb"},
    };

    struct DecCase {
        int n_head;
        int rows;
        float lb;
        uint64_t snap_bits;
    };
    const std::vector<DecCase> cases = {
        {32, 1,  -5.0f, 0ull},
        {64, 1,  -5.0f, 0ull},
        {64, 1,  -8.0f, 1ull},
        {32, 4,  -8.0f, 0b0111ull},
        {64, 4,  -5.0f, 0b1011ull},
        {32, 8,  -5.0f, 0b10101010ull},
        {64, 8,  -5.0f, 0b01111111ull},
        {64, 8,  -8.0f, 0b10100101ull},   // sparse snaps_spread() pattern!
        {64, 12, -5.0f, 0b100010001001ull}, // multi-batch (> DEC_TB=8) + sparse snaps!
    };

    uint32_t seed = 2001;
    for (const auto& tc : cases) {
        const int hd = 128;
        KdaCaseData data(tc.n_head, hd, tc.rows, tc.lb, 1e-6f, seed++, tc.lb < -6.0f);
        const size_t plane = size_t(tc.rows) * tc.n_head * hd;
        const size_t s_elems = size_t(tc.n_head) * hd * hd;
        // Stride larger than s_elems to verify non-tight stride handling (like rec_n_ in Glm5Next!)
        const size_t stride = s_elems + 3 * size_t(tc.n_head) * hd * 3;
        const int n_snap = __builtin_popcountll(tc.snap_bits);

        DevBuf<float> d_qkv(data.qkv.size()), d_g1(data.g1.size());
        DevBuf<float> d_a(data.a.size()), d_beta(data.beta.size()), d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s0(s_elems), d_s_ref(s_elems), d_s_got(s_elems);
        DevBuf<float> d_out_ref(plane), d_out_got(plane);
        // Reference captures ALL `rows` snapshots so we can compare any sparse bit subset!
        DevBuf<float> d_snap_all_ref(size_t(tc.rows) * stride);
        DevBuf<float> d_snap_got(std::max<size_t>(1, size_t(n_snap) * stride));

        d_qkv.upload(data.qkv);
        d_g1.upload(data.g1);
        d_a.upload(data.a);
        d_beta.upload(data.beta);
        d_g2.upload(data.g2);
        d_onorm.upload(data.o_norm);
        d_s0.upload(data.s0);
        d_s_ref.copy_from(d_s0);

        ref_kda::kda_step_ref(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s_ref.ptr,
                              d_g2.ptr, d_onorm.ptr, d_out_ref.ptr, hd, tc.n_head, tc.rows,
                              tc.lb, data.norm_eps, nullptr, d_snap_all_ref.ptr, stride, tc.rows);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_out_ref, h_s_ref, h_snap_all_ref;
        d_out_ref.download(h_out_ref);
        d_s_ref.download(h_s_ref);
        d_snap_all_ref.download(h_snap_all_ref);

        for (const auto& [cfg, name] : dcfgs) {
            d_s_got.copy_from(d_s0);
            CK(cudaMemset(d_out_got.ptr, 0, plane * sizeof(float)));
            CK(cudaMemset(d_snap_got.ptr, 0, std::max<size_t>(1, size_t(n_snap) * stride) * sizeof(float)));

            bool ok = strata::poly::kda_step_decode_h100_cfg(
                d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s_got.ptr,
                d_g2.ptr, d_onorm.ptr, d_out_got.ptr, hd, tc.n_head, tc.rows,
                tc.lb, data.norm_eps, nullptr,
                n_snap > 0 ? d_snap_got.ptr : nullptr, stride, tc.snap_bits, cfg);
            CK(cudaDeviceSynchronize());

            std::vector<float> h_out_got, h_s_got, h_snap_got;
            d_out_got.download(h_out_got);
            d_s_got.download(h_s_got);
            auto mo = compare_vecs(h_out_ref, h_out_got);
            auto ms = compare_vecs(h_s_ref, h_s_got);

            double max_snap_rel = 0.0;
            int snap_nan = 0;
            if (n_snap > 0) {
                d_snap_got.download(h_snap_got);
                int slot = 0;
                for (int r = 0; r < tc.rows; ++r) {
                    if ((tc.snap_bits >> r) & 1ull) {
                        std::vector<float> ref_slot(h_snap_all_ref.begin() + size_t(r) * stride,
                                                    h_snap_all_ref.begin() + size_t(r) * stride + s_elems);
                        std::vector<float> got_slot(h_snap_got.begin() + size_t(slot) * stride,
                                                    h_snap_got.begin() + size_t(slot) * stride + s_elems);
                        auto msn = compare_vecs(ref_slot, got_slot);
                        max_snap_rel = std::max(max_snap_rel, msn.max_rel);
                        snap_nan += msn.n_nan;
                        ++slot;
                    }
                }
            }

            const bool pass = ok && mo.n_nan == 0 && ms.n_nan == 0 && snap_nan == 0 &&
                              mo.max_rel < 1e-5 && ms.max_rel < 1e-5 && max_snap_rel < 1e-5;
            if (!pass) ++failures;
            std::printf("  [%-4s] H=%2d rows=%2d lb=%4.1f bits=0x%03llx %-5s | outRel=%.2e sRel=%.2e snapRel=%.2e\n",
                        pass ? "PASS" : "FAIL", tc.n_head, tc.rows, tc.lb,
                        (unsigned long long) tc.snap_bits, name, mo.max_rel, ms.max_rel, max_snap_rel);
        }
    }
    return failures;
}

int test_conv_and_pdl_graph() {
    std::printf("\n=== [3] Spread-Snapshot Conv1D & CUDA Graph + PDL Chained Test ===\n");
    int failures = 0;

    struct ConvCase {
        int d_inner;
        int rows;
        uint64_t snap_bits;
    };
    const std::vector<ConvCase> ccases = {
        {4096, 1,    0ull},
        {8192, 1,    1ull},
        {8192, 4,    0b0111ull},
        {8192, 8,    0b10100101ull},
        {8192, 12,   0b100010100011ull},
        {8192, 64,   0ull},
        {8192, 1024, 0ull},
    };

    std::mt19937 rng(3001);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    for (const auto& tc : ccases) {
        const size_t n_proj = size_t(3) * tc.rows * tc.d_inner;
        const size_t st_elems = size_t(3) * tc.d_inner * 3;
        const size_t stride = st_elems + 1024;
        const int n_snap = __builtin_popcountll(tc.snap_bits);

        std::vector<float> h_proj(n_proj), h_st0(st_elems), h_wq(4 * tc.d_inner), h_wk(4 * tc.d_inner), h_wv(4 * tc.d_inner);
        for (auto& x : h_proj) x = norm(rng);
        for (auto& x : h_st0) x = norm(rng);
        for (auto& x : h_wq) x = norm(rng) * 0.5f;
        for (auto& x : h_wk) x = norm(rng) * 0.5f;
        for (auto& x : h_wv) x = norm(rng) * 0.5f;

        DevBuf<float> d_proj(n_proj), d_st0(st_elems), d_st_ref(st_elems), d_st_got(st_elems);
        DevBuf<float> d_wq(h_wq.size()), d_wk(h_wk.size()), d_wv(h_wv.size());
        DevBuf<float> d_out_ref(n_proj), d_out_got(n_proj);
        DevBuf<float> d_snap_all_ref(std::max<size_t>(1, size_t(tc.rows) * stride));
        DevBuf<float> d_snap_got(std::max<size_t>(1, size_t(n_snap) * stride));

        d_proj.upload(h_proj);
        d_st0.upload(h_st0);
        d_wq.upload(h_wq);
        d_wk.upload(h_wk);
        d_wv.upload(h_wv);
        d_st_ref.copy_from(d_st0);
        d_st_got.copy_from(d_st0);

        ref_kda::kda_conv_ref(d_proj.ptr, d_st_ref.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_out_ref.ptr,
                              tc.d_inner, tc.rows, nullptr,
                              n_snap > 0 ? d_snap_all_ref.ptr : nullptr, stride, n_snap > 0 ? tc.rows : 0);
        strata::poly::kda_conv_decode_h100(d_proj.ptr, d_st_got.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_out_got.ptr,
                                           tc.d_inner, tc.rows, nullptr,
                                           n_snap > 0 ? d_snap_got.ptr : nullptr, stride, tc.snap_bits);
        CK(cudaDeviceSynchronize());

        std::vector<float> h_out_ref, h_out_got, h_st_ref, h_st_got;
        d_out_ref.download(h_out_ref);
        d_out_got.download(h_out_got);
        d_st_ref.download(h_st_ref);
        d_st_got.download(h_st_got);
        auto mo = compare_vecs(h_out_ref, h_out_got);
        auto ms = compare_vecs(h_st_ref, h_st_got);

        double max_snap_rel = 0.0;
        if (n_snap > 0) {
            std::vector<float> h_snap_ref, h_snap_got;
            d_snap_all_ref.download(h_snap_ref);
            d_snap_got.download(h_snap_got);
            int slot = 0;
            for (int r = 0; r < tc.rows; ++r) {
                if ((tc.snap_bits >> r) & 1ull) {
                    std::vector<float> ref_slot(h_snap_ref.begin() + size_t(r) * stride,
                                                h_snap_ref.begin() + size_t(r) * stride + st_elems);
                    std::vector<float> got_slot(h_snap_got.begin() + size_t(slot) * stride,
                                                h_snap_got.begin() + size_t(slot) * stride + st_elems);
                    max_snap_rel = std::max(max_snap_rel, compare_vecs(ref_slot, got_slot).max_rel);
                    ++slot;
                }
            }
        }
        const bool pass = mo.n_nan == 0 && ms.n_nan == 0 && mo.max_rel < 1e-6 && ms.max_rel < 1e-6 && max_snap_rel < 1e-6;
        if (!pass) ++failures;
        std::printf("  [%-4s] conv d=%4d rows=%4d bits=0x%03llx | outRel=%.2e stRel=%.2e snapRel=%.2e\n",
                    pass ? "PASS" : "FAIL", tc.d_inner, tc.rows, (unsigned long long) tc.snap_bits,
                    mo.max_rel, ms.max_rel, max_snap_rel);
    }

    // Chained CUDA Graph + PDL test: kda_conv_decode_h100 -> kda_step_decode_h100 (rows = 1, 8, H = 64)
    for (int rows : {1, 8}) {
        const int n_head = 64, hd = 128, d_inner = n_head * hd;
        KdaCaseData data(n_head, hd, rows, -5.0f, 1e-6f, 4000 + rows, false);
        const size_t n_proj = data.qkv.size();
        const size_t st_elems = size_t(3) * d_inner * 3;
        const size_t s_elems = size_t(n_head) * hd * hd;
        const size_t plane = size_t(rows) * d_inner;

        std::vector<float> h_st0(st_elems), h_wq(4 * d_inner), h_wk(4 * d_inner), h_wv(4 * d_inner);
        for (auto& x : h_st0) x = norm(rng);
        for (auto& x : h_wq) x = norm(rng) * 0.5f;
        for (auto& x : h_wk) x = norm(rng) * 0.5f;
        for (auto& x : h_wv) x = norm(rng) * 0.5f;

        DevBuf<float> d_proj(n_proj), d_qkv_ref(n_proj), d_qkv_got(n_proj);
        DevBuf<float> d_cst0(st_elems), d_cst_ref(st_elems), d_cst_got(st_elems);
        DevBuf<float> d_wq(h_wq.size()), d_wk(h_wk.size()), d_wv(h_wv.size());
        DevBuf<float> d_g1(data.g1.size()), d_a(data.a.size()), d_beta(data.beta.size());
        DevBuf<float> d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s0(s_elems), d_s_ref(s_elems), d_s_got(s_elems);
        DevBuf<float> d_out_ref(plane), d_out_got(plane);

        d_proj.upload(data.qkv);
        d_cst0.upload(h_st0);
        d_wq.upload(h_wq); d_wk.upload(h_wk); d_wv.upload(h_wv);
        d_g1.upload(data.g1); d_a.upload(data.a); d_beta.upload(data.beta);
        d_g2.upload(data.g2); d_onorm.upload(data.o_norm);
        d_s0.upload(data.s0);

        d_cst_ref.copy_from(d_cst0);
        d_s_ref.copy_from(d_s0);
        ref_kda::kda_conv_ref(d_proj.ptr, d_cst_ref.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_qkv_ref.ptr, d_inner, rows, nullptr);
        ref_kda::kda_step_ref(d_qkv_ref.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s_ref.ptr,
                              d_g2.ptr, d_onorm.ptr, d_out_ref.ptr, hd, n_head, rows, -5.0f, 1e-6f, nullptr);
        CK(cudaDeviceSynchronize());

        // Capture PDL-enabled graph on non-blocking stream!
        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        d_cst_got.copy_from(d_cst0);
        d_s_got.copy_from(d_s0);

        strata::kernels::pdl_scope() = true;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        strata::poly::kda_conv_decode_h100(d_proj.ptr, d_cst_got.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr,
                                           d_qkv_got.ptr, d_inner, rows, st);
        strata::poly::kda_step_decode_h100(d_qkv_got.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s_got.ptr,
                                           d_g2.ptr, d_onorm.ptr, d_out_got.ptr, hd, n_head, rows,
                                           -5.0f, 1e-6f, st);
        CK(cudaStreamEndCapture(st, &graph));
        strata::kernels::pdl_scope() = false;

        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));

        std::vector<float> h_out_ref, h_out_got, h_s_ref, h_s_got;
        d_out_ref.download(h_out_ref);
        d_out_got.download(h_out_got);
        d_s_ref.download(h_s_ref);
        d_s_got.download(h_s_got);
        auto mo = compare_vecs(h_out_ref, h_out_got);
        auto ms = compare_vecs(h_s_ref, h_s_got);
        bool pass = mo.n_nan == 0 && ms.n_nan == 0 && mo.max_rel < 1e-5 && ms.max_rel < 1e-5;
        if (!pass) ++failures;
        std::printf("  [%-4s] CUDA Graph + PDL (conv -> kda_step) H=64 rows=%d | outRel=%.2e sRel=%.2e\n",
                    pass ? "PASS" : "FAIL", rows, mo.max_rel, ms.max_rel);

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        CK(cudaStreamDestroy(st));
    }

    return failures;
}

// ============================================================================
// H100 Performance Benchmarks
// ============================================================================

template <typename Fn>
double bench_us(Fn&& fn, int warmup = 10, int iters = 50, cudaStream_t stream = nullptr) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    CK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(t1, stream));
    CK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, t0, t1));
    CK(cudaEventDestroy(t0));
    CK(cudaEventDestroy(t1));
    return (double(ms) * 1000.0) / double(iters);
}

void bench_prefill() {
    std::printf("\n=== [4] H100 Prefill Benchmark (Baseline vs Chunked WY MMA, 34 KDA layers) ===\n");
    std::printf("  %2s %5s | %9s | %8s %8s %8s %8s %8s %8s | %7s | %10s (34L)\n",
                "H", "rows", "Base(us)", "C32_V32", "C32_V64", "C32_W16", "C64_V32", "C64_V64", "C64_W16",
                "Speedup", "Best tok/s");
    std::printf("  -----------------------------------------------------------------------------------------------------\n");

    const std::vector<std::pair<int, int>> shapes = {
        {64, 64}, {64, 512}, {64, 1024}, {64, 4096}, {64, 8192},
        {32, 64}, {32, 512}, {32, 1024}, {32, 4096},
    };
    for (const auto& [nh, rows] : shapes) {
        const int hd = 128;
        KdaCaseData data(nh, hd, rows, -5.0f, 1e-6f, 5000 + rows + nh, false);
        const size_t plane = size_t(rows) * nh * hd;
        const size_t s_elems = size_t(nh) * hd * hd;

        DevBuf<float> d_qkv(data.qkv.size()), d_g1(data.g1.size());
        DevBuf<float> d_qkv_rw(data.qkv.size()), d_g1_rw(data.g1.size());
        DevBuf<float> d_a(data.a.size()), d_beta(data.beta.size()), d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s(s_elems), d_out(plane);

        d_qkv.upload(data.qkv); d_g1.upload(data.g1);
        d_qkv_rw.copy_from(d_qkv); d_g1_rw.copy_from(d_g1);
        d_a.upload(data.a); d_beta.upload(data.beta); d_g2.upload(data.g2); d_onorm.upload(data.o_norm);
        d_s.upload(data.s0);

        const int iters = (rows >= 4096) ? 15 : 40;
        const int warm = (rows >= 4096) ? 3 : 8;

        double us_base = bench_us([&] {
            ref_kda::kda_step_ref(d_qkv_rw.ptr, d_g1_rw.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                                  d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, nh, rows, -5.0f, 1e-6f, nullptr);
        }, warm, iters);

        double us_cfg[6];
        const strata::poly::KdaChunkConfig cfgs[6] = {
            strata::poly::KdaChunkConfig::C32_V32,
            strata::poly::KdaChunkConfig::C32_V64,
            strata::poly::KdaChunkConfig::C32_V64_W16,
            strata::poly::KdaChunkConfig::C64_V32,
            strata::poly::KdaChunkConfig::C64_V64,
            strata::poly::KdaChunkConfig::C64_V64_W16,
        };
        for (int ci = 0; ci < 6; ++ci) {
            d_s.upload(data.s0);
            us_cfg[ci] = bench_us([&] {
                strata::poly::kda_step_chunk_mma_cfg(
                    d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                    d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, nh, rows, -5.0f, 1e-6f, nullptr, cfgs[ci]);
            }, warm, iters);
        }
        double best_us = std::min({us_cfg[0], us_cfg[1], us_cfg[2], us_cfg[3], us_cfg[4], us_cfg[5]});
        double kda34_tok_s = (double(rows) / (best_us * 34.0 * 1e-6));
        std::printf("  %2d %5d | %9.1f | %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f | %6.2fx | %10.0f\n",
                    nh, rows, us_base, us_cfg[0], us_cfg[1], us_cfg[2], us_cfg[3], us_cfg[4], us_cfg[5],
                    us_base / best_us, kda34_tok_s);
    }
}

void bench_decode() {
    std::printf("\n=== [5] H100 Decode / Speculative Verify Benchmark (34 KDA layers) ===\n");
    std::printf("  %2s %4s %4s | %8s | %8s %8s %8s %8s %8s %8s | %7s | %10s (34L)\n",
                "H", "rows", "snap", "Base(us)", "S4_2L", "S8_2L", "S2_Cl", "S4_Cl", "S8_Cl", "S2_Hb",
                "Speedup", "Best tok/s");
    std::printf("  -----------------------------------------------------------------------------------------------------\n");

    struct DShape {
        int nh;
        int rows;
        uint64_t bits;
    };
    const std::vector<DShape> shapes = {
        {64, 1, 0ull},
        {64, 4, 0ull},
        {64, 4, 0b0111ull},
        {64, 8, 0ull},
        {64, 8, 0b01010101ull},   // sparse 4 snaps in window=8!
        {64, 8, 0b01111111ull},   // dense 7 snaps in window=8!
        {32, 1, 0ull},
        {32, 4, 0ull},
        {32, 8, 0b01010101ull},
    };
    const strata::poly::KdaDecodeConfig dcfgs[6] = {
        strata::poly::KdaDecodeConfig::Split4_TwoLaunch,
        strata::poly::KdaDecodeConfig::Split8_TwoLaunch,
        strata::poly::KdaDecodeConfig::Split2_Cluster,
        strata::poly::KdaDecodeConfig::Split4_Cluster,
        strata::poly::KdaDecodeConfig::Split8_Cluster,
        strata::poly::KdaDecodeConfig::Split2_Hibana,
    };

    for (const auto& sc : shapes) {
        const int hd = 128;
        KdaCaseData data(sc.nh, hd, sc.rows, -5.0f, 1e-6f, 6000 + sc.rows + sc.nh, false);
        const size_t plane = size_t(sc.rows) * sc.nh * hd;
        const size_t s_elems = size_t(sc.nh) * hd * hd;
        const size_t stride = s_elems;
        const int n_snap = __builtin_popcountll(sc.bits);

        DevBuf<float> d_qkv(data.qkv.size()), d_g1(data.g1.size());
        DevBuf<float> d_a(data.a.size()), d_beta(data.beta.size()), d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s(s_elems), d_out(plane);
        DevBuf<float> d_snap(std::max<size_t>(1, size_t(n_snap) * stride));

        d_qkv.upload(data.qkv); d_g1.upload(data.g1);
        d_a.upload(data.a); d_beta.upload(data.beta); d_g2.upload(data.g2); d_onorm.upload(data.o_norm);
        d_s.upload(data.s0);

        double us_base = bench_us([&] {
            ref_kda::kda_step_ref(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                                  d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, sc.nh, sc.rows, -5.0f, 1e-6f, nullptr,
                                  n_snap > 0 ? d_snap.ptr : nullptr, stride, n_snap);
        }, 20, 200);

        double us_d[6];
        for (int ci = 0; ci < 6; ++ci) {
            d_s.upload(data.s0);
            us_d[ci] = bench_us([&] {
                strata::poly::kda_step_decode_h100_cfg(
                    d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                    d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, sc.nh, sc.rows, -5.0f, 1e-6f, nullptr,
                    n_snap > 0 ? d_snap.ptr : nullptr, stride, sc.bits, dcfgs[ci]);
            }, 20, 200);
        }
        double best_us = std::min({us_d[0], us_d[1], us_d[2], us_d[3], us_d[4], us_d[5]});
        double kda34_tok_s = (double(sc.rows) / (best_us * 34.0 * 1e-6));
        std::printf("  %2d %4d %4d | %8.2f | %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f | %6.2fx | %10.0f\n",
                    sc.nh, sc.rows, n_snap, us_base,
                    us_d[0], us_d[1], us_d[2], us_d[3], us_d[4], us_d[5],
                    us_base / best_us, kda34_tok_s);
    }
}

void bench_conv_and_graph_pdl() {
    std::printf("\n=== [6] H100 Conv1D & Chained Graph (Conv -> Step) with PDL Benchmark (H=64, d=8192) ===\n");
    const int nh = 64, hd = 128, d_inner = nh * hd;
    std::mt19937 rng(7001);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    for (int rows : {1, 4, 8, 1024, 4096}) {
        const size_t n_proj = size_t(3) * rows * d_inner;
        const size_t st_elems = size_t(3) * d_inner * 3;
        std::vector<float> h_proj(n_proj, 0.1f), h_st(st_elems, 0.1f), h_w(4 * d_inner, 0.25f);
        DevBuf<float> d_proj(n_proj), d_st(st_elems), d_wq(4 * d_inner), d_wk(4 * d_inner), d_wv(4 * d_inner), d_out(n_proj);
        d_proj.upload(h_proj); d_st.upload(h_st); d_wq.upload(h_w); d_wk.upload(h_w); d_wv.upload(h_w);

        double us_ref = bench_us([&] {
            ref_kda::kda_conv_ref(d_proj.ptr, d_st.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_out.ptr, d_inner, rows, nullptr);
        }, 20, 200);
        double us_new = bench_us([&] {
            strata::poly::kda_conv_decode_h100(d_proj.ptr, d_st.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_out.ptr, d_inner, rows, nullptr);
        }, 20, 200);
        std::printf("  conv d=8192 rows=%4d | Base=%7.2f us | H100=%7.2f us | Speedup=%5.2fx\n",
                    rows, us_ref, us_new, us_ref / us_new);
    }

    // Chained Graph (Conv -> KDA Step) with PDL OFF vs PDL ON vs Baseline Graph!
    for (int rows : {1, 4, 8}) {
        KdaCaseData data(nh, hd, rows, -5.0f, 1e-6f, 8000 + rows, false);
        const size_t n_proj = data.qkv.size();
        const size_t st_elems = size_t(3) * d_inner * 3;
        const size_t s_elems = size_t(nh) * hd * hd;
        const size_t plane = size_t(rows) * d_inner;
        std::vector<float> h_st(st_elems, 0.1f), h_w(4 * d_inner, 0.25f);

        DevBuf<float> d_proj(n_proj), d_qkv(n_proj), d_cst(st_elems);
        DevBuf<float> d_wq(4 * d_inner), d_wk(4 * d_inner), d_wv(4 * d_inner);
        DevBuf<float> d_g1(data.g1.size()), d_a(data.a.size()), d_beta(data.beta.size());
        DevBuf<float> d_g2(data.g2.size()), d_onorm(data.o_norm.size());
        DevBuf<float> d_s(s_elems), d_out(plane);
        d_proj.upload(data.qkv); d_cst.upload(h_st);
        d_wq.upload(h_w); d_wk.upload(h_w); d_wv.upload(h_w);
        d_g1.upload(data.g1); d_a.upload(data.a); d_beta.upload(data.beta);
        d_g2.upload(data.g2); d_onorm.upload(data.o_norm); d_s.upload(data.s0);

        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

        auto bench_graph = [&](auto body, bool enable_pdl) -> double {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            strata::kernels::pdl_scope() = enable_pdl;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            body(st);
            CK(cudaStreamEndCapture(st, &g));
            strata::kernels::pdl_scope() = false;
            CK(cudaGraphInstantiate(&e, g, nullptr, nullptr, 0));
            double us = bench_us([&] { CK(cudaGraphLaunch(e, st)); }, 30, 400, st);
            CK(cudaGraphExecDestroy(e));
            CK(cudaGraphDestroy(g));
            return us;
        };

        double us_base_g = bench_graph([&](cudaStream_t s) {
            ref_kda::kda_conv_ref(d_proj.ptr, d_cst.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_qkv.ptr, d_inner, rows, s);
            ref_kda::kda_step_ref(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                                  d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, nh, rows, -5.0f, 1e-6f, s);
        }, false);

        double us_h100_nopdl = bench_graph([&](cudaStream_t s) {
            strata::poly::kda_conv_decode_h100(d_proj.ptr, d_cst.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_qkv.ptr, d_inner, rows, s);
            strata::poly::kda_step_decode_h100(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                                               d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, nh, rows, -5.0f, 1e-6f, s);
        }, false);

        double us_h100_pdl = bench_graph([&](cudaStream_t s) {
            strata::poly::kda_conv_decode_h100(d_proj.ptr, d_cst.ptr, d_wq.ptr, d_wk.ptr, d_wv.ptr, d_qkv.ptr, d_inner, rows, s);
            strata::poly::kda_step_decode_h100(d_qkv.ptr, d_g1.ptr, d_a.ptr, d_beta.ptr, d_s.ptr,
                                               d_g2.ptr, d_onorm.ptr, d_out.ptr, hd, nh, rows, -5.0f, 1e-6f, s);
        }, true);

        std::printf("  Graph(conv->step) H=64 rows=%d | Base=%6.2f us | H100=%6.2f us | H100+PDL=%6.2f us | Speedup=%5.2fx (34L=%.2f ms)\n",
                    rows, us_base_g, us_h100_nopdl, us_h100_pdl,
                    us_base_g / us_h100_pdl, us_h100_pdl * 34.0 / 1000.0);

        CK(cudaStreamDestroy(st));
    }
}

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d, %d SMs, opt-in SMEM=%zu bytes)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.sharedMemPerBlockOptin);

    int failures = 0;
    failures += test_prefill_correctness();
    failures += test_decode_and_snap_correctness();
    failures += test_conv_and_pdl_graph();

    if (failures > 0) {
        std::printf("\nFAILED: %d test case(s) failed!\n", failures);
        return 1;
    }
    std::printf("\nALL CORRECTNESS TESTS PASSED!\n");

    if (run_bench) {
        bench_prefill();
        bench_decode();
        bench_conv_and_graph_pdl();
    }
    return 0;
}
