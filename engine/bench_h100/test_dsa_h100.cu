// bench_h100/test_dsa_h100.cu - Standalone verification, CUDA Graph replay test, and H100 benchmark
// for H100-optimized GLM 5.3 Flash DSA (Indexer + FlashMLA) kernels against exact baseline copies
// from PolyStrata's src/poly/kernels.cu.
//
// Compile:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_90 -DSTRATA_DSA_STANDALONE \
//       -I/home/ubuntu/PolyStrata/engine/src/poly \
//       /home/ubuntu/PolyStrata/engine/bench_h100/test_dsa_h100.cu \
//       /home/ubuntu/PolyStrata/engine/src/poly/dsa_h100.cu \
//       -lcublas -o /tmp/test_dsa_h100
#include "dsa_h100.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#define CK_CUDA(call)                                                                                 \
    do {                                                                                              \
        cudaError_t err__ = (call);                                                                   \
        if (err__ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define CK_BLAS(call)                                                               \
    do {                                                                            \
        cublasStatus_t st__ = (call);                                               \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                        \
            fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, st__);  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// =================================================================================================
// Exact Baseline Reference Kernels (copied verbatim from PolyStrata src/poly/kernels.cu:963-1230, 3832-3908)
// =================================================================================================
namespace ref {

constexpr int WARP = 32;
constexpr int KEY_BLOCK = 16;
constexpr int IDX_DIM = 128, IDX_TILE = 32, IDX_WARPS = 8, IDX_SELECT = 1024;

inline unsigned grid(size_t n, unsigned b) { return unsigned((n + b - 1) / b); }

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

__device__ __forceinline__ float block_max(float x, float* part) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, WARP));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = part[0];
    for (int k = 1; k < int(blockDim.x) / WARP; ++k) m = fmaxf(m, part[k]);
    __syncthreads();
    return m;
}

__host__ __device__ inline int dsa_keys(int tok, long long pos, int dense_rows, int top_rows, int kpool) {
    const long long n = pos + tok + 1;
    return tok >= dense_rows ? top_rows + int(n % kpool) : int(n);
}

__global__ void dsa_keys_kernel(const half* __restrict__ cache, const int32_t* __restrict__ sel_all, int sel_stride,
                                int top_rows, int kpool, long long pos, int first, int dense_rows,
                                float* __restrict__ keys, int rank, int n_keys) {
    const int tok = first + blockIdx.y;
    const int n_sel = dsa_keys(tok, pos, dense_rows, top_rows, kpool);
    const int32_t* sel = tok >= dense_rows ? sel_all + size_t(tok - dense_rows) * sel_stride : nullptr;
    float* dst = keys + size_t(blockIdx.y) * n_keys * rank;
    const int j0 = blockIdx.x * KEY_BLOCK;
    for (int i = threadIdx.x; i < KEY_BLOCK * rank; i += blockDim.x) {
        const int j = j0 + i / rank, r = i % rank;
        if (j >= n_keys) return;
        dst[size_t(j) * rank + r] = j < n_sel ? __half2float(cache[size_t(sel ? sel[j] : j) * rank + r]) : 0.0f;
    }
}

__global__ void dsa_softmax_kernel(float* score, int n_keys, int top_rows, int kpool, long long pos, int first,
                                   int dense_rows) {
    __shared__ float part[8];
    const int n_sel = dsa_keys(first + blockIdx.y, pos, dense_rows, top_rows, kpool);
    float* row = score + (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * n_keys;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n_sel; j += blockDim.x) mx = fmaxf(mx, row[j]);
    mx = block_max(mx, part);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n_sel; j += blockDim.x) {
        row[j] = expf(row[j] - mx);
        sum += row[j];
    }
    const float inv = 1.0f / block_sum(sum, part);
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) row[j] = j < n_sel ? row[j] * inv : 0.0f;
}

__global__ void idx_store_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                 float* __restrict__ ring, int ring_rows, int dim, long long pos) {
    const int d = threadIdx.x;
    if (d >= dim) return;
    float* row = ring + size_t((pos + blockIdx.x) % ring_rows) * 2 * dim;
    row[d] = key[size_t(blockIdx.x) * dim + d];
    row[dim + d] = gate[size_t(blockIdx.x) * dim + d];
}

__global__ void idx_pool_kernel(const float* __restrict__ ring, int ring_rows, float* __restrict__ pool,
                                const float* __restrict__ ape, int dim, int kpool, long long pos) {
    const int d = threadIdx.x;
    const long long last = pos + blockIdx.x;
    if (d >= dim || (last + 1) % kpool != 0) return;
    const auto row = [&](int k) { return ring + size_t((last - kpool + 1 + k) % ring_rows) * 2 * dim; };
    float mx = -INFINITY;
    for (int k = 0; k < kpool; ++k) mx = fmaxf(mx, row(k)[dim + d] + ape[d + dim * k]);
    float sum = 0.0f, acc = 0.0f;
    for (int k = 0; k < kpool; ++k) {
        const float e = expf(row(k)[dim + d] + ape[d + dim * k] - mx);
        sum += e;
        acc += e * row(k)[d];
    }
    pool[size_t(last / kpool) * dim + d] = acc / sum;
}

template <int DIM>
__global__ void __launch_bounds__(IDX_WARPS * WARP)
    idx_score_kernel(const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ pool,
                     float* __restrict__ score, int score_stride, int n_head, int kpool, long long pos, float wscale,
                     int run, int rows) {
    __shared__ float4 tile[IDX_TILE * DIM / 4];
    const int warps = blockDim.x / WARP, h = threadIdx.x % WARP;
    const int tok = blockIdx.y * warps + threadIdx.x / WARP;
    const int first = blockIdx.x * run;
    const int last = min(first + run, int((pos + min(rows, int(blockIdx.y + 1) * warps)) / kpool));
    if (first >= last) return;
    const bool live = tok < rows;
    const int n_pool = live ? int((pos + tok + 1) / kpool) : 0;
    float qh[DIM];
    float wh = 0.0f;
    if (live && h < n_head) {
        const float4* src = reinterpret_cast<const float4*>(q + (size_t(tok) * n_head + h) * DIM);
#pragma unroll
        for (int d = 0; d < DIM / 4; ++d) {
            const float4 v = src[d];
            qh[4 * d] = v.x;
            qh[4 * d + 1] = v.y;
            qh[4 * d + 2] = v.z;
            qh[4 * d + 3] = v.w;
        }
        wh = w[size_t(tok) * n_head + h] * wscale;
    } else {
#pragma unroll
        for (int d = 0; d < DIM; ++d) qh[d] = 0.0f;
    }
    float* out = score + size_t(tok) * score_stride;
    const float4* keys = reinterpret_cast<const float4*>(pool);
    for (int p0 = first; p0 < last; p0 += IDX_TILE) {
        const int n = min(IDX_TILE, last - p0);
#pragma unroll 4
        for (int i = threadIdx.x; i < n * DIM / 4; i += blockDim.x) tile[i] = keys[size_t(p0) * (DIM / 4) + i];
        __syncthreads();
        const int m = min(n, n_pool - p0);
        for (int j = 0; j < m; j += 2) {
            const int j1 = min(j + 1, m - 1);
            const float4 *k0 = tile + j * (DIM / 4), *k1 = tile + j1 * (DIM / 4);
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int d = 0; d < DIM / 4; ++d) {
                const float4 a = k0[d], b = k1[d];
                d0 += qh[4 * d] * a.x;
                d1 += qh[4 * d] * b.x;
                d0 += qh[4 * d + 1] * a.y;
                d1 += qh[4 * d + 1] * b.y;
                d0 += qh[4 * d + 2] * a.z;
                d1 += qh[4 * d + 2] * b.z;
                d0 += qh[4 * d + 3] * a.w;
                d1 += qh[4 * d + 3] * b.w;
            }
            float s0 = 0.0f, s1 = 0.0f;
            if (h < n_head) {
                s0 += fmaxf(d0, 0.0f) * wh;
                s1 += fmaxf(d1, 0.0f) * wh;
            }
            s0 = warp_sum(s0);
            s1 = warp_sum(s1);
            if (h == 0) {
                out[p0 + j] = s0;
                if (j1 > j) out[p0 + j1] = s1;
            }
        }
        __syncthreads();
    }
}

__global__ void idx_weigh_kernel(const float* __restrict__ dot, const float* __restrict__ w,
                                 float* __restrict__ score, int score_stride, int n_pool, int n_head, int kpool,
                                 long long pos, float wscale) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tok = blockIdx.y;
    if (p >= (pos + tok + 1) / kpool) return;
    dot += tok * n_head * n_pool + p;
    w += tok * n_head;
    float acc = 0.0f;
    for (int h = 0; h < n_head; ++h) acc += fmaxf(dot[size_t(h) * n_pool], 0.0f) * (w[h] * wscale);
    score[tok * score_stride + p] = acc;
}

__device__ __forceinline__ uint32_t idx_key(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

__device__ __forceinline__ int block_before(int x, int* part, int* all) {
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, warps = blockDim.x / WARP;
    int in = x;
#pragma unroll
    for (int o = 1; o < WARP; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffff, in, o, WARP);
        if (lane >= o) in += y;
    }
    if (lane == WARP - 1) part[wid] = in;
    __syncthreads();
    if (wid == 0) {
        int v = lane < warps ? part[lane] : 0;
#pragma unroll
        for (int o = 1; o < WARP; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffff, v, o, WARP);
            if (lane >= o) v += y;
        }
        if (lane < warps) part[lane] = v;
    }
    __syncthreads();
    const int before = (wid ? part[wid - 1] : 0) + in - x;
    *all = part[warps - 1];
    __syncthreads();
    return before;
}

__global__ void __launch_bounds__(IDX_SELECT)
    idx_select_kernel(const float* __restrict__ score, int score_stride, int32_t* __restrict__ sel, int sel_stride,
                      int n_top, int kpool, long long pos) {
    extern __shared__ uint32_t chosen[];
    __shared__ int hist[IDX_SELECT / WARP][256], part[IDX_SELECT / WARP], pick[2];
    const long long at = pos + blockIdx.x;
    const int n_pool = int((at + 1) / kpool);
    const float* s = score + size_t(blockIdx.x) * score_stride;
    const int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP;
    uint32_t cut = 0, mask = 0;
    int want = n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int d = lane; d < 256; d += WARP) hist[wid][d] = 0;
        __syncwarp();
        for (int i = threadIdx.x; i < n_pool; i += blockDim.x) {
            const uint32_t k = idx_key(s[i]);
            if ((k & mask) == cut) atomicAdd(&hist[wid][(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x < 256) {
            int t = 0;
            for (int k = 0; k < IDX_SELECT / WARP; ++k) t += hist[k][threadIdx.x];
            hist[0][threadIdx.x] = t;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int d = 255, above = 0;
            for (; d > 0 && above + hist[0][d] < want; --d) above += hist[0][d];
            pick[0] = d;
            pick[1] = above;
        }
        __syncthreads();
        cut |= uint32_t(pick[0]) << shift;
        mask |= 255u << shift;
        want -= pick[1];
        __syncthreads();
    }
    const int per = (n_pool + int(blockDim.x) - 1) / int(blockDim.x);
    const int lo = threadIdx.x * per, hi = min(lo + per, n_pool);
    int g = 0, e = 0;
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = idx_key(s[i]);
        g += k > cut;
        e += k == cut;
    }
    int g_all, e_all;
    const int g0 = block_before(g, part, &g_all);
    int e0 = block_before(e, part, &e_all);
    const int need = n_top - g_all;
    int out = g0 + min(e0, need);
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = idx_key(s[i]);
        if (k > cut || (k == cut && e0++ < need)) {
            chosen[out] = i;
            chosen[n_top + out++] = k;
        }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < n_top; c += blockDim.x) {
        const uint32_t mine = chosen[n_top + c];
        int rank = 0;
        for (int k = 0; k < n_top; ++k) rank += chosen[n_top + k] > mine || (chosen[n_top + k] == mine && k < c);
        int32_t* row = sel + size_t(blockIdx.x) * sel_stride + size_t(rank) * kpool;
        for (int j = 0; j < kpool; ++j) row[j] = int32_t(chosen[c]) * kpool + j;
    }
    if (threadIdx.x != 0) return;
    int32_t* tail = sel + size_t(blockIdx.x) * sel_stride + size_t(n_top) * kpool;
    for (long long p = (long long) n_pool * kpool; p <= at; ++p) *tail++ = int32_t(p);
}

void idx_store(const float* key, const float* gate, float* ring, int ring_rows, int dim, int64_t pos, int rows,
               cudaStream_t st) {
    idx_store_kernel<<<rows, 256, 0, st>>>(key, gate, ring, ring_rows, dim, (long long) pos);
}

void idx_pool(const float* ring, int ring_rows, float* pool, const float* ape, int dim, int kpool, int64_t pos,
              int rows, cudaStream_t st) {
    idx_pool_kernel<<<rows, 256, 0, st>>>(ring, ring_rows, pool, ape, dim, kpool, (long long) pos);
}

void idx_score(const float* q, const float* w, const float* pool, float* score, int score_stride, int dim,
               int n_head, int kpool, int64_t pos, int rows, cudaStream_t st) {
    const int n_pool = int((pos + rows) / kpool);
    if (n_pool == 0) return;
    const int run = std::max(IDX_TILE, std::min(1024, n_pool / 512 / IDX_TILE * IDX_TILE));
    const int warps = std::min(rows, IDX_WARPS);
    idx_score_kernel<IDX_DIM><<<dim3((n_pool + run - 1) / run, (rows + warps - 1) / warps), warps * WARP, 0, st>>>(
        q, w, pool, score, score_stride, n_head, kpool, (long long) pos,
        1.0f / std::sqrt(float(dim) * float(n_head)), run, rows);
}

void idx_score_batch(cublasHandle_t blas, const float* q, const float* w, const float* pool, float* score,
                     int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows, float* work,
                     size_t work_floats, cudaStream_t st) {
    const float one = 1.0f, zero = 0.0f;
    const int n_pool = int((pos + rows) / kpool);
    if (n_pool == 0) return;
    const int chunk = int(std::min<size_t>(65535, work_floats / (size_t(n_pool) * n_head)));
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        CK_BLAS(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_pool, c * n_head, dim, &one, pool, dim,
                            q + size_t(first) * n_head * dim, dim, &zero, work, n_pool));
        idx_weigh_kernel<<<dim3(grid(n_pool, 256), c), 256, 0, st>>>(
            work, w + size_t(first) * n_head, score + size_t(first) * score_stride, score_stride, n_pool, n_head,
            kpool, (long long) pos + first, 1.0f / std::sqrt(float(dim) * float(n_head)));
    }
}

void idx_select(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int kpool,
                int64_t pos, int rows, cudaStream_t st) {
    idx_select_kernel<<<rows, IDX_SELECT, 2 * size_t(n_top) * sizeof(uint32_t), st>>>(
        score, score_stride, sel, sel_stride, n_top, kpool, (long long) pos);
}

void dsa_attend(cublasHandle_t blas, const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
                int top_rows, int kpool, int64_t pos, int rows, int dense_rows, float* keys, float* score,
                int chunk, float* out, int rank, int n_head, float scale, cudaStream_t st) {
    const float one = 1.0f, zero = 0.0f;
    const long long head = (long long) n_head * rank;
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        int n_keys = 0;
        for (int t = first; t < first + c; ++t)
            n_keys = std::max(n_keys, dsa_keys(t, (long long) pos, dense_rows, top_rows, kpool));
        const long long key_n = (long long) n_keys * rank, score_n = (long long) n_head * n_keys;
        dsa_keys_kernel<<<dim3(grid(n_keys, KEY_BLOCK), c), 256, 0, st>>>(
            (const half*) cache, sel, sel_stride, top_rows, kpool, (long long) pos, first, dense_rows, keys, rank,
            n_keys);
        CK_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_keys, n_head, rank, &scale, keys, rank,
                                          key_n, q + size_t(first) * head, rank, head, &zero, score, n_keys,
                                          score_n, c));
        dsa_softmax_kernel<<<dim3(n_head, c), 256, 0, st>>>(score, n_keys, top_rows, kpool, (long long) pos, first,
                                                            dense_rows);
        CK_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, rank, n_head, n_keys, &one, keys, rank,
                                          key_n, score, n_keys, score_n, &zero, out + size_t(first) * head, rank,
                                          head, c));
    }
}

}  // namespace ref

// =================================================================================================
// Utilities
// =================================================================================================
struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = double(a[i]) - double(b[i]);
        max_abs = std::max(max_abs, std::abs(d));
        diff_sq += d * d;
        ref_sq += double(a[i]) * double(a[i]);
    }
    return {max_abs, ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq)};
}

template <typename F>
double bench_us(cudaStream_t st, F&& fn, int warmup = 10, int iters = 50) {
    for (int i = 0; i < warmup; ++i) fn();
    CK_CUDA(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CK_CUDA(cudaEventCreate(&e0));
    CK_CUDA(cudaEventCreate(&e1));
    CK_CUDA(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) fn();
    CK_CUDA(cudaEventRecord(e1, st));
    CK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.f;
    CK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CK_CUDA(cudaEventDestroy(e0));
    CK_CUDA(cudaEventDestroy(e1));
    return double(ms) * 1000.0 / double(iters);
}

void fill_normal(std::vector<float>& v, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (float& x : v) x = dist(rng);
}

void fill_f16_normal(std::vector<uint16_t>& v, std::mt19937& rng, float scale = 1.0f) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (uint16_t& x : v) {
        __half h = __float2half_rn(dist(rng));
        std::memcpy(&x, &h, sizeof(uint16_t));
    }
}

double topk_overlap_rate(const std::vector<float>& ref_s, const std::vector<float>& cand_s,
                         int rows, int stride, int64_t pos, int kpool, int n_top) {
    double total_ov = 0.0;
    int counted = 0;
    for (int r = 0; r < rows; ++r) {
        const int n_pool = int((pos + r + 1) / kpool);
        if (n_pool <= n_top) continue;
        std::vector<int> idx_r(n_pool), idx_c(n_pool);
        for (int i = 0; i < n_pool; ++i) idx_r[i] = idx_c[i] = i;
        const float* pr = ref_s.data() + size_t(r) * stride;
        const float* pc = cand_s.data() + size_t(r) * stride;
        auto cmp_r = [&](int a, int b) { return pr[a] != pr[b] ? pr[a] > pr[b] : a < b; };
        auto cmp_c = [&](int a, int b) { return pc[a] != pc[b] ? pc[a] > pc[b] : a < b; };
        std::nth_element(idx_r.begin(), idx_r.begin() + n_top, idx_r.end(), cmp_r);
        std::nth_element(idx_c.begin(), idx_c.begin() + n_top, idx_c.end(), cmp_c);
        std::unordered_set<int> set_r(idx_r.begin(), idx_r.begin() + n_top);
        int hit = 0;
        for (int i = 0; i < n_top; ++i) hit += set_r.count(idx_c[i]) ? 1 : 0;
        total_ov += double(hit) / double(n_top);
        ++counted;
    }
    return counted > 0 ? total_ov / counted : 1.0;
}

// =================================================================================================
// Main Verification + Benchmark Suite
// =================================================================================================
int main() {
    using namespace strata::poly;

    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("==================================================================================\n");
    printf("Device: %s (SM %d.%d, %d SMs, %.1f GB)\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount, double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    printf("==================================================================================\n\n");

    dsa_h100_init();

    cudaStream_t st;
    CK_CUDA(cudaStreamCreate(&st));
    cublasHandle_t blas;
    CK_BLAS(cublasCreate(&blas));
    CK_BLAS(cublasSetStream(blas, st));
    // Ensure baseline cublasSgemm runs strict FP32 (matching PolyStrata's baseline)
    CK_BLAS(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH));

    std::mt19937 rng(42);
    int failures = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            printf("  [FAIL] %s\n", msg);
            ++failures;
        }
    };

    // ---------------------------------------------------------------------------------------------
    // Allocate reusable device buffers (max_ctx = 40960 -> covers pos = 32768 + rows = 8192!)
    // ---------------------------------------------------------------------------------------------
    constexpr int MAX_CTX = 40960;
    constexpr int MAX_ROWS = 8192;
    constexpr int MAX_RANK = 576;
    constexpr int MAX_HEADS = 64;
    constexpr int IDX_DIM = 128;
    constexpr int IDX_HEADS = 32;
    constexpr int IDX_TOP_K = 2048;
    constexpr int KPOOL = 4;
    constexpr int MAX_POOLS = MAX_CTX / KPOOL + 4;
    constexpr int SEL_STRIDE = IDX_TOP_K + KPOOL;
    constexpr int RING_ROWS = MAX_ROWS + KPOOL;

    uint16_t* d_cache = nullptr;
    float* d_pool = nullptr;
    float* d_pool_ref = nullptr;
    float* d_ring = nullptr;
    float* d_ring_ref = nullptr;
    float* d_ape = nullptr;
    float* d_ikey = nullptr;
    float* d_igate = nullptr;
    float* d_iq = nullptr;
    float* d_iw = nullptr;
    float* d_score_ref = nullptr;
    float* d_score_new = nullptr;
    int32_t* d_sel_ref = nullptr;
    int32_t* d_sel_new = nullptr;
    float* d_q = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_new = nullptr;
    float* d_work = nullptr;
    float* d_ascore = nullptr;
    long long* d_at = nullptr;

    const size_t work_floats = size_t(64) * 1024 * 1024;    // 256 MB scratch (covers 8192 prefill + cuBLAS)
    const size_t ascore_floats = size_t(16) * 1024 * 1024;  // 64 MB attention score scratch

    CK_CUDA(cudaMalloc(&d_cache, size_t(MAX_CTX) * MAX_RANK * sizeof(uint16_t)));
    CK_CUDA(cudaMalloc(&d_pool, size_t(MAX_POOLS) * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_pool_ref, size_t(MAX_POOLS) * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ring, size_t(RING_ROWS) * 2 * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ring_ref, size_t(RING_ROWS) * 2 * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ape, size_t(KPOOL) * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ikey, size_t(MAX_ROWS) * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_igate, size_t(MAX_ROWS) * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_iq, size_t(MAX_ROWS) * IDX_HEADS * IDX_DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_iw, size_t(MAX_ROWS) * IDX_HEADS * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_score_ref, size_t(MAX_ROWS) * MAX_POOLS * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_score_new, size_t(MAX_ROWS) * MAX_POOLS * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_sel_ref, size_t(MAX_ROWS) * SEL_STRIDE * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_sel_new, size_t(MAX_ROWS) * SEL_STRIDE * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_q, size_t(MAX_ROWS) * MAX_HEADS * MAX_RANK * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_ref, size_t(MAX_ROWS) * MAX_HEADS * MAX_RANK * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_out_new, size_t(MAX_ROWS) * MAX_HEADS * MAX_RANK * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_work, work_floats * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ascore, ascore_floats * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_at, sizeof(long long)));

    // Populate realistic random data
    {
        std::vector<uint16_t> h_cache(size_t(MAX_CTX) * MAX_RANK);
        fill_f16_normal(h_cache, rng, 0.5f);
        CK_CUDA(cudaMemcpy(d_cache, h_cache.data(), h_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        std::vector<float> h_pool(size_t(MAX_POOLS) * IDX_DIM);
        fill_normal(h_pool, rng, 0.5f);
        CK_CUDA(cudaMemcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_pool_ref, h_pool.data(), h_pool.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_ape(size_t(KPOOL) * IDX_DIM);
        fill_normal(h_ape, rng, 0.25f);
        CK_CUDA(cudaMemcpy(d_ape, h_ape.data(), h_ape.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_ikey(size_t(MAX_ROWS) * IDX_DIM), h_igate(size_t(MAX_ROWS) * IDX_DIM);
        fill_normal(h_ikey, rng, 0.5f);
        fill_normal(h_igate, rng, 0.5f);
        CK_CUDA(cudaMemcpy(d_ikey, h_ikey.data(), h_ikey.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_igate, h_igate.data(), h_igate.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_iq(size_t(MAX_ROWS) * IDX_HEADS * IDX_DIM), h_iw(size_t(MAX_ROWS) * IDX_HEADS);
        fill_normal(h_iq, rng, 0.5f);
        fill_normal(h_iw, rng, 0.5f);
        CK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_q(size_t(MAX_ROWS) * MAX_HEADS * MAX_RANK);
        fill_normal(h_q, rng, 0.5f);
        CK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // =============================================================================================
    // SECTION 1: CORRECTNESS TESTS
    // =============================================================================================
    printf("=== 1. CORRECTNESS VERIFICATION ===\n");

    // 1.1 idx_store_at + idx_pool_at
    {
        CK_CUDA(cudaMemset(d_ring, 0, size_t(RING_ROWS) * 2 * IDX_DIM * sizeof(float)));
        CK_CUDA(cudaMemset(d_ring_ref, 0, size_t(RING_ROWS) * 2 * IDX_DIM * sizeof(float)));
        const int test_pos[] = {0, 4, 5, 63, 4093};
        const int test_rows[] = {4, 1, 7, 8, 16};
        double worst = 0.0;
        for (int ti = 0; ti < 5; ++ti) {
            long long pos = test_pos[ti];
            int r = test_rows[ti];
            CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
            ref::idx_store(d_ikey, d_igate, d_ring_ref, RING_ROWS, IDX_DIM, pos, r, st);
            ref::idx_pool(d_ring_ref, RING_ROWS, d_pool_ref, d_ape, IDX_DIM, KPOOL, pos, r, st);
            idx_store_at(d_ikey, d_igate, d_ring, RING_ROWS, IDX_DIM, d_at, r, st);
            idx_pool_at(d_ring, RING_ROWS, d_pool, d_ape, IDX_DIM, KPOOL, d_at, r, st);
            CK_CUDA(cudaStreamSynchronize(st));
            const int p0 = int(pos / KPOOL);
            const int p1 = int((pos + r) / KPOOL);
            if (p1 > p0) {
                std::vector<float> hr(size_t(p1 - p0) * IDX_DIM), hn(size_t(p1 - p0) * IDX_DIM);
                CK_CUDA(cudaMemcpy(hr.data(), d_pool_ref + size_t(p0) * IDX_DIM, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK_CUDA(cudaMemcpy(hn.data(), d_pool + size_t(p0) * IDX_DIM, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
                worst = std::max(worst, compare_f32(hr, hn).max_abs);
            }
        }
        printf("  [idx_store_at + idx_pool_at] max_abs_err = %.3e  %s\n", worst, worst < 1e-5 ? "PASS" : "FAIL");
        check(worst < 1e-5, "idx_store_at + idx_pool_at");
    }

    // 1.2 idx_select_at: exact bit-for-bit parity (normal, ties, all-equal, negative, n_top=1024/kpool=2)
    {
        auto test_select = [&](const char* label, const std::vector<float>& scores, int rows, int stride,
                               int n_top, int kpool, long long pos) {
            CK_CUDA(cudaMemcpy(d_score_ref, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemset(d_sel_ref, 0xCC, size_t(rows) * SEL_STRIDE * sizeof(int32_t)));
            CK_CUDA(cudaMemset(d_sel_new, 0xCC, size_t(rows) * SEL_STRIDE * sizeof(int32_t)));

            ref::idx_select(d_score_ref, stride, d_sel_ref, SEL_STRIDE, n_top, kpool, pos, rows, st);
            idx_select_at(d_score_ref, stride, d_sel_new, SEL_STRIDE, n_top, kpool, d_at, rows, st);
            CK_CUDA(cudaStreamSynchronize(st));

            std::vector<int32_t> hr(size_t(rows) * SEL_STRIDE), hn(size_t(rows) * SEL_STRIDE);
            CK_CUDA(cudaMemcpy(hr.data(), d_sel_ref, hr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(hn.data(), d_sel_new, hn.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            int mismatches = 0;
            for (int r = 0; r < rows; ++r) {
                const int n_sel = n_top * kpool + int((pos + r + 1) % kpool);
                for (int j = 0; j < n_sel; ++j) {
                    if (hr[size_t(r) * SEL_STRIDE + j] != hn[size_t(r) * SEL_STRIDE + j]) {
                        if (mismatches < 5) {
                            printf("    mismatch (%s) row=%d j=%d: ref=%d new=%d\n", label, r, j,
                                   hr[size_t(r) * SEL_STRIDE + j], hn[size_t(r) * SEL_STRIDE + j]);
                        }
                        ++mismatches;
                    }
                }
            }
            printf("  [idx_select_at %-26s] mismatches = %d  %s\n", label, mismatches,
                   mismatches == 0 ? "PASS (BIT-EXACT)" : "FAIL");
            check(mismatches == 0, label);
        };

        // Random scores at pos = 4096, 32768
        for (long long pos : {4096LL, 32768LL}) {
            int rows = 8;
            std::vector<float> s(size_t(rows) * MAX_POOLS, 0.f);
            fill_normal(s, rng, 1.5f);
            char buf[64];
            snprintf(buf, sizeof(buf), "rand pos=%lld rows=%d", pos, rows);
            test_select(buf, s, rows, MAX_POOLS, IDX_TOP_K / KPOOL, KPOOL, pos);
        }
        // Heavy discrete ties (quantized to 8 values -> huge boundary tie split!)
        {
            long long pos = 32768;
            int rows = 4;
            std::vector<float> s(size_t(rows) * MAX_POOLS, 0.f);
            std::uniform_int_distribution<int> d(-4, 3);
            for (float& x : s) x = float(d(rng)) * 0.5f;
            test_select("heavy-ties (8 vals) 32K", s, rows, MAX_POOLS, IDX_TOP_K / KPOOL, KPOOL, pos);
        }
        // All-equal scores (-0.0f / +0.0f mix -> stresses non-staged tie path > CAP=4096!)
        {
            long long pos = 32768;
            int rows = 2;
            std::vector<float> s(size_t(rows) * MAX_POOLS, 0.0f);
            for (size_t i = 0; i < s.size(); i += 2) s[i] = -0.0f;
            test_select("all-zero +-0.0f 32K", s, rows, MAX_POOLS, IDX_TOP_K / KPOOL, KPOOL, pos);
        }
        // n_top = 1024, kpool = 2 (general sort_n = 1024 path!)
        {
            long long pos = 8192;
            int rows = 4;
            std::vector<float> s(size_t(rows) * MAX_POOLS, 0.f);
            fill_normal(s, rng, 1.0f);
            test_select("n_top=1024 kpool=2", s, rows, MAX_POOLS, 1024, 2, pos);
        }
    }

    // 1.3 idx_score_at (FP16 TC & TF32 TC) vs baseline ref::idx_score
    {
        for (long long pos : {4096LL, 32768LL}) {
            for (int rows : {1, 4, 8}) {
                CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
                CK_CUDA(cudaMemset(d_score_ref, 0, size_t(rows) * MAX_POOLS * sizeof(float)));
                ref::idx_score(d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows, st);
                CK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> hr(size_t(rows) * MAX_POOLS);
                CK_CUDA(cudaMemcpy(hr.data(), d_score_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));

                for (int mode : {1, 2}) {
                    CK_CUDA(cudaMemset(d_score_new, 0, size_t(rows) * MAX_POOLS * sizeof(float)));
                    idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL,
                                 IDX_TOP_K, d_at, rows, st, 0, mode);
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> hn(size_t(rows) * MAX_POOLS);
                    CK_CUDA(cudaMemcpy(hn.data(), d_score_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    // Compare only valid pools per row
                    double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
                    for (int r = 0; r < rows; ++r) {
                        const int np = int((pos + r + 1) / KPOOL);
                        for (int p = 0; p < np; ++p) {
                            double a = hr[size_t(r) * MAX_POOLS + p];
                            double b = hn[size_t(r) * MAX_POOLS + p];
                            max_abs = std::max(max_abs, std::abs(a - b));
                            diff_sq += (a - b) * (a - b);
                            ref_sq += a * a;
                        }
                    }
                    double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
                    double ov = topk_overlap_rate(hr, hn, rows, MAX_POOLS, pos, KPOOL, IDX_TOP_K / KPOOL);
                    printf("  [idx_score_at %-4s pos=%5lld rows=%d] max_abs=%.2e rel_l2=%.2e top512_match=%.2f%%  %s\n",
                           mode == 1 ? "FP16" : "TF32", pos, rows, max_abs, rel, ov * 100.0,
                           (rel < 2e-3 && ov > 0.99) ? "PASS" : "FAIL");
                    check(rel < 2e-3 && ov > 0.99, "idx_score_at accuracy");
                }
            }
        }
    }

    // 1.4 idx_score_batch_h100 (all 5 modes) vs ref::idx_score_batch
    {
        const long long pos = 8192;
        const int rows = 256;
        CK_CUDA(cudaMemset(d_score_ref, 0, size_t(rows) * MAX_POOLS * sizeof(float)));
        ref::idx_score_batch(blas, d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows,
                             d_work, work_floats, st);
        CK_CUDA(cudaStreamSynchronize(st));
        std::vector<float> hr(size_t(rows) * MAX_POOLS);
        CK_CUDA(cudaMemcpy(hr.data(), d_score_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const char* mode_names[] = {"", "Fused-FP16", "Fused-BF16", "cuBLAS-FP16", "cuBLAS-BF16", "cuBLAS-TF32"};
        for (int mode = 1; mode <= 5; ++mode) {
            CK_CUDA(cudaMemset(d_score_new, 0, size_t(rows) * MAX_POOLS * sizeof(float)));
            idx_score_batch_h100(blas, d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos,
                                 rows, d_work, work_floats, st, mode);
            CK_CUDA(cudaStreamSynchronize(st));
            std::vector<float> hn(size_t(rows) * MAX_POOLS);
            CK_CUDA(cudaMemcpy(hn.data(), d_score_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double max_abs = 0.0, diff_sq = 0.0, ref_sq = 0.0;
            for (int r = 0; r < rows; ++r) {
                const int np = int((pos + r + 1) / KPOOL);
                for (int p = 0; p < np; ++p) {
                    double a = hr[size_t(r) * MAX_POOLS + p];
                    double b = hn[size_t(r) * MAX_POOLS + p];
                    max_abs = std::max(max_abs, std::abs(a - b));
                    diff_sq += (a - b) * (a - b);
                    ref_sq += a * a;
                }
            }
            double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-30));
            double ov = topk_overlap_rate(hr, hn, rows, MAX_POOLS, pos, KPOOL, IDX_TOP_K / KPOOL);
            const double rel_lim = (mode == 2 || mode == 4) ? 1.5e-2 : 2e-3;
            printf("  [idx_score_batch %-11s pos=%lld rows=%d] max_abs=%.2e rel_l2=%.2e top512=%.2f%%  %s\n",
                   mode_names[mode], pos, rows, max_abs, rel, ov * 100.0,
                   (rel < rel_lim && ov > 0.985) ? "PASS" : "FAIL");
            check(rel < rel_lim && ov > 0.985, mode_names[mode]);
        }
    }

    // 1.5 dsa_attend_decode_at vs ref::dsa_attend across n_head = 32, 64, pos = 64, 2049 (straddle!), 4096, 32768
    {
        const float scale = 1.0f / std::sqrt(256.0f);  // qk_head_dim = 256
        const int rank = 512;
        for (int n_head : {32, 64}) {
            for (long long pos : {64LL, 2049LL, 4096LL, 32768LL}) {
                for (int rows : {1, 4, 8}) {
                    const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
                    const int dense_rows = int(std::clamp<int64_t>(last_dense - pos + 1, 0, rows));

                    // Build valid selection indices for sparse tokens (both dense-offset for ref and tok-offset for _at)
                    CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
                    if (dense_rows < rows) {
                        ref::idx_score(d_iq + size_t(dense_rows) * IDX_HEADS * IDX_DIM,
                                       d_iw + size_t(dense_rows) * IDX_HEADS, d_pool, d_score_ref, MAX_POOLS,
                                       IDX_DIM, IDX_HEADS, KPOOL, pos + dense_rows, rows - dense_rows, st);
                        ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL,
                                        pos + dense_rows, rows - dense_rows, st);
                        // For _at API, sparse token `tok` reads `sel + tok * SEL_STRIDE`
                        CK_CUDA(cudaMemcpyAsync(d_sel_new + size_t(dense_rows) * SEL_STRIDE, d_sel_ref,
                                                size_t(rows - dense_rows) * SEL_STRIDE * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, st));
                    }

                    ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows,
                                    dense_rows, d_work, d_ascore, 1, d_out_ref, rank, n_head, scale, st);
                    dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows,
                                         d_work, work_floats, d_out_new, rank, n_head, scale, st);
                    CK_CUDA(cudaStreamSynchronize(st));

                    std::vector<float> hr(size_t(rows) * n_head * rank), hn(size_t(rows) * n_head * rank);
                    CK_CUDA(cudaMemcpy(hr.data(), d_out_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    CK_CUDA(cudaMemcpy(hn.data(), d_out_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    ErrStats e = compare_f32(hr, hn);
                    const bool ok = e.max_abs < 1e-3 && e.rel_l2 < 1e-3;
                    if (!ok || rows == 8 || pos == 2049) {
                        printf("  [dsa_attend_decode_at H=%d D=%d pos=%5lld rows=%d] max_abs=%.2e rel_l2=%.2e  %s\n",
                               n_head, rank, pos, rows, e.max_abs, e.rel_l2, ok ? "PASS" : "FAIL");
                    }
                    check(ok, "dsa_attend_decode_at parity");
                }
            }
        }
    }

    // 1.6 dsa_attend_prefill_h100 (Mode 1 Fused FlashMLA & Mode 2 cuBLAS FP16 TC) vs ref::dsa_attend
    {
        const float scale = 1.0f / std::sqrt(256.0f);
        const int rank = 512;
        for (int n_head : {32, 64}) {
            for (long long pos : {0LL, 4096LL}) {
                const int rows = 256;
                const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
                const int dense_rows = int(std::clamp<int64_t>(last_dense - pos + 1, 0, rows));
                if (dense_rows < rows) {
                    ref::idx_score_batch(blas, d_iq + size_t(dense_rows) * IDX_HEADS * IDX_DIM,
                                         d_iw + size_t(dense_rows) * IDX_HEADS, d_pool, d_score_ref, MAX_POOLS,
                                         IDX_DIM, IDX_HEADS, KPOOL, pos + dense_rows, rows - dense_rows, d_work,
                                         work_floats, st);
                    ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL,
                                    pos + dense_rows, rows - dense_rows, st);
                }
                ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows, dense_rows,
                                d_work, d_ascore, 32, d_out_ref, rank, n_head, scale, st);
                CK_CUDA(cudaStreamSynchronize(st));
                std::vector<float> hr(size_t(rows) * n_head * rank);
                CK_CUDA(cudaMemcpy(hr.data(), d_out_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));

                for (int mode : {1, 2}) {
                    dsa_attend_prefill_h100(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows,
                                            dense_rows, d_work, work_floats, d_ascore, ascore_floats, d_out_new,
                                            rank, n_head, scale, st, mode);
                    CK_CUDA(cudaStreamSynchronize(st));
                    std::vector<float> hn(size_t(rows) * n_head * rank);
                    CK_CUDA(cudaMemcpy(hn.data(), d_out_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    ErrStats e = compare_f32(hr, hn);
                    const bool ok = e.max_abs < 1e-3 && e.rel_l2 < 1e-3;
                    printf("  [dsa_attend_prefill %-10s H=%d pos=%4lld rows=%d] max_abs=%.2e rel_l2=%.2e  %s\n",
                           mode == 1 ? "FlashMLA" : "cuBLAS-F16", n_head, pos, rows, e.max_abs, e.rel_l2,
                           ok ? "PASS" : "FAIL");
                    check(ok, "dsa_attend_prefill_h100 parity");
                }
            }
        }
    }

    // 1.7 Full End-to-End CUDA Graph Capture & Multi-Position Replay (Dense -> Straddle -> Deep Sparse!)
    printf("\n=== 2. CUDA GRAPH CAPTURE & MULTI-POSITION REPLAY TEST ===\n");
    {
        const int n_head = 64, rank = 512, rows = 8;
        const float scale = 1.0f / std::sqrt(256.0f);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        idx_store_at(d_ikey, d_igate, d_ring, RING_ROWS, IDX_DIM, d_at, rows, st);
        idx_pool_at(d_ring, RING_ROWS, d_pool, d_ape, IDX_DIM, KPOOL, d_at, rows, st);
        idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, rows,
                     st);
        idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, rows, st);
        dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows, d_work,
                             work_floats, d_out_new, rank, n_head, scale, st);
        CK_CUDA(cudaStreamEndCapture(st, &graph));
        CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        const long long replay_positions[] = {64, 2049, 4096, 24000, 32768};
        for (long long pos : replay_positions) {
            // Replay the EXACT SAME captured graph, only updating *d_at!
            CK_CUDA(cudaMemcpyAsync(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice, st));
            CK_CUDA(cudaGraphLaunch(exec, st));
            CK_CUDA(cudaStreamSynchronize(st));

            // 1. Verify idx_score_at + idx_select_at inside the captured graph
            const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
            const int dense_rows = int(std::clamp<int64_t>(last_dense - pos + 1, 0, rows));
            double sc_ov = 1.0;
            int sel_mismatch = 0;
            if (dense_rows < rows) {
                ref::idx_score(d_iq + size_t(dense_rows) * IDX_HEADS * IDX_DIM,
                               d_iw + size_t(dense_rows) * IDX_HEADS, d_pool, d_score_ref, MAX_POOLS, IDX_DIM,
                               IDX_HEADS, KPOOL, pos + dense_rows, rows - dense_rows, st);
                // Check exact bit-identical selection from graph's own scores
                ref::idx_select(d_score_new + size_t(dense_rows) * MAX_POOLS, MAX_POOLS, d_sel_ref, SEL_STRIDE,
                                IDX_TOP_K / KPOOL, KPOOL, pos + dense_rows, rows - dense_rows, st);
                CK_CUDA(cudaStreamSynchronize(st));

                std::vector<float> hsr(size_t(rows - dense_rows) * MAX_POOLS),
                    hsn(size_t(rows - dense_rows) * MAX_POOLS);
                CK_CUDA(cudaMemcpy(hsr.data(), d_score_ref, hsr.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK_CUDA(cudaMemcpy(hsn.data(), d_score_new + size_t(dense_rows) * MAX_POOLS,
                                   hsn.size() * sizeof(float), cudaMemcpyDeviceToHost));
                sc_ov = topk_overlap_rate(hsr, hsn, rows - dense_rows, MAX_POOLS, pos + dense_rows, KPOOL,
                                          IDX_TOP_K / KPOOL);

                std::vector<int32_t> hsel_r(size_t(rows - dense_rows) * SEL_STRIDE),
                    hsel_n(size_t(rows - dense_rows) * SEL_STRIDE);
                CK_CUDA(cudaMemcpy(hsel_r.data(), d_sel_ref, hsel_r.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CK_CUDA(cudaMemcpy(hsel_n.data(), d_sel_new + size_t(dense_rows) * SEL_STRIDE,
                                   hsel_n.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                for (int r = 0; r < rows - dense_rows; ++r) {
                    const int n_sel = IDX_TOP_K + int((pos + dense_rows + r + 1) % KPOOL);
                    for (int j = 0; j < n_sel; ++j)
                        if (hsel_r[size_t(r) * SEL_STRIDE + j] != hsel_n[size_t(r) * SEL_STRIDE + j]) ++sel_mismatch;
                }
            }
            // 2. Verify dsa_attend_decode_at inside the captured graph against baseline ref::dsa_attend on exact same sel
            ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows, dense_rows,
                            d_work, d_ascore, 1, d_out_ref, rank, n_head, scale, st);
            CK_CUDA(cudaStreamSynchronize(st));

            std::vector<float> hr(size_t(rows) * n_head * rank), hn(size_t(rows) * n_head * rank);
            CK_CUDA(cudaMemcpy(hr.data(), d_out_ref, hr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(hn.data(), d_out_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            ErrStats e = compare_f32(hr, hn);
            const bool ok = (sel_mismatch == 0) && (sc_ov > 0.99) && (e.max_abs < 1e-3) && (e.rel_l2 < 1e-3);
            printf("  [Graph replay rows=%d pos=%5lld (dense=%d)] top512=%.2f%% sel_diff=%d att_max=%.2e att_rel=%.2e  %s\n",
                   rows, pos, dense_rows, sc_ov * 100.0, sel_mismatch, e.max_abs, e.rel_l2, ok ? "PASS" : "FAIL");
            check(ok, "CUDA Graph replay");
        }
        CK_CUDA(cudaGraphExecDestroy(exec));
        CK_CUDA(cudaGraphDestroy(graph));
    }

    if (failures > 0) {
        printf("\n*** %d CHECK(S) FAILED — FIX BEFORE BENCHMARKING! ***\n", failures);
        return 1;
    }
    printf("\nAll correctness & CUDA Graph replay checks PASSED!\n\n");

    // =============================================================================================
    // SECTION 3: H100 BENCHMARKS (GLM 5.3 Flash: H=64, D=512, idx_H=32, idx_D=128, top_k=2048, kpool=4)
    // =============================================================================================
    printf("=== 3. H100 DECODE / VERIFY BENCHMARK (H=64, D=512, idx_H=32, top_k=2048, kpool=4) ===\n");
    const float scale = 1.0f / std::sqrt(256.0f);
    const int n_head = 64, rank = 512;

    // 3.1 Split-K tuning sweep for FlashMLA decode_at
    printf("\n--- 3.1 FlashMLA Split-K Sweep (pos=32768, H=64, D=512) ---\n");
    {
        long long pos = 32768;
        CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
        idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, 8, st);
        idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, 8, st);
        CK_CUDA(cudaStreamSynchronize(st));
        for (int rows : {1, 4, 8}) {
            printf("  rows=%d: ", rows);
            for (int sp : {1, 8, 16, 22, 32, 33, 48, 65}) {
                double us = bench_us(st, [&] {
                    dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows, d_work,
                                         work_floats, d_out_new, rank, n_head, scale, st, sp);
                });
                printf("sp=%2d: %5.1fus | ", sp, us);
            }
            printf("\n");
        }
    }

    // 3.2 Decode/Verify breakdown: Baseline vs H100 (Eager & Graph Replay) across pos = 64, 4096, 24000, 32768
    printf("\n--- 3.2 Full Decode/Verify Breakdown (per-layer us & 11-layer ms) ---\n");
    printf("%-6s %-6s | %-28s | %-28s | %-10s | %-16s\n", "rows", "pos", "Baseline (sc/sel/att/TOT us)",
           "H100 Eager (sc/sel/att/TOT)", "H100 Graph", "11-Layer (ms)");
    printf("-------------------------------------------------------------------------------------------------------------\n");
    for (int rows : {1, 4, 8}) {
        // Capture one graph per `rows` for Graph Replay timing!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        idx_store_at(d_ikey, d_igate, d_ring, RING_ROWS, IDX_DIM, d_at, rows, st);
        idx_pool_at(d_ring, RING_ROWS, d_pool, d_ape, IDX_DIM, KPOOL, d_at, rows, st);
        idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, rows,
                     st);
        idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, rows, st);
        dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows, d_work,
                             work_floats, d_out_new, rank, n_head, scale, st);
        CK_CUDA(cudaStreamEndCapture(st, &graph));
        CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (long long pos : {64LL, 4096LL, 24000LL, 32768LL}) {
            CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
            const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
            const int dense_rows = int(std::clamp<int64_t>(last_dense - pos + 1, 0, rows));

            // Prepare valid sel before timing attend
            if (dense_rows < rows) {
                ref::idx_score(d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows, st);
                ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, pos, rows, st);
                idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, rows, st);
                idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, rows, st);
            }
            CK_CUDA(cudaStreamSynchronize(st));

            double b_sc = 0.0, b_sel = 0.0;
            if (dense_rows < rows) {
                b_sc = bench_us(st, [&] {
                    ref::idx_score(d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows, st);
                });
                b_sel = bench_us(st, [&] {
                    ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, pos, rows, st);
                });
            }
            double b_att = bench_us(st, [&] {
                ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows, dense_rows,
                                d_work, d_ascore, 1, d_out_ref, rank, n_head, scale, st);
            });
            double b_tot = bench_us(st, [&] {
                ref::idx_store(d_ikey, d_igate, d_ring_ref, RING_ROWS, IDX_DIM, pos, rows, st);
                ref::idx_pool(d_ring_ref, RING_ROWS, d_pool_ref, d_ape, IDX_DIM, KPOOL, pos, rows, st);
                if (dense_rows < rows) {
                    ref::idx_score(d_iq, d_iw, d_pool_ref, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows, st);
                    ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, pos, rows, st);
                }
                ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, pos, rows, dense_rows,
                                d_work, d_ascore, 1, d_out_ref, rank, n_head, scale, st);
            });

            double h_sc = bench_us(st, [&] {
                idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, rows, st);
            });
            double h_sel = bench_us(st, [&] {
                idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, rows, st);
            });
            double h_att = bench_us(st, [&] {
                dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows, d_work,
                                     work_floats, d_out_new, rank, n_head, scale, st);
            });
            double h_tot = bench_us(st, [&] {
                idx_store_at(d_ikey, d_igate, d_ring, RING_ROWS, IDX_DIM, d_at, rows, st);
                idx_pool_at(d_ring, RING_ROWS, d_pool, d_ape, IDX_DIM, KPOOL, d_at, rows, st);
                idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at, rows, st);
                idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at, rows, st);
                dsa_attend_decode_at(d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, d_at, rows, d_work,
                                     work_floats, d_out_new, rank, n_head, scale, st);
            });
            double h_grp = bench_us(st, [&] { CK_CUDA(cudaGraphLaunch(exec, st)); });

            printf("%-6d %-6lld | %5.1f/%5.1f/%6.1f/%6.1f  | %5.1f/%5.1f/%6.1f/%6.1f  | %7.1f us | %5.2f -> %4.2f ms (%.1fx)\n",
                   rows, pos, b_sc, b_sel, b_att, b_tot, h_sc, h_sel, h_att, h_tot, h_grp,
                   b_tot * 11.0 / 1000.0, h_grp * 11.0 / 1000.0, b_tot / h_grp);
        }
        CK_CUDA(cudaGraphExecDestroy(exec));
        CK_CUDA(cudaGraphDestroy(graph));
    }

    // 3.3 idx_score_at FP16 vs TF32 speed comparison
    printf("\n--- 3.3 idx_score_at FP16 TC vs TF32 TC (pos=32768) ---\n");
    {
        long long pos = 32768;
        CK_CUDA(cudaMemcpy(d_at, &pos, sizeof(long long), cudaMemcpyHostToDevice));
        for (int rows : {1, 4, 8}) {
            double base = bench_us(st, [&] {
                ref::idx_score(d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, pos, rows, st);
            });
            double f16 = bench_us(st, [&] {
                idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at,
                             rows, st, 0, 1);
            });
            double tf32 = bench_us(st, [&] {
                idx_score_at(d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL, IDX_TOP_K, d_at,
                             rows, st, 0, 2);
            });
            printf("  rows=%d: baseline=%6.1f us | FP16-TC=%5.1f us (%.1fx) | TF32-TC=%5.1f us (%.1fx)\n",
                   rows, base, f16, base / f16, tf32, base / tf32);
        }
    }

    // =============================================================================================
    // SECTION 4: H100 PREFILL BENCHMARKS (rows = 256, 1024, 2048, 4096, 8192; pos = 0, 8192, 24000)
    // =============================================================================================
    printf("\n=== 4. H100 PREFILL BENCHMARK (H=64, D=512, idx_H=32, idx_D=128, top_k=2048, kpool=4) ===\n");

    struct PrefCase { int rows; long long pos; };
    const PrefCase pref_cases[] = {
        {256, 4096}, {1024, 0}, {1024, 8192}, {2048, 8192},
        {4096, 0}, {4096, 8192}, {4096, 24000}, {8192, 0}, {8192, 24000}
    };

    printf("\n--- 4.1 Prefill Indexer Scoring (idx_score_batch baseline vs H100 modes, us) ---\n");
    printf("%-5s %-6s | %-9s | %-9s %-9s %-9s %-9s %-9s | %-8s\n", "rows", "pos", "Base-FP32",
           "Fused-F16", "Fused-BF16", "BLAS-F16", "BLAS-BF16", "BLAS-TF32", "Best x");
    printf("-------------------------------------------------------------------------------------------------\n");
    for (auto tc : pref_cases) {
        const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
        const int dense_rows = int(std::clamp<int64_t>(last_dense - tc.pos + 1, 0, tc.rows));
        const int sp_rows = tc.rows - dense_rows;
        if (sp_rows <= 0) continue;
        const int64_t sp_pos = tc.pos + dense_rows;
        const int iters = tc.rows >= 4096 ? 10 : 25;

        double b = bench_us(st, [&] {
            ref::idx_score_batch(blas, d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL,
                                 sp_pos, sp_rows, d_work, work_floats, st);
        }, 3, iters);
        double m[6] = {};
        for (int mode = 1; mode <= 5; ++mode) {
            m[mode] = bench_us(st, [&] {
                idx_score_batch_h100(blas, d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL,
                                     sp_pos, sp_rows, d_work, work_floats, st, mode);
            }, 3, iters);
        }
        double best = std::min({m[1], m[2], m[3], m[4], m[5]});
        printf("%-5d %-6lld | %8.1f  | %8.1f  %8.1f  %8.1f  %8.1f  %8.1f  | %6.1fx\n",
               tc.rows, tc.pos, b, m[1], m[2], m[3], m[4], m[5], b / best);
    }

    printf("\n--- 4.2 Prefill Indexer Select + Attention (per-layer us & 11-layer ms) ---\n");
    printf("%-5s %-6s | %-18s | %-10s | %-28s | %-16s\n", "rows", "pos", "Select Base->H100",
           "Att Base", "Att FlashMLA vs cuBLAS-F16", "11-Layer Full");
    printf("-------------------------------------------------------------------------------------------------------------\n");
    for (auto tc : pref_cases) {
        const int64_t last_dense = IDX_TOP_K + KPOOL - 2;
        const int dense_rows = int(std::clamp<int64_t>(last_dense - tc.pos + 1, 0, tc.rows));
        const int sp_rows = tc.rows - dense_rows;
        const int64_t sp_pos = tc.pos + dense_rows;
        const int iters = tc.rows >= 4096 ? 8 : 20;

        double sel_b = 0.0, sel_h = 0.0, sc_b = 0.0, sc_h = 0.0;
        if (sp_rows > 0) {
            sc_b = bench_us(st, [&] {
                ref::idx_score_batch(blas, d_iq, d_iw, d_pool, d_score_ref, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL,
                                     sp_pos, sp_rows, d_work, work_floats, st);
            }, 2, iters);
            sc_h = bench_us(st, [&] {
                idx_score_batch_h100(blas, d_iq, d_iw, d_pool, d_score_new, MAX_POOLS, IDX_DIM, IDX_HEADS, KPOOL,
                                     sp_pos, sp_rows, d_work, work_floats, st, 0);
            }, 2, iters);
            CK_CUDA(cudaMemcpy(d_at, &sp_pos, sizeof(long long), cudaMemcpyHostToDevice));
            sel_b = bench_us(st, [&] {
                ref::idx_select(d_score_ref, MAX_POOLS, d_sel_ref, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, sp_pos,
                                sp_rows, st);
            }, 2, iters);
            sel_h = bench_us(st, [&] {
                idx_select_at(d_score_new, MAX_POOLS, d_sel_new, SEL_STRIDE, IDX_TOP_K / KPOOL, KPOOL, d_at,
                              sp_rows, st);
            }, 2, iters);
        }

        double att_b = bench_us(st, [&] {
            ref::dsa_attend(blas, d_q, d_cache, d_sel_ref, SEL_STRIDE, IDX_TOP_K, KPOOL, tc.pos, tc.rows,
                            dense_rows, d_work, d_ascore, 32, d_out_ref, rank, n_head, scale, st);
        }, 2, iters);
        double att_m1 = bench_us(st, [&] {
            dsa_attend_prefill_h100(blas, d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, tc.pos, tc.rows,
                                    dense_rows, d_work, work_floats, d_ascore, ascore_floats, d_out_new, rank,
                                    n_head, scale, st, 1);
        }, 2, iters);
        double att_m2 = bench_us(st, [&] {
            dsa_attend_prefill_h100(blas, d_q, d_cache, d_sel_new, SEL_STRIDE, IDX_TOP_K, KPOOL, tc.pos, tc.rows,
                                    dense_rows, d_work, work_floats, d_ascore, ascore_floats, d_out_new, rank,
                                    n_head, scale, st, 2);
        }, 2, iters);

        double base_layer = sc_b + sel_b + att_b;
        double best_att = std::min(att_m1, att_m2);
        double h100_layer = sc_h + sel_h + best_att;
        printf("%-5d %-6lld | %6.1f -> %6.1f   | %8.1f   | %8.1f vs %8.1f (%s) | %6.1f -> %5.1f ms (%.1fx)\n",
               tc.rows, tc.pos, sel_b, sel_h, att_b, att_m1, att_m2, att_m1 <= att_m2 ? "FMLA" : "BLAS",
               base_layer * 11.0 / 1000.0, h100_layer * 11.0 / 1000.0, base_layer / h100_layer);
    }

    // Cleanup
    cublasDestroy(blas);
    cudaStreamDestroy(st);
    cudaFree(d_cache); cudaFree(d_pool); cudaFree(d_pool_ref); cudaFree(d_ring); cudaFree(d_ring_ref);
    cudaFree(d_ape); cudaFree(d_ikey); cudaFree(d_igate); cudaFree(d_iq); cudaFree(d_iw);
    cudaFree(d_score_ref); cudaFree(d_score_new); cudaFree(d_sel_ref); cudaFree(d_sel_new);
    cudaFree(d_q); cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_work); cudaFree(d_ascore); cudaFree(d_at);
    return 0;
}
