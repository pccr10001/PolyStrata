// bench_h100/bench_native_mmvq.cu - H100 (sm_90) parity & benchmark suite for native_mmvq, dense_i8_tc,
// grouped native_mmvq_ids, PDL, and fused swiglu_clamp_quantize_q8_1 on RED-SNOW-5.3-FLASH UD-Q4_K_XL shapes.
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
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

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

struct FmtInfo {
    int type;
    const char* name;
    int block_elems;
    int block_bytes;
    int scale_at[2]; // byte offsets of fp16 scales (-1 if none)
    bool is_mxfp4;
};

const FmtInfo kAllNativeFmts[] = {
    {8,  "Q8_0",   32,  34,  {0, -1},   false},
    {12, "Q4_K",   256, 144, {0, 2},    false},
    {13, "Q5_K",   256, 176, {0, 2},    false},
    {14, "Q6_K",   256, 210, {208, -1}, false},
    {23, "IQ4_XS", 256, 136, {0, -1},   false},
    {2,  "Q4_0",   32,  18,  {0, -1},   false},
    {6,  "Q5_0",   32,  22,  {0, -1},   false},
    {20, "IQ4_NL", 32,  18,  {0, -1},   false},
    {10, "Q2_K",   256, 84,  {80, 82},  false},
    {11, "Q3_K",   256, 110, {108, -1}, false},
    {42, "Q2_0",   64,  18,  {0, -1},   false},
    {39, "MXFP4",  32,  17,  {-1, -1},  true},
};

const FmtInfo* find_fmt(int type) {
    for (const auto& f : kAllNativeFmts)
        if (f.type == type) return &f;
    return nullptr;
}

std::vector<uint8_t> make_weights(int type, int n_in, int n_out, std::mt19937& rng) {
    const FmtInfo* f = find_fmt(type);
    const size_t bytes = k::native_mmvq_weight_bytes(type, n_in, n_out);
    std::vector<uint8_t> buf(bytes);
    for (auto& b : buf) b = (uint8_t) (rng() & 0xffu);
    const size_t nb = (size_t) n_out * (size_t) (n_in / f->block_elems);
    for (size_t i = 0; i < nb; ++i) {
        if (f->is_mxfp4) {
            buf[i * 17u] = (uint8_t) (118u + (rng() % 12u)); // sane E8M0 exponent
        } else {
            for (int at : f->scale_at) {
                if (at >= 0) {
                    uint16_t h = sane_half(rng);
                    std::memcpy(buf.data() + i * (size_t) f->block_bytes + (size_t) at, &h, 2);
                }
            }
        }
    }
    return buf;
}

template <class Fn>
double bench_median_us(Fn fn, int iters, int rounds, cudaStream_t s) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    // warmup
    for (int i = 0; i < std::min(10, iters); ++i) fn(i);
    ck(cudaStreamSynchronize(s), "warm");
    std::vector<double> ts;
    ts.reserve(rounds);
    for (int r = 0; r < rounds; ++r) {
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < iters; ++i) fn(r * iters + i);
        ck(cudaEventRecord(e1, s), "r1");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        ts.push_back(1000.0 * (double) ms / (double) iters);
    }
    ck(cudaEventDestroy(e0), "d0");
    ck(cudaEventDestroy(e1), "d1");
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

// Reference swiglu_clamp_kernel (exact copy of poly/kernels.cu; unclamped when limit <= 0)
__global__ void ref_swiglu_clamp_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ out, int n, float limit) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n) return;
    const float g = limit > 0.0f ? fminf(gate[i], limit) : gate[i];
    const float u = limit > 0.0f ? fminf(fmaxf(up[i], -limit), limit) : up[i];
    out[i] = g / (1.0f + expf(-g)) * u;
}

__global__ void ref_swiglu_clamp_rows_kernel(const float* __restrict__ gate_up, float* __restrict__ out,
                                             int n, float limit) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n) return;
    const float* row = gate_up + size_t(blockIdx.y) * 2 * n;
    const float g = limit > 0.0f ? fminf(row[i], limit) : row[i];
    const float u = limit > 0.0f ? fminf(fmaxf(row[n + i], -limit), limit) : row[n + i];
    out[size_t(blockIdx.y) * n + i] = g / (1.0f + expf(-g)) * u;
}

int test_grouped_ids_parity(cudaStream_t s) {
    std::printf("\n=== Parity: grouped vs ungrouped native_mmvq_ids (all 12 native formats, m=1..8, odd n_out) ===\n");
    int fail = 0;
    std::mt19937 rng(20261130u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    constexpr int n_experts = 16;
    struct ShapeCfg { int n_in; int n_out; int count; int x_every; const char* tag; };
    const ShapeCfg cfgs[] = {
        {256,  515,  32, 8, "smallK_gu_odd"},
        {512,  259,  24, 1, "smallK_dn_odd"},
        {2048, 513,  48, 1, "medK_dn_odd"},
        {4096, 1027, 64, 8, "glm_gu_64slots"},
        {2048, 1025, 64, 1, "glm_dn_64slots"},
    };

    void* d_grp = nullptr;
    ck(cudaMalloc(&d_grp, k::kMmvqIdsGroupBytes), "malloc grp");

    for (const auto& f : kAllNativeFmts) {
        int fmt_fail = 0;
        for (const auto& cfg : cfgs) {
            // Craft ids with rich multiplicity distribution: m=1, 2, 3, 4, 5, 6, 7, 8, and >8 (splitting across groups!)
            std::vector<int32_t> h_ids(cfg.count);
            int p = 0;
            int mults[] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 2, 1, 3, 5, 7};
            int e = 0;
            for (int m : mults) {
                for (int j = 0; j < m && p < cfg.count; ++j) h_ids[p++] = e % n_experts;
                ++e;
            }
            while (p < cfg.count) h_ids[p++] = (int32_t) (rng() % n_experts);
            // Shuffle so slots of the same expert are non-contiguous!
            std::shuffle(h_ids.begin(), h_ids.end(), rng);

            const size_t wbytes = k::native_mmvq_weight_bytes(f.type, cfg.n_in, cfg.n_out);
            const size_t offset = 256; // non-zero offset test
            std::vector<void*> d_exp(n_experts, nullptr);
            for (int i = 0; i < n_experts; ++i) {
                auto hw = make_weights(f.type, cfg.n_in, cfg.n_out, rng);
                ck(cudaMalloc(&d_exp[i], wbytes + offset), "malloc exp");
                ck(cudaMemset(d_exp[i], 0xaa, offset), "memset off");
                ck(cudaMemcpy((uint8_t*) d_exp[i] + offset, hw.data(), wbytes, cudaMemcpyHostToDevice), "H2D exp");
            }
            const void** d_table = nullptr;
            ck(cudaMalloc(&d_table, n_experts * sizeof(void*)), "malloc tab");
            ck(cudaMemcpy(d_table, d_exp.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice), "H2D tab");

            int32_t* d_ids = nullptr;
            ck(cudaMalloc(&d_ids, cfg.count * sizeof(int32_t)), "malloc ids");
            ck(cudaMemcpy(d_ids, h_ids.data(), cfg.count * sizeof(int32_t), cudaMemcpyHostToDevice), "H2D ids");

            const int n_x = (cfg.count + cfg.x_every - 1) / cfg.x_every;
            const size_t x_stride = k::native_q8_1_bytes(cfg.n_in, 1);
            std::vector<float> hx((size_t) n_x * cfg.n_in);
            for (auto& v : hx) v = nd(rng);
            float* d_x = nullptr;
            void* d_xq = nullptr;
            ck(cudaMalloc(&d_x, hx.size() * 4), "malloc x");
            ck(cudaMalloc(&d_xq, (size_t) n_x * x_stride), "malloc xq");
            ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D x");
            for (int xi = 0; xi < n_x; xi += 8) {
                int chunk = std::min(8, n_x - xi);
                k::native_quantize_q8_1(d_x + (size_t) xi * cfg.n_in, (uint8_t*) d_xq + (size_t) xi * x_stride,
                                        cfg.n_in, chunk, s);
            }

            const size_t y_stride = (size_t) cfg.n_out + 17; // test non-trivial y_stride
            const size_t y_total = (size_t) cfg.count * y_stride;
            float *d_yref = nullptr, *d_yg1 = nullptr, *d_yg2 = nullptr;
            ck(cudaMalloc(&d_yref, y_total * 4), "malloc yref");
            ck(cudaMalloc(&d_yg1, y_total * 4), "malloc yg1");
            ck(cudaMalloc(&d_yg2, y_total * 4), "malloc yg2");
            ck(cudaMemset(d_yref, 0x7f, y_total * 4), "set yref");
            ck(cudaMemset(d_yg1, 0x7f, y_total * 4), "set yg1");
            ck(cudaMemset(d_yg2, 0x7f, y_total * 4), "set yg2");
            ck(cudaDeviceSynchronize(), "setup sync");

            // 1. Ungrouped reference
            k::MmvqIds ref_ids{d_table, d_ids, offset, d_xq, x_stride, cfg.x_every, d_yref, y_stride, false, nullptr, false};
            if (!k::native_mmvq_ids(f.type, ref_ids, cfg.count, cfg.n_in, cfg.n_out, s)) {
                std::printf("FAIL %s %s: ungrouped returned false\n", f.name, cfg.tag);
                ++fmt_fail;
            }
            // 2. Grouped with pre-grouped group_ready = true
            k::native_mmvq_ids_group(d_ids, cfg.count, d_grp, s);
            k::MmvqIds grp_ids1{d_table, d_ids, offset, d_xq, x_stride, cfg.x_every, d_yg1, y_stride, false, d_grp, true};
            if (!k::native_mmvq_ids(f.type, grp_ids1, cfg.count, cfg.n_in, cfg.n_out, s)) {
                std::printf("FAIL %s %s: grouped(ready) returned false\n", f.name, cfg.tag);
                ++fmt_fail;
            }
            // 3. Grouped with auto-group group_ready = false
            ck(cudaMemsetAsync(d_grp, 0, k::kMmvqIdsGroupBytes, s), "zero grp");
            k::MmvqIds grp_ids2{d_table, d_ids, offset, d_xq, x_stride, cfg.x_every, d_yg2, y_stride, false, d_grp, false};
            if (!k::native_mmvq_ids(f.type, grp_ids2, cfg.count, cfg.n_in, cfg.n_out, s)) {
                std::printf("FAIL %s %s: grouped(auto) returned false\n", f.name, cfg.tag);
                ++fmt_fail;
            }
            ck(cudaStreamSynchronize(s), "sync parity");

            std::vector<uint32_t> hr(y_total), h1(y_total), h2(y_total);
            ck(cudaMemcpy(hr.data(), d_yref, y_total * 4, cudaMemcpyDeviceToHost), "D2H r");
            ck(cudaMemcpy(h1.data(), d_yg1, y_total * 4, cudaMemcpyDeviceToHost), "D2H g1");
            ck(cudaMemcpy(h2.data(), d_yg2, y_total * 4, cudaMemcpyDeviceToHost), "D2H g2");

            long long diff1 = 0, diff2 = 0, nonfin = 0;
            for (int sl = 0; sl < cfg.count; ++sl) {
                for (int r = 0; r < cfg.n_out; ++r) {
                    const size_t idx = (size_t) sl * y_stride + (size_t) r;
                    float fv;
                    std::memcpy(&fv, &hr[idx], 4);
                    if (!std::isfinite(fv)) ++nonfin;
                    if (hr[idx] != h1[idx]) ++diff1;
                    if (hr[idx] != h2[idx]) ++diff2;
                }
            }
            if (diff1 || diff2 || nonfin) {
                std::printf("FAIL %-6s %-16s: diff(ready)=%lld diff(auto)=%lld nonfinite=%lld\n",
                            f.name, cfg.tag, diff1, diff2, nonfin);
                ++fmt_fail;
            }

            cudaFree(d_yref); cudaFree(d_yg1); cudaFree(d_yg2);
            cudaFree(d_x); cudaFree(d_xq); cudaFree(d_ids); cudaFree(d_table);
            for (void* pexp : d_exp) cudaFree(pexp);
        }
        if (fmt_fail == 0) std::printf("  %-6s: BITWISE EQUAL across all 5 configs (m=1..8, pre-grouped & auto-grouped)\n", f.name);
        fail += fmt_fail;
    }

    cudaFree(d_grp);
    return fail;
}

int test_swiglu_clamp_q8_1_parity(cudaStream_t s) {
    std::printf("\n=== Parity & Speed: native_swiglu_clamp_quantize_q8_1 & rows (limit=10.0 and unclamped 0.0) ===\n");
    int fail = 0;
    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 6.0f); // wide enough to trigger clamping at +-10.0!

    const int shapes[][2] = {{2048, 1}, {2048, 8}, {8192, 1}, {8192, 8}, {2048, 64}};

    for (float limit : {10.0f, 0.0f}) {
        for (const auto& sh : shapes) {
            const int n_in = sh[0], ncols = sh[1];
            const size_t n_tot = (size_t) n_in * ncols;
            const size_t q_bytes = (size_t) (n_tot / 32) * 36;
            std::vector<float> hg(n_tot), hu(n_tot), hgu(n_tot * 2);
            for (size_t i = 0; i < n_tot; ++i) { hg[i] = nd(rng); hu[i] = nd(rng); }
            for (int r = 0; r < ncols; ++r) {
                std::memcpy(hgu.data() + (size_t) r * 2 * n_in, hg.data() + (size_t) r * n_in, (size_t) n_in * 4);
                std::memcpy(hgu.data() + (size_t) r * 2 * n_in + n_in, hu.data() + (size_t) r * n_in, (size_t) n_in * 4);
            }

            float *dg = nullptr, *du = nullptr, *dgu = nullptr, *dh = nullptr;
            uint8_t *dq_ref = nullptr, *dq_fused = nullptr, *dq_rows_ref = nullptr, *dq_rows_fused = nullptr;
            ck(cudaMalloc(&dg, n_tot * 4), "g");
            ck(cudaMalloc(&du, n_tot * 4), "u");
            ck(cudaMalloc(&dgu, n_tot * 8), "gu");
            ck(cudaMalloc(&dh, n_tot * 4), "h");
            ck(cudaMalloc(&dq_ref, q_bytes), "qr");
            ck(cudaMalloc(&dq_fused, q_bytes), "qf");
            ck(cudaMalloc(&dq_rows_ref, q_bytes), "qrr");
            ck(cudaMalloc(&dq_rows_fused, q_bytes), "qrf");
            ck(cudaMemcpyAsync(dg, hg.data(), n_tot * 4, cudaMemcpyHostToDevice, s), "H2Dg");
            ck(cudaMemcpyAsync(du, hu.data(), n_tot * 4, cudaMemcpyHostToDevice, s), "H2Du");
            ck(cudaMemcpyAsync(dgu, hgu.data(), n_tot * 8, cudaMemcpyHostToDevice, s), "H2Dgu");

            // Reference 1: separate gate/up -> ref_swiglu_clamp_kernel + native_quantize_q8_1
            ref_swiglu_clamp_kernel<<<(unsigned) ((n_tot + 255) / 256), 256, 0, s>>>(dg, du, dh, (int) n_tot, limit);
            k::native_quantize_q8_1(dh, dq_ref, (int) n_tot, 1, s);

            // Fused 1: native_swiglu_clamp_quantize_q8_1 (supports ncols <= 64 directly!)
            k::native_swiglu_clamp_quantize_q8_1(dg, du, dq_fused, n_in, ncols, limit, s);

            // Reference 2: interleaved [gate|up] rows -> ref_swiglu_clamp_rows_kernel + native_quantize_q8_1
            ref_swiglu_clamp_rows_kernel<<<dim3((unsigned) ((n_in + 255) / 256), (unsigned) ncols), 256, 0, s>>>(dgu, dh, n_in, limit);
            k::native_quantize_q8_1(dh, dq_rows_ref, (int) n_tot, 1, s);

            // Fused 2: native_swiglu_clamp_rows_quantize_q8_1
            k::native_swiglu_clamp_rows_quantize_q8_1(dgu, dq_rows_fused, n_in, ncols, limit, s);
            ck(cudaStreamSynchronize(s), "sync swiglu");

            std::vector<uint8_t> hr(q_bytes), hf(q_bytes), hrr(q_bytes), hrf(q_bytes);
            ck(cudaMemcpy(hr.data(), dq_ref, q_bytes, cudaMemcpyDeviceToHost), "D2Hr");
            ck(cudaMemcpy(hf.data(), dq_fused, q_bytes, cudaMemcpyDeviceToHost), "D2Hf");
            ck(cudaMemcpy(hrr.data(), dq_rows_ref, q_bytes, cudaMemcpyDeviceToHost), "D2Hrr");
            ck(cudaMemcpy(hrf.data(), dq_rows_fused, q_bytes, cudaMemcpyDeviceToHost), "D2Hrf");

            long long d1 = 0, d2 = 0, max_qdiff1 = 0, max_qdiff2 = 0;
            for (size_t blk = 0; blk < n_tot / 32; ++blk) {
                for (int j = 0; j < 36; ++j) {
                    const size_t idx = blk * 36 + (size_t) j;
                    if (hr[idx] != hf[idx]) {
                        ++d1;
                        if (j >= 4) max_qdiff1 = std::max<long long>(max_qdiff1, std::abs((int)(int8_t)hr[idx] - (int)(int8_t)hf[idx]));
                    }
                    if (hrr[idx] != hrf[idx]) {
                        ++d2;
                        if (j >= 4) max_qdiff2 = std::max<long long>(max_qdiff2, std::abs((int)(int8_t)hrr[idx] - (int)(int8_t)hrf[idx]));
                    }
                }
            }
            if (limit > 0.0f) {
                double t_sep = bench_median_us([&](int) {
                    ref_swiglu_clamp_kernel<<<(unsigned) ((n_tot + 255) / 256), 256, 0, s>>>(dg, du, dh, (int) n_tot, limit);
                    k::native_quantize_q8_1(dh, dq_ref, (int) n_tot, 1, s);
                }, 200, 5, s);
                double t_fused = bench_median_us([&](int) {
                    k::native_swiglu_clamp_quantize_q8_1(dg, du, dq_fused, n_in, ncols, limit, s);
                }, 200, 5, s);
                double t_rsep = bench_median_us([&](int) {
                    ref_swiglu_clamp_rows_kernel<<<dim3((unsigned) ((n_in + 255) / 256), (unsigned) ncols), 256, 0, s>>>(dgu, dh, n_in, limit);
                    k::native_quantize_q8_1(dh, dq_rows_ref, (int) n_tot, 1, s);
                }, 200, 5, s);
                double t_rfused = bench_median_us([&](int) {
                    k::native_swiglu_clamp_rows_quantize_q8_1(dgu, dq_rows_fused, n_in, ncols, limit, s);
                }, 200, 5, s);

                std::printf("  lim=%4.1f n_in=%4d ncols=%2d: sep_diff=%lld (max_dq=%lld, %.2f -> %.2f us, %.2fx) | rows_diff=%lld (max_dq=%lld, %.2f -> %.2f us, %.2fx)\n",
                            limit, n_in, ncols, d1, max_qdiff1, t_sep, t_fused, t_sep / t_fused, d2, max_qdiff2, t_rsep, t_rfused, t_rsep / t_rfused);
            } else {
                std::printf("  lim=%4.1f n_in=%4d ncols=%2d: sep_diff=%lld (max_dq=%lld) | rows_diff=%lld (max_dq=%lld)\n",
                            limit, n_in, ncols, d1, max_qdiff1, d2, max_qdiff2);
            }
            // Allow <= 1 ULP expf rounding boundary (+-1 int8 code on rare half-integer inputs); fail on any real mismatch.
            if (max_qdiff1 > 1 || max_qdiff2 > 1 || d1 > (long long)(n_tot / 10000 + 2) || d2 > (long long)(n_tot / 10000 + 2)) ++fail;

            cudaFree(dg); cudaFree(du); cudaFree(dgu); cudaFree(dh);
            cudaFree(dq_ref); cudaFree(dq_fused); cudaFree(dq_rows_ref); cudaFree(dq_rows_fused);
        }
    }
    return fail;
}

int bench_q8_0_glm(cudaStream_t s) {
    int fail = 0;
    std::printf("\n=== Benchmark: Q8_0 Dense / Attention / Shared / LM-Head (RED-SNOW-5.3-FLASH shapes, cold >=256MB rot) ===\n");
    struct Shape { const char* name; int n_in; int n_out; };
    const Shape shapes[] = {
        {"4096->8192",   4096,  8192},
        {"8192->4096",   8192,  4096},
        {"4096->12288",  4096,  12288},
        {"12288->4096",  12288, 4096},
        {"4096->2048",   4096,  2048},
        {"2048->4096",   2048,  4096},
        {"1536->16384",  1536,  16384},
        {"16384->4096",  16384, 4096},
        {"4096->154880", 4096,  154880},
    };
    const int Ts[] = {1, 2, 3, 4, 5, 6, 7, 8};

    std::mt19937 rng(123456u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (const auto& sh : shapes) {
        const size_t wbytes = k::native_mmvq_weight_bytes(8, sh.n_in, sh.n_out);
        const int copies = (sh.n_out >= 100000) ? 1 : (int) std::max<size_t>(2, std::min<size_t>(16, (256ull << 20) / wbytes + 1));
        auto hw = make_weights(8, sh.n_in, sh.n_out, rng);
        std::vector<void*> dw(copies, nullptr);
        for (int c = 0; c < copies; ++c) {
            ck(cudaMalloc(&dw[c], wbytes), "malloc w");
            ck(cudaMemcpy(dw[c], hw.data(), wbytes, cudaMemcpyHostToDevice), "H2D w");
        }
        std::vector<float> hx((size_t) 8 * sh.n_in);
        for (auto& v : hx) v = nd(rng);
        float *dx = nullptr, *dy_dp4a = nullptr, *dy_disp = nullptr, *dy_tc = nullptr;
        void* dxq = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "dx");
        ck(cudaMalloc(&dxq, k::native_q8_1_bytes(sh.n_in, 8)), "dxq");
        ck(cudaMalloc(&dy_dp4a, (size_t) 8 * sh.n_out * 4), "dydp4a");
        ck(cudaMalloc(&dy_disp, (size_t) 8 * sh.n_out * 4), "dydisp");
        ck(cudaMalloc(&dy_tc, (size_t) 8 * sh.n_out * 4), "dytc");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2Dx");
        ck(cudaDeviceSynchronize(), "setup sync");
        k::native_quantize_q8_1(dx, dxq, sh.n_in, 8, s);
        ck(cudaStreamSynchronize(s), "qsync");

        std::printf("\nShape %-13s (%.2f MB, %d cold copies):\n", sh.name, (double) wbytes / 1e6, copies);
        std::printf("  T | dp4a_q8_0 (us / TB/s)  | native_mmvq (us / TB/s) | dense_i8_tc (us / TB/s) | disp vs dp4a | TC rel_rms\n");
        const int iters = (sh.n_out >= 100000) ? 15 : 80;
        for (int T : Ts) {
            const double bytes_total = (double) wbytes + (double) T * (double) k::native_q8_1_bytes(sh.n_in, 1) + (double) T * sh.n_out * 4.0;
            // Check parity between exact DP4A oracle (native_q8_0_mmvq) and dense_i8_tc_mmvq
            k::native_q8_0_mmvq(dw[0], dxq, dy_dp4a, sh.n_in, sh.n_out, T, s);
            k::dense_i8_tc_mmvq(8, dw[0], dxq, dy_tc, sh.n_in, sh.n_out, T, s);
            ck(cudaStreamSynchronize(s), "psync");
            std::vector<float> h1((size_t) T * sh.n_out), h2((size_t) T * sh.n_out);
            ck(cudaMemcpy(h1.data(), dy_dp4a, h1.size() * 4, cudaMemcpyDeviceToHost), "d2h1");
            ck(cudaMemcpy(h2.data(), dy_tc, h2.size() * 4, cudaMemcpyDeviceToHost), "d2h2");
            double num = 0, den = 0;
            for (size_t i = 0; i < h1.size(); ++i) {
                double d = (double) h1[i] - (double) h2[i];
                num += d * d;
                den += (double) h1[i] * (double) h1[i];
            }
            const double rms = den > 0 ? std::sqrt(num / den) : 0.0;
            if (rms > 1e-5) {
                std::printf("  ERROR: TC rel_rms=%.3e for %s T=%d\n", rms, sh.name, T);
                ++fail;
            }

            const double us_dp4a = bench_median_us([&](int i) {
                k::native_q8_0_mmvq(dw[i % copies], dxq, dy_dp4a, sh.n_in, sh.n_out, T, s);
            }, iters, 5, s);
            const double us_disp = bench_median_us([&](int i) {
                k::native_mmvq(8, dw[i % copies], dxq, dy_disp, sh.n_in, sh.n_out, T, s);
            }, iters, 5, s);
            const double us_tc = bench_median_us([&](int i) {
                k::dense_i8_tc_mmvq(8, dw[i % copies], dxq, dy_tc, sh.n_in, sh.n_out, T, s);
            }, iters, 5, s);

            const double tbs_dp4a = bytes_total / (us_dp4a * 1e6);
            const double tbs_disp = bytes_total / (us_disp * 1e6);
            const double tbs_tc   = bytes_total / (us_tc * 1e6);
            std::printf("  %d | %6.2f us (%4.2f TB/s)  | %6.2f us (%4.2f TB/s)   | %6.2f us (%4.2f TB/s)   |    %5.2fx    | %.2e\n",
                        T, us_dp4a, tbs_dp4a, us_disp, tbs_disp, us_tc, tbs_tc, us_dp4a / us_disp, rms);
        }

        cudaFree(dx); cudaFree(dxq); cudaFree(dy_dp4a); cudaFree(dy_disp); cudaFree(dy_tc);
        for (void* p : dw) cudaFree(p);
    }
    return fail;
}

void bench_moe_ids_glm(cudaStream_t s) {
    std::printf("\n=== Benchmark: Routed MoE native_mmvq_ids (ungrouped vs grouped, 288 experts, top-8, cold rotation) ===\n");
    struct MoeCase { const char* name; int type; int n_in; int n_out; int x_every; };
    const MoeCase cases[] = {
        {"Gate+Up Q4_K 4096->4096", 12, 4096, 4096, 8},
        {"Gate+Up Q5_K 4096->4096", 13, 4096, 4096, 8},
        {"Down    Q5_K 2048->4096", 13, 2048, 4096, 1},
        {"Down    Q6_K 2048->4096", 14, 2048, 4096, 1},
    };
    // 288 experts in VRAM (same as RED-SNOW-5.3-FLASH! 288 * ~10MB = ~2.9 GB -> easily fits on H100 80GB and 100% cold!)
    constexpr int n_experts = 288;
    constexpr int n_used = 8;

    std::mt19937 rng(77777u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    void* d_grp = nullptr;
    ck(cudaMalloc(&d_grp, k::kMmvqIdsGroupBytes), "d_grp");

    // Pre-generate 16 distinct routing tables per T with realistic verify-window expert reuse:
    // In speculative verify (consecutive tokens of same sequence), ~30-50% of experts repeat across tokens.
    // Test both:
    //   (A) realistic verify overlap (Zipf / sticky routing: T=4 -> ~16 unique of 32 slots, T=8 -> ~24 unique of 64 slots)
    //   (B) uniform-with-collisions (T=8 -> ~32 unique of 64 slots)
    for (const auto& mc : cases) {
        const size_t wbytes = k::native_mmvq_weight_bytes(mc.type, mc.n_in, mc.n_out);
        auto hw = make_weights(mc.type, mc.n_in, mc.n_out, rng);
        // Allocate one contiguous slab of 288 experts (~2.7-3.4 GB) so every rotation step reads completely cold HBM3!
        uint8_t* d_slab = nullptr;
        ck(cudaMalloc(&d_slab, (size_t) n_experts * wbytes), "slab");
        for (int e = 0; e < n_experts; ++e) {
            ck(cudaMemcpy(d_slab + (size_t) e * wbytes, hw.data(), wbytes, cudaMemcpyHostToDevice), "H2D slab");
        }
        std::vector<const void*> h_tab(n_experts);
        for (int e = 0; e < n_experts; ++e) h_tab[e] = d_slab + (size_t) e * wbytes;
        const void** d_tab = nullptr;
        ck(cudaMalloc(&d_tab, n_experts * sizeof(void*)), "dtab");
        ck(cudaMemcpy(d_tab, h_tab.data(), n_experts * sizeof(void*), cudaMemcpyHostToDevice), "H2Dtab");

        const int max_slots = 64;
        const int max_x = (mc.x_every == 1) ? max_slots : 8;
        const size_t x_stride = k::native_q8_1_bytes(mc.n_in, 1);
        std::vector<float> hx((size_t) max_x * mc.n_in);
        for (auto& v : hx) v = nd(rng);
        float *dx = nullptr, *dy_u = nullptr, *dy_g = nullptr;
        void* dxq = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "dx");
        ck(cudaMalloc(&dxq, (size_t) max_x * x_stride), "dxq");
        ck(cudaMalloc(&dy_u, (size_t) max_slots * mc.n_out * 4), "dyu");
        ck(cudaMalloc(&dy_g, (size_t) max_slots * mc.n_out * 4), "dyg");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2Dx");
        for (int xi = 0; xi < max_x; xi += 8) {
            int ch = std::min(8, max_x - xi);
            k::native_quantize_q8_1(dx + (size_t) xi * mc.n_in, (uint8_t*) dxq + (size_t) xi * x_stride, mc.n_in, ch, s);
        }

        std::printf("\n%s (%.2f MB/expert):\n", mc.name, (double) wbytes / 1e6);
        std::printf("  T | slots | uniq_exp | ungrouped (us / TB/s) | grouped (us / TB/s_uniq) | speedup\n");

        // Build rotating id sets to guarantee cold HBM3 on every iteration
        constexpr int n_rot = 16;
        struct TCase { int T; int pool; };
        // pool controls how many distinct experts are active in a verify window (realistic: ~16 for T=4, ~24 for T=8)
        const TCase tcases[] = {{1, 8}, {4, 16}, {8, 24}, {8, 36}};
        for (const auto& tc : tcases) {
            const int slots = tc.T * n_used;
            std::vector<int32_t*> d_ids_rot(n_rot, nullptr);
            int uniq_sample = 0;
            for (int r = 0; r < n_rot; ++r) {
                std::vector<int32_t> ids(slots);
                const int base = (r * 17) % n_experts;
                // Each token picks 8 distinct experts from a window of `pool` experts around `base`
                for (int tok = 0; tok < tc.T; ++tok) {
                    std::vector<int> perm(tc.pool);
                    for (int i = 0; i < tc.pool; ++i) perm[i] = (base + i) % n_experts;
                    std::shuffle(perm.begin(), perm.end(), rng);
                    for (int k_i = 0; k_i < n_used; ++k_i) ids[tok * n_used + k_i] = perm[k_i];
                }
                if (r == 0) {
                    std::vector<int32_t> tmp = ids;
                    std::sort(tmp.begin(), tmp.end());
                    tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                    uniq_sample = (int) tmp.size();
                }
                ck(cudaMalloc(&d_ids_rot[r], slots * sizeof(int32_t)), "dids");
                ck(cudaMemcpy(d_ids_rot[r], ids.data(), slots * sizeof(int32_t), cudaMemcpyHostToDevice), "H2Dids");
            }
            ck(cudaDeviceSynchronize(), "setup sync");

            // Bitwise parity check on rotation 0
            k::MmvqIds id_u{d_tab, d_ids_rot[0], 0, dxq, x_stride, mc.x_every, dy_u, (size_t) mc.n_out, false, nullptr, false};
            k::native_mmvq_ids(mc.type, id_u, slots, mc.n_in, mc.n_out, s);
            if (tc.T > 1) k::native_mmvq_ids_group(d_ids_rot[0], slots, d_grp, s);
            k::MmvqIds id_g{d_tab, d_ids_rot[0], 0, dxq, x_stride, mc.x_every, dy_g, (size_t) mc.n_out, false,
                            tc.T > 1 ? d_grp : nullptr, tc.T > 1};
            k::native_mmvq_ids(mc.type, id_g, slots, mc.n_in, mc.n_out, s);
            ck(cudaStreamSynchronize(s), "moesync");

            std::vector<uint32_t> hu((size_t) slots * mc.n_out), hg((size_t) slots * mc.n_out);
            ck(cudaMemcpy(hu.data(), dy_u, hu.size() * 4, cudaMemcpyDeviceToHost), "d2hu");
            ck(cudaMemcpy(hg.data(), dy_g, hg.size() * 4, cudaMemcpyDeviceToHost), "d2hg");
            if (hu != hg) {
                std::printf("  ERROR: grouped != ungrouped for %s T=%d!\n", mc.name, tc.T);
            }

            const double us_u = bench_median_us([&](int i) {
                k::MmvqIds id{d_tab, d_ids_rot[i % n_rot], 0, dxq, x_stride, mc.x_every, dy_u, (size_t) mc.n_out, false, nullptr, false};
                k::native_mmvq_ids(mc.type, id, slots, mc.n_in, mc.n_out, s);
            }, 48, 5, s);

            const double us_g = bench_median_us([&](int i) {
                if (tc.T > 1) k::native_mmvq_ids_group(d_ids_rot[i % n_rot], slots, d_grp, s);
                k::MmvqIds id{d_tab, d_ids_rot[i % n_rot], 0, dxq, x_stride, mc.x_every, dy_g, (size_t) mc.n_out, false,
                              tc.T > 1 ? d_grp : nullptr, tc.T > 1};
                k::native_mmvq_ids(mc.type, id, slots, mc.n_in, mc.n_out, s);
            }, 48, 5, s);

            const double tbs_u = ((double) slots * (double) wbytes) / (us_u * 1e6);
            const double tbs_g = ((double) uniq_sample * (double) wbytes) / (us_g * 1e6);
            std::printf("  %d |  %3d  |    %2d    | %7.2f us (%4.2f TB/s) | %7.2f us (%4.2f TB/s)    |  %5.2fx\n",
                        tc.T, slots, uniq_sample, us_u, tbs_u, us_g, tbs_g, us_u / us_g);

            for (auto* p : d_ids_rot) cudaFree(p);
        }

        cudaFree(dx); cudaFree(dxq); cudaFree(dy_u); cudaFree(dy_g);
        cudaFree(d_tab); cudaFree(d_slab);
    }

    cudaFree(d_grp);
}

void bench_il_glm(cudaStream_t s) {
    std::printf("\n=== Benchmark: native_mmvq_il (Q4_K / Q5_K / Q6_K on GLM shapes, cold >=256MB rot) ===\n");
    struct Case { const char* name; int type; int n_in; int n_out; };
    const Case cases[] = {
        {"Q4_K 4096->4096", 12, 4096, 4096},
        {"Q5_K 4096->4096", 13, 4096, 4096},
        {"Q5_K 2048->4096", 13, 2048, 4096},
        {"Q6_K 2048->4096", 14, 2048, 4096},
    };
    std::mt19937 rng(99999u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const auto& c : cases) {
        const size_t wbytes = k::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
        const int copies = (int) std::max<size_t>(4, std::min<size_t>(24, (256ull << 20) / wbytes + 1));
        auto hw = make_weights(c.type, c.n_in, c.n_out, rng);
        std::vector<void*> dw(copies, nullptr);
        for (int i = 0; i < copies; ++i) {
            ck(cudaMalloc(&dw[i], wbytes), "w");
            ck(cudaMemcpy(dw[i], hw.data(), wbytes, cudaMemcpyHostToDevice), "h2dw");
        }
        std::vector<float> hx((size_t) 8 * c.n_in);
        for (auto& v : hx) v = nd(rng);
        float *dx = nullptr, *dy1 = nullptr, *dy2 = nullptr;
        void *dxq = nullptr, *dxil = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "dx");
        ck(cudaMalloc(&dxq, k::native_q8_1_bytes(c.n_in, 8)), "dxq");
        ck(cudaMalloc(&dxil, k::native_q8_1_il_bytes(c.n_in, 8)), "dxil");
        ck(cudaMalloc(&dy1, (size_t) 8 * c.n_out * 4), "dy1");
        ck(cudaMalloc(&dy2, (size_t) 8 * c.n_out * 4), "dy2");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "h2dx");
        ck(cudaDeviceSynchronize(), "setup sync");
        k::native_quantize_q8_1(dx, dxq, c.n_in, 8, s);
        std::printf("\n%s (%.2f MB):\n", c.name, (double) wbytes / 1e6);
        for (int T : {1, 2, 4, 8}) {
            if (T >= 2) k::native_q8_1_interleave(dxq, dxil, c.n_in, T, s);
            const double us_plain = bench_median_us([&](int i) {
                k::native_mmvq(c.type, dw[i % copies], dxq, dy1, c.n_in, c.n_out, T, s);
            }, 80, 5, s);
            const double us_il = bench_median_us([&](int i) {
                k::native_mmvq_il(c.type, dw[i % copies], dxq, dxil, dy2, c.n_in, c.n_out, T, s);
            }, 80, 5, s);
            const double us_tc = bench_median_us([&](int i) {
                k::dense_i8_tc_mmvq(c.type, dw[i % copies], dxq, dy2, c.n_in, c.n_out, T, s);
            }, 80, 5, s);
            std::printf("  T=%d: mmvq %6.2f us (%.2f TB/s) | il %6.2f us (%.2f TB/s, %.2fx) | i8_tc %6.2f us (%.2f TB/s, %.2fx)\n",
                        T, us_plain, (double) wbytes / (us_plain * 1e6),
                        us_il, (double) wbytes / (us_il * 1e6), us_plain / us_il,
                        us_tc, (double) wbytes / (us_tc * 1e6), us_plain / us_tc);
        }
        cudaFree(dx); cudaFree(dxq); cudaFree(dxil); cudaFree(dy1); cudaFree(dy2);
        for (void* p : dw) cudaFree(p);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_parity = true, do_q8 = true, do_moe = true, do_il = true;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--parity-only") { do_q8 = do_moe = do_il = false; }
        else if (a == "--q8-only") { do_parity = do_moe = do_il = false; }
        else if (a == "--moe-only") { do_parity = do_q8 = do_il = false; }
        else if (a == "--il-only") { do_parity = do_q8 = do_moe = false; }
    }

    int dev = 0;
    cudaDeviceProp prop{};
    ck(cudaGetDevice(&dev), "getdev");
    ck(cudaGetDeviceProperties(&prop, dev), "props");
    std::printf("Device: %s (sm_%d%d, %d SMs, L2 %.1f MB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, (double) prop.l2CacheSize / 1e6);

    cudaStream_t s = nullptr;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");

    // Warm up GPU clocks (~100 ms)
    {
        void *w = nullptr, *xq = nullptr; float* y = nullptr;
        ck(cudaMalloc(&w, k::native_mmvq_weight_bytes(8, 4096, 8192)), "warm w");
        ck(cudaMalloc(&xq, k::native_q8_1_bytes(4096, 4)), "warm xq");
        ck(cudaMalloc(&y, 4 * 8192 * 4), "warm y");
        ck(cudaMemset(w, 0, k::native_mmvq_weight_bytes(8, 4096, 8192)), "zw");
        ck(cudaMemset(xq, 0, k::native_q8_1_bytes(4096, 4)), "zx");
        for (int i = 0; i < 400; ++i) k::native_mmvq(8, w, xq, y, 4096, 8192, 4, s);
        ck(cudaStreamSynchronize(s), "warm sync");
        cudaFree(w); cudaFree(xq); cudaFree(y);
    }

    int fail = 0;
    if (do_parity) {
        fail += test_grouped_ids_parity(s);
        fail += test_swiglu_clamp_q8_1_parity(s);
    }
    if (do_q8) fail += bench_q8_0_glm(s);
    if (do_moe) bench_moe_ids_glm(s);
    if (do_il) bench_il_glm(s);

    ck(cudaStreamDestroy(s), "destroy");
    std::printf("\nResult: %s (failures=%d)\n", fail == 0 ? "PASS" : "FAIL", fail);
    return fail ? 1 : 0;
}
