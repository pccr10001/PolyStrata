// bench_h100/bench_i8_mma.cu - H100 benchmark & parity harness for PolyStrata's i8_mma prefill engine
// Tests Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23), Q4_0 (2), Q5_0 (6), IQ4_NL (20)
// on RED-SNOW-5.3-FLASH (UD-Q4_K_XL) dense & grouped MoE shapes + GLM shapes + activation quantization.
//
// Usage:
//   bench_i8_mma [--dump-ref FILE] [--check-ref FILE] [--filter SUBSTR] [--iters N] [--quick]

#include "strata/kernels/iq_kernels.hpp"
#include "mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

const char* type_name(int t) {
    switch (t) {
        case 2:  return "Q4_0";
        case 6:  return "Q5_0";
        case 8:  return "Q8_0";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 20: return "IQ4_NL";
        case 23: return "IQ4_XS";
        default: return "UNK";
    }
}

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

// Fill a buffer of valid GGUF blocks for type `ty` (clean finite scales, deterministic RNG)
void fill_valid_weights(int ty, uint8_t* dst, size_t n_rows, int K, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    auto rand_byte = [&]() -> uint8_t { return (uint8_t) (rng() & 0xFFu); };
    auto rand_scale = [&](float lo, float hi) -> uint16_t {
        float u = (float) (rng() & 0xFFFFu) / 65535.0f;
        return f32_to_f16_bits(lo + u * (hi - lo));
    };

    const size_t row_bytes = strata::kernels::iq_row_bytes(ty, K);
    // Generate one template matrix of up to 256 rows and tile with slight perturbations for huge buffers
    const size_t gen_rows = std::min<size_t>(n_rows, 512);
    for (size_t r = 0; r < gen_rows; ++r) {
        uint8_t* row = dst + r * row_bytes;
        if (ty == 8) {  // Q8_0: 34B per 32 vals (fp16 d, int8 qs[32])
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 34;
                uint16_t d = rand_scale(0.005f, 0.05f);
                std::memcpy(p, &d, 2);
                for (int i = 0; i < 32; ++i) p[2 + i] = (uint8_t) (int8_t) ((int) (rng() % 251) - 125);
            }
        } else if (ty == 12) {  // Q4_K: 144B per 256 vals (d, dmin, scales[12], qs[128])
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 144;
                uint16_t d = rand_scale(0.002f, 0.02f);
                uint16_t dmin = rand_scale(0.002f, 0.02f);
                std::memcpy(p, &d, 2);
                std::memcpy(p + 2, &dmin, 2);
                for (int i = 0; i < 140; ++i) p[4 + i] = rand_byte();
            }
        } else if (ty == 13) {  // Q5_K: 176B per 256 vals (d, dmin, scales[12], qh[32], qs[128])
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 176;
                uint16_t d = rand_scale(0.002f, 0.02f);
                uint16_t dmin = rand_scale(0.002f, 0.02f);
                std::memcpy(p, &d, 2);
                std::memcpy(p + 2, &dmin, 2);
                for (int i = 0; i < 172; ++i) p[4 + i] = rand_byte();
            }
        } else if (ty == 14) {  // Q6_K: 210B per 256 vals (ql[128], qh[64], scales[16], d)
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 210;
                for (int i = 0; i < 192; ++i) p[i] = rand_byte();
                for (int i = 0; i < 16; ++i) p[192 + i] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                uint16_t d = rand_scale(0.002f, 0.02f);
                std::memcpy(p + 208, &d, 2);
            }
        } else if (ty == 23) {  // IQ4_XS: 136B per 256 vals (d, scales_h, scales_l[4], qs[128])
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 136;
                uint16_t d = rand_scale(0.002f, 0.02f);
                std::memcpy(p, &d, 2);
                for (int i = 2; i < 136; ++i) p[i] = rand_byte();
            }
        } else if (ty == 2 || ty == 20) {  // Q4_0 / IQ4_NL: 18B per 32 vals (d, qs[16])
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 18;
                uint16_t d = rand_scale(0.005f, 0.05f);
                std::memcpy(p, &d, 2);
                for (int i = 2; i < 18; ++i) p[i] = rand_byte();
            }
        } else if (ty == 6) {  // Q5_0: 22B per 32 vals (d, qh[4], qs[16])
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = row + (size_t) b * 22;
                uint16_t d = rand_scale(0.005f, 0.05f);
                std::memcpy(p, &d, 2);
                for (int i = 2; i < 22; ++i) p[i] = rand_byte();
            }
        }
    }
    for (size_t r = gen_rows; r < n_rows; ++r) {
        std::memcpy(dst + r * row_bytes, dst + (r % gen_rows) * row_bytes, row_bytes);
    }
}

void fill_activations(std::vector<float>& x, int64_t rows, int K, uint64_t seed) {
    x.resize((size_t) rows * (size_t) K);
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const int64_t gen_rows = std::min<int64_t>(rows, 256);
    for (int64_t r = 0; r < gen_rows; ++r) {
        const float row_scale = 0.5f + (float) (r % 7) * 0.25f;
        for (int k = 0; k < K; ++k) {
            float v = dist(rng) * row_scale;
            if ((k % 97) == 0) v *= 8.0f;
            x[(size_t) r * K + k] = v;
        }
    }
    for (int64_t r = gen_rows; r < rows; ++r) {
        std::memcpy(x.data() + (size_t) r * K, x.data() + (size_t) (r % gen_rows) * K, (size_t) K * sizeof(float));
    }
}

struct CaseSpec {
    std::string name;
    int ty;
    int E;            // number of matrices (1 = dense)
    int N;            // n_out
    int K;            // K
    int M_per_e;      // rows per matrix
    bool use_mmq;     // call Mmq::mul (with bounds=nullptr for dense!)
    bool cold_pool;   // rotate W across >= 128 MB to simulate cold HBM3 streaming
};

struct ParityCase {
    std::string name;
    int ty;
    int E;
    int N;
    int K;
    std::vector<int32_t> counts;  // per-expert row counts
    bool null_bounds;
    bool use_ids;
    bool use_from;
    bool use_at;
};

void run_parity(const std::string& dump_path, const std::string& check_path) {
    std::vector<ParityCase> cases;
    const int types[] = {8, 12, 13, 14, 23, 2, 6, 20};
    for (int ty : types) {
        std::string tn = type_name(ty);
        // Dense with null bounds, M = 17, 128, 256, 300, non-multiple N
        cases.push_back({tn + "_dense_M17_N300_K512",   ty, 1, 300,  512,  {17},  true,  false, false, false});
        cases.push_back({tn + "_dense_M128_N512_K1024", ty, 1, 512,  1024, {128}, true,  false, false, false});
        cases.push_back({tn + "_dense_M300_N512_K1024", ty, 1, 512,  1024, {300}, true,  false, false, false});
        // Grouped with uneven rows, empty expert, ids, from
        cases.push_back({tn + "_moe_uneven_ids",        ty, 4, 384,  1024, {100, 0, 7, 265}, false, true,  false, false});
        cases.push_back({tn + "_moe_uneven_from",       ty, 4, 256,  512,  {64, 15, 0, 140}, false, true,  true,  false});
        cases.push_back({tn + "_moe_at",                ty, 4, 256,  512,  {33, 0, 129, 19}, false, false, false, true});
    }
    // Partial K (multiple of 32, not 256) for 32-value block types
    for (int ty : {8, 2, 6, 20}) {
        std::string tn = type_name(ty);
        cases.push_back({tn + "_dense_K704_M200", ty, 1, 256, 704, {200}, true, false, false, false});
    }

    std::ofstream fout;
    std::ifstream fin;
    if (!dump_path.empty()) {
        fout.open(dump_path, std::ios::binary);
        if (!fout) { std::fprintf(stderr, "Cannot open dump file %s\n", dump_path.c_str()); std::exit(1); }
    }
    if (!check_path.empty()) {
        fin.open(check_path, std::ios::binary);
        if (!fin) { std::fprintf(stderr, "Cannot open ref file %s\n", check_path.c_str()); std::exit(1); }
    }

    strata::poly::Mmq mmq;
    int fails = 0;
    double worst_abs = 0.0, worst_rel = 0.0;
    std::printf("\n=== Parity Suite (%zu cases) ===\n", cases.size());

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        int32_t total_rows = 0, max_rows = 0;
        std::vector<int32_t> bounds(c.E + 1, 0);
        for (int e = 0; e < c.E; ++e) {
            bounds[e] = total_rows;
            total_rows += c.counts[e];
            max_rows = std::max(max_rows, c.counts[e]);
        }
        bounds[c.E] = total_rows;

        const size_t row_bytes = strata::kernels::iq_row_bytes(c.ty, c.K);
        const size_t mat_bytes = ((row_bytes * c.N + 15) / 16) * 16;
        std::vector<uint8_t> h_w(mat_bytes * c.E, 0);
        for (int e = 0; e < c.E; ++e) {
            fill_valid_weights(c.ty, h_w.data() + e * mat_bytes, c.N, c.K, 1000 + ci * 31 + e);
        }

        const int x_rows = c.use_from ? 73 : total_rows;
        std::vector<float> h_x;
        fill_activations(h_x, x_rows, c.K, 5000 + ci * 17);

        std::vector<int32_t> h_ids(total_rows + 128, 0), h_from(total_rows, 0);
        for (int i = 0; i < total_rows; ++i) {
            h_ids[i] = (i * 37 + 11) % total_rows;
            h_from[i] = (i * 7 + 3) % x_rows;
        }
        // Make ids a permutation so no two rows collide
        if (c.use_ids) {
            for (int i = 0; i < total_rows; ++i) h_ids[i] = i;
            std::mt19937 prng((uint32_t) (9000 + ci));
            std::shuffle(h_ids.begin(), h_ids.begin() + total_rows, prng);
        }

        std::vector<int64_t> h_at(c.E);
        for (int e = 0; e < c.E; ++e) h_at[e] = (int64_t) (c.E - 1 - e) * (int64_t) mat_bytes;

        uint8_t* d_w = nullptr;
        float *d_x = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        int32_t *d_bounds = nullptr, *d_ids = nullptr, *d_from = nullptr;
        int64_t* d_at = nullptr;

        CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        const size_t xq_bytes = strata::poly::Mmq::q8_bytes(x_rows, c.K);
        CK(cudaMalloc(&d_xq, xq_bytes));
        CK(cudaMalloc(&d_y, (size_t) total_rows * c.N * sizeof(float)));
        CK(cudaMemset(d_y, 0, (size_t) total_rows * c.N * sizeof(float)));
        if (!c.null_bounds) {
            CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
            CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (c.use_ids) {
            CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
            CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (c.use_from) {
            CK(cudaMalloc(&d_from, h_from.size() * sizeof(int32_t)));
            CK(cudaMemcpy(d_from, h_from.data(), h_from.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        if (c.use_at) {
            CK(cudaMalloc(&d_at, h_at.size() * sizeof(int64_t)));
            CK(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        }

        strata::poly::Mmq::quantize(d_x, nullptr, d_xq, c.ty, c.K, c.K, x_rows, nullptr);
        if (c.use_at) {
            mmq.mul_at(d_w, d_at, c.ty, c.N, c.K, c.E, d_xq, d_bounds, d_ids, x_rows, max_rows, d_y, c.N, nullptr, d_from);
        } else {
            mmq.mul(d_w, c.ty, c.N, c.K, mat_bytes, c.E, d_xq, c.null_bounds ? nullptr : d_bounds, d_ids,
                    x_rows, max_rows, d_y, c.N, nullptr, d_from);
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> h_y((size_t) total_rows * c.N);
        CK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Check no NaN / Inf
        bool finite = true;
        for (float v : h_y) if (!std::isfinite(v)) { finite = false; break; }
        if (!finite) {
            std::printf("  [FAIL] %-34s NaN/Inf detected!\n", c.name.c_str());
            ++fails;
        }

        if (fout.is_open()) {
            uint64_t sz = h_y.size();
            fout.write((const char*) &sz, sizeof(sz));
            fout.write((const char*) h_y.data(), (std::streamsize) (sz * sizeof(float)));
        }
        if (fin.is_open()) {
            uint64_t sz = 0;
            fin.read((char*) &sz, sizeof(sz));
            std::vector<float> ref(sz);
            fin.read((char*) ref.data(), (std::streamsize) (sz * sizeof(float)));
            if (sz != h_y.size()) {
                std::printf("  [FAIL] %-34s size mismatch\n", c.name.c_str());
                ++fails;
            } else {
                double max_abs = 0.0, se = 0.0, sr = 0.0;
                size_t exact_diff = 0;
                for (size_t i = 0; i < sz; ++i) {
                    if (std::memcmp(&h_y[i], &ref[i], 4) != 0) ++exact_diff;
                    double e = (double) h_y[i] - (double) ref[i];
                    double r = (double) ref[i];
                    max_abs = std::max(max_abs, std::fabs(e));
                    se += e * e;
                    sr += r * r;
                }
                double rel_l2 = std::sqrt(se / std::max(sr, 1e-30));
                worst_abs = std::max(worst_abs, max_abs);
                worst_rel = std::max(worst_rel, rel_l2);
                bool pass = finite && rel_l2 < 5e-4;
                if (!pass) ++fails;
                std::printf("  [%s] %-34s max_abs=%.3e  rel_l2=%.3e  bit_diffs=%zu/%zu\n",
                            pass ? "PASS" : "FAIL", c.name.c_str(), max_abs, rel_l2, exact_diff, (size_t) sz);
            }
        } else if (finite) {
            double norm = 0.0;
            for (float v : h_y) norm += (double) v * (double) v;
            std::printf("  [DUMP] %-34s l2=%.4f\n", c.name.c_str(), std::sqrt(norm));
        }

        cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_y);
        if (d_bounds) cudaFree(d_bounds);
        if (d_ids) cudaFree(d_ids);
        if (d_from) cudaFree(d_from);
        if (d_at) cudaFree(d_at);
    }

    if (!check_path.empty()) {
        std::printf("Parity summary: fails=%d  worst_max_abs=%.3e  worst_rel_l2=%.3e\n", fails, worst_abs, worst_rel);
        if (fails > 0) std::exit(2);
    }
}

void bench_quantize(const std::string& filter, int iters) {
    struct QCase { int M; int K; bool ids; };
    std::vector<QCase> qcases = {
        {128,  4096,  false}, {1024, 4096,  false}, {4096, 4096,  false}, {8192, 4096,  false},
        {1024, 12288, false}, {4096, 12288, false}, {4096, 16384, false}, {4096, 2048,  false},
        {4096, 4096,  true},  {8192, 4096,  true},
    };
    std::printf("\n=== Quantize Benchmark (gemm_iq_i8_quantize) ===\n");
    std::printf("%-26s | %9s | %10s\n", "Shape", "Time (us)", "Eff GB/s");
    std::printf("---------------------------+-----------+-----------\n");

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (const auto& q : qcases) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "quant_M%d_K%d%s", q.M, q.K, q.ids ? "_ids" : "");
        if (!filter.empty() && std::string(buf).find(filter) == std::string::npos) continue;

        const size_t x_bytes = (size_t) q.M * q.K * sizeof(float);
        const size_t xq_bytes = strata::poly::Mmq::q8_bytes(q.M, q.K);
        // Rotate across >= 128 MB so L2 is cold
        const int nbuf = std::max(1, (int) ((160ull << 20) / (x_bytes + xq_bytes) + 1));
        std::vector<float*> dx(nbuf);
        std::vector<void*> dxq(nbuf);
        for (int b = 0; b < nbuf; ++b) {
            CK(cudaMalloc(&dx[b], x_bytes));
            CK(cudaMemset(dx[b], 0x3f, x_bytes));
            CK(cudaMalloc(&dxq[b], xq_bytes));
        }
        int32_t* d_ids = nullptr;
        if (q.ids) {
            std::vector<int32_t> h_ids(q.M);
            for (int i = 0; i < q.M; ++i) h_ids[i] = (i * 131 + 7) % q.M;
            CK(cudaMalloc(&d_ids, (size_t) q.M * sizeof(int32_t)));
            CK(cudaMemcpy(d_ids, h_ids.data(), (size_t) q.M * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        for (int w = 0; w < 5; ++w)
            strata::kernels::gemm_iq_i8_quantize(dx[w % nbuf], d_ids, q.K, q.M, q.K, dxq[w % nbuf], nullptr);
        CK(cudaDeviceSynchronize());

        CK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it)
            strata::kernels::gemm_iq_i8_quantize(dx[it % nbuf], d_ids, q.K, q.M, q.K, dxq[it % nbuf], nullptr);
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        double us = (double) ms * 1000.0 / iters;
        double rw_bytes = (double) q.M * q.K * 4.0 + (double) q.M * q.K * 1.25 + (q.ids ? (double) q.M * 4.0 : 0.0);
        double gbps = rw_bytes / (us * 1e-6) / 1e9;
        std::printf("%-26s | %9.2f | %10.1f\n", buf, us, gbps);

        for (int b = 0; b < nbuf; ++b) { cudaFree(dx[b]); cudaFree(dxq[b]); }
        if (d_ids) cudaFree(d_ids);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

void bench_gemm(const std::string& filter, int iters, bool quick) {
    std::vector<CaseSpec> cases;

    // 1. Dense RED-SNOW-5.3-FLASH (Q8_0) + GLM shapes (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS)
    // Primary Q8_0 dense projections at M=128, 1024, 4096, 8192
    for (int M : {128, 1024, 4096, 8192}) {
        cases.push_back({"dense_Q8_0_4096x8192_M" + std::to_string(M),   8, 1, 8192,  4096,  M, true, true});
        if (!quick || M == 1024 || M == 4096) {
            cases.push_back({"dense_Q8_0_8192x4096_M" + std::to_string(M),   8, 1, 4096,  8192,  M, true, true});
            cases.push_back({"dense_Q8_0_4096x12288_M" + std::to_string(M),  8, 1, 12288, 4096,  M, true, true});
            cases.push_back({"dense_Q8_0_12288x4096_M" + std::to_string(M),  8, 1, 4096,  12288, M, true, true});
        }
    }
    cases.push_back({"dense_Q8_0_1536x16384_M1024", 8, 1, 16384, 1536,  1024, true, true});
    cases.push_back({"dense_Q8_0_1536x16384_M4096", 8, 1, 16384, 1536,  4096, true, true});
    cases.push_back({"dense_Q8_0_16384x4096_M1024", 8, 1, 4096,  16384, 1024, true, true});
    cases.push_back({"dense_Q8_0_16384x4096_M4096", 8, 1, 4096,  16384, 4096, true, true});
    cases.push_back({"dense_Q8_0_4096x154880_M128", 8, 1, 154880, 4096, 128,  true, false});
    cases.push_back({"dense_Q8_0_4096x154880_M1024",8, 1, 154880, 4096, 1024, true, false});

    // Dense across all 5 main types on [4096, 4096] and [4096, 12288]
    for (int ty : {12, 13, 14, 23}) {
        std::string tn = type_name(ty);
        for (int M : {128, 1024, 4096}) {
            cases.push_back({"dense_" + tn + "_4096x4096_M" + std::to_string(M),  ty, 1, 4096,  4096, M, true, true});
            if (!quick || M == 1024 || M == 4096)
                cases.push_back({"dense_" + tn + "_4096x12288_M" + std::to_string(M), ty, 1, 12288, 4096, M, true, true});
        }
    }

    // 2. RED-SNOW-5.3-FLASH Routed MoE (E = 288):
    //    gate+up [4096 -> 4096]: Q4_K (42 layers), Q5_K (1 layer)
    //    down    [2048 -> 4096]: Q5_K (40 layers), Q6_K (3 layers)
    for (int Mpe : {16, 32, 64, 128, 256}) {
        cases.push_back({"moe288_Q4_K_4096x4096_m" + std::to_string(Mpe), 12, 288, 4096, 4096, Mpe, true, false});
        cases.push_back({"moe288_Q5_K_4096x4096_m" + std::to_string(Mpe), 13, 288, 4096, 4096, Mpe, true, false});
        cases.push_back({"moe288_Q5_K_2048x4096_m" + std::to_string(Mpe), 13, 288, 4096, 2048, Mpe, true, false});
        cases.push_back({"moe288_Q6_K_2048x4096_m" + std::to_string(Mpe), 14, 288, 4096, 2048, Mpe, true, false});
    }

    // 3. E = 64 MoE shapes ([4096 -> 3072], [1536 -> 4096]) across Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS
    if (!quick) {
        for (int ty : {12, 13, 14, 8, 23}) {
            std::string tn = type_name(ty);
            for (int Mpe : {16, 64, 128, 256}) {
                cases.push_back({"moe64_" + tn + "_4096x3072_m" + std::to_string(Mpe), ty, 64, 3072, 4096, Mpe, true, false});
                cases.push_back({"moe64_" + tn + "_1536x4096_m" + std::to_string(Mpe), ty, 64, 4096, 1536, Mpe, true, false});
            }
        }
    }

    strata::poly::Mmq mmq;
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    std::printf("\n=== GEMM Benchmark (H100 80GB) ===\n");
    std::printf("%-34s | %9s | %8s | %9s | %s\n", "Case", "Time (us)", "TFLOPS", "Eff GB/s", "W_MB");
    std::printf("-----------------------------------+-----------+----------+-----------+------\n");

    for (const auto& c : cases) {
        if (!filter.empty() && c.name.find(filter) == std::string::npos) continue;

        const int64_t total_rows = (int64_t) c.E * c.M_per_e;
        const size_t row_bytes = strata::kernels::iq_row_bytes(c.ty, c.K);
        const size_t mat_bytes = ((row_bytes * c.N + 15) / 16) * 16;
        const size_t total_w_bytes = mat_bytes * (size_t) c.E;

        // Rotate across pool >= 128 MB when cold_pool is true so weights always stream from HBM3
        const int nbuf = (c.cold_pool && total_w_bytes < (160ull << 20))
                             ? std::min(16, (int) ((160ull << 20) / total_w_bytes + 1))
                             : 1;

        std::vector<uint8_t> h_one(std::min<size_t>(total_w_bytes, mat_bytes));
        fill_valid_weights(c.ty, h_one.data(), c.N, c.K, 42);

        std::vector<uint8_t*> d_w(nbuf, nullptr);
        for (int b = 0; b < nbuf; ++b) {
            CK(cudaMalloc(&d_w[b], total_w_bytes));
            for (int e = 0; e < c.E; ++e) {
                CK(cudaMemcpy(d_w[b] + (size_t) e * mat_bytes, h_one.data(), mat_bytes, cudaMemcpyHostToDevice));
            }
        }

        // Fill activations
        const size_t xq_bytes = strata::poly::Mmq::q8_bytes(total_rows, c.K);
        const size_t y_bytes = (size_t) total_rows * c.N * sizeof(float);
        float *d_x = nullptr, *d_y = nullptr;
        void* d_xq = nullptr;
        CK(cudaMalloc(&d_x, (size_t) total_rows * c.K * sizeof(float)));
        CK(cudaMemset(d_x, 0x3e, (size_t) total_rows * c.K * sizeof(float)));
        CK(cudaMalloc(&d_xq, xq_bytes));
        CK(cudaMalloc(&d_y, y_bytes));
        strata::poly::Mmq::quantize(d_x, nullptr, d_xq, c.ty, c.K, c.K, total_rows, nullptr);
        cudaFree(d_x);

        int32_t* d_bounds = nullptr;
        if (c.E > 1) {
            std::vector<int32_t> h_bounds(c.E + 1);
            for (int e = 0; e <= c.E; ++e) h_bounds[e] = e * c.M_per_e;
            CK(cudaMalloc(&d_bounds, h_bounds.size() * sizeof(int32_t)));
            CK(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        // Warmup
        for (int w = 0; w < 3; ++w) {
            mmq.mul(d_w[w % nbuf], c.ty, c.N, c.K, mat_bytes, c.E, d_xq, d_bounds, nullptr,
                    total_rows, c.M_per_e, d_y, c.N, nullptr);
        }
        CK(cudaDeviceSynchronize());

        const int run_iters = (total_w_bytes > (400ull << 20)) ? std::min(iters, 10) : iters;
        CK(cudaEventRecord(ev0));
        for (int it = 0; it < run_iters; ++it) {
            mmq.mul(d_w[it % nbuf], c.ty, c.N, c.K, mat_bytes, c.E, d_xq, d_bounds, nullptr,
                    total_rows, c.M_per_e, d_y, c.N, nullptr);
        }
        CK(cudaEventRecord(ev1));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double us = (double) ms * 1000.0 / run_iters;
        const double flops = 2.0 * (double) total_rows * (double) c.N * (double) c.K;
        const double tflops = flops / (us * 1e-6) / 1e12;
        const double traffic = (double) total_w_bytes + (double) total_rows * (double) c.K * 1.25 + (double) total_rows * (double) c.N * 4.0;
        const double gbps = traffic / (us * 1e-6) / 1e9;
        std::printf("%-34s | %9.1f | %8.1f | %9.1f | %5.1f\n",
                    c.name.c_str(), us, tflops, gbps, (double) total_w_bytes / (1024.0 * 1024.0));
        std::fflush(stdout);

        for (int b = 0; b < nbuf; ++b) cudaFree(d_w[b]);
        cudaFree(d_xq);
        cudaFree(d_y);
        if (d_bounds) cudaFree(d_bounds);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace

int main(int argc, char** argv) {
    std::string dump_path, check_path, filter;
    int iters = 20;
    bool quick = false;
    bool skip_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-ref") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (std::strcmp(argv[i], "--check-ref") == 0 && i + 1 < argc) check_path = argv[++i];
        else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) filter = argv[++i];
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--parity-only") == 0) skip_bench = true;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, %.0f KB SMEM/SM, %.1f MB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double) prop.sharedMemPerMultiprocessor / 1024.0,
                (double) prop.l2CacheSize / (1024.0 * 1024.0));

    if (!dump_path.empty() || !check_path.empty()) {
        run_parity(dump_path, check_path);
    }
    if (!skip_bench) {
        bench_quantize(filter, iters);
        bench_gemm(filter, iters, quick);
    }
    return 0;
}
