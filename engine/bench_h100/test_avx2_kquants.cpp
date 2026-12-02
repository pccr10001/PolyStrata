// SPDX-License-Identifier: MIT
// Standalone CPU-only parity verification & 16-thread throughput benchmark for PolyStrata AVX2 K-quant kernels
// (Q4_K, Q5_K, Q6_K: single-row _opt, 4-row _x4_avx2, and multi-token avx2_dot_rows).
//
/*
 * Build:
 *   g++ -O3 -march=native -ffp-contract=fast -std=c++20 -pthread \
 *       -I/home/ubuntu/PolyStrata/engine/include -I/home/ubuntu/PolyStrata/engine/src/quant \
 *       /home/ubuntu/PolyStrata/engine/bench_h100/test_avx2_kquants.cpp \
 *       /home/ubuntu/PolyStrata/engine/src/quant/x86/dot_avx2.cpp \
 *       /home/ubuntu/PolyStrata/engine/src/quant/types.cpp \
 *       -o /home/ubuntu/PolyStrata/engine/bench_h100/test_avx2_kquants
 */

#define STRATA_QUANT_X86_TIERS 1
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"
#include "registry.hpp"
#include "generic.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

// Minimal definitions for the two external symbols referenced by dot_avx2.cpp's table (unused by K-quants).
namespace strata::quant {
bool iq3s_own_on() noexcept { return true; }
namespace generic {
void dot_q2_0_q8_0_generic(int, float* s, const void*, const void*) {
    if (s) *s = 0.0f;
}
}  // namespace generic
}  // namespace strata::quant

namespace {

using namespace strata::quant;

// Mirror the exact K-quant block layouts for test generation.
#pragma pack(push, 1)
struct RawBlockQ4K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct RawBlockQ5K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct RawBlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct RawBlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
struct RawBlockQ80 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)

static_assert(sizeof(RawBlockQ4K) == 144);
static_assert(sizeof(RawBlockQ5K) == 176);
static_assert(sizeof(RawBlockQ6K) == 210);
static_assert(sizeof(RawBlockQ8K) == 292);
static_assert(sizeof(RawBlockQ80) == 34);

const DotKernel* find_avx2_dot(Type w) {
    const DotTable tb = avx2_dot_table();
    for (int i = 0; i < tb.n; ++i) {
        if (tb.v[i].weight == w && tb.v[i].isa == Isa::Avx2) return &tb.v[i];
    }
    return nullptr;
}

const DotX4Kernel* find_avx2_x4(Type w) {
    const DotX4Table tb = avx2_dot_x4_table();
    for (int i = 0; i < tb.n; ++i) {
        if (tb.v[i].weight == w && tb.v[i].isa == Isa::Avx2) return &tb.v[i];
    }
    return nullptr;
}

uint16_t rand_fp16(std::mt19937& rng, bool extreme = false) {
    if (extreme) {
        static constexpr float vals[] = {0.0f, -0.0f, 1e-4f, -1e-4f, 0.03125f, -0.125f, 1.0f, -1.0f, 3.5f, -7.25f};
        return fp32_to_fp16(vals[rng() % (sizeof(vals) / sizeof(vals[0]))]);
    }
    const uint16_t sign = static_cast<uint16_t>((rng() & 1u) << 15);
    const uint16_t exp  = static_cast<uint16_t>((7u + (rng() % 9u)) << 10);  // ~[0.0039, 4.0)
    const uint16_t man  = static_cast<uint16_t>(rng() & 0x03FFu);
    return static_cast<uint16_t>(sign | exp | man);
}

void fill_q8k_row(uint8_t* dst, int n, std::mt19937& rng, int mode) {
    const int nb = n / 256;
    auto* blk = reinterpret_cast<RawBlockQ8K*>(dst);
    for (int i = 0; i < nb; ++i) {
        if (mode == 0) {
            // Normal random realistic Q8_K
            blk[i].d = (static_cast<float>(static_cast<int>(rng() % 401) - 200)) * 0.005f;
            for (int k = 0; k < 256; ++k) {
                blk[i].qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
            }
        } else if (mode == 1) {
            // All zeros
            blk[i].d = 0.0f;
            std::memset(blk[i].qs, 0, 256);
        } else if (mode == 2) {
            // Extreme saturated values including -128!
            blk[i].d = (i & 1) ? -2.75f : 3.25f;
            for (int k = 0; k < 256; ++k) {
                const uint32_t r = rng() & 3u;
                blk[i].qs[k] = r == 0 ? static_cast<int8_t>(-128)
                             : r == 1 ? static_cast<int8_t>(-127)
                             : r == 2 ? static_cast<int8_t>(127)
                                      : static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
            }
        } else if (mode == 3) {
            // High dynamic range + alternating signs
            blk[i].d = ((i & 1) ? -1.0f : 1.0f) * ((i % 4 == 0) ? 10.0f : 1e-4f);
            for (int k = 0; k < 256; ++k) {
                blk[i].qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
            }
        } else {
            // Single non-zero impulse per block
            blk[i].d = 0.25f;
            std::memset(blk[i].qs, 0, 256);
            const int pos = static_cast<int>(rng() % 256);
            blk[i].qs[pos] = (rng() & 1u) ? static_cast<int8_t>(113) : static_cast<int8_t>(-113);
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int k = 0; k < 16; ++k) s += blk[i].qs[g * 16 + k];
            blk[i].bsums[g] = static_cast<int16_t>(s);
        }
    }
}

void fill_q80_row(uint8_t* dst, int n, std::mt19937& rng, int mode) {
    const int nb = n / 32;
    auto* blk = reinterpret_cast<RawBlockQ80*>(dst);
    for (int i = 0; i < nb; ++i) {
        if (mode == 1) {
            blk[i].d = 0;
            std::memset(blk[i].qs, 0, 32);
        } else if (mode == 2) {
            blk[i].d = rand_fp16(rng, true);
            for (int k = 0; k < 32; ++k) {
                const uint32_t r = rng() & 3u;
                blk[i].qs[k] = r == 0 ? static_cast<int8_t>(-128)
                             : r == 1 ? static_cast<int8_t>(-127)
                             : r == 2 ? static_cast<int8_t>(127)
                                      : static_cast<int8_t>(static_cast<int>(rng() % 256) - 128);
            }
        } else {
            blk[i].d = rand_fp16(rng, mode == 3);
            for (int k = 0; k < 32; ++k) {
                blk[i].qs[k] = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
            }
        }
    }
}

void fill_weight_row(Type wt, uint8_t* dst, int n, std::mt19937& rng, int mode) {
    if (wt == Type::Q8_0) {
        fill_q80_row(dst, n, rng, mode);
        return;
    }
    const int nb = n / 256;
    const size_t bs = type_info(wt)->bytes;
    if (mode == 1) {
        std::memset(dst, 0, static_cast<size_t>(nb) * bs);
        return;
    }
    for (int i = 0; i < nb; ++i) {
        uint8_t* bp = dst + static_cast<size_t>(i) * bs;
        if (mode == 2) {
            // Saturated extremes
            std::memset(bp, 0xFF, bs);
            if (wt == Type::Q4_K || wt == Type::Q5_K) {
                const uint16_t d = rand_fp16(rng, true);
                const uint16_t dm = rand_fp16(rng, true);
                std::memcpy(bp + 0, &d, 2);
                std::memcpy(bp + 2, &dm, 2);
            } else if (wt == Type::Q6_K) {
                auto* b = reinterpret_cast<RawBlockQ6K*>(bp);
                for (int s = 0; s < 16; ++s) b->scales[s] = (s & 1) ? static_cast<int8_t>(-128) : static_cast<int8_t>(127);
                b->d = rand_fp16(rng, true);
            }
        } else {
            for (size_t k = 0; k < bs; ++k) bp[k] = static_cast<uint8_t>(rng() & 0xFFu);
            if (wt == Type::Q4_K || wt == Type::Q5_K) {
                const uint16_t d = rand_fp16(rng, mode == 3);
                const uint16_t dm = rand_fp16(rng, mode == 3);
                std::memcpy(bp + 0, &d, 2);
                std::memcpy(bp + 2, &dm, 2);
            } else if (wt == Type::Q6_K) {
                auto* b = reinterpret_cast<RawBlockQ6K*>(bp);
                b->d = rand_fp16(rng, mode == 3);
            }
        }
    }
}

uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    if (ua == ub) return 0;
    // Treat +0.0 and -0.0 as 0 ULP diff (report bitwise separately).
    if (((ua | ub) & 0x7FFFFFFFu) == 0) return 0;
    int32_t ia = (ua & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ua) : static_cast<int32_t>(ua);
    int32_t ib = (ub & 0x80000000u) ? static_cast<int32_t>(0x80000000u - ub) : static_cast<int32_t>(ub);
    return static_cast<uint32_t>(std::abs(static_cast<int64_t>(ia) - static_cast<int64_t>(ib)));
}

bool verify_type(Type wt) {
    const TypeInfo* wi = type_info(wt);
    const DotKernel* k1 = find_avx2_dot(wt);
    const DotX4Kernel* k4 = find_avx2_x4(wt);
    const DotRowsFn kr = avx2_dot_rows(wt);

    if (!k1 || !k4 || !kr) {
        std::fprintf(stderr, "FAIL: missing kernel for %s (k1=%p k4=%p kr=%p)\n",
                     wi->name, (void*)k1, (void*)k4, (void*)kr);
        return false;
    }

    std::mt19937 rng(0xC0FFEE00u ^ static_cast<uint32_t>(wt));
    double max_abs_x4 = 0.0, max_abs_rows = 0.0;
    uint32_t max_ulp_x4 = 0, max_ulp_rows = 0;
    long long bit_diffs_x4 = 0, bit_diffs_rows = 0;
    long long total_x4 = 0, total_rows = 0;

    for (const int n : {256, 2048, 4096, 5120, 8192}) {
        const size_t w_rb = row_bytes(static_cast<int>(wt), n);
        const Type at = (wt == Type::Q8_0) ? Type::Q8_0 : Type::Q8_K;
        const size_t a_rb = row_bytes(static_cast<int>(at), n);
        auto fill_act = [&](uint8_t* dst, int len, int mode) {
            if (at == Type::Q8_0) fill_q80_row(dst, len, rng, mode);
            else fill_q8k_row(dst, len, rng, mode);
        };

        // 1) Test x4 across 5 modes x 8 trials each
        std::vector<uint8_t> w4(4 * w_rb);
        std::vector<uint8_t> a1(a_rb);
        for (int mode = 0; mode < 5; ++mode) {
            for (int trial = 0; trial < 8; ++trial) {
                for (int r = 0; r < 4; ++r) {
                    fill_weight_row(wt, w4.data() + static_cast<size_t>(r) * w_rb, n, rng, mode);
                }
                fill_act(a1.data(), n, mode);

                float ref[4] = {}, got[4] = {};
                for (int r = 0; r < 4; ++r) {
                    k1->fn(n, &ref[r], w4.data() + static_cast<size_t>(r) * w_rb, a1.data());
                }
                k4->fn(n, got, w4.data(), w_rb, a1.data());

                for (int r = 0; r < 4; ++r) {
                    ++total_x4;
                    const double err = std::fabs(static_cast<double>(got[r]) - static_cast<double>(ref[r]));
                    const uint32_t u = ulp_diff(got[r], ref[r]);
                    max_abs_x4 = std::max(max_abs_x4, err);
                    max_ulp_x4 = std::max(max_ulp_x4, u);
                    if (std::memcmp(&got[r], &ref[r], 4) != 0) ++bit_diffs_x4;
                    if (err > 1e-5 && u > 1) {
                        std::fprintf(stderr, "FAIL %s x4 n=%d mode=%d trial=%d r=%d ref=%.9g got=%.9g err=%.3e ulp=%u\n",
                                     wi->name, n, mode, trial, r, ref[r], got[r], err, u);
                        return false;
                    }
                }
            }
        }

        // 2) Test single-bit isolation for qh / qs / scales (n=256)
        if (n == 256 && wt != Type::Q8_0) {
            std::vector<uint8_t> w_iso(4 * w_rb, 0);
            std::vector<uint8_t> a_iso(a_rb);
            fill_act(a_iso.data(), 256, 0);
            for (size_t byte_i = 0; byte_i < w_rb; ++byte_i) {
                std::fill(w_iso.begin(), w_iso.end(), 0);
                for (int r = 0; r < 4; ++r) {
                    uint8_t* bp = w_iso.data() + static_cast<size_t>(r) * w_rb;
                    // Set valid unit scales/d so changing any byte produces a non-zero dot
                    if (wt == Type::Q4_K || wt == Type::Q5_K) {
                        uint16_t one = fp32_to_fp16(1.0f);
                        std::memcpy(bp + 0, &one, 2);
                        std::memcpy(bp + 2, &one, 2);
                        std::memset(bp + 4, 0x15, 12);
                    } else if (wt == Type::Q6_K) {
                        auto* b = reinterpret_cast<RawBlockQ6K*>(bp);
                        b->d = fp32_to_fp16(1.0f);
                        for (int s = 0; s < 16; ++s) b->scales[s] = static_cast<int8_t>(s + 1);
                    }
                    if (byte_i >= (wt == Type::Q6_K ? 0u : 4u) && !(wt == Type::Q6_K && byte_i >= 208u)) {
                        bp[byte_i] ^= static_cast<uint8_t>(1u << ((byte_i + r) & 7u));
                    }
                }
                float ref[4] = {}, got[4] = {};
                for (int r = 0; r < 4; ++r) k1->fn(256, &ref[r], w_iso.data() + static_cast<size_t>(r) * w_rb, a_iso.data());
                k4->fn(256, got, w_iso.data(), w_rb, a_iso.data());
                for (int r = 0; r < 4; ++r) {
                    ++total_x4;
                    const uint32_t u = ulp_diff(got[r], ref[r]);
                    max_ulp_x4 = std::max(max_ulp_x4, u);
                    if (std::memcmp(&got[r], &ref[r], 4) != 0) ++bit_diffs_x4;
                    if (u > 0) {
                        std::fprintf(stderr, "FAIL %s bit-isolation x4 byte=%zu r=%d ref=%.9g got=%.9g\n",
                                     wi->name, byte_i, r, ref[r], got[r]);
                        return false;
                    }
                }
            }
        }

        // 3) Test avx2_dot_rows for M = 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 32 across all 5 modes
        const int max_m = 32;
        std::vector<uint8_t> w1(w_rb);
        std::vector<uint8_t> a_many(static_cast<size_t>(max_m) * a_rb);
        std::vector<const void*> a_ptrs(max_m);
        for (int k = 0; k < max_m; ++k) a_ptrs[k] = a_many.data() + static_cast<size_t>(k) * a_rb;

        for (int mode = 0; mode < 5; ++mode) {
            fill_weight_row(wt, w1.data(), n, rng, mode);
            for (int k = 0; k < max_m; ++k) {
                fill_act(a_many.data() + static_cast<size_t>(k) * a_rb, n, mode);
            }
            for (const int m : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 17, 23, 32}) {
                std::vector<float> ref(m, 0.f), got(m, 0.f);
                for (int k = 0; k < m; ++k) {
                    k1->fn(n, &ref[k], w1.data(), a_ptrs[k]);
                }
                kr(n, m, got.data(), w1.data(), a_ptrs.data());
                for (int k = 0; k < m; ++k) {
                    ++total_rows;
                    const double err = std::fabs(static_cast<double>(got[k]) - static_cast<double>(ref[k]));
                    const uint32_t u = ulp_diff(got[k], ref[k]);
                    max_abs_rows = std::max(max_abs_rows, err);
                    max_ulp_rows = std::max(max_ulp_rows, u);
                    if (std::memcmp(&got[k], &ref[k], 4) != 0) ++bit_diffs_rows;
                    if (err > 1e-5 && u > 1) {
                        std::fprintf(stderr, "FAIL %s rows m=%d n=%d mode=%d k=%d ref=%.9g got=%.9g err=%.3e ulp=%u\n",
                                     wi->name, m, n, mode, k, ref[k], got[k], err, u);
                        return false;
                    }
                }
            }
        }
    }

    std::printf("PARITY PASS %-5s | x4 (%s): %lld dots, max_abs=%.2e, max_ulp=%u, bit_diffs=%lld"
                " | rows: %lld dots, max_abs=%.2e, max_ulp=%u, bit_diffs=%lld\n",
                wi->name, k4->name, total_x4, max_abs_x4, max_ulp_x4, bit_diffs_x4,
                total_rows, max_abs_rows, max_ulp_rows, bit_diffs_rows);
    return (bit_diffs_x4 == 0 && bit_diffs_rows == 0) || (max_abs_x4 < 1e-5 && max_abs_rows < 1e-5);
}

// Persistent work-stealing pool modeled directly on PolyStrata's cpu_experts.cpp Workers:
// completes immediately when all tasks finish (`left == 0`) without stalling for any OS-preempted worker.
class ThreadPool {
public:
    explicit ThreadPool(int nthreads) : nthreads_(nthreads), busy_(static_cast<size_t>(std::max(nthreads - 1, 0))) {
        for (int i = 1; i < nthreads_; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i - 1); });
        }
    }
    ~ThreadPool() {
        quit_.store(true, std::memory_order_release);
        posted_.fetch_add(1, std::memory_order_acq_rel);
        posted_.notify_all();
        for (auto& t : workers_) t.join();
    }

    void run(int ntasks, const std::function<void(int)>& fn) {
        if (nthreads_ <= 1 || ntasks <= 1) {
            for (int i = 0; i < ntasks; ++i) fn(i);
            return;
        }
        Batch b;
        b.fn = &fn;
        b.n = ntasks;
        b.left.store(ntasks, std::memory_order_relaxed);
        cur_.store(&b, std::memory_order_seq_cst);
        posted_.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) > 0) posted_.notify_all();
        drain(b);
        cur_.store(nullptr, std::memory_order_seq_cst);
        while (b.left.load(std::memory_order_acquire) != 0) _mm_pause();
        for (auto& w : busy_) {
            while (w.on.load(std::memory_order_acquire) != 0) _mm_pause();
        }
    }

    int threads() const { return nthreads_; }

private:
    struct Batch {
        const std::function<void(int)>* fn = nullptr;
        int n = 0;
        std::atomic<int> next{0};
        std::atomic<int> left{0};
    };
    struct alignas(64) Busy {
        std::atomic<int> on{0};
    };

    bool drain(Batch& b) {
        int ran = 0;
        while (b.next.load(std::memory_order_relaxed) < b.n) {
            const int i = b.next.fetch_add(1, std::memory_order_relaxed);
            if (i >= b.n) break;
            (*b.fn)(i);
            ++ran;
        }
        if (ran) b.left.fetch_sub(ran, std::memory_order_release);
        return ran > 0;
    }

    void worker_loop(int idx) {
        std::atomic<int>& busy = busy_[static_cast<size_t>(idx)].on;
        uint32_t seen = posted_.load(std::memory_order_acquire) - 1;
        int idle = 0;
        while (!quit_.load(std::memory_order_relaxed)) {
            const uint32_t now = posted_.load(std::memory_order_acquire);
            if (now != seen) {
                bool ran = false;
                if (cur_.load(std::memory_order_acquire)) {
                    busy.store(1, std::memory_order_seq_cst);
                    Batch* b = cur_.load(std::memory_order_seq_cst);
                    if (b) ran = drain(*b);
                    busy.store(0, std::memory_order_release);
                }
                if (ran) {
                    idle = 0;
                    continue;
                }
                seen = now;
            }
            if (++idle < 4000) {
                _mm_pause();
                continue;
            }
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            if (!quit_.load(std::memory_order_seq_cst)) posted_.wait(seen);
            sleepers_.fetch_sub(1, std::memory_order_seq_cst);
            idle = 0;
        }
    }

    int nthreads_;
    std::vector<Busy> busy_;
    std::vector<std::thread> workers_;
    std::atomic<Batch*> cur_{nullptr};
    std::atomic<uint32_t> posted_{0};
    std::atomic<int> sleepers_{0};
    std::atomic<bool> quit_{false};
};

struct ShapeBench {
    Type wt;
    const char* label;
    int k;
    int out_rows;
};

void run_benchmarks(ThreadPool& pool, bool cold_dram) {
    const ShapeBench shapes[] = {
        {Type::Q4_K, "Q4_K [4096->4096]", 4096, 4096},
        {Type::Q5_K, "Q5_K [2048->4096]", 2048, 4096},
        {Type::Q6_K, "Q6_K [2048->4096]", 2048, 4096},
    };

    std::printf("\n========================================================================================================\n");
    std::printf("BENCHMARK (%d threads, %s)\n", pool.threads(),
                cold_dram ? "COLD DRAM streaming (>128 MB rotating pool >> 32 MB L3)" : "L3-HOT single matrix");
    std::printf("========================================================================================================\n");

    std::mt19937 rng(0x1337BEEFu);

    for (const auto& sh : shapes) {
        const DotKernel* k1 = find_avx2_dot(sh.wt);
        const DotX4Kernel* k4 = find_avx2_x4(sh.wt);
        const DotRowsFn kr = avx2_dot_rows(sh.wt);
        assert(k1 && k4 && kr);

        const size_t w_rb = row_bytes(static_cast<int>(sh.wt), sh.k);
        const size_t mat_bytes = static_cast<size_t>(sh.out_rows) * w_rb;
        const size_t a_rb = row_bytes(static_cast<int>(Type::Q8_K), sh.k);

        // Allocate rotating weight pool >= 144 MB when cold_dram=true so every matrix misses L3 (32 MB).
        const int n_mats = cold_dram ? std::max(4, static_cast<int>((144ull * 1024 * 1024 + mat_bytes - 1) / mat_bytes)) : 1;
        std::vector<uint8_t> w_pool(static_cast<size_t>(n_mats) * mat_bytes);
        // Fill first matrix with valid blocks, replicate across pool (fast init + touches all pages).
        for (int r = 0; r < sh.out_rows; ++r) {
            fill_weight_row(sh.wt, w_pool.data() + static_cast<size_t>(r) * w_rb, sh.k, rng, 0);
        }
        for (int p = 1; p < n_mats; ++p) {
            std::memcpy(w_pool.data() + static_cast<size_t>(p) * mat_bytes, w_pool.data(), mat_bytes);
        }

        const int max_m = 128;
        std::vector<uint8_t> a_buf(static_cast<size_t>(max_m) * a_rb);
        std::vector<const void*> a_ptrs(max_m);
        for (int t = 0; t < max_m; ++t) {
            fill_q8k_row(a_buf.data() + static_cast<size_t>(t) * a_rb, sh.k, rng, 0);
            a_ptrs[t] = a_buf.data() + static_cast<size_t>(t) * a_rb;
        }
        std::vector<float> out(static_cast<size_t>(sh.out_rows) * max_m, 0.f);

        constexpr int kTaskRows = 32;
        const int ntasks = sh.out_rows / kTaskRows;
        int mat_cursor = 0;

        auto time_ms = [&](int warmup, int iters, auto&& body) -> double {
            for (int it = 0; it < warmup; ++it) {
                const uint8_t* W = w_pool.data() + static_cast<size_t>(mat_cursor % n_mats) * mat_bytes;
                ++mat_cursor;
                body(W);
            }
            std::vector<double> samples(iters);
            for (int it = 0; it < iters; ++it) {
                const uint8_t* W = w_pool.data() + static_cast<size_t>(mat_cursor % n_mats) * mat_bytes;
                ++mat_cursor;
                const auto t0 = std::chrono::steady_clock::now();
                body(W);
                const auto t1 = std::chrono::steady_clock::now();
                samples[it] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            std::sort(samples.begin(), samples.end());
            return samples[iters / 2];  // median ms
        };

        std::printf("\n--- %s  (matrix = %.2f MB, row_bytes = %zu, pool = %d x %.2f MB = %.1f MB) ---\n",
                    sh.label, mat_bytes / 1e6, w_rb, n_mats, mat_bytes / 1e6, (n_mats * mat_bytes) / 1e6);

        // m = 1: single vs x4
        {
            const int warm = cold_dram ? n_mats : 10;
            const int iters = cold_dram ? std::max(n_mats * 2, 24) : 60;
            const double ms_single = time_ms(warm, iters, [&](const uint8_t* W) {
                pool.run(ntasks, [&](int t) {
                    const int r0 = t * kTaskRows;
                    for (int r = r0; r < r0 + kTaskRows; ++r) {
                        k1->fn(sh.k, &out[r], W + static_cast<size_t>(r) * w_rb, a_ptrs[0]);
                    }
                });
            });
            const double ms_x4 = time_ms(warm, iters, [&](const uint8_t* W) {
                pool.run(ntasks, [&](int t) {
                    const int r0 = t * kTaskRows;
                    for (int r = r0; r < r0 + kTaskRows; r += 4) {
                        k4->fn(sh.k, &out[r], W + static_cast<size_t>(r) * w_rb, w_rb, a_ptrs[0]);
                    }
                });
            });
            const double gbs_single = (mat_bytes / 1e9) / (ms_single / 1e3);
            const double gbs_x4 = (mat_bytes / 1e9) / (ms_x4 / 1e3);
            std::printf("  m=  1 | single(_opt): %6.3f ms (%6.2f GB/s) | x4: %6.3f ms (%6.2f GB/s) | x4 speedup: %.2fx\n",
                        ms_single, gbs_single, ms_x4, gbs_x4, ms_single / ms_x4);
        }

        // m = 4, 8, 32, 128: single-row loop vs x4-per-token vs avx2_dot_rows
        for (const int m : {4, 8, 32, 128}) {
            const int warm = (m >= 32) ? 4 : (cold_dram ? n_mats : 8);
            const int iters = (m == 128) ? 8 : (m == 32 ? 15 : 24);

            // Baseline 1: single-row loop (dot_opt called m times per row)
            const double ms_single = time_ms(warm, iters, [&](const uint8_t* W) {
                pool.run(ntasks, [&](int t) {
                    const int r0 = t * kTaskRows;
                    for (int r = r0; r < r0 + kTaskRows; ++r) {
                        const uint8_t* row = W + static_cast<size_t>(r) * w_rb;
                        float* dst = out.data() + static_cast<size_t>(r) * m;
                        for (int i = 0; i < m; ++i) {
                            k1->fn(sh.k, dst + i, row, a_ptrs[i]);
                        }
                    }
                });
            });

            // Baseline 2: x4 called per token in batches of 4 rows (what cpu_experts did before dot_rows existed)
            const double ms_x4loop = time_ms(warm, iters, [&](const uint8_t* W) {
                pool.run(ntasks, [&](int t) {
                    const int r0 = t * kTaskRows;
                    for (int r = r0; r < r0 + kTaskRows; r += 4) {
                        const uint8_t* base = W + static_cast<size_t>(r) * w_rb;
                        for (int i = 0; i < m; ++i) {
                            float tmp[4];
                            k4->fn(sh.k, tmp, base, w_rb, a_ptrs[i]);
                            for (int q = 0; q < 4; ++q) out[static_cast<size_t>(r + q) * m + i] = tmp[q];
                        }
                    }
                });
            });

            // New: avx2_dot_rows (chunks of 8 tokens like cpu_experts's kUses=8, calling rows_by_four)
            const double ms_rows = time_ms(warm, iters, [&](const uint8_t* W) {
                pool.run(ntasks, [&](int t) {
                    const int r0 = t * kTaskRows;
                    for (int r = r0; r < r0 + kTaskRows; ++r) {
                        const uint8_t* row = W + static_cast<size_t>(r) * w_rb;
                        float* dst = out.data() + static_cast<size_t>(r) * m;
                        kr(sh.k, m, dst, row, a_ptrs.data());
                    }
                });
            });

            const double gbs_rows   = (mat_bytes / 1e9) / (ms_rows / 1e3);
            const double eff_gbs_single = (static_cast<double>(m) * mat_bytes / 1e9) / (ms_single / 1e3);
            const double eff_gbs_rows   = (static_cast<double>(m) * mat_bytes / 1e9) / (ms_rows / 1e3);
            std::printf("  m=%3d | single: %7.3f ms (%6.1f eff GB/s) | x4-loop: %7.3f ms | dot_rows: %7.3f ms (%6.2f W-GB/s, %6.1f eff GB/s) | vs single: %.2fx | vs x4: %.2fx\n",
                        m, ms_single, eff_gbs_single, ms_x4loop, ms_rows, gbs_rows, eff_gbs_rows,
                        ms_single / ms_rows, ms_x4loop / ms_rows);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int nthreads = 16;
    if (argc > 1) nthreads = std::max(1, std::atoi(argv[1]));

    std::printf("=== PolyStrata AVX2 K-quant Parity Verification ===\n");
    bool ok = true;
    ok &= verify_type(Type::Q4_K);
    ok &= verify_type(Type::Q5_K);
    ok &= verify_type(Type::Q6_K);
    ok &= verify_type(Type::Q8_0);
    if (!ok) {
        std::fprintf(stderr, "PARITY VERIFICATION FAILED!\n");
        return 1;
    }

    ThreadPool pool(nthreads);
    run_benchmarks(pool, /*cold_dram=*/true);
    run_benchmarks(pool, /*cold_dram=*/false);
    return 0;
}
