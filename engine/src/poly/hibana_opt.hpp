// src/poly/hibana_opt.hpp - Hibana GPU engine optimizations & H100 high-occupancy GLM micro-kernels.
//
// Standalone, CUDA-Graph-capturable module in namespace `strata::poly::hibana`.
// All pointers passed to kernel entry points are device pointers unless noted otherwise.
// No kernel launch allocates memory or synchronizes the host (except ShortlistHead2Bit::pack_from_q8_0 at load time).
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::hibana {

// Exact RED-SNOW-5.3-FLASH / GLM 5.3 Flash constants.
inline constexpr int kHc = 4;
inline constexpr int kHcMix = kHc * (2 + kHc);          // 24
inline constexpr int kHcWeights = kHc + kHc * kHc;      // 20 (post[4] + comb[4*4])
inline constexpr int kHcSplitK = 16;                    // split-K partitions for small-row hc_mix_h100
inline constexpr int kMaxRouteExperts = 512;
inline constexpr int kMaxRouteUsed = 16;
inline constexpr int kMaxRouteRows = 16;
inline constexpr int kShortlistK = 16;
inline constexpr float kMinWeightSum = 6.103515625e-5f; // ggml MoE weight-sum floor (2^-14)

// Binary-compatible layout with `iq_kernels.cu`'s `IdsGroups` (fits `kernels::kMmvqIdsGroupBytes == 1024`).
struct IdsGroups {
    int32_t count;
    int32_t expert[64];
    uint8_t n[64];
    uint8_t slot[64][8];
};
static_assert(sizeof(IdsGroups) <= 1024, "IdsGroups must fit kMmvqIdsGroupBytes (1024)");

/// Enable/query Hopper Programmatic Dependent Launch (PDL) for compatible kernels on sm_90+.
/// Off by default until explicitly enabled (or when STRATA_HIBANA_PDL=1 is set in the environment).
void set_pdl_enabled(bool enable);
bool pdl_enabled();

// ============================================================================
// 1. Native BF16 Tensor-Core GEMM & Fast H100 BF16 GEMV
// ============================================================================

/// Vectorized FP32 -> BF16 conversion (float4/float8 -> uint2/uint4 round-to-nearest-even).
void f32_to_bf16_vec4(const float* x, uint16_t* out, size_t n, void* stream);

/// Native BF16 Tensor-Core GEMM for prefill (and batched projections):
///   y[t, o] = sum_i bf16(w[o, i]) * bf16(x[(t * groups + o / rows_per_x) * n_in + i])
/// where groups = n_out / rows_per_x (rows_per_x == 0 or n_out => groups = 1).
/// `x_bf16` is caller-owned scratch of at least `size_t(rows) * groups * n_in` uint16_t elements.
/// If `x_already_bf16` is true, `x_bf16` already holds the converted activations (skips f32_to_bf16).
/// If `stream` is null, uses the stream bound to `blas` (cublasHandle_t).
void gemm_bf16_tc(void* blas, const uint16_t* w, const float* x, uint16_t* x_bf16, float* y,
                  int n_in, int n_out, int rows_per_x, int rows, void* stream = nullptr,
                  bool x_already_bf16 = false);

/// Vectorized Q8_0 -> BF16 weight dequantization (4 threads/block, 16B coalesced BF16 stores).
void q8_0_to_bf16_h100(const void* w_q8_0, uint16_t* dst_bf16, int64_t n_elems, void* stream);

/// High-throughput H100 dense Q8_0 prefill GEMM: dequants Q8_0 weights to BF16 (`w_bf16` scratch)
/// and executes cuBLAS BF16 WGMMA Tensor-Core GEMM (~900 TFLOPS, 3.1x faster than per-block INT8 MMA).
/// `x_bf16` must hold `rows * n_in` uint16_t; `w_bf16` must hold `n_out * n_in` uint16_t.
void gemm_q8_0_bf16_tc(void* blas, const void* w_q8_0, const float* x, uint16_t* x_bf16, uint16_t* w_bf16,
                       float* y, int n_in, int n_out, int rows, void* stream, bool x_already_bf16 = false);

/// Fast H100 BF16 GEMV for small row counts (optimized for rows = 1..8, loops in chunks of 8 beyond that):
/// loads BF16 weights with streaming `uint4` (8 BF16s/load, `__ldcs`), keeps FP32 activations in L1,
/// supports grouped MLA shapes (`rows_per_x < n_out`), and supports Hopper PDL prefetch/wait/trigger.
void gemv_bf16_h100(const uint16_t* w, const float* x, float* y, int n_in, int n_out,
                    int rows_per_x, int rows, void* stream);

// ============================================================================
// 2. Fused H100 Hyper-Connections + RMSNorm + Q8_1 Quantization
// ============================================================================

/// Scratch floats required by `hc_mix_h100` / `hc_pre_norm_q8_h100` for deterministic split-K partial sums.
inline constexpr size_t hc_mix_scratch_floats(int rows) {
    return size_t(rows) * size_t(kHcMix + 1) * size_t(kHcSplitK);
}

/// High-occupancy Hyper-Connections mix (`mix[t, 0..23] = fn @ r[t]`, `mix[t, 24] = r[t] . r[t]`):
/// - For small `rows` (< 4, or when `blas == nullptr`): 128-block split-K kernel (8 row-groups x 16 K-splits)
///   reading `r` once per 3 mix rows and fusing `norm_sq` with zero atomics and zero memset.
///   When `mix_part != nullptr`, writes split partials into `mix_part` (reduced inside `hc_read_norm_q8_h100`);
///   when `mix_part == nullptr`, reduces immediately into `mix`.
/// - For `rows >= 4` with `blas != nullptr`: cuBLAS Tensor-Core GEMM (`CUBLAS_COMPUTE_32F_FAST_TF32` if `use_tf32`,
///   else exact `CUBLAS_COMPUTE_32F`) + vectorized row-norm kernel.
/// Returns true if split partials were left in `mix_part` (for `hc_read_norm_q8_h100` to fuse-reduce), false if `mix`
/// already holds the final reduced values.
bool hc_mix_h100(void* blas, const float* r, const float* fn, float* mix, float* mix_part,
                 int n_embd, int rows, void* stream, bool use_tf32 = false);

/// Fused Hyper-Connections read (16-lane parallel 4x4 Sinkhorn-Knopp in warp 0) + stream mix (`cur`)
/// + RMSNorm (`xn`) + Q8_1 quantization (`xq`), all in registers in 1 launch (with `pdl_trigger()`).
/// If `reduce_part` is true, warp 0 reduces `kHcSplitK` split partials from `mix_part` directly into `mix` first.
/// `cur` and `xn` may be nullptr if only `hcw` + `xq` are needed; `norm_w` may be nullptr (unit weights).
void hc_read_norm_q8_h100(const float* r, float* mix, const float* mix_part, bool reduce_part,
                          const float* scale, const float* base, const float* norm_w,
                          float* hcw, float* cur, float* xn, void* xq,
                          int n_embd, int rows, float norm_eps, float hc_eps, int sinkhorn_iters,
                          void* stream);

/// Full 2-launch replacement for `hc_pre` + `rms_norm` + `native_quantize_q8_1`:
/// Launch 1: `hc_mix_h100` (128-block split-K or cuBLAS GEMM + norm_sq)
/// Launch 2: `hc_read_norm_q8_h100` (parallel Sinkhorn + stream mix + RMSNorm + Q8_1 quant in registers).
void hc_pre_norm_q8_h100(void* blas, const float* r, const float* fn, const float* scale, const float* base,
                         const float* norm_w, float* mix, float* mix_part, float* hcw, float* cur,
                         float* xn, void* xq, int n_embd, int rows, float norm_eps, float hc_eps,
                         int sinkhorn_iters, void* stream, bool use_tf32 = false);

// ============================================================================
// 3. Residency-Aware Budgeted Expert Sharing Router (Hibana #26)
// ============================================================================

/// 1-block CUDA-Graph-capturable GLM router (`n_expert <= 512`, `n_used <= 16`, `rows <= 16`).
/// Exact GLM routing math: `prob = sigmoid(logit)`, select top-`n_used` by `prob + bias` (lower id wins ties),
/// normalize by `max(sum, kMinWeightSum)` when `norm` is true, scale by `w_scale` when non-zero.
/// - When `cold_cap <= 0` or `rows <= 1` or `slots == nullptr`: EXACT bit-identical routing to `route_rows`.
/// - When `cold_cap > 0` and `rows > 1` and `slots != nullptr`:
///     * Resident experts (`slots[e] != nullptr`) are FREE and always in the candidate bitmask.
///     * Every token's top-`guarantee` experts (clamped to `[0, n_used]`) are guaranteed in the bitmask.
///     * Remaining cold experts from tokens' top-`n_used` are ranked by summed batch routing probability
///       (deterministic, no atomics) and greedily added up to `cold_cap` total distinct cold experts.
///     * Every token picks its top-`n_used` experts from the combined bitmask (free-riding on all resident +
///       selected cold experts) and renormalizes their weights.
/// Optional `out_cold_count` (device int32_t*) receives the distinct cold expert count selected for the batch.
void route_budget_h100(const float* logits, const float* bias, const void* const* slots,
                       int n_expert, int n_used, int rows, bool norm, float w_scale,
                       int cold_cap, int guarantee, int32_t* ids, float* w, void* stream,
                       int32_t* out_cold_count = nullptr);

/// High-throughput H100 prefill router (1 warp/token, rows up to 4096+, n_expert <= 512, n_used <= 16) with
/// residency+staged active-expert mask (`allowed_mask[e] != 0` => active; nullptr => all active).
/// Every token still selects a full top-`n_used` set from active experts with exact GLM sigmoid + bias + renormalized weights.
void route_prefill_masked_h100(const float* logits, const float* bias, const uint8_t* allowed_mask,
                               int n_expert, int n_used, int rows, bool norm, float w_scale,
                               int32_t* ids, float* w, void* stream, int n_pick = 0);

// ============================================================================
// 4. Split-Plan `far_plan_split` & Multi-Stream Overlap `far_pull_h100`
// ============================================================================

/// 1-block parallel plan kernel for `rr = n * n_used <= 64`:
/// - Populates `tab[0..n_expert-1]` (`slots[e]` for HBM3 hits; deduplicated `stage + f * stride` for cold misses).
/// - Populates `fetch[0..*fetch_count-1]` = `{far[e], stage + f * stride}` (each distinct cold expert fetched ONCE).
/// - Directly builds two disjoint `IdsGroups` structs (`hit_grp` for resident hits, `miss_grp` for cold misses),
///   preserving original slot indices `0..rr-1` so `native_mmvq_ids(..., group_ready=true)` writes into exact rows.
/// - Optionally outputs compact original-slot lists `hit_slots`/`hit_count` and `miss_slots`/`miss_count`.
/// Any of `hit_grp`, `miss_grp`, `hit_slots`, `hit_count`, `miss_slots`, `miss_count` may be nullptr.
void far_plan_split(const void* const* slots, const void* const* far,
                    const int32_t* ids, int rr, int n_expert,
                    uint8_t* stage, size_t stride,
                    void** tab, FarFetch* fetch, int32_t* fetch_count,
                    IdsGroups* hit_grp, IdsGroups* miss_grp,
                    int32_t* hit_slots, int32_t* hit_count,
                    int32_t* miss_slots, int32_t* miss_count,
                    void* stream);

/// Dual-Bus Hybrid cold-expert planner for `rr = n * n_used <= 64`:
/// Splits cold misses between GPU PCIe pull (`up_` stream -> `stage`) and CPU DRAM (`bell_ring`):
/// - Resident hits (`slots[e] != nullptr`) go into `hit_grp` and keep `tab[e] = slots[e]`.
/// - When distinct mirrored cold misses `U >= min_dma_unique`, the top `k_dma = clamp(round(U * dma_pct / 100), 1, max_dma_cap)`
///   cold misses with the HIGHEST token multiplicity (ties broken by lowest expert ID) go to GPU PCIe pull (`fetch`, `miss_grp`,
///   and `tab[e] = stage + f * stride`).
/// - Remaining cold misses stay `tab[e] = nullptr`, so passing `tab` to `bell_ring` dispatches ONLY those to 16-thread AVX2 CPU
///   while `moe_sum_hits(..., tab, ...)` sums hits + DMA misses before `bell_add` adds CPU outputs.
void far_plan_hybrid(const void* const* slots, const void* const* far,
                     const int32_t* ids, int rr, int n_expert,
                     uint8_t* stage, size_t stride,
                     int max_dma_cap, int dma_pct, int min_dma_unique,
                     void** tab, FarFetch* fetch, int32_t* fetch_count,
                     IdsGroups* hit_grp, IdsGroups* miss_grp,
                     void* stream);

/// Pre-warm cuBLASLt lazy kernel libraries (TF32, FP32, FP16, BF16, StridedBatched FP16/BF16) once during model load
/// so the first prompt does not pay ~400 ms of one-time cuBLAS initialization latency.
void warmup_cublas_h100(void* blas, void* stream);

/// Fast H100 HBM3 1-stream -> n_streams Hyper-Connections broadcast (`src[row, embd]` -> `dst[row, h, embd]`):
/// avoids 4x redundant CPU writes and 4x redundant PCIe H2D traffic during long-context prefill embed upload.
void broadcast_streams_h100(const float* src, float* dst, int n_embd, int rows, int n_streams, void* stream);

/// Fused KDA gate projections for GLM-5.3-Flash decode/verify (rows <= 8, BF16 weights):
///   - `kda_gates_a_bf16_h100`: fuses f_a [r_f, n_embd], g_a [r_g, n_embd], and beta [n_head, n_embd]
///     into 1 launch reading xn [rows, n_embd] once.
///   - `kda_gates_b_bf16_h100`: fuses f_b * fa + dt_b -> g1 and g_b * ga -> g2 into 1 launch (eliminates add_bias).
void kda_gates_a_bf16_h100(const void* w_fa, const void* w_ga, const void* w_beta,
                           const float* xn, float* fa, float* ga, float* beta,
                           int n_embd, int r_f, int r_g, int n_head, int rows, void* stream);
void kda_gates_b_bf16_h100(const void* w_fb, const float* dt_b, const float* fa,
                           const void* w_gb, const float* ga,
                           float* g1, float* g2,
                           int r_f, int r_g, int d_inner, int rows, void* stream);

/// High-throughput H100 PCIe Gen5 x16 copy kernel for `fetch[0..*count-1]` (`bytes` each, multiple of 16):
/// 4x unrolled `uint4` loads/stores in flight per thread to saturate PCIe Gen5 read latency.
/// `blocks_per_fetch == 0` uses the H100-tuned default (32 blocks/fetch).
void far_pull_h100(const FarFetch* fetch, const int32_t* count, int most, size_t bytes,
                   void* stream, int blocks_per_fetch = 0);

/// CUDA-Graph-capturable multi-stream overlap helpers:
///   1. `far_overlap_launch`: records `plan_ready_event` on `compute_stream`, waits on `pull_stream`,
///      launches `far_pull_h100` on `pull_stream`, and records `pull_done_event` on `pull_stream`.
///      `compute_stream` immediately proceeds to run `moe_shared` + cached `hit_grp` experts concurrently!
///   2. `far_overlap_join`: makes `compute_stream` wait on `pull_done_event` before launching staged `miss_grp` experts.
void far_overlap_launch(void* compute_stream, void* pull_stream, void* plan_ready_event,
                        const FarFetch* fetch, const int32_t* count, int most, size_t bytes,
                        void* pull_done_event, int blocks_per_fetch = 0);
void far_overlap_join(void* compute_stream, void* pull_done_event);

// ============================================================================
// 5. 132-SM Split-V `likeliest_h100` + `relaxed_rank_h100` + `embed_q8_0_hc_h100`
// ============================================================================

/// Scratch bytes needed by `likeliest_h100` (<= 132 partitions total for 1..8 rows; 16 bytes/partition).
size_t likeliest_scratch_bytes(int max_rows);

/// 2-stage 132-SM Split-V parallel argmax + softmax top-1 probability over `n_vocab` logits for `rows` rows.
/// Matches `likeliest_rows` argmax bit-for-bit (lowest id wins ties) and softmax prob to < 1e-6.
void likeliest_h100(const float* logits, int n_vocab, int rows, Likeliest* out,
                    void* scratch, void* stream);

/// Scratch bytes needed by `relaxed_rank_h100`.
size_t relaxed_rank_scratch_bytes(int max_rows);

/// Hibana's 1-pass Split-V relaxed acceptance check:
/// For each row `r in [0, rows)` and drafted token `y = draft_tokens[r]`:
/// - `out_above[r]` = exact count of `v in [0, n_vocab)` with `logits[r, v] > logits[r, y]` (or `1 << 30` if `y < 0`)
/// - `out_gap[r]`   = `max_v logits[r, v] - logits[r, y]` (or `+INFINITY` if `y < 0`)
/// - `out_accept[r]` (if non-null) = 1 iff `y >= 0 && y < n_vocab && out_above[r] < top_k && out_gap[r] <= margin`.
void relaxed_rank_h100(const float* logits, const int32_t* draft_tokens, int n_vocab, int rows,
                       int top_k, float margin, int32_t* out_above, float* out_gap,
                       uint8_t* out_accept, void* scratch, void* stream);

/// GPU Q8_0 token embedding dequantizer directly into `n_streams` residual streams (`n_streams == 4` for HC `r_`,
/// `n_streams == 1` for draft `cur_`):
///   out[(t * n_streams + h) * n_embd + i] = dequant_q8_0(token_embd[tokens[t], i]) * embed_scale
/// Eliminates CPU `embed_rows` + H2D copy and is 100% CUDA-Graph capturable.
void embed_q8_0_hc_h100(const void* token_embd_q8_0, const int32_t* tokens, float* out,
                        int n_embd, int n_vocab, int rows, int n_streams,
                        float embed_scale, void* stream);

// ============================================================================
// 6. Hibana 2-bit Shortlist Draft Head (`ShortlistHead2Bit`, Hibana #20)
// ============================================================================

/// Standalone GPU packer: converts a resident `Q8_0` `lm_head` (`[n_vocab, n_embd]`, `n_embd % 32 == 0`)
/// into compact 2-bit `lloyd2` codes (`{-1.51, -0.453, 0.453, 1.51}`, `codes` `[n_vocab, n_embd / 16]` uint32_t)
/// and per-32 FP16 group scales (`scales` `[n_vocab, n_embd / 32]` uint16_t).
/// When `fit_scales` is true, performs MSE-optimal per-group scale search over `0.55..1.00` (Hibana `FIT_SCALES`).
void shortlist_pack_q8_0_to_2bit(const void* lm_head_q8_0, uint32_t* codes_out, uint16_t* scales_out,
                                 int n_vocab, int n_embd, bool fit_scales, void* stream);

/// Fast H100 2-bit GEMV over the full vocabulary (`[rows, n_vocab]` approximate logits).
/// Accepts either pre-quantized `x_q8_1` (non-null) or quantizes `x` into `q8_1_scratch` automatically.
void shortlist_gemv_2bit(const uint32_t* codes, const uint16_t* scales,
                         const float* x, const void* x_q8_1, void* q8_1_scratch,
                         float* logits_approx, int n_vocab, int n_embd, int rows, void* stream);

/// Exact `Q8_0` rescore of `kShortlistK` (16) candidates per row, sorting descending and computing top-16 softmax.
void shortlist_rescore_q8_0(const void* lm_head_q8_0, const float* x, const int32_t* cand_ids_in,
                            int n_vocab, int n_embd, int rows,
                            Likeliest* top1_out, int32_t* cand_ids_out,
                            float* cand_logits_out, float* cand_probs_out, void* stream);

/// High-level Hibana 2-bit Shortlist Draft Head (Hibana #20):
/// Packs `[V, K]` `Q8_0` `lm_head` at load time (~189 MiB vs ~643 MiB `Q8_0` for 154880 x 4096),
/// then executes a 2-launch CUDA-Graph-capturable pipeline:
///   Stage 1: Fused 2-bit GEMV + in-register per-warp top-16 candidate extraction (no `[rows, V]` logit write!).
///   Stage 2: Global top-16 merge + exact 16-row `Q8_0` rescore + descending sort + top-16 softmax distribution.
class ShortlistHead2Bit {
public:
    ShortlistHead2Bit() = default;
    ~ShortlistHead2Bit();

    ShortlistHead2Bit(const ShortlistHead2Bit&) = delete;
    ShortlistHead2Bit& operator=(const ShortlistHead2Bit&) = delete;
    ShortlistHead2Bit(ShortlistHead2Bit&& other) noexcept;
    ShortlistHead2Bit& operator=(ShortlistHead2Bit&& other) noexcept;

    /// Pack a resident GPU `Q8_0` `lm_head` (`[n_vocab, n_embd]`) into compact 2-bit `lloyd2` buffers
    /// and pre-allocate static scratch for up to `max_rows` (default 8) so `run()` never allocates.
    void pack_from_q8_0(const void* lm_head_q8_0, int n_vocab, int n_embd,
                        int max_rows = 8, void* stream = nullptr, bool fit_scales = true);

    void release();

    bool ready() const noexcept { return d_codes_ != nullptr; }
    int n_vocab() const noexcept { return n_vocab_; }
    int n_embd() const noexcept { return n_embd_; }
    int max_rows() const noexcept { return max_rows_; }
    size_t weight_bytes() const noexcept;
    size_t scratch_bytes() const noexcept;
    const uint32_t* codes() const noexcept { return d_codes_; }
    const uint16_t* scales() const noexcept { return d_scales_; }

    /// Full-vocab 2-bit GEMV into `logits_approx` (`[rows, n_vocab]`).
    void gemv_2bit(const float* x, const void* x_q8_1, float* logits_approx,
                   int rows, void* stream) const;

    /// Fused 2-bit shortlist -> top-16 extraction -> exact `Q8_0` 16-row rescore -> final exact top-1 +
    /// sorted top-16 exact logits and softmax probabilities (for greedy and Sampled MTP).
    /// `x_q8_1` may be nullptr (quantized internally into pre-allocated scratch from FP32 `x`).
    /// Any of `top1_out`, `cand_ids_out`, `cand_logits_out`, `cand_probs_out` may be nullptr.
    void run(const float* x, const void* x_q8_1, int rows,
             Likeliest* top1_out, int32_t* cand_ids_out,
             float* cand_logits_out, float* cand_probs_out, void* stream) const;

private:
    const void* d_q8_0_ref_ = nullptr;
    uint32_t* d_codes_ = nullptr;
    uint16_t* d_scales_ = nullptr;
    void* d_x_q8_1_ = nullptr;
    void* d_part_buf_ = nullptr;
    int n_vocab_ = 0;
    int n_embd_ = 0;
    int max_rows_ = 0;
    int num_blocks_ = 0;
};

}  // namespace strata::poly::hibana
