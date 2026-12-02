// src/poly/dsa_h100.hpp - H100-optimized, CUDA-Graph-compatible Dynamic Sparse MLA Attention
// and Compressed-Pool Indexer kernels for GLM 5.3 Flash (and general MLA + DSA models).
//
// All *_at functions read the starting sequence position from a device pointer `const long long* at`,
// enabling full CUDA Graph capture and replay across arbitrary context positions (including transitions
// across the dense -> sparse boundary).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// One-time device attribute initialization (dynamic shared memory limits for H100 kernels).
/// Also invoked lazily on first kernel launch; calling ahead of CUDA Graph capture avoids
/// first-use driver attribute calls inside a capture region.
void dsa_h100_init();

/// Graphable indexer ring-buffer store: writes `rows` tokens' keys and gates from device position `*at`
/// into `ring[(pos + tok) % ring_rows]` (key[0..dim) | gate[0..dim)).
void idx_store_at(const float* key, const float* gate, float* ring, int ring_rows, int dim,
                  const long long* at, int rows, void* stream);

/// Graphable indexer compressed-pool builder (FP32 pool): for each token in `[0, rows)` whose global
/// position `last = *at + tok` completes a pool (`(last + 1) % kpool == 0`), computes the softmax-weighted
/// pool key with APE bias into `pool[last / kpool]`.
void idx_pool_at(const float* ring, int ring_rows, float* pool, const float* ape, int dim, int kpool,
                 const long long* at, int rows, void* stream);

/// Graphable native-FP16 indexer compressed-pool builder (saves 50% pool VRAM & 50% decode bandwidth).
void idx_pool_at_f16(const float* ring, int ring_rows, uint16_t* pool16, const float* ape, int dim, int kpool,
                     const long long* at, int rows, void* stream);

/// Prefill native-FP16 indexer compressed-pool builder (host `pos`, zero H2D pos copy).
void idx_pool_f16(const float* ring, int ring_rows, uint16_t* pool16, const float* ape, int dim, int kpool,
                  int64_t pos, int rows, void* stream);

/// Graphable H100 Tensor-Core indexer scoring for decode/verify (`rows <= 16`, works for any `rows > 0`).
/// Computes `score[tok * score_stride + p] = sum_h relu(q[tok, h] . pool[p]) * w[tok, h] / sqrt(dim * n_head)`
/// for pools `p < (*at + tok + 1) / kpool`.
/// Skips dense tokens where `(*at + tok + 1) <= top_rows + kpool - 1` (pass `top_rows = 0` to score all).
/// `max_pools = 0` launches a persistent H100-tuned grid valid for any context length.
/// `mode`: 0 = auto (FP16 TC), 1 = FP16 TC (`m16n8k16`), 2 = TF32 TC (`m16n8k8`).
void idx_score_at(const float* q, const float* w, const float* pool, float* score, int score_stride,
                  int dim, int n_head, int kpool, int top_rows, const long long* at, int rows,
                  void* stream, int max_pools = 0, int mode = 0);

/// Graphable H100 Tensor-Core indexer scoring for decode/verify directly from native FP16 `pool16`.
/// Halves HBM3 pool traffic (33.5 MB vs 67.1 MB at 1M context) and eliminates FP32->FP16 conversion.
void idx_score_at_f16(const float* q, const float* w, const uint16_t* pool16, float* score, int score_stride,
                      int dim, int n_head, int kpool, int top_rows, const long long* at, int rows,
                      void* stream, int max_pools = 0, int mode = 0);

/// H100 Tensor-Core indexer scoring for prefill (`rows >= 32`).
/// Computes the same indexer score formula for `rows` tokens starting at `pos`.
/// `work` / `work_floats`: optional scratch buffer (e.g. `akeys_` / `akeys_n_`).
/// `mode`: 0 = auto (fastest H100 path),
///         1 = fused 64x128 FP16 TC (zero dot-product HBM materialization),
///         2 = fused 64x128 BF16 TC,
///         3 = cuBLAS FP16 TC + vectorized weigh,
///         4 = cuBLAS BF16 TC + vectorized weigh,
///         5 = cuBLAS TF32 TC + vectorized weigh,
///         6 = fused 128x128 FP8 E4M3 TC (1979 TFLOPS Hopper Tensor Core with dynamic per-pool & per-head scaling).
void idx_score_batch_h100(void* blas, const float* q, const float* w, const float* pool, float* score,
                          int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows,
                          float* work, size_t work_floats, void* stream, int mode = 0);

/// Quantize FP16 pool `[n_pool, dim]` -> FP8 E4M3 `[n_pool, dim]` + per-pool float scale `[n_pool]`
/// ONCE ahead of a chunked prefill `dsa_select` loop. Returns bytes consumed in `work`.
size_t idx_pool_f16_to_fp8(const uint16_t* pool16, int n_pool, int dim, void* work, size_t work_bytes, void* stream);

/// H100 Tensor-Core prefill indexer scoring directly from native FP16 `pool16` (zero pool F32->F16 copy).
/// When `pool_fp8_ready` is true and mode selects FP8 (mode 6), reuses the pre-quantized FP8 pool + scales
/// placed at the start of `work` by `idx_pool_f16_to_fp8()`.
void idx_score_batch_h100_f16(void* blas, const float* q, const float* w, const uint16_t* pool16, float* score,
                              int score_stride, int dim, int n_head, int kpool, int64_t pos, int rows,
                              float* work, size_t work_floats, void* stream, int mode = 0,
                              bool pool_fp8_ready = false, int pool_fp8_n = 0);

/// Graphable 2-pass 11-bit radix top-k + warp-register parallel bitonic sort indexer selection.
/// Reads `pos = *at` on device. Early-exits dense tokens where `(*at + tok + 1) / kpool <= n_top`.
/// Selects the `n_top` highest-scoring pools (exact deterministic tie-breaking: lower pool index first),
/// expands each pool to its `kpool` row indices, and appends partial-pool tail rows.
/// When `scratch` is provided (>= `rows * 32 * n_top * 8` bytes) and `rows <= 8`, uses 2-stage
/// Multi-CTA Split-Pool top-k across Hopper's 132 SMs (6-8x faster at 1M context, bit-identical!).
/// Supports `n_top` up to 2048.
void idx_select_at(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top,
                   int kpool, const long long* at, int rows, void* stream,
                   void* scratch = nullptr, size_t scratch_bytes = 0);

/// Prefill direct-position indexer selection (host `pos`, zero stack H2D copy, warp-aggregated radix).
void idx_select_pos(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top,
                    int kpool, int64_t pos, int rows, void* stream);

/// Returns the H100 wave-aligned Split-K count chosen for decode/verify FlashMLA when `splits == 0`.
int dsa_attend_decode_splits(int rows, int n_head, int kv_rank);

/// Minimum scratch size in floats required by `dsa_attend_decode_at` for Split-K partial outputs & LSEs.
size_t dsa_attend_decode_scratch_floats(int rows, int n_head, int kv_rank, int splits = 0);

/// Graphable Fused Online-Softmax Tensor-Core FlashMLA sparse attention for decode/verify (`rows <= 16`).
/// Reads `pos = *at` on device. Handles both dense tokens (`(*at + tok + 1) <= top_rows + kpool - 1`)
/// and sparse tokens (`sel + tok * sel_stride`) seamlessly within the same captured CUDA Graph.
/// Zero FP32 key materialization, zero HBM attention-score matrix, zero cuBLAS calls.
/// `cache` is FP16 `[max_context, rank]`; `q` and `out` are FP32 `[rows, n_head, rank]`.
void dsa_attend_decode_at(const float* q, const uint16_t* cache, const int32_t* sel, int sel_stride,
                          int top_rows, int kpool, const long long* at, int rows,
                          float* scratch, size_t scratch_floats, float* out,
                          int rank, int n_head, float scale, void* stream, int splits = 0);

/// H100 Tensor-Core MLA sparse attention for prefill (`rows >= 32`).
/// Matches baseline `dsa_attend` indexing: the first `dense_rows` tokens attend densely to `0..pos+tok`,
/// while sparse token `tok >= dense_rows` reads `sel + (tok - dense_rows) * sel_stride`.
/// `mode`: 0 = auto (fastest H100 path),
///         1 = fused FlashMLA FP16 TC (zero keys/score HBM materialization),
///         2 = FP16-TC batched cuBLAS (`dsa_keys_f16` + 2x `cublasGemmStridedBatchedEx` + `dsa_softmax_f16`).
void dsa_attend_prefill_h100(void* blas, const float* q, const uint16_t* cache, const int32_t* sel,
                             int sel_stride, int top_rows, int kpool, int64_t pos, int rows,
                             int dense_rows, float* keys_scratch, size_t keys_scratch_floats,
                             float* score_scratch, size_t score_scratch_floats, float* out,
                             int rank, int n_head, float scale, void* stream, int mode = 0);

/// Block size for high-precision Q8_B8 MLA latent KV quantization (`rank / 8` FP16 scales per row;
/// split-planar `[int8_t[rank] | uint16_t[rank/8]]`, 640 B/row = 62.5% of FP16 for rank=512, 48.03 dB SNR).
constexpr int kDsaQ8Block = 8;

/// Graphable Q8_B8 MLA latent store: quantizes `rows` tokens of FP32 `src[rows, rank]` from device
/// position `*at` into split-planar `dst_q8[*at + tok, rank]` and FP16 `dst_scale[*at + tok, rank / 8]`.
void store_q8_lat_at(const float* src, int8_t* dst_q8, uint16_t* dst_scale, int rank,
                     const long long* at, int rows, void* stream);

/// Prefill Q8_B8 MLA latent store (host `pos`, zero H2D pos copy).
void store_q8_lat(const float* src, int8_t* dst_q8, uint16_t* dst_scale, int rank,
                  int64_t pos, int rows, void* stream);

/// Graphable Fused Online-Softmax Tensor-Core FlashMLA sparse attention for decode/verify (`rows <= 16`)
/// reading a Q8_B8 split-planar latent cache `(cache_q8, cache_scale)` and dequantizing directly into FP16
/// SMEM tiles (zero FP32 key materialization, 37.5% less HBM3 KV read bandwidth, CUDA-Graph & PDL safe).
void dsa_attend_decode_at_q8(const float* q, const int8_t* cache_q8, const uint16_t* cache_scale,
                             const int32_t* sel, int sel_stride, int top_rows, int kpool,
                             const long long* at, int rows, float* scratch, size_t scratch_floats,
                             float* out, int rank, int n_head, float scale, void* stream, int splits = 0);

/// H100 Tensor-Core MLA sparse attention for prefill (`rows >= 32`) reading a Q8_B8 split-planar latent cache.
void dsa_attend_prefill_h100_q8(void* blas, const float* q, const int8_t* cache_q8, const uint16_t* cache_scale,
                                const int32_t* sel, int sel_stride, int top_rows, int kpool, int64_t pos,
                                int rows, int dense_rows, float* keys_scratch, size_t keys_scratch_floats,
                                float* score_scratch, size_t score_scratch_floats, float* out,
                                int rank, int n_head, float scale, void* stream, int mode = 0);

}  // namespace strata::poly
