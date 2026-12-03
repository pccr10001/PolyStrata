# PolyStrata H100 & Hibana Optimization Engineering Report

**Project:** Single-GPU NVIDIA H100 80GB Inference Optimization for `RED-SNOW-5.3-FLASH` (`glm5-next`, 320.76B MoE, 1M Context)  
**Base Upstream:** `PolyStrata` commit `42e489d14` (engine `0.1.66`, branch `main`)  
**Optimized Branch:** `h100-hibana-opt` / GitHub `pccr10001/PolyStrata@hibana-h100` (commit `d860e16b3`, 44 files changed, `+29,709 / -482` LOC)  
**Report Date:** December 2, 2026

---

## 1. Executive Summary

This report documents the end-to-end kernel engineering, memory/PCIe scheduling, quantization, multi-request concurrency, and production debugging performed to run a **320.76B-parameter hybrid linear/sparse-attention MoE model** (`RED-SNOW-5.3-FLASH`, 200.2 GB at `UD-Q4_K_XL` and 240.8 GB at `UD-Q5_K_XL`) on a **single NVIDIA H100 80GB HBM3 GPU** paired with an **8-physical-core AMD EPYC 7R13 host** (249 GiB DDR4, 44.4 GB/s host DRAM ceiling, 14.27 GB/s VM PCIe DMA ceiling) up to **1,048,576-token (1M) context**.

By introducing Hopper-native CUDA/PTX kernels (`sm_90` / `sm_90a` WGMMA, PDL, Thread-Block Clusters, Persisting L2), 100% CUDA-Graph-capturable DSA/KDA/MTP execution, zero-spill AVX2 8-core pinned CPU expert offloading, high-precision `Q8_B8` MLA KV quantization, and VMM dynamic KV + `--batch 4 --batch-mtp` concurrent serving, the engine achieved order-of-magnitude gains across both prefill and decode while preserving **100% exact lossless output in the default mode**.

### Headline End-to-End Performance Comparison (Single H100 80GB)

| Workload / Metric | Upstream Baseline (`42e489d14`) | H100 100% Exact Lossless (Default) | H100 `--fast` (`UD-Q4_K_XL`) | H100 `--fast` (`UD-Q5_K_XL`) | Speedup vs. Baseline |
|---|---:|---:|---:|---:|---:|
| **Short Decode (256 tok, solo)** | `16.46 tok/s` (`60.75 ms/tok`) | `25.77–28.05 tok/s` (`35.65 ms/tok`) | **`78.60–119.81 tok/s`** (`9.49 ms/tok` @ 105.4) | **`60.7–84.3 tok/s`** | **1.70× (Exact) / 4.8×–7.3× (`--fast`)** |
| **64K Context Decode (128–256 tok)** | — | `16.6–17.3 tok/s` (Q4) / `10.6–10.8` (Q5) | **`82.5–90.4 tok/s`** | **`70.2–72.7 tok/s`** *(was `51.2`)* | **+37%–42%** on Q5 after PCIe fix |
| **256K Context Decode (256 tok)** | — | — | **`83.86 tok/s`** (`11.92 ms/tok`) | — | Near-zero context attenuation |
| **1M Context Decode (`1,048,000` tok)** | — | — | **`87.44 tok/s`** *(wall `88.32`, `11.44 ms/tok`)* | — | Flat across 3,500× context growth |
| **Long Prefill (`read()` / e2e)** | `118.3 tok/s` (16K, `pb=1024`) | **`3,300.7` (32K) / `3,593.8 tok/s` (48K)** | **`5,291.4` cold / `5,579.0 tok/s` warm** (64K) | **`4,965.4–5,025.5` cold / `5,333.2` warm** (64K) | **29.8× (Exact) / 42×–47× (`--fast`)** |
| **256K / 1M Full Prefill (e2e)** | — | — | **`3,895.2 tok/s`** (256K, 67.3 s) / **`3,420.5 tok/s`** (1M, 5m 06s) | — | 650.6 W peak, 100% GPU util, 0 OOM |
| **Live Production Solo Decode (Q5)** | — | — | — | Non-looping: `77–158 tok/s` (`--fast`) / `47.9` median (`22.4–82.6`, Plan A anti-loop, `0/407` loops)\* | Warm cache + VMM dynamic KV |
| **Live Production Long Prefill (Q5)** | — | — | — | **Peak `4,815.6 tok/s`** (`120,562` tok in 25.0 s) | `resident_r=ON`, `wgmma=ON` |
| **Live Concurrent `--batch 4 --batch-mtp` (Q5)** | — | — | — | **3 slots: `~100 tok/s`** (incl. 137.9K ctx); **2 slots: `~77 tok/s`**; 1-slot: **`49 tok/s`** *(was `13.3`)* | **3.7×** single-slot fix + 87 ms solo return |

> **Operating Modes:** Without `--fast`, `strata-poly` guarantees **exact lossless numerical parity** (all approximate shortcuts off by default). Passing `--fast` enables the validated high-throughput profile: `--moe-budget 1 --moe-guarantee 0 --relaxed-accept 2:0.6 --prefill-keep 55 --prefill-top 6 --prompt-batch 4096` (each flag remains individually overridable).

---

## 2. Hardware, Software & Model Specification

### 2.1 System Environment & Measured Hardware Ceilings

| Component | Specification | Measured Ceiling / Relevant Notes |
|---|---|---|
| **GPU** | NVIDIA H100 80GB HBM3 (`sm_90` / `sm_90a`, 132 SMs) | `79.179 GiB` (`81,559 MiB`) VRAM, 3.35 TB/s HBM3 theoretical (`2.82 TB/s` achieved in `lm_head` / `2.81 TB/s` in 2-bit shortlist), 50 MB L2 (24 MiB persisting limit), 700 W TDP (`650.6 W` observed peak) |
| **CPU** | AMD EPYC 7R13 (Zen 3, 8 physical cores / 16 SMT threads) | AVX2 + FMA + F16C (no AVX-512 / EVEX / ZMM); physical cores `0..7`, SMT siblings `8..15` |
| **Host RAM** | 249 GiB DDR4 | **`44.4 GB/s`** cold DRAM streaming ceiling (`37.4–38.8 GB/s` = **84.3%–87.4%** achieved inside `cpu_experts_glm5()` including dequant + SwiGLU + Q8_K quant); `>= 16 GiB` strict OS reserve enforced |
| **PCIe Interconnect** | Cloud VM PCIe pass-through | **`14.27 GB/s`** raw `cudaMemcpyAsync` H2D/D2H DMA ceiling (`13.0 GB/s` achieved by 4× unrolled `uint4` `far_pull_h100`) |
| **NVMe Storage** | 3.5 TB ephemeral volume (`/opt/dlami/nvme`) | Hosts GGUF models, BF16 staging, and 3-day Zstd-compressed Context Storage |
| **Software Toolchain** | CUDA `12.8.93`, Driver `13000`, GCC `11.4.0`, CMake `4.4.3`, Ninja `1.13.2` | `llama.cpp` `b12859` (`aa631e0`) for GGUF conversion/quantization; Python `3.10` / `3.12` + `/usr/bin/zstd` v1.4.8 |

### 2.2 Target Model Architecture (`RED-SNOW-5.3-FLASH` / `glm5-next`)

| Architectural Property | Value |
|---|---|
| **Architecture / Format** | `glm5-next` (`Glm5NextForConditionalGeneration`), GGUF v3, `1,412` tensors, `320,759,404,382` params (`320.76B`) |
| **Layer Topology** | **45 main layers** (34 KDA linear-attention + 11 DSA sparse MLA/Indexer layers at indices `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43`) + **1 MTP draft DSA layer** (`blk.45`) |
| **Hidden / Residual Streams** | `n_embd = 4096`, 4-stream Hyper-Connections (`hc = 4`, 20-iter 4×4 Sinkhorn-Knopp), `vocab = 154,880` |
| **KDA (Linear Attention)** | `n_head = 64`, `kda_dim = 128`, `d_inner = 8192`, `gate_lower_bound = -5.0`, $O(1)$ recurrent state (~145.6 MiB per checkpoint across all layers) |
| **DSA (Sparse MLA + Indexer)** | `n_head = 64`, `kv_rank = 512`, `idx_heads = 32`, `idx_dim = 128`, `idx_top_k = 2048`, `kpool = 4` (top-512 compressed pools) |
| **MoE Structure** | 42 main MoE layers + 1 MTP draft MoE layer × **288 routed experts** (`12,384` total routed experts), top-8 active + 1 shared expert (`d_ff = 2048`, SwiGLU clamp) |

### 2.3 True-BF16 Quantization Pipeline & FP8-Source Regression Analysis

Early experiments used an FP8-derived GGUF (`RED-SNOW-5.3-FLASH-UD-Q4_K_XL.fp8src.bak.gguf`). To eliminate double-quantization artifacts (FP8 → K-quant), the entire model was re-downloaded and quantized directly from true BF16 weights (`Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16`, verified **38,479 BF16 + 291 F32 tensors, 0 FP8/scale tensors**, `120/120` safetensors shards, `81/81` SHA-256 checksums, `203/203` Hub file sizes) with `CUDA_VISIBLE_DEVICES=""` (zero GPU contention) and **100% Unsloth XL recipe parity** (`1,412/1,412` tensors, `0` unexpected diffs).

#### Pipeline Stage Timings

| Stage | Elapsed | Throughput / Details |
|---|---:|---|
| 1. HF Download (`Blackfrost-AI/RED-SNOW-5.3-FLASH-BF16`) | `427 s` (7.12 min) | **`1,505.12 MB/s`** avg (`642.686 GB` / `598.548 GiB`, 16 workers, `HF_XET_HIGH_PERFORMANCE=1`) |
| 2. BF16 Safetensors → `BF16.gguf` | `3,083 s` (51.38 min) | `~209 MB/s` (`641.724 GB` / `597.652 GiB`, `16.005 BPW`, `672` BF16 + `740` F32) |
| 3. `BF16.gguf` → `UD-Q4_K_XL.gguf` (`15` CPU threads) | `5,086 s` (84.77 min) | `200.227 GB` (`186.476 GiB`), `4.9936 BPW`, dry-run + Unsloth header parity PASS |
| 4. `BF16.gguf` → `UD-Q5_K_XL.gguf` (`15` CPU threads) | `3,943 s` (65.72 min) | `240.826 GB` (`224.287 GiB`), `6.0062 BPW`, dry-run + Unsloth header parity PASS |
| **Total Active Pipeline** | **`12,550 s` (3h 29m 10s)** | Zero GPU interference; `/dev/root` stayed flat at `29%` |

#### Quantized Artifact Tensor Histograms (1,412 Tensors, 320.76B Params)

| Model Variant | Size (GB / GiB) | BPW | Routed MoE (`gate/up` / `down`) | Dense, Attn, Shared, Embed, Head | Control Tensors |
|---|---:|---:|---|---|---|
| **`UD-Q4_K_XL`** (`file_type=15`) | `200.227 / 186.476` | `4.9936` | `84× Q4_K` (106.31 GiB, 63.27%) / `42× Q5_K` (64.97 GiB, 31.63%) + `3× Q6_K` (`blk.11,12,44`, 5.54 GiB) | `313× Q8_0` (8.49 GiB, 2.68%) | `230× BF16` + `740× F32` (1.15 GiB) |
| **`UD-Q5_K_XL`** (`file_type=17`) | `240.826 / 224.287` | `6.0062` | `84× Q5_K` (129.94 GiB, 63.27%) / `42× Q6_K` (77.52 GiB, 31.63%) + `blk.11,12,44` down in `Q8_0` | `316× Q8_0` (15.67 GiB, 4.94%) | `230× BF16` + `740× F32` (1.15 GiB) |

#### Deterministic Greedy Accuracy Comparison (`--window 1`, `STRATA_FREEZE_EXPERTS=1`, 4 Prompts)

Evaluated across `coding_algo` (135 tok), `reasoning_zh` (256 tok), `math_logic` (256 tok, inclusion-exclusion for $n \le 1000$ divisible by 3 or 5 but not 15), and `code_8k_needle` (8K codebase retrieval of `deployment_key`, `retry_limit`, `fallback_node`):

- **FP8-Derived Q4 vs. True-BF16 Q5/Q4:** On `math_logic`, the FP8-derived Q4 **immediately hallucinated an incorrect answer at token 0 (`<answer> 267 </answer>`)**, diverging at token 0 on both `reasoning_zh` (`0/256` prefix) and `math_logic` (`0/256` prefix) relative to True-BF16 Q5. Both True-BF16 `UD-Q4_K_XL` and True-BF16 `UD-Q5_K_XL` performed clean step-by-step Principle of Inclusion-Exclusion derivations (`|A|=333, |B|=200, |C|=66`, zero premature guessing), achieved **`135/135` (100.0%) exact token parity** on `coding_algo`, and extracted **3/3 exact needle fields** at 8K context (`deployment_key = K9-DELTA-48219`, `retry_limit = 17`, `fallback_node = eu-west-3b`).
- **`Q8_B8` KV vs. `FP16` KV on True-BF16 `UD-Q5_K_XL`:** Achieved **`135/135` (100.0%)** exact parity on `coding_algo`, **`210/256` (82.0%)** prefix match on `code_8k_needle`, **`150/256` (58.6%)** prefix match on `math_logic`, **`500/903` (55.4%)** total prefix / **`511/903` (56.6%)** exact token parity, and 100% factual/coding correctness across all 4 prompts.

---

## 3. Optimization Engineering Architecture

### 3.1 Technical Foundations & References

1. **Hibana (`sharar-project/hibana`, commit `739ee71`)**: Residency-aware MoE cold budget routing (`--moe-budget` / `--moe-guarantee`), relaxed speculative acceptance (`--relaxed-accept K:M`), self-resetting Split-K INT8 TC GEMM, Hopper PDL, 2-bit Shortlist Draft Head, and split-plan multi-stream `card_far_` overlap.
2. **llama.cpp / GGML (`b12859` / `aa631e0`)**: K-quant (`Q4_K`/`Q5_K`/`Q6_K`) & `Q8_0`/`Q8_K`/`Q8_1` block layouts, MMQ/MMVQ dot-product specs, and shared-activation AVX2 scheduling.
3. **NVIDIA Hopper PTX ISA 8.x / CUTLASS 3.x / FlashAttention-3**: `sm_90a` `wgmma.mma_async.sync.aligned.m64n{32,64,128}k16.f32.f16.f16`, 128B swizzled SMEM descriptors, `fence.proxy.async.shared::cta`, `cp.async.cg.shared.global.L2::cache_hint` (`L2::evict_first`/`L2::evict_normal`), Persisting L2 cache windows, Thread-Block Clusters (DSMEM), and PDL (`griddepcontrol`).
4. **DeepSeek-V3.2 / FlashMLA & DSA**: Compressed-pool indexer, online-softmax Split-KV FlashMLA, native FP16 pool cache, and Split-Planar `Q8_B8` MLA KV cache.
5. **Kimi Delta Attention (KDA)**: Overflow-free chunkwise WY Tensor-Core recurrence and register-resident high-occupancy decode.

### 3.2 Complete Module Inventory

| Module / File | Status | Responsibility & Key Optimizations |
|---|---|---|
| `engine/src/poly/wgmma_moe_h100.{hpp,cu}` | **New** | Hopper `sm_90a` WGMMA-FP16 magic-bias fused-dequant grouped MoE GEMM (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`), fused power-of-2 FP16 SwiGLU, `fence.proxy.async.shared::cta` deterministic barrier |
| `engine/src/poly/dsa_h100.{hpp,cu}` | **New** | 100% CUDA-Graph-capturable (`const long long* at`) DSA Indexer + 2-Stage 132-SM Split-Pool `idx_select_at` + native FP16 pool + Split-K/Q-in-SMEM FlashMLA (`FP16` and native `Q8_B8`) |
| `engine/src/poly/kda_mma.{hpp,cu}` | **New** | Overflow-free chunked Tensor-Core WY KDA prefill (`C32_W16`, 0B spill), Hopper Thread-Block Cluster + PDL decode/verify with sparse `uint64_t snap_bits`, vectorized Conv1D |
| `engine/src/poly/hibana_opt.{hpp,cu}` | **New** | BF16 TC GEMM/GEMV, `Q8_0→BF16` TC prefill, fused mHC+RMSNorm+Q8_1, fused KDA BF16 gates, 1-block deterministic exact/budgeted MoE router, `far_plan_split` + `far_pull_h100`, 132-SM Split-V `likeliest_h100`, `relaxed_rank_h100`, GPU `embed_q8_0_hc_h100`, `ShortlistHead2Bit` |
| `engine/src/kernels/cuda/i8_mma.{cuh,cu}` & `mmq_own.cu` | **Modified** | Hopper 2-stage `cp.async` double-buffered `i8m_h100_kernel` across 8 quant types (0B spills across 40/40 instantiations), 2D L2 CTA swizzling, `gridDim.z` K-split quantizer, zero-copy `bounds == nullptr` |
| `engine/src/kernels/cuda/native_mmvq.cu`, `dense_i8_tc.cu`, `native_mmvq.hpp` | **Modified** | Measured `sm_90` IL tables (`dev_class() == 4`), 12-format bitwise-exact grouped MoE (`IdsGroups`), 3-stage `cp.async` `dense_i8_tc_q8_0_pipe_kernel` with self-resetting Split-K, Hopper PDL, fused SwiGLU-clamp-Q8_1 |
| `engine/src/quant/x86/dot_avx2.cpp` & `engine/src/poly/cpu_experts.cpp` | **Modified** | Zero-spill `x4` and multi-token `rows_by_eight` (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`) with `STRATA_PIN_YMM`, 1:1 physical-core (`0..7`) affinity pinning, zero-atomic single-barrier `cpu_experts_glm5()` |
| `engine/src/poly/glm5next.{hpp,cpp}` | **Modified** | Full H100 kernel wiring, `L.fixed = true` across all 45+1 layers, `snaps_spread()`, `rows_snaps()` (`--batch-mtp`), dynamic `score_stride`, scratch aliasing, native `Q8_B8` KV & FP16 pool |
| `engine/src/poly/engine.{hpp,cpp}`, `kernels.{hpp,cu}`, `guesses.hpp`, `main.cpp` | **Modified** | Persisting L2 (16 MiB), full permanent mirror (24 GiB threshold), 42-layer Ping-Pong + calibrated Dual-Bus CPU+GPU Prefill, 4 GiB VMM `carry_take`, `end_read_h100()`, per-`Seq` `draft_graphs_[4]`, `ev_slots_pin_`/`ev_hr_` sync, `BYIELD` 32K offloaded MoE slicing, `slot_cache=1`, sticky-CUDA clean exit, `--fast` & H100 profilers |
| `terminal/serve/server.py` | **Modified** | `HTTP/1.1` + `Transfer-Encoding: chunked` SSE across OpenAI/Responses/Anthropic endpoints, `"max_tokens_cap"` hard cap, `SOLO_AGAIN_MAX = 64` |
| `tools/context_storage/*` | **New** | 3-day TTL tiered RAM → Zstd NVMe Context Storage (`POLYSES1` + logical messages, SQLite WAL, `/proc/meminfo` strict 16 GiB reserve, `--serve` bridge, CLI, 9-test suite) |
| `engine/cmake/{backends/cuda.cmake, strata_poly.cmake}` | **Modified** | `sm_90` detection (`native` + explicit), isolated `sm_90a` `OBJECT` build for `wgmma_moe_h100.cu`, `strata_poly_h100` static library |
| `engine/bench_h100/*` | **New** | Standalone microbenchmark, parity, and synthetic GLM-5 E2E verification harnesses (10 files) |

---

## 4. Kernel & Subsystem Microbenchmark Results

All GPU microbenchmarks were measured on an **idle NVIDIA H100 80GB HBM3** (verified `0%` external GPU activity) and CPU microbenchmarks on the **AMD EPYC 7R13 (8C/16T)** with cold `>=150–256 MB` rotating weight pools where applicable.

### 4.1 Dynamic Sparse MLA & Compressed-Pool Indexer (`dsa_h100.cu`)

Configuration: GLM-5.3-Flash exact geometry (`H = 64`, `D = 512`, `idx_H = 32`, `idx_D = 128`, `idx_top_k = 2048`, `kpool = 4`, 11 main DSA layers).

#### Decode / Verify (Per-Layer Breakdown & 11-Layer Total)

| `rows` | `pos` | Baseline (`sc / sel / att / TOT µs`) | H100 Eager (`sc / sel / att / TOT µs`) | H100 Graph (`µs`) | 11-Layer Total | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 | `0.0 / 0.0 / 26.6 / 30.9` | `2.4 / 2.3 / 15.0 / 24.5` | **`19.9`** | `0.34 → 0.22 ms` | **1.6×** |
| 1 | 4,096 | `18.2 / 28.7 / 42.2 / 91.9` | `4.8 / 8.9 / 21.4 / 40.0` | **`35.6`** | `1.01 → 0.39 ms` | **2.6×** |
| 1 | 24,000 | `19.3 / 38.9 / 42.2 / 104.9` | `5.6 / 13.3 / 21.3 / 45.4` | **`41.0`** | `1.15 → 0.45 ms` | **2.6×** |
| 1 | 32,768 | `19.3 / 37.3 / 42.1 / 108.0` | `5.8 / 16.0 / 21.3 / 47.9` | **`43.5`** | `1.19 → 0.48 ms` | **2.5×** |
| 4 | 64 | `0.0 / 0.0 / 104.9 / 111.3` | `2.4 / 2.1 / 15.0 / 26.0` | **`21.7`** | `1.22 → 0.24 ms` | **5.1×** |
| 4 | 4,096 | `15.3 / 36.2 / 167.9 / 227.7` | `6.4 / 9.1 / 24.5 / 47.1` | **`42.7`** | `2.50 → 0.47 ms` | **5.3×** |
| 4 | 24,000 | `20.2 / 39.4 / 169.2 / 238.2` | `7.9 / 13.8 / 24.6 / 53.2` | **`48.8`** | `2.62 → 0.54 ms` | **4.9×** |
| 4 | 32,768 | `19.9 / 37.7 / 169.4 / 238.6` | `8.2 / 16.6 / 24.5 / 56.6` | **`52.3`** | `2.62 → 0.57 ms` | **4.6×** |
| 8 | 64 | `0.0 / 0.0 / 212.5 / 218.6` | `2.4 / 2.2 / 15.5 / 27.0` | **`22.3`** | `2.40 → 0.25 ms` | **9.8×** |
| 8 | 4,096 | `19.0 / 36.8 / 338.2 / 403.9` | `8.6 / 9.1 / 30.2 / 56.6` | **`52.8`** | `4.44 → 0.58 ms` | **7.7×** |
| 8 | 24,000 | `36.3 / 39.4 / 350.7 / 461.2` | `11.5 / 14.0 / 31.7 / 67.4` | **`62.6`** | `5.07 → 0.69 ms` | **7.4×** |
| 8 | 32,768 | `37.0 / 41.5 / 354.4 / 474.7` | `11.8 / 16.9 / 31.4 / 70.6` | **`66.1`** | `5.22 → 0.73 ms` | **7.2×** *(FlashMLA alone: **11.3×**)* |

- **1M-Context (`pos = 1,048,000`) Decode Upgrades:**
  - Native FP16 Indexer Pool (`idx_pool_at_f16`): halves 1M decode pool bandwidth (`0.063 → 0.032 ms/layer`), saves **0.75 GiB HBM3** (+92 resident MoE experts), zero score error vs. FP32→FP16 conversion.
  - 2-Stage 132-SM Split-Pool `idx_select_at` (`float4` vectorized): cuts 262,144-pool top-512 selection from `0.187 ms/layer` → **`0.034–0.036 ms/layer` (`5.3×`)** (0 tie-breaking mismatches); prefill `idx_select_pos` `0.370 → 0.157 ms` (**`2.36×`**).
  - Combined 1M per-layer DSA decode latency: `0.271 ms → 0.088 ms` (**`3.08×`**).

#### Prefill (Per-Layer `µs` & 11-Layer Full DSA `ms`)

| `rows` | `pos` | Score: Base → **Fused-FP16** *(vs BLAS-F16 / TF32)* | Select: Base → **H100** | Att: Base → **FlashMLA** *(vs BLAS-F16)* | 11-Layer Total | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 4,096 | `83.9 → 43.7` *(48.5 / 46.0)* | `52.5 → 12.9` | `2,763 → 346` *(2,401)* | `31.9 → 4.4 ms` | **7.2×** |
| 1,024 | 0 | dense | dense | `3,487 → 404` *(1,701)* | `38.4 → 4.4 ms` | **8.6×** |
| 1,024 | 8,192 | `638.8 → 108.5` *(343.1 / 380.4)* | `182.3 → 45.4` | `11,220 → 1,350` *(9,599)* | `132.4 → 16.5 ms` | **8.0×** |
| 2,048 | 8,192 | `1,398 → 178.1` *(775.0 / 698.9)* | `337.5 → 86.6` | `22,547 → 2,678` *(19,041)* | `266.7 → 32.3 ms` | **8.2×** |
| 4,096 | 0 | `561.4 → 88.3` *(294.7 / 215.0)* | `329.8 → 68.8` | `34,036 → 3,951` *(23,261)* | `384.0 → 45.2 ms` | **8.5×** |
| 4,096 | 8,192 | `3,376 → 343.8` *(1,731 / 1,714)* | `660.4 → 170.9` | `45,247 → 5,270` *(38,058)* | `540.4 → 63.5 ms` | **8.5×** |
| 4,096 | 24,000 | `7,854 → 773.6` *(4,073 / 3,984)* | `787.5 → 242.3` | `46,602 → 5,265` *(38,742)* | `604.6 → 69.1 ms` | **8.8×** |
| 8,192 | 0 | `3,125 → 293.9` *(1,375 / 961.5)* | `952.2 → 206.3` | `78,635 → 9,005` *(60,570)* | `909.4 → 104.5 ms` | **8.7×** |
| 8,192 | 24,000 | `17,947 → 1,666` *(6,431 / 8,776)* | `1,599 → 483.4` | `93,186 → 10,362` *(77,370)* | `1,235.4 → 137.5 ms` | **9.0×** *(Score: **10.8×**)* |

*Verification:* `idx_store_at` + `idx_pool_at` bit-exact (`0.000e+00`); `idx_select_at` 0 mismatches across random, heavy-tie, and all-`±0.0f` inputs; single captured CUDA Graph replayed cleanly across `pos = 64 (dense) → 2049 (straddle) → 4096 / 24000 / 32768 (sparse)` updating only `*d_at` (`att_rel <= 2.11e-4`, `sel_diff = 0`).

---

### 4.2 Key-Gated Delta Attention (`kda_mma.cu`)

Configuration: `H = 64`, `hd = 128`, `d_inner = 8192`, `lb = -5.0`, 34 KDA layers; `C32_W16` (`C=32, V=64, 16 warps, 128 blocks`, `128 regs, 0B stack/spill`).

#### Prefill (Overflow-Free Tensor-Core WY Recurrence)

| `H` | `rows` | Baseline (`µs`) | **`C32_W16` (`µs`)** | Speedup | 34-Layer KDA Throughput |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | `96.9` | **`34.3`** | **2.82×** | `54,859 tok/s` |
| 64 | 512 | `1,017.4` | **`244.0`** | **4.17×** | `61,709 tok/s` |
| 64 | 1,024 | `2,036.6` | **`477.6`** | **4.26×** | `63,061 tok/s` |
| 64 | 4,096 | `8,001.5` | **`1,864.4`** | **4.29×** | **`64,616 tok/s`** (`63.4 ms / 34L`) |
| 64 | 8,192 | `15,981.3` | **`3,738.0`** | **4.28×** | **`64,457 tok/s`** (`127.1 ms / 34L`) |
| 32 | 4,096 | `7,430.4` | **`1,827.0`** | **4.07×** | `65,941 tok/s` |

#### Decode / Speculative Verify & Chained Graph (`conv → step`) with Hopper Cluster + PDL

| `H` | `rows` | `snaps` | Baseline (`µs`) | Best H100 Variant (`µs`) | Speedup | 34-Layer Total |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0 | `11.06` | **`6.13`** (`Split2_Cluster`) | **1.80×** | `0.21 ms` (`4,798 tok/s`) |
| 64 | 4 | 0 | `35.92` | **`8.74`** (`Split2_Cluster`) | **4.11×** | `0.30 ms` (`13,455 tok/s`) |
| 64 | 4 | 3 | `39.37` | **`10.75`** (`Split2_Cluster`) | **3.66×** | `0.37 ms` (`10,943 tok/s`) |
| 64 | 8 | 0 | `70.49` | **`11.68`** (`Split4_TwoLaunch`) | **6.03×** | `0.40 ms` (`20,136 tok/s`) |
| 64 | 8 | 4 (sparse) | `76.24` | **`13.47`** (`Split8_TwoLaunch`) | **5.66×** | `0.46 ms` (`17,473 tok/s`) |
| 64 | 8 | 7 | `81.37` | **`15.97`** (`Split8_TwoLaunch`) | **5.10×** | `0.54 ms` (`14,738 tok/s`) |
| 32 | 8 | 4 (sparse) | `76.10` | **`9.96`** (`Split8_TwoLaunch`) | **7.64×** | `0.34 ms` (`23,614 tok/s`) |

- **Conv1D & Chained CUDA Graph (`conv → step`) + PDL (`H = 64, d_inner = 8192`):**
  - Conv1D prefill (`rows = 1024 / 4096`): `144.7 → 83.8 µs` (**`1.73×`**), `561.2 → 309.5 µs` (**`1.81×`**).
  - Chained Graph (`conv → step`): `rows = 1`: `13.33 → 7.67 µs` (**`1.74×`**, `0.26 ms/34L`); `rows = 4`: `40.29 → 11.08 µs` (**`3.64×`**, `0.38 ms/34L`); `rows = 8`: `76.15 → 13.99 µs` (**`5.44×`**, `0.48 ms/34L`).
- *Parity:* Prefill `maxRel <= 1.61e-5` (`L2 rel ~5e-6`), Decode `outRel <= 1.03e-6`, `sRel <= 2.44e-7`, Conv1D bit-exact (`0.00e+00`).

---

### 4.3 Quantized Prefill GEMM (`i8_mma.cuh` + `sm_90a` WGMMA MoE + Dense `Q8_0→BF16` TC)

#### Part A — Hopper `i8_mma` Fast Path (106 Shapes, 40/40 Instantiations at 0B Spills)

- **Overall (106 shapes):** **`1.424×` geomean** (min `1.11×`, max **`2.22×`**, **0 regressions `< 1.00×`**).
- **Parity:** `52/52` PASS (`46/52` bit-exact `0` bit diffs; `6/52` `Q6_K` `rel_l2 <= 1.79e-7`); `split_exact()` invariance `0/153,600` bit diffs across all 8 formats; `poly_mmq_tiles_test` `48/48` PASS, `poly_mmq_k32_test` `70/70` PASS.
- **Quantizer (`gemm_iq_i8_quantize`):** `M=128, K=4096` `5.78 → 4.24 µs` (**`1.36×`**); `M=4096..8192` reaches **`2,645–2,884 GB/s`** (~86% HBM3 peak), 0 byte diffs.

| Selected Shape (RED-SNOW-5.3-FLASH) | Base (`µs`) | Opt (`µs`) | Speedup | Base → Opt TFLOPS | Base → Opt GB/s |
|---|---:|---:|---:|---:|---:|
| `dense_Q8_0_12288x4096_M128` | `169.1` | `99.1` | **1.71×** | `76.2 → 130.0` | `340.3 → 580.6` |
| `dense_Q8_0_4096x12288_M4096` | `2,500.2` | `1,843.7` | **1.36×** | `164.9 → 223.6` | `110.3 → 149.6` |
| `dense_Q8_0_4096x154880_M1024` | `7,742.4` | `5,591.4` | **1.38×** | `167.8 → 232.4` | `169.7 → 234.9` |
| `dense_Q5_K_4096x4096_M128` | `79.0` | `42.0` | **1.88×** | `54.4 → 102.4` | `180.9 → 340.6` |
| `moe288_Q4_K_4096x4096_m16` | `3,581.2` | `1,964.4` | **1.82×** | `43.2 → 78.7` | `786.6 → 1,434.0` |
| `moe288_Q4_K_4096x4096_m128` | `8,854.8` | `6,609.2` | **1.34×** | `139.7 → 187.2` | `396.5 → 531.2` |
| `moe288_Q5_K_4096x4096_m16` | `4,817.1` | `2,189.3` | **2.20×** | `32.1 → 70.6` | `710.2 → 1,562.6` |
| `moe288_Q5_K_2048x4096_m16` | `2,455.5` | `1,108.4` | **2.22×** | `31.5 → 69.7` | `712.0 → 1,577.2` |
| `moe288_Q5_K_2048x4096_m64` | `4,156.0` | `2,177.0` | **1.91×** | `74.4 → 142.0` | `483.7 → 923.4` |
| `moe288_Q6_K_2048x4096_m16` | `2,168.8` | `1,396.6` | **1.55×** | `35.6 → 55.4` | `954.0 → 1,481.5` |
| `moe288_Q6_K_2048x4096_m64` | `4,446.4` | `2,925.0` | **1.52×** | `69.5 → 105.7` | `524.2 → 796.9` |

#### Register & Spill Elimination (`ptxas -v` on `sm_90`)

| Format | Baseline (`NJ1/W64 → NJ8/W128`) | H100 Fast Path (`NJ1/W64 → NJ8/W128`) |
|---|---|---|
| `Q8_0` | `74r/0B, 122r/0B, 122r/0B, 122r/0B, 128r/32B spill` | `57r/0B, 51r/0B, 74r/0B, 82r/0B, 127r/0B` |
| `Q4_K` | `84r/0B, 128r/0B, 128r/0B, 220r/0B, 128r/120B spill` | `59r/0B, 104r/0B, 125r/0B, 128r/0B, 128r/0B` |
| `Q5_K` | `122r/0B, 128r/0B, 155r/0B, 236r/0B, 128r/192B spill` | `78r/0B, 104r/0B, 125r/0B, 126r/0B, 128r/0B` |
| `Q6_K` | `120r/0B, 126r/0B, 164r/0B, 127r/0B, 128r/168B spill` | `64r/0B, 60r/0B, 78r/0B, 92r/0B, 119r/0B` |
| `IQ4_XS` | `64r/0B, 97r/0B, 126r/0B, 121r/0B, 128r/56B spill` | `48r/0B, 62r/0B, 74r/0B, 86r/0B, 128r/0B` |

#### Part B — Breaking `i8_mma`'s ~220 TOPS Scale Ceiling via Hopper `sm_90a` WGMMA & BF16 TC

Layer profiling (`STRATA_H100_PF_LAYER_PROF=1`) proved that even with `i8_mma` optimized, 64K prefill was 100% GPU compute-bound (`pp_wait = 0.0 ms/layer`) due to per-32 FP32 dequant scaling. Two lossless Hopper Tensor-Core upgrades broke that ceiling:
- **`wgmma_moe_h100.cu` (`sm_90a` WGMMA-FP16 Magic-Bias Fused-Dequant MoE):** Supports `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` (`K % 256 == 0`), 3-op `PRMT + HSUB2 + HFMA2` decode into 128B-swizzled FP16 SMEM overlapped with `wgmma.mma_async` (2 CTAs/SM), fused power-of-2 FP16 SwiGLU (11-bit mantissa vs. 7-bit INT8), 0 bytes decode VRAM cost (lives in VMM-lent `prompt_map_`). Delivers an additional **`1.42×–1.66×`** speedup over `i8m_h100` across `Q4_K`/`Q5_K`/`Q6_K` (**~2.2–2.65 s saved** at 64K).
- **Dense `Q8_0 → BF16` + cuBLAS BF16 TC (`hibana_opt.cu`):** On-the-fly `q8_0_to_bf16_h100()` + `cublasGemmEx(CUDA_R_16BF)` for `n >= 256` (zero extra VRAM; single `xn_ → BF16` conversion reused across 6 KDA projections), achieving **~900 TFLOPS** (**~3.1×** faster than `i8m`).

---

### 4.4 Decode / Verify MMVQ, Grouped MoE & `dense_i8_tc` (`native_mmvq.cu`, `dense_i8_tc.cu`)

All kernels compiled on `sm_90` with **0 bytes stack frame / 0 spills** and passed all 7 parity suites (`148,480/148,480` outputs bitwise equal in `mmvq_multi_parity`, 12/12 formats bitwise equal in `bench_native_mmvq`, 0 diffs over 200 PDL replays).

#### 1. `Q8_0` Dense / Attention / Shared / LM-Head (Cold `>=256 MB` Weight Rotation)

| Shape | `T=1` Base → Opt | `T=4` Base → Opt | `T=8` Base → Opt | `T=8` Speedup | Peak Bandwidth |
|---|---:|---:|---:|---:|---:|
| `4096 → 8192` | `17.18 → 16.95 µs` | `26.37 → 21.52 µs` | `37.71 → 24.45 µs` | **1.54×** | `2.11 TB/s` (`T=1`) |
| `8192 → 4096` | `17.22 → 17.24 µs` | `24.12 → 21.53 µs` | `36.06 → 24.85 µs` | **1.45×** | `2.07 TB/s` (`T=1`) |
| `4096 → 12288` | `23.61 → 23.45 µs` | `36.00 → 26.55 µs` | `53.45 → 29.17 µs` | **1.83×** | `2.28 TB/s` (`T=1`) |
| `12288 → 4096` | `24.01 → 23.95 µs` | `33.29 → 28.98 µs` | `51.19 → 33.25 µs` | **1.54×** | `2.23 TB/s` (`T=1`) |
| `4096 → 2048` | `7.36 → 7.37 µs` | `9.26 → 9.92 µs` | `14.34 → 10.70 µs` | **1.34×** | `1.21 TB/s` |
| `2048 → 4096` | `7.58 → 6.98 µs` | `9.94 → 10.05 µs` | `14.00 → 10.85 µs` | **1.29×** | `1.28 TB/s` (`1.09×` `T=1`) |
| `1536 → 16384` | `18.26 → 13.72 µs` | `25.66 → 15.22 µs` | `37.92 → 17.13 µs` | **2.21×** | `1.95 TB/s` (**`1.33×`** `T=1`) |
| `16384 → 4096` | `30.74 → 30.74 µs` | `42.51 → 36.50 µs` | `66.22 → 41.61 µs` | **1.59×** | `2.32 TB/s` (`T=1`) |
| `4096 → 154880` (`lm_head`) | `241.89 → 240.67 µs` | `385.43 → 242.68 µs` | `597.47 → 255.99 µs` | **2.33×** | **`2.82 TB/s`** (`T=2`) / `2.65 TB/s` (`T=8`) |

*(Standalone `dense_i8_tc` improved up to **4.6×–5.2×** over baseline, e.g., `16384→4096` `T=8`: `191.7 → 41.7 µs`, `rel_rms ~1.1–1.6e-7`.)*

#### 2. Routed MoE `native_mmvq_ids` Grouped (`IdsGroups`, 100% Bitwise Identical Across 12 Formats)

| Projection (288 Experts, Top-8) | `T=1` (8u) Base → Opt | `T=4` (~15u) Base → Grouped | `T=8` (~24u) Base → Grouped | `T=8` (~31u) Base → Grouped |
|---|---:|---:|---:|---:|
| Gate+Up `Q4_K 4096→4096` | `46.94 → 39.27 µs` (**1.20×**, 1.92 TB/s) | `173.56 → 95.12 µs` (**1.82×**) | `342.91 → 166.90 µs` (**2.05×**) | `343.14 → 178.29 µs` (**1.92×**) |
| Gate+Up `Q5_K 4096→4096` | `50.42 → 50.43 µs` (`1.00×`, 1.83 TB/s) | `186.86 → 109.40 µs` (**1.71×**) | `369.25 → 189.88 µs` (**1.94×**) | `369.60 → 216.63 µs` (**1.71×**) |
| Down `Q5_K 2048→4096` | `34.94 → 31.13 µs` (**1.12×**, 1.48 TB/s) | `125.93 → 64.40 µs` (**1.96×**) | `247.86 → 108.67 µs` (**2.28×**) | `247.94 → 124.74 µs` (**1.99×**) |
| Down `Q6_K 2048→4096` | `45.38 → 37.08 µs` (**1.22×**, 1.48 TB/s) | `166.99 → 78.46 µs` (**2.13×**) | `329.86 → 139.72 µs` (**2.36×**) | `330.09 → 150.63 µs` (**2.19×**) |

- **`native_mmvq_il` (`sm_90` tables + PF on by default, bitwise equal):** `Q4_K 4096→4096` `1.27×` (`T=4, 8`); `Q5_K 4096→4096` `1.26×/1.22×`; `Q5_K 2048→4096` `1.20×/1.32×`; `Q6_K 2048→4096` `1.39×` (`T=2`) / **`1.46×`** (`T=8`).
- **Fused `native_swiglu_clamp*_quantize_q8_1` (`18 regs`, 0 spills):** `n_in=2048/8192, ncols=1..8`: `4.33–4.71 → 2.37–2.60 µs` (**`1.80×–1.84×`**, `max_dq = 0`); `n_in=2048, ncols=64` (8 tok × 8 experts): `5.14 → 2.96 µs` (**`1.74×`**).

---

### 4.5 Hibana GPU Micro-Kernels & 2-bit Shortlist Draft Head (`hibana_opt.cu`)

| Kernel / Subsystem | Workload / Shape | Baseline (`µs`) | H100 Opt (`µs`) | Speedup | Bandwidth / Compute & Parity |
|---|---|---:|---:|---:|---|
| **`gemm_bf16_tc`** (Prefill, `rows=512`) | `indexer.attn_q_b` `[4096, 1536]` | `162.33` | **`15.30`** | **10.61×** | **`421.15 TFLOPS`**, rel err `1.4e-3..1.8e-3` |
| | `attn_kv_a_mqa` `[512, 4096]` | `66.53` | **`12.85`** | **5.18×** | `167.06 TFLOPS` |
| | `attn_k_b` (32g `192→512`) / `attn_v_b` (32g `512→128`) | `91.58` / `65.57` | **`27.63`** / **`29.25`** | **3.31×** / **2.24×** | `116.57` / `73.42 TFLOPS` |
| **`gemv_bf16_h100`** (Decode, `rows=1/4/8`) | `indexer.attn_q_b` | `17.83 / 31.14 / 47.27` | **`5.73 / 11.01 / 25.92`** | **3.11× / 2.83× / 1.82×** | **`2,200 GB/s`** (`rows=1`), max abs `<=5.96e-7` |
| | `attn_k_b` (32g) / `attn_v_b` (32g) | `96.91` (`r=8`) / — | **`16.54`** (`r=8`) / — | **5.86×** / **3.21×** (`r=8`) | `1.89×/5.10×/5.86×` & `1.51×/3.07×/3.21×` |
| | `attn_kv_a_mqa` | `7.52 / 11.14 / 15.80` | **`3.68 / 5.53 / 11.03`** | **2.04× / 2.02× / 1.43×** | `uint4` `__ldcs` + PDL |
| **`hc_pre_norm_q8_h100`** (`hc=4, K=4096`) | `rows = 1` / `rows = 2..8` / `rows = 512` (TF32) | `24.22` / `55.7–56.4` / `227.4` | **`13.08` / `13.53–16.40` / `76.02`** | **1.85× / 3.44×–4.12× / 2.99×** | **`xq_diff = 0`** across every row; `hcw`/`cur` bit-exact |
| **`route_budget_h100`** (`E=288, top-8`) | Exact (`cold_cap=0`) / Budgeted (`g=2, cap=4`) | — | **`~6.0`** / **`9.7–12.3`** | Exact bit-identical | Cuts cold misses **2×–3.5×** (`35 → 10` at `r=8`, 25% res) |
| **`likeliest_h100`** (`V=154,880`) | `rows = 1 / 4 / 8` | `20.87 / 28.10 / 27.86` | **`6.90 / 7.56 / 9.39`** | **3.02× / 3.72× / 2.97×** | `328–528 GB/s`, exact lowest-id tie-break |
| **`relaxed_rank_h100`** (`V=154,880`) | `rows = 8` | — | **`6.79`** | — | `730 GB/s`, exact `above`/`gap`/`accept` parity |
| **`embed_q8_0_hc_h100`** (`V=154,880, K=4096`) | `n_streams = 4` / `1` | H2D memcpy | **`2.35–3.63`** | **3.0×–81.6×** vs H2D | `0.0e+00` bit-exact vs CPU `Q8_0` |
| **`ShortlistHead2Bit`** (`154880×4096`) | `rows = 1 / 4 / 8` (vs full `Q8_0` head + `likeliest`) | `403.13 / 613.19 / 878.95` | **`132.30 / 142.10 / 208.04`** | **3.05× / 4.32× / 4.22×** | `189.1 MiB` (**3.40×** smaller), **256/256 (100.0%)** top-1 exact; pure 2b-GEMV **`70.6 µs` / `2.81 TB/s`** (84% HBM3 peak) |

---

### 4.6 CPU AVX2 K-Quant Expert Kernels (`dot_avx2.cpp`, `cpu_experts.cpp`)

Target: AMD EPYC 7R13 (Zen 3, AVX2+FMA+F16C, 0 EVEX/ZMM). All kernels verified **100% bit-exact (`max_abs = 0.00e+00, max_ulp = 0, bit_diffs = 0`)** across `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0` (`4,520` `x4` + `12,075` `rows` test dots).

#### Cold DRAM Streaming (`>150 MB` Rotating Weight Pool, 16T Microbench Baseline vs. `avx2_dot_rows`)

| Shape (Matrix Size) | `m` | Baseline `single(_opt)` | `x4` / `x4-loop` | **`avx2_dot_rows`** | Effective GB/s | Speedup vs. `single` |
|---|---:|---:|---:|---:|---:|---:|
| **`Q4_K [4096→4096]`** (9.44 MB) | 1 | `0.232 ms` (40.7 GB/s) | **`0.212 ms` (44.4 GB/s)** | — | `44.4 GB/s` | **1.09×** (`x4`) |
| | 4 | `0.277 ms` | `0.321 ms` | **`0.251 ms`** | `150.6 eff GB/s` | **1.11×** (`1.28×` vs `x4`) |
| | 8 | `0.625 ms` | `0.640 ms` | **`0.379 ms`** | **`199.0 eff GB/s`** | **1.65×** (`1.69×` vs `x4`) |
| | 32 / 128 | `2.439 / 9.822 ms` | `2.420 / 10.160 ms` | **`1.646 / 7.034 ms`** | `183.5 / 171.7 eff` | **1.48× / 1.40×** |
| **`Q5_K [2048→4096]`** (5.77 MB) | 1 | `0.137 ms` (42.0 GB/s) | **`0.135 ms` (42.6 GB/s)** | — | `42.6–43.8 GB/s` | **1.01–1.09×** (`x4`) |
| | 4 | `0.238 ms` | `0.269 ms` | **`0.143 ms`** | `161.5 eff GB/s` | **1.67×** (`1.88×` vs `x4`) |
| | 8 | `0.453 ms` | `0.546 ms` | **`0.178 ms`** | **`259.8 eff GB/s`** | **2.55×** (`3.07×` vs `x4`) |
| | 32 / 128 | `1.799 / 7.882 ms` | `1.903 / 6.938 ms` | **`0.802 / 3.882 ms`** | `230.2 / 190.2 eff` | **2.24× / 2.03×** |
| **`Q6_K [2048→4096]`** (6.88 MB) | 1 | `0.167 ms` (41.1 GB/s) | **`0.155 ms` (44.4 GB/s)** | — | `44.4 GB/s` | **1.08×** (`x4`) |
| | 4 | `0.177 ms` | `0.200 ms` | **`0.160 ms`** | `171.5 eff GB/s` | **1.10×** (`1.24×` vs `x4`) |
| | 8 | `0.400 ms` | `0.362 ms` | **`0.181 ms`** | **`304.7 eff GB/s`** | **2.21×** (`2.01×` vs `x4`) |
| | 32 / 128 | `1.625 / 6.239 ms` | `1.352 / 5.952 ms` | **`0.750 / 2.952 ms`** | `293.7 / 298.4 eff` | **2.17× / 2.11×** |

- **L3-Hot Compute-Bound Peak (`m=8`):** `Q4_K` **`189.8 eff GB/s`** (`1.50–1.93×`), `Q5_K` **`235.1 eff GB/s`** (`2.25×`), `Q6_K` **`355.5 eff GB/s`** (`2.11×`).
- **End-to-End Specialized `cpu_experts_glm5()` (8 Physical Cores `0..7` 1:1 Pinned, 0 Atomics, Single Barrier, L1d-Fused 256-Row `Q8_K` Quant):** Reduced real-model cold-expert latency from `0.851 ms/uniq` (16 SMT threads) → `0.429 ms/uniq` (8 unpinned) → **`0.406 ms/uniq`** (`0.392–0.410 ms/uniq` = **`37.4–38.8 GB/s`**, achieving **84.3%–87.4%** of EPYC 7R13's `44.4 GB/s` DDR4 ceiling including full dequant + SwiGLU + `Q8_K` quantization).

---

### 4.7 High-Precision Q8 MLA KV Cache Ablation & Native `Q8_B8` (`--kv q8_0`)

#### Phase 1A — Baseline Quantization Comparison on Real 200.2 GB RedSnow (`B.lat`, 12 DSA Layers, `code_16384`)

Because `B.lat` (`kv_rank = 512`) is **post-RMSNorm** (`attn_kv_a_norm`), it exhibits a remarkably clean, near-isotropic sub-Gaussian distribution with zero outlier channels (per-layer RMS `0.43–1.00`, global absmax `2.18–5.56`, mean crest factor `3.26–3.36`, kurtosis `3.623`, channel RMS `max/p50` only `1.32×–1.76×`).

| KV Scheme (`B.lat` only; `B.pool` FP16) | Bytes/tok/L | Rel L2 (%) | Global Cosine | SNR (dB) | `coding_short` | `reasoning_zh` | `code_8192` (4× Sparse) | `code_16384` (8× Sparse) | Deterministic Total (`--window 1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FP16` Control | `1,024` | `0.000%` | `1.0000000` | `∞` | `64/64` | `64/64` | `64/64` | `64/64` | **`256/256` (100.0%)** |
| **`Q8_0` (blk-32 sym, FP16 scale)** | `544` | **`0.538%`** | **`0.9999855`** | **`45.38`** | **`64/64`** | **`61/64`** | **`64/64`** | **`63/64`** | **`252/256` (98.4%)** |
| Per-token `INT8` (FP32 scale) | `516` | `0.751%` | `0.9999718` | `42.49` | `38/64` | `61/64` | `21/64` | `13/64` | `133/256` (52.0%) |
| Per-token `FP8 E4M3` | `516` | `2.630%` | `0.9996541` | `31.60` | `38/64` | `61/64` | `22/64` | `13/64` | `134/256` (52.3%) |
| `Q4_0` (blk-32 4-bit) | `288` | `8.635%` | `0.9962775` | `21.27` | `25/64` | `60/64` | `43/64` | `13/64` | `141/256` (55.1%) |
| *Ablation: `Q8_0` on `B.lat` + `B.pool`* | — | — | — | — | `64/64` | `61/64` | **`21/64`** | **`22/64`** | **`168/256` (65.6%)** |

#### Phase 1B — 9-Variant High-Precision Q8 Ablation (Selecting `Q8_B8`)

| Scheme (`B.lat`, `kv_rank=512`) | B/row (% FP16) | 1M `B.lat` VRAM (12L) | 1M Saved | 16K SNR | Rel-L2 | Cosine | Prefix / 256 | Exact / 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp16` | `1,024` (100.0%) | `12.00 GiB` | `0.00 GiB` | `∞` | `0.000000` | `1.00000000` | `256/256` | `256/256` |
| `q8_0` (blk-32 sym) | `544` (53.1%) | `6.375 GiB` | `5.625 GiB` | `45.39 dB` | `0.005375` | `0.99998555` | `162/256` (63.3%) | `171/256` (66.8%) |
| `q8_b16` (blk-16 sym) | `576` (56.25%) | `6.75 GiB` | `5.25 GiB` | `46.53 dB` | `0.004716` | `0.99998888` | `161/256` (62.9%) | `198/256` (77.3%) |
| `q8_b16_mse` / `q8_b16_sink16` | `576` (56.25%) | `6.75 GiB` | `5.25 GiB` | `46.53 dB` | `0.004716` | `0.99998888` | `161` / `180` | `198` / `180` |
| `q8_a32` (blk-32 asym) | `576` (56.25%) | `6.75 GiB` | `5.25 GiB` | `46.70 dB` | `0.004622` | `0.99998932` | `189/256` (73.8%) | `192/256` (75.0%) |
| `q8_a16` (blk-16 asym) | `640` (62.5%) | `7.50 GiB` | `4.50 GiB` | `48.31 dB` | `0.003841` | `0.99999262` | `144/256` (56.3%) | `189/256` (73.8%) |
| **`q8_b8` (blk-8 sym, WINNER)** | **`640` (62.5%)** | **`7.50 GiB`** | **`4.50 GiB`** | **`48.03 dB`** | **`0.003967`** | **`0.99999213`** | **`199/256` (77.7%)** | **`199/256` (77.7%)** |
| `q8_b8_mse` / `q8_b8_sink16` | `640` (62.5%) | `7.50 GiB` | `4.50 GiB` | `48.03 dB` | `0.003967` | `0.99999213` | `199` / `121` | `199` / `125` |

#### Phase 2 — Native H100 `Q8_B8` Kernel & Real-Model Impact

- **Format:** Split-planar `int8_t[max_context, 512]` + `uint16_t[max_context, 64]` FP16 scales (**640 B/row = 62.5% FP16**); `B.pool` preserved in native FP16. Cuts quantization error energy by **45.5%** vs. `Q8_0` (`+2.64 dB` SNR).
- **Kernel Overhead (Isolated H100, sparse `pos = 4096, top_k = 2048`):** Branchless IEEE-754 bit-level `int8 → half2` (`XOR + PRMT + HSUB2 + HMUL2`) overlapped with 16B `cp.async.cg`:
  - Decode `rows = 1 / 4 / 8`: `21.46 → 21.90 µs` (`+0.44 µs`), `25.49 → 26.04 µs` (`+0.55 µs`), `30.67 → 30.82 µs` (**`+0.15 µs` / `+0.5%`**).
  - Prefill `rows = 256`: `342.35 → 396.92 µs` (`+54 µs/DSA layer`).
- **Real-Model 1M VRAM Gain (`--max-context 1048576 --kv-whole`):** Frees **`4.6 GiB` HBM3** → **+315 GPU experts on Q4** (`3,479 → 3,794`, `+9.1%`) and **+259 GPU experts on Q5** (`3,063 → 3,322`).
- **Real-Model `SAVE`/`RESTORE` & Regression Check:** Default `--kv fp16` stayed **`256/256` (100.0%) bit-exact**; 16K `--kv q8_0` `SAVE` (`513.8 MB` vs `582.2 MB` FP16 in `546 ms`) + `RESTORE` (`292 ms`) + `GEN 64` matched live `--kv q8_0` **`64/64` (100.0% bit-exact)**; `compute-sanitizer --tool memcheck` **0 errors**.

---

### 4.8 3-Day Tiered RAM → Zstd NVMe Context Storage (`tools/context_storage/`)

Zero external Python dependencies (Python 3 stdlib + `/usr/bin/zstd` v1.4.8), dual-layer logical (`messages` + `token_ids` + incremental SHA-256 `prefix_hash`) + physical (`POLYSES1` checkpoint) storage with SQLite WAL crash recovery, 3-day TTL (`259,200 s`), and live `/proc/meminfo` `>= 16 GiB` OS RAM enforcement (`9/9` unit tests PASS in `2.485 s`).

| Operation / Metric (64 MiB Realistic FP16 `POLYSES1` Blobs × 3 on `/opt/dlami/nvme`) | Measured Result |
|---|---|
| Hot RAM `get` latency | **`0.282 ms`** (`0.320 ms` at 16 MiB) |
| Longest-prefix lookup (`find_longest_prefix`) | **`0.567–2.380 ms`** |
| RAM → NVMe demotion (`zstd -3 -T0` + atomic `fsync` + `os.replace`) | **`331.91 ms` (`192.8 MiB/s` avg; `339.2 MiB/s` / `188.68 ms` peak)** |
| NVMe → RAM cold promotion (`zstd -d -T0` + SHA-256 verify + RAM insert) | **`395.48 ms` (`161.8 MiB/s` avg; `304 MiB/s` peak)** |
| Compression Ratio (`zstd -3 -T0` on FP16 KV / Messages JSON) | `1.18×` realistic FP16 KV / `2.60×` messages JSON (`54.42 MiB` from `64.00 MiB`) |
| `zstd -1 -T0` vs `zstd -3 -T0` on real 16K `POLYSES1` (`579.29 MiB`) | `466.92 MiB` (`1.241×`, `1,214 MiB/s`) vs `465.88 MiB` (`1.243×`, `1,088 MiB/s`) — identical ratio, `-1` is ~30% faster |

---

## 5. End-to-End Real-Model Benchmarks (200.2 GB Q4 & 240.8 GB Q5)

### 5.1 Decode Optimization Progression & Latency Breakdown (`UD-Q4_K_XL`, 256 Tokens)

Tested on `coding_short.tok` (C++20 lock-free SPSC ring buffer) and `reasoning_zh.tok` (Traditional Chinese CRT derivation + H100 architecture analysis) with `--vram-reserve-mib 640`:

| Configuration | C++20 Code (`tok/s`) | Chinese Math (`tok/s`) | Best Latency (`ms/tok`) | Speedup vs. Baseline | Peak GPU Power | Quality Verification |
|---|---:|---:|---:|---:|---:|---|
| **Upstream Baseline** (`build-baseline`) | `16.46` | — | `60.75 ms` | `1.00×` | ~115 W | Lossless reference (10,712 graph drops) |
| **H100 100% Exact Lossless** (Default) | **`25.77`** | **`28.05`** | `35.65 ms` | **1.70×** | `193.4 W` | 100% bit-exact; CRT `n = 23` verified |
| **H100 `--moe-budget 1 --moe-guarantee 1`** (0 relax) | **`62.57`** *(cold)* | — | `15.98 ms` | **3.80×** | — | Clean C++20 SPSC implementation |
| **H100 `--fast` Conservative** (`b=1, g=1, 2:0.5`) | `70.05–78.46` | `71.71–95.23` | `10.50 ms` | **4.8×–5.8×** | `327.3 W` | Clean C++20 + CRT `n = 23` verified |
| **H100 `--fast` Consolidated** (`b=1, g=0, 2:0.6`) | **`78.60–119.81`** | **`88.88–105.35`** | **`9.49 ms`** | **4.8×–7.3×** | `353.6 W` | Clean C++20 + CRT `n = 23` verified |

#### Per-Token Latency Breakdown (`STRATA_H100_DECODE_PROF=1`)

| Pipeline Stage | 100% Exact (`28.05 tok/s`) | Conservative `--fast` (`95.23 tok/s`) | Consolidated `--fast` (`103.92 tok/s`) | Hardware Bottleneck & Engineering Notes |
|---|---:|---:|---:|---|
| **Total per-token latency** | **`35.65 ms`** | **`10.50 ms`** | **`9.62 ms`** | End-to-end GPU + CPU + sampling |
| 1. MTP Draft Block (`blk.45`) | `0.51 ms` (`0.50/call`) | `0.57 ms` (`0.50/call`) | `0.62 ms` (`0.48/call`) | All 288 draft experts pinned in HBM3 (4.08 GiB) + 2-bit Shortlist + CUDA Graph |
| 2a. GPU Compute (`bell_wait`) | `4.13 ms` (`0.282/ring`) | `3.15 ms` (`0.323/ring`) | `3.33 ms` (`0.343/ring`) | All 45 layers of KDA/DSA/HC/resident-MoE complete in only `3.3–4.1 ms/tok` |
| 2b. CPU Cold Experts (`bell_cpu`, 8C AVX2) | `29.02 ms` (`5.04 u/ring`) | `5.04 ms` (`1.28 u/ring`) | **`4.34 ms`** (`1.00 u/ring`) | `0.392–0.446 ms/uniq` (**87.4%** of 44.4 GB/s DDR4 peak) |
| 2c. `follow()` Swaps / Graph Re-record | `0.29 ms` / `0.00 ms` | `0.55 ms` / `0.00 ms` | `0.23 ms` / `0.00 ms` | `full_mirror_` = 0 D2H eviction stalls, 0 steady-state graph drops |
| 3. LM Head + Split-V `likeliest_h100` | `0.12 ms` | `0.08 ms` | **`0.08 ms`** | 132-SM Split-V argmax |
| 4. `keep()` + KDA Snapshot Restore | `0.02 ms` | `0.02 ms` | **`0.02 ms`** | `snap_places_ = 7` (reduced 75× from `2.25 ms`) |
| 5. `eval(t=1)` / Host Misc | `1.03 ms` | `0.01 ms` | `0.01 ms` | Eliminated wasteful `t=1` fallback |

> **Why Decode Averages ~115–133 W While Prefill Reaches 584–651 W:** Because the entire 45-layer GPU forward pass finishes in just `3.3–4.1 ms/tok`, the H100 spends **45%–81%** of solo decode time idling at `bell_add` waiting for the 8-core EPYC CPU to stream cold expert weights from 172–210 GiB host RAM at `38.8 / 44.4 GB/s` (**87.4%** of physical DDR4 peak). Once compute dominates (long prefill), H100 utilization hits **98%–100%** and power scales immediately to **550–651 W**.

---

### 5.2 Long-Context Prefill & 1M-Context Scaling (`UD-Q4_K_XL`, Single H100 80GB)

#### Exact Lossless vs. `--fast` Prefill Progression (Pre-WGMMA & Post-WGMMA)

| Mode & Prompt Length | `read()` Throughput | End-to-End `prompt_ms` | Speedup vs. Baseline | GPU Power (Avg / Peak) | GPU Util |
|---|---:|---:|---:|---:|---:|
| **Baseline** `16,384 tok` (`pb=1024`) | — | `118.3 tok/s` (`138.5 s`) | `1.0×` | `169.0 W` / `242.6 W` | `100.0%` |
| **H100 100% Exact** `24,576 tok` (`pb=4096`) | `2,501.7 tok/s` | `2,432.4 tok/s` | **20.6×** | `418.6 W` / `455.5 W` | `97.8%` |
| **H100 100% Exact** `32,768 tok` (`pb=4096`) | **`3,300.7 tok/s`** | **`3,155.2 tok/s`** | **26.7×** | `518.5 W` / `556.4 W` | `99.1%` |
| **H100 100% Exact** `49,152 tok` (single-pass 64K) | **`3,593.8 tok/s`** | **`3,524.1 tok/s`** | **29.8×** | `543.6 W` / `576.9 W` | **`100.0%`** |
| **H100 `--fast` (Pre-WGMMA)** `32K / 64K` | `4,110.6 / 4,159.5 tok/s` | `3,979.9 / 3,849.7 tok/s` | **33.6×** | `549 W` / `584 W` | `99.6%` |
| **H100 `--fast` + WGMMA + BF16 TC** `64K` (Cold / Warm) | **`5,291.4 / 5,579.0 tok/s`** | **`4,813.5 / 4,982.3 tok/s`** | **42.1×** | — | `100.0%` |

#### Full 1,048,000-Token (1M) Context Scaling (`--max-context 1048576 --kv-whole --fast`, `UD-Q4_K_XL`)

| Context Size | Prompt Tokens | Prefill Speed | Decode Speed (256 tok) | Latency (`ms/tok`) | MTP `/call` | `bell_wait` `/ring` | `bell_cpu` `/uniq` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Short (Chinese Math)** | `300` | — | **`105.35 tok/s`** *(wall `105.66`)* | **`9.49 ms`** | `0.49 ms` | `0.342 ms` | `0.410 ms` |
| **Short (C++20 SPSC)** | `227` | — | `79.59 tok/s` *(incl. 1st graph)* | `12.56 ms` | `0.51 ms` | `0.323 ms` | `0.406 ms` |
| **64K Context** | `65,536` | `4,159.5 tok/s` *(pre-WGMMA)* | **`82.52 tok/s`** *(was `51.06`, +61.6%)* | `12.12 ms` | `0.52 ms` | `0.340 ms` | `0.406 ms` |
| **256K Context** | `262,144` | **`3,895.2 tok/s`** (`67.3 s` e2e) | **`83.86 tok/s`** *(wall `84.26`)* | `11.92 ms` | `0.53 ms` | `0.343 ms` | `0.406 ms` |
| **Full 1M Context** | **`1,048,000`** | **`3,420.5 tok/s`** (`5m 06s`, `4,144→2,946`) | **`87.44 tok/s`** *(wall **`88.32`**)* | **`11.44 ms`** | **`0.57 ms`** | **`0.364 ms`** | **`0.408 ms`** |

- **1M Resource Envelope:** Active average power **`572.8 W`**, peak **`650.6 W`**, GPU utilization **`100.0%`**, peak VRAM **`80,953 / 81,559 MiB` (0 OOM)**. Scaling from `300` → `1,048,000` tokens (3,500×) added only **`+0.022 ms/ring`** (~0.9 ms/window) to decode!

---

### 5.3 Head-to-Head True-BF16 `UD-Q4_K_XL` vs. `UD-Q5_K_XL` × `FP16` vs. `Q8_B8` KV

#### Matrix 1 — Controlled 1M `--kv-whole` Baseline Comparison (Prior to Q5 Full-Mirror & WGMMA Wave)

| Model + KV (`--max-context 1048576 --kv-whole`) | Mode | VRAM Experts | Code Decode (256t) | ZH Decode (256t) | 64K Prefill | 64K Decode (128t) | Host RSS / Min Avail | Peak Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **True-BF16 `UD-Q4_K_XL` + `FP16`** | `--fast` | `3,718 / 12,384` | **`119.81 tok/s`** | `82.37 tok/s` | `2,914.6 tok/s` | `75.00 tok/s` | `175.0 / 65.3 GiB` | `544.1 W` |
| **True-BF16 `UD-Q4_K_XL` + `Q8_B8`** | `--fast` | **`4,033 / 12,384`** (`+315`) | `113.03 tok/s` | **`83.81 tok/s`** | `2,905.8 tok/s` | **`79.30 tok/s`** | `175.0 / 65.7 GiB` | `539.7 W` |
| **True-BF16 `UD-Q5_K_XL` + `FP16`** | `--fast` | `3,063 / 12,384` | `71.04 tok/s` | `69.19 tok/s` | `2,746.6 tok/s` | `50.84 tok/s` | `186.7 / 53.8 GiB` | `535.2 W` |
| **True-BF16 `UD-Q5_K_XL` + `Q8_B8`** | `--fast` | **`3,322 / 12,384`** (`+259`) | **`77.11 tok/s`** | `59.23 tok/s` | `2,700.4 tok/s` | `49.44 tok/s` | `182.6 / 57.4 GiB` | `541.9 W` |
| **True-BF16 `UD-Q4_K_XL` (`fp16` / `q8_0`)** | Exact | `3,718` / `4,033` | `15.69` / `15.89` | `18.17` / `18.17` | `2,180` / `2,256` | `17.25` / `16.58` | `175.0 / 65.3 GiB` | `545.4 W` |
| **True-BF16 `UD-Q5_K_XL` (`fp16` / `q8_0`)** | Exact | `3,063` / `3,322` | `10.88` / `12.42` | `14.20` / `13.79` | `1,520` / `1,533` | `10.84` / `10.61` | `186.9 / 54.0 GiB` | `461.8 W` |

#### Matrix 2 — Q5/Q4 Optimization Wave (Full Mirror 24 GiB + `end_read_h100` + AVX2 `Q8_0` + `sm_90a` WGMMA + Dense BF16 TC + `pb=4096`)

| Metric (1M `--kv-whole --fast`) | Q5 (`--kv q8_0`) **Before → After** | Q5 (`--kv fp16`) **After** | Q4 (`--kv q8_0`) **Before → After** |
|---|---|---|---|
| **Cold-Start 64K (1st req)** | `SIGSEGV` Crash → **PASS (`RC=0`)** | **PASS (`RC=0`)** | `pingpong=OFF` at `pb=4096` → **PASS (`RC=0`)** |
| **42-Layer Ping-Pong** | `OFF` (`blk.44` `3100>3094`) → **`ON (42L)`** (`pb=1K/2K/4K`) | **`ON (42L)`** | `OFF` (`pb=4096`) → **`ON (42L)`** (`pb=2K/4K`) |
| **64K Prefill `read()` (Cold / Warm)** | `~2,718` (`pb=1K`) / `3,365` (`pb=4K`) → **`4,965.4 / 5,333.2 tok/s`** (**+83%–96%**) | **`5,025.5 tok/s`** (Cold) | `~3,600` → **`5,291.4 / 5,579.0 tok/s`** |
| **64K Prefill e2e `prompt_ms`** | `~2,500` → **`4,501.6` (Cold) / `4,777.6 tok/s` (Warm)** | **`4,547.4 tok/s`** (Cold) | `~3,300` → **`4,813.5` (Cold) / `4,982.3 tok/s` (Warm)** |
| **64K Decode (`128 tok`)** | `51.2 tok/s` (`2,501 ms`) → **`70.2 tok/s` Warm** (`1,822 ms`, **+37%**) | **`72.7 tok/s`** (`1,760 ms`, **+42%**) | `86.0` → **`90.4 tok/s` Cold** (`1,416 ms`) |
| **`DECODE_PROF` `follow` / `bell_wait`** | `414.0 ms` `[727 swaps]` / `931.0 ms` → **`5.5–6.9 ms` `[86–98]` / `588–680 ms`** | **`5.4 ms` / `639.7 ms`** | `5.5 / 569 ms` → **`4.6 / 548.4 ms`** |
| **`PF_PROF` `widen+carry` / `pp_launch`** | `1,007 ms` / `926 ms` → **`31.4 ms` / `17.5 ms`** (**−1,884 ms**) | **`38.2 ms` / `16.8 ms`** | **`30.0 ms` / `14.7 ms`** |
| **`PF_PROF` `dense(0..2)` / `blk.4` / `blk.35`** | `~1,100` / `364.7` / `673 ms` → **`364.4–650.6` / `250.9–261.4` / `344.1–347.1 ms`** | **`632.1` / `268.6` / `328.9 ms`** | **`315.4–558.0` / `224.4–250.0` / `311.5–332.1 ms`** |
| **VRAM Experts (load → decoded)** | `3,118 → 3,400` (`54.0 → 58.6 GiB`) | `2,859 → 3,142` (`49.5 → 54.1 GiB`) | `3,786 → 4,130` (`54.0 → 58.7 GiB`) |
| **Min Host `MemAvailable`** | **`26.68 GiB`** (`>= 16 GiB` PASS) | **`26.39 GiB`** | **`64.50 GiB`** |

---

### 5.4 Live Production Serving Telemetry (`UD-Q5_K_XL`, `0.0.0.0:8765`)

Captured from real multi-turn agentic/coding workloads logged in `/opt/dlami/nvme/redsnow_serve/engine.log.prev` (solo mode, `--kv-whole`) and `/opt/dlami/nvme/redsnow_serve/engine.log` (`--batch 4 --batch-mtp`, VMM dynamic KV up to 1M, `max_tokens_cap = 32000`, `27–29 GiB` free OS RAM):

- **Dynamic VMM KV Expert Gain (Removing `--kv-whole` while keeping `--max-context 1048576`):** Increased VRAM-resident Q5 experts from `2,864` (`49.5 GiB`) → **`3,485–3,776` (`~60.3–65 GiB`, +621 to +912 resident experts!)** with `29 GiB` free OS RAM.
- **Production Long-Context Prefills (`>= 4,096` tokens read, `resident_r=ON, wgmma=ON`):**
  - `engine.log.prev` (44 long prefills): Peak **`4,815.6 tok/s`** (`120,562` tok in `25.04 s`), `4,808.6 tok/s` (`117,537` tok in `24.44 s`), `4,751.9 tok/s` (`94,863` tok in `19.96 s`), `4,584.0 tok/s` (`89,485` tot = `41,467` reused + `48,018` read in `10.48 s`).
  - `engine.log` (35 long prefills under `--batch 4`): Peak **`4,383.2 tok/s`** (`32,768` read in `7.48 s`), **`4,339.5 tok/s`** (`65,536` read in `15.10 s` on a `137,900`-token conversation), **`4,028.9 tok/s`** (`55,146` tok in `13.69 s`), **`3,372.1 tok/s`** (`25,747` tok in `7.64 s`).
- **Production Sustained Solo MTP Decodes (`>= 50` tokens generated, warm expert cache):**
  - *Pre-Plan A (`--fast`, greedy `temp=0`)*: Normal non-looping turns ran **`77–158 tok/s`** (e.g., `179.9 tok/s` at `139,990` context, 94.7% MTP; `148.9–158.4 tok/s` medians across `engine.log` and `engine.log.prev`). Note that isolated extreme bursts of **`220–247.9 tok/s`** with `99.6%–100.0%` MTP acceptance (`24K–64K` tokens, `99.7%` VRAM hit) were subsequently diagnosed as greedy repetition-loop attractors (see Section 6, Item 13) and should not be conflated with normal non-looping decode throughput.
  - *Post-Plan A (`--moe-budget 2 --moe-guarantee 1`, lossless prefill, `temperature=0.7, top_p=0.95, presence_penalty=0.3, penalty_last_n=128`, `reasoning_loop_recovery="stop"`)*: **`0 / 407`** 32K repetition loops (`0` loop-brake triggers required), solo decode median **`47.9 tok/s`** (range `22.4–82.6 tok/s`, genuine `50%–81%` MTP acceptance). Under heavy 15-way concurrent load (4 active + 11 queued), unbounded `--moe-guarantee 1` expanded to `5–7` cold experts/layer (`12–18 tok/s` batch) and lossless prefill doubled scan time (`7.5 s → 15.3 s`), motivating strict-cap `guarantee=0` + `prefill-keep` alongside the anti-loop sampling config for high-concurrency deployments.

### 5.5 Concurrent Serving (`--batch 4 --batch-mtp`) & Calibrated Dual-Bus Prefill (`UD-Q5_K_XL`)

| Scenario | Before Fix | After Fix | Key Mechanism |
|---|---|---|---|
| **Single active slot inside `--batch 4`** | `13.3–16 tok/s` (8C CPU 93%) | **`~49 tok/s`** (**3.7×**) | Fixed `route_budget_h100()` `rows == 1` bypass (`hibana_opt.cu:2781`) + `--batch-mtp` |
| **2 concurrent slots decoding** | `~60 tok/s` (`30 + 30`, no MTP) | **`~77+ tok/s`** (`38 + 39`, climbing w/ warmup) | Enabled `Glm5Next::rows_snaps() = true` (`--batch-mtp`) + `draft_rows_of` `ev_hr_` fix |
| **3 concurrent slots decoding (incl. `137.9K` ctx)** | Serialized / timeout | **`~100 tok/s`** (`29 + 36 + 35`) | Shared expert reads + per-slot KDA rollback snapshots |
| **Return to solo 8-token MTP after concurrency ends** | Permanently locked in batch | **`87 ms` seamless switch** (`325/326` reused, 92.9% hit, up to `219.5 tok/s`) | Advertised `slot_cache=1` in `main.cpp:1114` + raised `SOLO_AGAIN_MAX: 2 → 64` |
| **Concurrent long prompt admission (`BYIELD`)** | `4,096` tok/slice (~8× redundant PCIe scans) | **`32,768` tok/slice** (`55K` @ `4,028.9 tok/s`, **7–8× faster**) | Offloaded MoE `piece_calls = kPiece` in `main.cpp:1314-1318` |
| **Calibrated Dual-Bus CPU+GPU Prefill (`1K–4K` tok)** | `7.1–7.5 s` (CPU idle) or `13.8 s` regression @ 7.9K (`cpu=12%`) | **`6.19 s`** @ `1,997` tok (`cpu=13%`); **`0%` CPU** above `4K` | Empirical 8C AVX2 curve `p = 100/(100 + 0.33*all)` + single-call Ping-Pong (`1K..4K`) |

---

## 6. Bottlenecks Encountered, Root Causes & Fixes

### 1. Missing Hopper `sm_90`/`sm_90a` CMake Support & Outdated System CMake
- **Symptom:** System `/usr/bin/cmake` (`3.22.1`) rejected `cmake_minimum_required(VERSION 3.24)`, and `engine/cmake/backends/cuda.cmake` defaulted `CMAKE_CUDA_ARCHITECTURES` to `120` (Blackwell) only, omitting `sm_90`/`sm_90a`. `native_mmvq.cu` lacked `sm_90` tuning tables and fell back to RTX 3060/5070 tables.
- **Root Cause:** Upstream PolyStrata targeted consumer RTX 30/40/50 GPUs (`[75, 80, 86, 89, 120]`), not Hopper H100.
- **Fix:** Installed isolated `cmake==4.4.3` and `ninja==1.13.2` via `uv tool install`; added `sm_90`/`native` detection in `cuda.cmake`, an isolated `-arch=sm_90a` `OBJECT` target for `wgmma_moe_h100.cu` in `strata_poly.cmake`, and measured `sm_90` IL tables (`dev_class() == 4`) in `native_mmvq.cu`.
- **Impact:** Clean zero-error Hopper release builds with native `sm_90`/`sm_90a` SASS, PDL, Clusters, and WGMMA enabled; `native_mmvq_il` gained `1.09×–1.46×` immediately.

### 2. Whole-Pass CUDA Graph & Hopper PDL Disabled by Host-`pos` DSA Layers
- **Symptom:** Baseline `strata-poly` suffered **`10,712` graph drops** during a single 256-token decode, leaving whole-pass graphs and `whole_pdl()` inactive on GLM-5.3-Flash.
- **Root Cause:** The 11 DSA layers read context position `pos` as a host scalar argument (`L.fixed = false`), invalidating captured CUDA graphs on every step.
- **Fix:** Implemented device-pointer `*_at` (`const long long* at`) kernels in `dsa_h100.cu` (`idx_store_at`, `idx_pool_at_f16`, `idx_score_at`, `idx_select_at`, `dsa_attend_decode_at`) handling dense, boundary-straddling, and sparse tokens in one graph, and set `L.fixed = true` across all 45+1 layers in `glm5next.cpp`.
- **Impact:** Steady-state graph drops fell from **`10,712 → 0`**, unlocking whole-pass CUDA Graphs + Hopper PDL and speeding up 11-layer DSA decode/verify by **`2.5×–9.8×`**.

### 3. AMD EPYC 7R13 16-SMT Thrashing & Per-Layer Atomic/Barrier Overhead
- **Symptom:** CPU cold-expert execution took `0.851 ms/uniq` at 16 threads (`31.78 tok/s` under `--fast`), achieving well under the DDR4 memory ceiling.
- **Root Cause:** On 8-physical-core Zen 3, 16 SMT threads thrashed shared L1d/L2 caches on streaming weight reads; meanwhile generic `cpu_experts` incurred 2 threadpool barriers + ~300 `fetch_add` atomics per layer and hopped across 5.5 MiB expert matrices every 4 rows during down-projection.
- **Fix:** Added 1:1 `pthread_setaffinity_np` pinning on physical cores `0..7` (defaulting to 8 threads) and wrote specialized `cpu_experts_glm5()` exploiting `8 cores == 2048 / 256 = 8 Q8_K superblocks` for **0 atomics**, a **single spin barrier**, L1d-fused 256-row `Q8_K` quantization, and outer-expert down-projection streaming, plus `STRATA_PIN_YMM` in `dot_avx2.cpp` to eliminate GCC 11.4 register spills.
- **Impact:** Cold-expert latency dropped **`0.851 → 0.406 ms/uniq`** (`37.4–38.8 GB/s` = **84.3%–87.4%** of EPYC's `44.4 GB/s` DDR4 peak), propelling `--fast` decode past 60 TPS (`31.78 → 78.20+ tok/s`).

### 4. 45-Layer KDA Replay in `keep()` (`2.25 ms/tok`)
- **Symptom:** `keep() + draft_rows` consumed `2.25 ms/tok` (9.9% of total `--fast` decode time).
- **Root Cause:** `snap_places_` was capped at `3`, forcing a full 45-layer recomputation to reconstruct KDA recurrent state whenever a speculative verify window accepted 2, 4, or 6 tokens.
- **Fix:** Raised `snap_places_ = window - 1` (`7`, costing 582 MiB HBM3) in `engine.cpp` together with sparse `uint64_t snap_bits` in `kda_mma.cu`.
- **Impact:** `keep()` latency dropped from **`2.25 ms/tok → 0.02 ms/tok`** (**75× faster**).

### 5. `blk.44` Ping-Pong Staging Overflow Silently Disabling All 42 Layers
- **Symptom:** Early long-context Q4 prefill plateaued at `1,825 tok/s` (32K) despite marginal GPU compute rate of `5,185 tok/s`, revealing a ~10.2 s serialized PCIe intercept; on Q5 and Q4 `pb=4096`, `pingpong` silently flipped `OFF`.
- **Root Cause:** `widen_stage()` estimated tail expert eviction via the heuristic `unc + 68`, underestimating `blk.44` (`283` vs `288` actual experts → `3,100 > 3,094 MiB` on Q5, `2,474 > 2,382 MiB` on Q4 `pb=4096`), which triggered the safety guard disabling DMA/compute Ping-Pong overlap across all 42 layers.
- **Fix:** Computed exact per-trade-class `tail_cached` counts in `widen_stage()` (`engine.cpp`), added a tail-eviction guard for `il >= hi_ - 12`, raised virtual `default_read_mib` (`9,728 → 14,336 MiB`), and printed `pingpong=ON/OFF` telemetry.
- **Impact:** Enabled **`pingpong=ON (42 layers)`** across `pb=1024/2048/4096` for both Q4 and Q5, boosting prefill from **`1,825 → 3,594 tok/s`** (Exact) and **`4,965–5,579 tok/s`** (`--fast` + WGMMA).

### 6. Q5 64K Cold-Start `SIGSEGV` Crash (4-Link Failure Chain)
- **Symptom:** First 64K request on a cold-started Q5 engine crashed with `SIGSEGV` / `EOF during GEN`.
- **Root Cause:** Four interacting conditions: (1) On Q5 with `!full_mirror_`, `end_read()` skipped draining `refill_`, leaving `blk.43/44` with `0` cached experts; (2) `route_budget_1blk_kernel` (`moe_cold_cap=1`) padded duplicate expert IDs with `w = 0.0f`; (3) `bell_ring_kernel` queued zero-weight duplicates to CPU; (4) `cpu_experts_glm5()` overflowed its fixed `kUses = 8` stack array.
- **Fix:** Filtered `w[k] == 0.0f` in `bell_ring_kernel` (`kernels.cu`), structurally split duplicate runs `> kUses = 8` in `cpu_experts_glm5()` (`cpu_experts.cpp`), and introduced unified `end_read_h100()` (`engine.hpp`/`.cpp`) to coalesce sync + `grow_cache` + synchronous `fill_now()` whenever `!mirror_of_.empty() && !refill_.empty()`.
- **Impact:** Eliminated cold-start crash completely (`PASS RC=0`, `0` memcheck errors).

### 7. Q5 64K Decode PCIe Contention & `Q8_0` CPU Fallback
- **Symptom:** Q5 64K decode ran at only `51.2 tok/s` (`2,501 ms`) vs Q4's `86.0 tok/s` (`1,488 ms`) — `76%` (`+770.5 ms`) of the `+1,013 ms` gap was in `follow()` (`414.0 ms / 727 swaps`) and `bell_wait` (`931.0 ms / 0.482 ms/ring`), not GPU compute.
- **Root Cause:** `full_mirror_` required `36 GiB` free host RAM; Q5 (`213 GiB` experts on `243 GiB` free) missed by 6 GiB, disabling full mirror so ~640 experts evicted during prefill streamed back via background `kick_refill()` during decode, fighting doorbell transfers on the 14.27 GB/s PCIe bus and causing D2H writebacks on every swap. Additionally, `cpu_experts_glm5()` did not handle `d_type == Q8_0`, falling back to slow generic CPU code on Q5's `blk.11, 12, 44`.
- **Fix:** Safely lowered the `full_mirror_` headroom threshold `36 → 24 GiB` in `engine.cpp` (preserving `26.4–28.3 GiB` free RAM, well above the `16 GiB` OS reserve) and implemented bit-exact native AVX2 `rows_q8_0_q8_0<R>` in `dot_avx2.cpp` + `cpu_experts_glm5()` (`cpu_experts.cpp`).
- **Impact:** Q5 64K decode jumped **`51.2 → 70.2–72.7 tok/s` (+37%–42%)**; `follow()` dropped **`414.0 → 5.4–6.9 ms`**, `bell_wait` dropped **`931.0 → 588–640 ms`**, and `widen+carry+pp_launch` dropped **`1,933 → 48.9 ms` (−1.88 s)**.

### 8. Hopper `sm_90a` WGMMA Missing Proxy Fence → `NaN` → Router OOB `288` → Sticky CUDA Crash
- **Symptom:** Under sustained Q5 production load, prefill intermittently produced `NaN`, triggering `draft: an illegal memory access was encountered` and permanently poisoning the CUDA context (`cudaMemGetInfo: an illegal memory access`).
- **Root Cause:**
  1. `wgmma_f16_moe_kernel` (`wgmma_moe_h100.cu`) wrote shared memory via the **generic proxy** (`st.shared`, `cp.async`) and consumed it via Hopper's **async proxy** (`wgmma.mma_async`) without `fence.proxy.async.shared::cta`. In standalone testing, **49/49 iterations** exhibited non-deterministic SMEM corruption (up to `856,023` float diffs per call) and occasional FP16 `NaN`/`Inf`.
  2. All 4 GPU router kernels (`hibana_opt.cu`, `kernels.cu`) initialized `at = n_expert (288)`; on `NaN` logits, they wrote `288` into `ids`, causing an out-of-bounds read on `d_slots_[46 * 288]` in draft layer `blk.45`.
  3. Secondary concurrency hardening uncovered missing `ev_slots_pin_` sync on async pinned H2D in `card_moe()`, shared `draft_graphs_[4]` across sequences, and unrecovered sticky CUDA errors in `main.cpp --serve`.
- **Fix:** Added `wgmma_proxy_fence()` (`fence.proxy.async.shared::cta`) before `__syncthreads()` in both prologue and K-loop of `wgmma_f16_moe_kernel`; clamped all 4 GPU router kernels strictly to `[0, n_expert - 1]`; added `ev_slots_pin_`, per-`Seq` `draft_graphs_[4]`, extended `ev_hr_` to cover `h_at_`, and exited cleanly (`return 1`) on sticky CUDA errors so `server.py` auto-restarts.
- **Impact:** Standalone WGMMA determinism improved from **`49/49` corrupted → `0/50` NaN and `0/49` diffs (100% bit-exact)** across all 7 test shapes; passed **42/42** real-Q5 stress requests, `compute-sanitizer` **0 errors**, and 18h+ zero-error production uptime.

### 9. VMM `carry_take(need, need)` Permanently Locking Virtual Reserve (`resident_r=OFF`)
- **Symptom:** Production 36.8K and 83.7K prompts dropped to `1,278–1,369 tok/s` (`28.8 s` and `61.1 s`) with `resident_r=OFF`, even though 64K benchmarks hit `4,500+ tok/s`.
- **Root Cause:** `Engine::read()` called `carry_take(need, need)`. The first short prompt after server boot permanently froze `carry_map_.reserved` at a tiny size, forcing all subsequent 32K–84K prompts to spill residuals over host PCIe.
- **Fix:** Changed `carry_take(need, need)` → `carry_take(need, 4 GiB)` (`engine.cpp` — virtual reservation consumes zero physical VRAM until committed) and extended `--fast` `keep=55%` masking to single-batch `64..4096` incremental prefills.
- **Impact:** Restored `resident_r=ON` across all prompt sizes: **`83.7K` (`61.1 s`, `1,369 tok/s`) → `90.1K` (`20.5 s`, `4,390.7 tok/s`)** and **`120.6K` (`25.0 s`, `4,815.6 tok/s`)** — a **3.2×–3.5×** production prefill speedup.

### 10. HTTP/1.0 SSE `CLOSE-WAIT` 300s Hang Over Reverse SSH Tunnel
- **Symptom:** OpenAI `/v1/responses` streams hung for `307 s` until `undici` `bodyTimeout` over a reverse SSH tunnel, accumulating `CLOSE-WAIT` sockets.
- **Root Cause:** `server.py` served SSE over `HTTP/1.0`, relying on TCP `FIN` to terminate streams; `/v1/responses` omits `data: [DONE]`, and intermediate tunnels/proxies delayed half-close EOF propagation.
- **Fix:** Upgraded `server.py` SSE responses for `HTTP/1.1` clients to `Transfer-Encoding: chunked` with explicit `0\r\n\r\n` terminator across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
- **Impact:** Zero SSE hangs over proxies/tunnels; `197/197` Python server tests (`test_responses`, `test_chunked_body`, `test_stop_holdback`, `test_models`, `test_parallel`) PASS.

### 11. Uncalibrated Dual-Bus CPU Share & Single-Call Ping-Pong Bypass
- **Symptom:** Enabling Dual-Bus CPU+GPU prefill with a flat CPU share regressed a `7,896`-token prompt to `13.8 s` (`cpu=12%`), while `1,024..4,096`-token single-batch prompts (`n_calls == 1`) bypassed H100 Ping-Pong entirely.
- **Root Cause:** 8-core AVX2 compute scales linearly with token count (`~0.33 * all * p ms/layer`), exceeding the ~100 ms/layer PCIe transfer window whenever `all * p` grows too large; meanwhile Ping-Pong required `n_calls > 1`.
- **Fix:** Enabled `h100_single_pp` for `1,024..4,096` tokens and calibrated `--fast` Dual-Bus share in `engine.cpp` to `p = 100 / (100 + 0.33 * all)` for `all <= 4096` (`1K→22%`, `2K→13%`, `4K→6%`) and `0%` (100% GPU WGMMA) above `4,096` tokens.
- **Impact:** Medium incremental prefills improved to **`6.19 s` at `1,997` tokens** (`cpu=13%`, down from `7.1–7.5 s`) with zero large-prompt regressions.

### 12. Multi-Request `--batch 4` Throughput Collapses (`BYIELD`, `rows == 1` Budget Bypass, Missing `--batch-mtp` & `slot_cache=1`)
- **Symptom:** Under `--batch 4`, (a) concurrent long prompt admission ran 7–8× slower, (b) a single remaining slot in batch mode collapsed to **`13.3–16 tok/s`** (93% 8C CPU), (c) 2-slot decode capped at `~60 tok/s` (`30 + 30`), and (d) long sessions never returned to solo 8-token MTP (`~220 tok/s`).
- **Root Cause:**
  1. `main.cpp` sliced `BYIELD` prompts to `1` call (`4,096` tok), rescanning all 42 PCIe expert layers 8× per 32K chunk.
  2. `hibana_opt.cu:2781` gated `route_budget_h100()` on `(rows > 1)`, causing single-row steps (`rows == 1`) to bypass `--moe-budget 1` and dump 4–6 cold experts/layer onto CPU (`75 ms/step`).
  3. `Glm5Next` omitted `rows_snaps() = true` (leaving `--batch-mtp` disabled) and `draft_rows_of()` wrote `h_at_` before waiting on `ev_hr_`.
  4. `main.cpp` `INFO` omitted `slot_cache=1` (preventing `server.py` from ever re-entering solo mode) and `server.py` capped `SOLO_AGAIN_MAX = 2`.
- **Fix:** Set `piece_calls = kPiece` (`32,768` tok) for offloaded MoE in `main.cpp:1314-1318`; changed `hibana_opt.cu:2781` to `(rows > 1 || guarantee == 0)`; enabled `rows_snaps() = true` in `glm5next.hpp` + moved `ev_hr_` sync before `h_at_` write in `draft_rows_of()`; printed `slot_cache=1` in `main.cpp:1114`; raised `SOLO_AGAIN_MAX = 64` in `server.py:2124`.
- **Impact:** Single-slot batch jumped **`13.3 → 49 tok/s` (3.7×)**; 2-slot reached **`~77+ tok/s`**; 3-slot (incl. `137.9K` ctx) reached **`~100 tok/s`**; concurrent 55K prefill hit **`4,028.9 tok/s`**; remaining solo request switched back to solo MTP in **`87 ms`** (`325/326` reused, up to **`219.5 tok/s`**).

### 13. Long-Context Repetition Loops Under Greedy `--fast` (`relaxed_accept` + `use.lookup` Interaction & Missing Model-Card Sampling)
- **Symptom:** On long agentic coding sessions (`10K–171K` context), `56 / 100` requests under `--fast` + greedy decoding entered infinite phrase repetition loops across `thinking`, `answering`, and `tool_call` phases (`32,000` tokens at `98%–99.7%` VRAM hit and `99.9%` MTP acceptance).
- **Root Cause:** Four compounding factors: (1) Clients omitted sampling parameters and `strata-poly` skipped model-card defaults, forcing greedy `temperature = 0` with zero penalties instead of the model's `generation_config.json` (`temperature = 0.7, top_p = 0.95`); (2) `main.cpp:626` did not exclude `use.lookup` (n-gram copy drafting via `repeats.propose`) from `--relaxed-accept 2:0.6`, allowing rank-2 copied tokens to override the main model's argmax; (3) `--moe-budget 1 --moe-guarantee 0` starved cold experts once a repeated phrase's experts became VRAM-hot, creating a fixed-point loop attractor; (4) `reasoning_loop_recovery` defaulted to `False` and only checked `reasoning` (not `answering` or `tool_call`).
- **Fix:** Guarded `allow_relaxed` with `&& !use.lookup` (`main.cpp:626`), unified single-row budgeted routing (`hibana_opt.cu:2781`), extended calibrated Dual-Bus CPU+GPU prefill to lossless `<= 4,096`-token reads (`engine.cpp:9883-9888`), added an all-phase periodic token-ID loop brake (`period 2..96` over 512 trailing tokens) in `server.py:6977-6984`, and configured official sampling (`temperature=0.7, top_p=0.95, presence_penalty=0.3, penalty_last_n=128`) + `reasoning_loop_recovery="stop"`.
- **Impact:** Repetition loops dropped from **`56 / 100` → `0 / 407`** live requests (`0` 32K loops, `0` loop-brake triggers required); `215 / 215` serve unit tests + targeted `640`-token periodic answering-loop brake test PASS; `compute-sanitizer` `0` errors. *(High-concurrency note: under 15-way concurrent load, unbounded `--moe-guarantee 1` expands cold experts to `5–7`/layer; keeping the anti-loop sampling + loop brake while capping cold experts with `--moe-guarantee 0` restores full batch throughput.)*

---

## 7. Evaluated & Rejected Optimizations (Empirical Negative Results)

Every optimization candidate was microbenchmarked and parity-tested on the target H100 before adoption. The following six approaches were explicitly evaluated and rejected based on empirical evidence:

| Candidate Approach | Empirical Measurement on H100 / Real RedSnow | Reason Rejected |
|---|---|---|
| **1. FP8 E4M3 `mma.m16n8k32` inside `i8_mma`** | `394.7` vs `390.4 TF` (+1%) on `Q8_0` with **2–3% rel L2 error**; **slower** on `Q4_K` (`231.1` vs `307.1 TF`) | Failed `< 5e-4` accuracy bar and lost speed on 4-bit weights; INT8 `mma.sync` remained bit-exact (and `sm_90a` WGMMA-FP16 later provided lossless 11-bit acceleration) |
| **2. 1D TMA (`cp.async.bulk` + `mbarrier`) for Quantized Row Strips** | **30%–50% slower** than warp-coalesced `cp.async` | Uniform single-thread TMA issue serialized 32-lane warp fetches on small `136–272 B` quantized strips |
| **3. `NJ=16, WR=64` Tile in `i8_mma`** | `Q8_0`: `177.7` vs `223.1 TF` (`8B` spill); `Q4_K`: **`66.9` vs `181.2 TF`** (`248B` stack / `728B` spill) | Strictly worse perimeter-to-area reuse (`320` vs `256`), cannot double-buffer inside 227 KB SMEM, and causes severe register spills vs. square `NJ=8, WR=128` |
| **4. Quantizing DSA Indexer Pool `B.pool` to `Q8_0`** | Deterministic 8K/16K parity collapsed **3×**: `64/64 → 21/64` (`code_8192`) and `63/64 → 22/64` (`code_16384`) | Tiny pool perturbations flip discrete top-512 pool-selection ties; keeping `B.pool` in native FP16 costs only `0.75 GiB` at 1M context (5.9% of KV) |
| **5. MSE Clipping, FP16 Attention Sinks & WHT-8 Rotation on `B.lat`** | `+0.000 dB` (MSE clip / sinks) and `+0.004 dB` (WHT-8); `q8_b8_sink16` dropped parity `199 → 121/256` | Post-RMSNorm `B.lat` is near-isotropic Gaussian (kurtosis `3.623`, sink SNR `48.036` vs normal `48.031 dB`); shrinking symmetric blocks to `Q8_B8` delivered `+2.64 dB` cleanly |
| **6. `zstd` Compression on `Q8_0` KV Blobs** | `1.038×` interleaved / `1.051×` planar (`~7.65 bits/byte` entropy) | Negligible 3.8%–5.1% space gain for heavy CPU cost; compacting zero-padded FP32 `B.pool` (`6.00 → 0.75 GiB` at 1M) yields an immediate lossless **8×** pool storage win |

---

## 8. Verification Matrix & Reproducibility

### 8.1 Comprehensive Verification Summary

| Verification Suite | Scope | Result |
|---|---|---|
| `test_dsa_h100` (standalone + graph replay) | Dense, straddle (`pos=2049`), sparse (`32K`), heavy-tie `idx_select_at`, `Q8_B8` FlashMLA | **ALL PASS** (`sel_diff = 0`, `Q8_B8` vs dequant-FP16 `0.00e+00`) |
| `test_kda_mma` (multi-arch `sm_80`+`sm_90`) | Prefill (`rows=32..4096`), Decode + sparse `snap_bits`, Conv1D, PDL+Graph | **100% PASS** (`0B` spill, `outRel <= 1.03e-6`) |
| `bench_i8_mma` + `poly_mmq_tiles_test` + `poly_mmq_k32_test` | 52 parity cases, `split_exact()`, 40/40 `sm_90` zero-spill check | **52/52, 48/48, 70/70 PASS** (`0` regressions across 106 shapes) |
| `mmvq_multi_parity`, `mmvq_il_parity`, `dense_i8_tc_test`, `pdl_parity`, `bench_native_mmvq` | All 12 grouped MoE formats, `sm_90` IL tables, 200× PDL replays, SwiGLU-clamp | **7/7 Suites PASS** (`148,480/148,480` bitwise equal) |
| `test_hibana_opt` | BF16 TC GEMM/GEMV, mHC fusion, `route_budget`, `likeliest`, `ShortlistHead2Bit` | **ALL PASS (0 failures)** (`256/256` shortlist top-1 exact) |
| `test_avx2_kquants 8` | `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` `x4` and `rows` kernels | **ALL PASS (`0` ULP, `0` bit diffs, `0` EVEX)** |
| Standalone `wgmma_moe_h100` determinism test | `Q5_K`/`Q6_K`/`Q8_0`, `MT=32/64/128`, 7 cases × 50 iterations | **`0/50` NaN, `0/49` diffs (100% bit-exact)** |
| `compute-sanitizer --tool memcheck --error-exitcode 1` | Synthetic GLM-5 (`FP16`/`Q8_B8` KV, VMM grow, `SAVE`/`RESTORE`, `--fast`, `--batch 4 --batch-mtp`) | **`ERROR SUMMARY: 0 errors`** |
| Synthetic GLM-5 `--check-batch 4 --batch-mtp` | Multi-slot speculative decode with 124 rollbacks vs. non-MTP batch | **100% token-identical** |
| Real-Q5 Stress Test | 42 requests (`64..4,096` tok, conversation park/restore) | **`42/42` PASS, `0` errors, `rc = 0`** |
| Python Server Test Suite (`terminal/serve/`) | `test_responses`, `test_models`, `test_parallel` (`54/54`), `test_chunked_body`, `test_stop_holdback` | **`197/197` PASS** |
| Tiered Context Storage (`tools/context_storage/`) | RAM/NVMe tiering, 16 GiB guard, longest-prefix, 3-day TTL, WAL recovery, `--serve` bridge | **`9/9` PASS (`2.485 s`)** |
| Live Production Soak (`0.0.0.0:8765`, Q5) | OpenAI `/v1/chat/completions`, `/v1/responses`, Anthropic `/v1/messages` | **18h+ uptime, 0 CUDA errors, 118+ sustained turns (`41–241.6 tok/s`)** |

### 8.2 Reproducible Build & Launch Commands

```bash
# 1. Build optimized H100 (sm_90 + sm_90a WGMMA) strata-poly
export PATH=/home/ubuntu/.local/bin:/usr/local/cuda/bin:$PATH
cmake -G Ninja -S /home/ubuntu/PolyStrata/engine -B /home/ubuntu/PolyStrata/engine/build-h100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=90 \
  -DSTRATA_PORTABLE=OFF
cmake --build /home/ubuntu/PolyStrata/engine/build-h100 --target strata-poly -j$(nproc)

# 2. Recommended 1M-Context Production Launch (UD-Q5_K_XL, VMM Dynamic KV, --batch 4 --batch-mtp)
/home/ubuntu/PolyStrata/engine/build-h100/strata-poly \
  --model /home/ubuntu/model/Blackfrost-AI/RED-SNOW-5.3-FLASH-UD-Q5_K_XL.gguf \
  --max-context 1048576 --kv fp16 --batch 4 --batch-mtp --fast \
  --conversation-cache-min-free-mib 16384 --serve

# 3. Maximum-Speed 1M-Context Solo Launch (UD-Q4_K_XL, Q8_B8 KV, --kv-whole)
/home/ubuntu/PolyStrata/engine/build-h100/strata-poly \
  --model /home/ubuntu/model/Blackfrost-AI/RED-SNOW-5.3-FLASH-UD-Q4_K_XL.gguf \
  --max-context 1048576 --kv-whole --kv q8_0 --fast --serve
```
