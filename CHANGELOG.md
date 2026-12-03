# PolyStrata H100 / Hibana Optimization Changelog

- **Base Upstream Commit**: `42e489d14` (`main` — *Merge PR 331: Inkling 2 on AMD: faster loop-controller and small products*)
- **Branch**: `h100-hibana-opt`
- **Target Hardware & Model**: NVIDIA H100 80GB HBM3 (`sm_90a`, Hopper) + AMD EPYC 7R13 (8C/16T AVX2),針對 **GLM-5.3-Flash / RED-SNOW-5.3-FLASH**（MoE 288 experts / top-8, MLA + DSA Dynamic Sparse Attention, KDA Key-gated Delta Attention, Hyper-Connections `hc=4`, MTP Draft Block）的 Q4_K / Q5_K / Q6_K / Q8_0 推論最佳化。
- **預設模式原則**：未加 `--fast` 時維持 **100% 精確無損（exact lossless）**；加速近似選項皆需透過旗標明確啟用（`--fast`、`--moe-budget`、`--relaxed-accept`、`--prefill-keep`、`--prefill-top`）。

---

## 一、參考來源（References）

本次修改主要參考以下專案、論文與硬體架構規格：

1. **Hibana (`https://github.com/sharar-project/hibana`, commit `739ee71`)**
   - Residency-aware MoE 冷專家預算路由（`--moe-budget` / `--moe-guarantee`，`route_budget_1blk_kernel`）
   - 放寬型 Speculative Decoding 驗收機制（`--relaxed-accept K:M`，`relaxed_rank_h100`）
   - Self-resetting Split-K INT8 Tensor Core GEMM（無額外 `cudaMemset`、確定性歸約順序、可進 CUDA Graph）
   - Hopper Programmatic Dependent Launch（PDL，`griddepcontrol.wait` / `griddepcontrol.launch_dependents`）
   - H100 2-bit Shortlist Draft Head（2-bit 粗篩 + Q8_0 精算重排）
   - Split-Plan & Multi-Stream Overlap `card_far_` 冷專家 PCIe 拉取重疊
2. **llama.cpp / GGML (`https://github.com/ggml-org/llama.cpp`, tag `b12859` / commit `aa631e0`)**
   - K-Quant (`Q4_K`, `Q5_K`, `Q6_K`) 與 `Q8_0` / `Q8_K` / `Q8_1` 區塊記憶體佈局與量化數學規格
   - MMQ（Matrix-Matrix Quantized）INT8 MMA 與 MMVQ（Matrix-Vector Quantized）dot-product 設計、MoE 權重總和下限（`2^-14 = 6.103515625e-5f`）
   - x86 AVX2 `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` 向量化點積與多列共享活化（shared-activation）排程技巧
3. **NVIDIA Hopper Architecture / PTX ISA 8.x / CUTLASS 3.x / FlashAttention-3**
   - `sm_90a` Warpgroup MMA（`wgmma.mma_async.sync.aligned.m64n{32,64,128}k16.f32.f16.f16`）與 128B Swizzle Shared Memory Descriptor
   - Generic Proxy（`st.shared`、`cp.async`）與 Async Proxy（`wgmma.mma_async`）之間的 `fence.proxy.async.shared::cta` 記憶體一致性模型
   - `cp.async.cg.shared.global.L2::cache_hint`（`L2::evict_first` / `L2::evict_normal`）與 H100 Persisting L2 Cache Window（`cudaAccessPropertyPersisting`）
   - Hopper Programmatic Dependent Launch（PDL）跨 kernel 重疊執行
4. **DeepSeek-V3.2 / FlashMLA & Dynamic Sparse Attention (DSA)**
   - Compressed-Pool Indexer（壓縮池索引 + APE bias + Top-K 稀疏塊選取）與 Split-KV FlashMLA 注意力核心設計
   - Native FP16 Indexer Pool 與 Split-Planar `Q8_B8`（per-8-elem FP16 scale）高精確度 MLA KV Cache 量化
5. **Kimi Delta Attention (KDA) / Chunkwise WY Recurrence**
   - 將長序列 KDA 遞迴分解為區塊級 WY Tensor-Core MMA（`kda_step_chunk_mma`）與高佔用率 Decode 暫存器遞迴（`kda_step_decode_h100`）
6. **PolyStrata Upstream (`42e489d14`)**
   - 既有 `Engine` 架構、Doorbell（`bell_add` / `bell_serve`）CPU-GPU 非同步協同、`POLYSES1` 會話序列化與 `--serve` 協定

---

## 二、新增檔案（New Files）

### 1. Hopper / H100 核心模組（`engine/src/poly/`）
- **`engine/src/poly/wgmma_moe_h100.hpp` / `wgmma_moe_h100.cu`**
  - 實作 Hopper `sm_90a` WGMMA FP16 Magic-Bias Fused-Dequant Grouped MoE GEMM（支援 `Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`，`K % 256 == 0`）。
  - 透過 3-op SIMD（`__byte_perm` + `__hsub2` + `__hfma2`）即時解量化權重至 128B-swizzled FP16 SMEM，搭配精確 2 的冪次 per-row FP16 活化縮放（11-bit mantissa，精度高於 INT8）與融合 SwiGLU+FP16 量化核心（`wgmma_swiglu_f16_kernel`）。
  - 透過 `fence.proxy.async.shared::cta` 確保 `st.shared` / `cp.async`（generic proxy）對 `wgmma.mma_async`（async proxy）的完全記憶體可見性與 bit-exact 確定性。
- **`engine/src/poly/dsa_h100.hpp` / `dsa_h100.cu`**
  - 全程 CUDA-Graph 可錄製的 H100 Dynamic Sparse MLA Attention 與 Compressed-Pool Indexer 核心（`idx_store_at`, `idx_pool_at`, `idx_pool_at_f16`, `idx_pool_f16`, `dsa_select_at`, `dsa_mla_decode_at`, `dsa_mla_prefill` 等）。
  - 所有 `*_at` 核心從裝置指標 `const long long* at` 讀取位置，讓 CUDA Graph 可跨任意 context 位置（含 dense → sparse 邊界）直接重播。
  - 支援原生 FP16 Indexer Pool（省 50% pool VRAM 與 decode 頻寬）以及原生 `--kv q8_0`（Split-Planar `Q8_B8`）MLA KV Cache 讀寫。
- **`engine/src/poly/kda_mma.hpp` / `kda_mma.cu`**
  - H100 Key-gated Delta Attention (KDA) 最佳化核心：
    - `kda_step_chunk_mma`：Prefill 階段利用 Tensor Core 執行區塊化 WY 遞迴（大幅加速長 prompt）。
    - `kda_step_decode_h100`：Decode 階段打滿 H100 132 SM、將 state 保留於暫存器、`__ldcs float4` 向量化載入、支援 Hopper PDL 與 sparse `snap_bits`。
    - `kda_conv_decode_h100`：Decode 階段 KDA 短卷積融合核心。
- **`engine/src/poly/hibana_opt.hpp` / `hibana_opt.cu`**
  - 彙整 Hibana 啟發之 GPU 最佳化與 GLM-5.3-Flash H100 微核心（全部 CUDA-Graph 可錄製）：
    - Hopper PDL 開關與工具（`set_pdl_enabled` / `pdl_enabled`）
    - BF16 Tensor Core Dense GEMM/GEMV（`gemm_bf16_tc`, `gemm_q8_0_bf16_tc`, `gemv_bf16_h100`, `q8_0_to_bf16_h100`, `f32_to_bf16_vec4`）
    - Hyper-Connections 融合核心（`hc_mix_h100`, `hc_read_norm_q8_h100`, `hc_pre_norm_q8_h100`, `broadcast_streams_h100`, `embed_q8_0_hc_h100`）
    - KDA Gate BF16 融合核心（`kda_gates_a_bf16_h100`, `kda_gates_b_bf16_h100`）
    - 單 Block 確定性 MoE 路由器（`route_exact_1blk_kernel`, `route_budget_1blk_kernel`, `route_prefill_masked_h100_kernel`）
    - Split-Plan & Multi-Stream Overlap 冷專家拉取（`far_plan_split`, `far_plan_hybrid`, `far_pull_h100`, `far_overlap_launch`, `far_overlap_join`）
    - 2-bit Shortlist Draft Head（`ShortlistHead2Bit`、`shortlist_pack_q8_0_to_2bit`、`shortlist_gemv_2bit`、`shortlist_rescore_q8_0`）
    - Split-V 高速 `likeliest_h100` 與放寬型驗收排序核心 `relaxed_rank_h100`

### 2. 三天分層上下文儲存系統（`tools/context_storage/`）
- **`tools/context_storage/{README.md, __init__.py, storage.py, polystrata_bridge.py, cli.py, test_context_storage.py}`**
  - 零外部 Python 依賴（僅用標準函式庫 + `zstd`），實作 3 天 RAM → Zstd NVMe 分層上下文儲存（SQLite WAL 索引 + Adaptive LRU/LFU 熱層 + `zstd -3 -T0` 原子落盤）。
  - 透過即時讀取 `/proc/meminfo` `MemAvailable` 嚴格守住至少 **16 GiB 作業系統可用記憶體**，並橋接 PolyStrata `--serve` 的 `SAVE` / `RESTORE` 協定。

### 3. H100 驗證與基準測試套件（`engine/bench_h100/`）
- **`bench_h100_mem.cu`, `bench_i8_mma.cu`, `bench_native_mmvq.cu`, `test_avx2_kquants.cpp`, `test_dsa_h100.cu`, `test_hibana_opt.cu`, `test_kda_mma.cu`, `make_test_glm5.py`, `verify_e2e_h100.py`, `decode_tokens.py`**
  - 涵蓋記憶體頻寬微基準、INT8 MMA / MMVQ / WGMMA / KDA / DSA / Hibana 微核心正確性與吞吐量測試、AVX2 K-quant bit-exact 驗算測試、以及合成 GLM-5 模型端對端測試。

---

## 三、既有檔案修改明細（Modified Files）

### 1. 建置系統（CMake）
- **`engine/cmake/backends/cuda.cmake`**
  - 新增 `sm_90` / `sm_90a`（H100 Hopper）架構偵測（含 `CMAKE_CUDA_ARCHITECTURES=native` 自動識別），啟用 Hopper 專屬編譯旗標與 PDL / WGMMA 支援。
- **`engine/cmake/strata_poly.cmake`**
  - 納編 `dsa_h100.cu`、`hibana_opt.cu`、`kda_mma.cu`、`wgmma_moe_h100.cu`（`wgmma_moe_h100.cu` 獨立以 `sm_90a` 編譯並定義 `STRATA_POLY_WGMMA_90A`）。

### 2. CUDA 低階矩陣核心（`engine/src/kernels/cuda/` & `engine/include/strata/kernels/`）
- **`engine/src/kernels/cuda/dense_i8_tc.cu`**
  - 新增 3-stage `cp.async` pipelined Q8_0 INT8 Tensor Core Decode/Verify 核心（`dense_i8_tc_q8_0_pipe_kernel`），搭配 `L2::evict_first`、Hopper PDL 與 Hibana Self-Resetting Split-K 工作區（針對 `n_out <= 8192` 填滿 H100 132 SM）。
- **`engine/src/kernels/cuda/i8_mma.cuh` / `i8_mma.cu`**
  - 新增 H100 專屬高吞吐量分群量化 INT8 MMA Prefill 核心（`i8m_h100_kernel`），針對 `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` 雙緩衝解碼與 132 SM 排程調校。
- **`engine/src/kernels/cuda/native_mmvq.cu` & `engine/include/strata/kernels/native_mmvq.hpp`**
  - 新增 `dev_class() == 4`（H100 `sm_90`）專屬 MMVQ 調校表。
  - 新增多 token 分群 MoE 去重（`IdsGroups`）與熱格式（`Q4_K` / `Q5_K` / `Q6_K` / `Q8_0`）共享活化載入路徑。
  - 新增融合核心：`native_swiglu_quantize_q8_1_kernel`、`native_swiglu_clamp_quantize_q8_1_kernel`、`native_swiglu_clamp_rows_quantize_q8_1_kernel`、`native_add_rms_norm_q8_1_kernel`、以及 `1-warp-per-2-rows` 虛擬 warp Q8_0 核心 `native_q8_0_vout_t1_kernel`（保留精確 FP 歸約順序）。

### 3. x86 CPU 專家計算（AVX2）
- **`engine/src/quant/x86/dot_avx2.cpp`**
  - 新增 4-row 共享活化 AVX2 核心（`dot_q4_K_q8_K_x4_avx2`、`dot_q5_K_q8_K_x4_avx2`、`dot_q6_K_q8_K_x4_avx2`、`dot_q8_0_q8_0_x4_avx2`）與 `rows_by_eight` 批次排程。
  - 使用 `STRATA_PIN_YMM` 避免 GCC 在 16-register AVX2 上過度延後 `vpaddd` 導致 register spill，大幅提升冷 DRAM 串流有效頻寬（與基準 bit-exact `bit_diffs=0`）。
- **`engine/src/poly/cpu_experts.cpp`**
  - 新增 `cpu_experts_glm5` 單次 thread-pool launch 專化路徑（原地 spin barrier、256-row L1d 熱量化 superblock、down 矩陣外層遍歷 expert 減少 5.5 MiB cache 跳躍），加速 CPU 協同 MoE 計算。

### 4. 模型架構與推論引擎（`engine/src/poly/`）
- **`engine/src/poly/glm5next.hpp` / `glm5next.cpp`**
  - 串接 H100 DSA FlashMLA（`dsa_h100`）、原生 FP16 Indexer Pool、原生 `--kv q8_0`（Split-Planar `Q8_B8` MLA KV Cache）、KDA Tensor Core Chunk/Decode（`kda_mma`）、BF16 Tensor Core Dense 投影與 Hyper-Connections 融合核心（`hibana_opt`）。
  - 支援全段 CUDA Graph 錄製（包含 `dsa_store_at` / `dsa_select_at` 與 MTP Draft Block），並於 H100 開啟 `rows_snaps() = true` 完整支援 `--batch-mtp`（多請求併發時每槽皆可投機猜字並於誤猜時精確回滾 KDA 狀態）。
- **`engine/src/poly/engine.hpp` / `engine.cpp`**
  - **H100 推論加速整合**：
    - H100 Persisting L2 Cache（釘選 16 MiB 熱 decode scratch）
    - 全量常駐 Pinned Mirror（Full Permanent Mirror，消除 D2H eviction stalls）
    - Dual-Bus Ping-Pong Prefill（`up_` DMA 預取下一層專家 + GPU 計算當前層 + CPU AVX2 併行計算冷專家）；在 `--fast` 下與 `keep=55%` 專家遮罩整合，依 8 核 AVX2 實測曲線自動分配 CPU 比例（`1K→22%`、`2K→13%`、`4K→6%`、`>4K→0%` 全 GPU），並打通單批 `1,024..4,096` token 走 H100 Ping-Pong 路徑
    - 整合 `wgmma_moe_h100` 分群 MoE Prefill（相較 INT8 MMQ 大幅提升 Q5 64K Prefill 速度）
    - MTP Draft Block 全段單一 CUDA Graph 錄製（`draft_graphs_[4]`）與 2-bit Shortlist Draft Head
    - Decode 階段 Split-Plan `card_far_` 多串流重疊拉取、Hibana MoE 冷專家預算路由、放寬型投機驗收
    - 修復背景 `swap_st_` PCIe 傳輸與主串流 `st_` 之間的同步爭用（使用 pinned async `h_use_pin_` / `h_slots_pin_` 避免隱式 device-wide 同步）
    - H100 詳細 Decode / Prefill Profiler（`STRATA_H100_DECODE_PROF` / `STRATA_H100_PREFILL_PROF`）
- **`engine/src/poly/kernels.cu` & `engine/include/strata/poly/kernels.hpp`**
  - 新增 `moe_sum_hits_kernel` / `moe_sum_hits`（僅加總 VRAM 命中專家，供 split `card_far_` 重疊路徑使用）。
- **`engine/src/poly/mmq_own.cu`**
  - 調整 `Mmq::mul` 調度與 H100 `i8_mma` 介面整合。
- **`engine/src/poly/guesses.hpp`**
  - 擴充 `Options` 以支援 H100/Hibana 參數（`draft_window`, `moe_cold_cap`, `moe_guarantee`, `prefill_keep_pct`, `prefill_top`, `relaxed_top_k`, `relaxed_margin`, `shortlist_head` 等）。
- **`engine/src/poly/main.cpp`**
  - 新增 CLI 參數：`--draft-window`, `--moe-budget`, `--moe-guarantee`, `--prefill-keep`, `--prefill-top`, `--relaxed-accept`, `--shortlist-head` / `--no-shortlist-head`, `--fast`（整合快速模式，並於 `--fast` 下預設 `--prompt-batch 4096`）。
  - 實作放寬型投機驗收判斷（僅在 greedy 取樣下啟用）。
  - 強化 `--serve` 錯誤處理：遇到不可恢復的 sticky CUDA error（如 `illegal memory access` / `unspecified launch failure`）時在印出 `ERR` 後乾淨退出（`return 1`），讓 `serve/server.py` 能自動重啟而非永久卡死在損毀的 CUDA context。
  - 最佳化 `--batch` 多請求併發下的 `BYIELD` 切片大小：離線 MoE 模型（`cached_experts < total_experts`）在有其他 slot 輸出時改維持 `kPiece`（`32,768` tokens）為一單位而非 `1` 個 call（`4,096` tokens），避免重複掃描 42 層 PCIe，將併發長 prompt 讀取吞吐量提升約 7–8×。
- **`terminal/serve/server.py`**
  - 升級 SSE 串流為 `HTTP/1.1` + `Transfer-Encoding: chunked`（含明確 `0\r\n\r\n` 結尾），涵蓋 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`。
  - 新增 server 端輸出長度硬上限設定 `"max_tokens_cap"`（可寫入 `strata-*.json`），無論客戶端省略或送出超過上限的 `max_tokens` / `max_completion_tokens` / `max_output_tokens`，三條 API 一律強制限制在設定值內。

---

## 四、關鍵 Bug 修復紀錄（Bug Fixes）

1. **修復 Hopper `wgmma` 缺少 proxy fence 導致隨機 SMEM 損毀與 `NaN`（`wgmma_moe_h100.cu`）**
   - **現象**：高負載 Q5 Prefill 偶發 `NaN`，隨後在 draft 階段觸發 `draft: an illegal memory access was encountered` 與後續 `cudaMemGetInfo: an illegal memory access`。
   - **根因**：`wgmma_f16_moe_kernel` 使用 generic proxy（`st.shared`、`cp.async`）寫入 SMEM，但呼叫 async proxy `wgmma.mma_async` 前未執行 `fence.proxy.async.shared::cta`，在 H100 上導致非確定性讀到舊/殘留 SMEM（獨立微測試 49/49 次執行皆出現數十萬筆數值誤差）。
   - **修復**：於 prologue 及 K-loop 每次 `__syncthreads()` 之前補上 `wgmma_proxy_fence()`（`fence.proxy.async.shared::cta`）。修復後 7 組測試案例皆達 `0/50 NaN`、`0/49 diff`（100% bit-exact）。
2. **修復 GPU Router 遇到非有限 logits 時輸出越界專家索引 `n_expert`（`hibana_opt.cu`, `kernels.cu`）**
   - **根因**：`route_exact_1blk_kernel`、`route_budget_1blk_kernel`、`route_prefill_masked_h100_kernel`、`route_rows_kernel` 皆以 `at = n_expert` 為初始值；遇到 `NaN` 時會將 `288` 寫入 `ids`，在最後一層存取 `d_slots_[46 * 288]` 越界造成 `illegal memory access`。
   - **修復**：4 個核心皆補上邊界防呆，保證輸出專家編號永遠嚴格落在 `[0, n_expert - 1]`。
3. **修復 `Engine::card_moe()` 非同步 pinned host buffer 競態（`engine.hpp`, `engine.cpp`）**
   - 新增 `ev_slots_pin_` 事件，在覆寫或重新配置 `h_slots_pin_` / `h_zslots_pin_` / `h_far_pin_` 前先等待上一次非同步 H2D 完成。
4. **修復 `draft_graphs_[4]` 未隨多序列切換與失效清除（`engine.hpp`, `engine.cpp`）**
   - 將 `draft_graphs_[4]` 移入 `Engine::Seq` 並於 `park_bound()`、`take_bound()`、`drop_recordings()`、`metal_invalidate_graphs()` 正確交換與清理；並於 `draft_step()` 將 `ev_hr_` 同步範圍延伸至涵蓋 `h_at_`。
5. **修復 Q5 64K 冷啟動 SIGSEGV 與 `blk.44` Ping-Pong 緩衝區溢位（`engine.cpp`）**
   - 修正超大 batch / 最後一層專家 staging 與 ping-pong buffer 邊界計算。
6. **修復 `--serve` 遇到 sticky CUDA error 時無限卡死（`main.cpp`）**
   - 偵測不可恢復 CUDA context 錯誤時輸出 `ERR` 並結束行程，讓前端 server 可自動重啟復原。
7. **修復 32K–84K Prefill `resident_r` 掉成 `OFF` 導致掉速 4×（`engine.cpp`）**
   - **根因**：`Engine::read()` 呼叫 `carry_take(need, need)` 時，首次執行就把 `carry_map_` 的 VMM 虛擬保留空間永久鎖死在第一筆較短 prompt 的大小，導致後續 31K–84K prompt 超過 `carry_map_.reserved` 而退回 host swap（`resident_r=OFF`，36.8K 耗時 28.8s、83.7K 耗時 61.1s）。
   - **修復**：改為 `carry_take(need, 4 GiB)`（虛擬保留零物理 VRAM 成本），並將 `--fast` 的 `keep=55%` 專家遮罩同步延伸至單 batch 中短增量 prefill（`64..4096` tokens）。
8. **升級 SSE 為 `HTTP/1.1` + `Transfer-Encoding: chunked`（`terminal/serve/server.py`）**
   - **根因**：原本使用 `HTTP/1.0` 靠關閉 TCP 連線（`FIN`）標示 SSE 結束；在 `/v1/responses`（無 `data: [DONE]`）經過 SSH reverse tunnel / 反向代理時，半關閉 EOF 未透傳導致 `undici` 卡死 300 秒 `bodyTimeout`、本機 `ssh` 堆積 `CLOSE-WAIT`。
   - **修復**：對 `HTTP/1.1` 客戶端改用 `Transfer-Encoding: chunked`（結尾明確送出 `0\r\n\r\n`，仍維持 `Connection: close`），涵蓋 `/v1/chat/completions`、`/v1/responses`、`/v1/messages`。
9. **修復 `--batch` 併發下單槽掉速、無法回切 solo MTP 與 `draft_rows_of()` 事件競態（`hibana_opt.cu`, `main.cpp`, `engine.cpp`, `server.py`）**
   - **`route_budget_h100()`（`hibana_opt.cu`）**：將預算路由條件由 `(rows > 1)` 改為 `(rows > 1 || guarantee == 0)`，修復單槽單步（`rows == 1`）在 `--fast` 下繞過 `--moe-budget 1` 導致掉速至 13–16 tok/s 的問題。
   - **宣告 `slot_cache=1`（`main.cpp`）並調高 `SOLO_AGAIN_MAX=64`（`server.py`）**：`main.cpp` 雖已實作 `from_slot()` 但 `INFO` 行漏印 `slot_cache=1`，導致 `server.py` 永遠不把剩餘單一請求切回 solo 8-token MTP；補上宣告並提高回切上限後，單人請求皆可自動回到滿速。
   - **`draft_rows_of()`（`engine.cpp`）**：將 `ev_hr_` 同步前移至寫入 `h_at_` 之前，消除 `--batch-mtp` 下的非同步 pinned buffer 競態。

10. **修復長上下文跳針迴圈與防呆機制（`main.cpp`, `hibana_opt.cu`, `engine.cpp`, `server.py`）**
    - **`main.cpp`**：於 `allow_relaxed` 加入 `&& !use.lookup`，禁止 `--relaxed-accept` 覆蓋主模型 argmax 而強迫接受 `repeats.propose` 的 n-gram 重複抄寫草稿。
    - **`hibana_opt.cu`**：簡化 `route_budget_h100()` 預算啟用條件為 `(cold_cap > 0) && (slots != nullptr)`，讓單步（`rows == 1`）在 `--moe-guarantee >= 1` 下同樣套用預算路由。
    - **`engine.cpp`**：將校準版 Dual-Bus CPU+GPU Prefill（`<= 4,096` tok）延伸至無損 Prefill（`pf_mask_want == false && moe_cold_cap > 0`），依 180 ms/層 PCIe 視窗動態分配 CPU 比例（`1K→25%`, `2K→21%`, `4K→11%`, `>4K→0%`）。
    - **`server.py`**：在開啟 `reasoning_loop_recovery` 時，補上涵蓋 `reasoning` / `answering` / `tool_call` 全階段的 token 週期重複煞車（尾端 512 token 出現 `2..96` token 精確週期即安全中止，避免浪費 32K token）。

---

## 五、建置方式（Build Instructions）

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S engine -B engine/build-h100 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90
cmake --build engine/build-h100 --target strata-poly -j$(nproc)
```
