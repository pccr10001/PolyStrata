# PolyStrata 3-Day Tiered RAM → Zstd NVMe Context Storage

專為 **PolyStrata (`strata-poly --serve`)** 設計的生產級 3 天分層上下文儲存系統：**零外部 Python 套件依賴**（僅使用 Python 3 標準函式庫 + `/usr/bin/zstd`），將熱對話保留於主機 RAM、冷對話自動以 `zstd -3 -T0` 原子壓縮落盤至 NVMe（預設 `/opt/dlami/nvme/context_storage`），並嚴格保留至少 **16 GiB 作業系統可用記憶體 (`MemAvailable`)**。

---

## 架構設計

```text
Incoming Request (messages, token_ids, model_id)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  PolyStrataContextClient (polystrata_bridge.py)          │
│  1. find_longest_prefix(token_ids, model_id)             │
│  2. 命中 → export_kv_to_file(/dev/shm) → RESTORE <path>  │
│  3. GEN <max_new> ... <token_ids>                        │
│  4. SAVE <path> → TieredContextStore.put(...)            │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│  TieredContextStore (storage.py)                         │
│                                                          │
│  SQLite WAL Index (index.db)                             │
│   ├─ contexts (prefix_hash, token_count, tier, expires)  │
│   └─ prefix_checkpoints (POLYSES1 turn/checkpoint marks) │
│                                                          │
│  Hot Tier (RAM OrderedDict — Adaptive LRU/LFU)           │
│   └─ 每次寫入/升溫前即時檢查 /proc/meminfo MemAvailable   │
│      嚴格守住 os_reserve_bytes >= 16 GiB 與 max_ram_bytes │
│                │ 記憶體吃緊時自動降溫 (Demote)             │
│                ▼  zstd -3 -T0 + atomic tmp + os.replace  │
│  Warm/Cold Tier (NVMe: /opt/dlami/nvme/context_storage)  │
│   ├─ blobs/<context_id>.msg.zst  (邏輯對話 messages/ids)  │
│   └─ blobs/<context_id>.kv.zst   (POLYSES1 KV/KDA 狀態)   │
│                ▲  冷命中自動解壓 (zstd -d -T0) + SHA-256  │
│                └─ 空間允許時升溫回 RAM (Promote)          │
└──────────────────────────────────────────────────────────┘
```

### 核心特性

1. **雙層 Context 模型（Dual-Layer）**
   - **邏輯對話層**：`messages` (JSON)、`token_ids` (`list[int]`，完整支援 PolyStrata 負數視覺 embedding token)、`prefix_hash`（canonical int64 little-endian SHA-256）、`conversation_id`、`model_id`、`token_count`。
   - **二進位 KV / 遞迴狀態層**：原生儲存 PolyStrata `SAVE` 產生的 `POLYSES1` 二進位 checkpoint（包含 QSA attention K/V rows 與 KDA/GDN/PLE recurrent states），自動解析 `POLYSES1` header 與 checkpoint marks。
2. **動態 16 GiB OS RAM 保護線 (`os_reserve_bytes = 16 GiB`)**
   - 每次 RAM 准入或冷命中升溫前即時讀取 Linux `/proc/meminfo` 的 `MemAvailable` 與 `MemTotal`。
   - 絕不讓系統 `MemAvailable` 跌破 16 GiB（同時支援額外硬上限 `max_ram_bytes`）。
   - 當記憶體逼近警戒線時，以 **Time-Decayed LRU/LFU** 策略淘汰最舊／最冷的 RAM 項目，以 `/usr/bin/zstd -3 -T0` 原子寫入暫存檔並 `os.replace` 至 NVMe 後立即釋放 RAM；若單筆 checkpoint 本身大於可用 headroom，直接從 staging 檔串流壓縮落盤，完全不造成 Python RAM 峰值。
3. **3 天 TTL 自動過期機制 (`ttl_seconds = 259200`)**
   - `get()` 與 `find_longest_prefix()` 執行 Lazy Expiration（命中已過期項目立即清理 RAM、SQLite 與 `.zst` 檔案）。
   - 提供手動 `prune_expired()`、CLI `prune`，以及選配背景 Reaper 執行緒 (`reaper_interval_seconds`)。
4. **最長前綴匹配 (`find_longest_prefix`)**
   - 單次線性 C-speed 計算所有活躍前綴長度的漸進式 SHA-256，由長至短分批查詢 SQLite 複合索引，精準命中多輪對話最新一輪（或 checkpoint 分岔點），最大化減少 prefill。
5. **SQLite WAL 重啟恢復與完整性校驗**
   - 重啟時自動依據 `index.db` 與 `blobs/*.zst` 重建冷資料索引並清理殘留 `.tmp.zst`；每次從 NVMe 解壓均驗證 SHA-256，防止資料損毀。
6. **原生對接 PolyStrata `strata-poly --serve` 協定**
   - `PolyStrataContextClient` 封裝 `RESTORE` / `GEN` / `SAVE` / `PIN_CUR` / `PIN_LOAD` / `UNPIN` / `PINS` / `STOP` / `QUIT`。
   - 自動優先選用 `/dev/shm` 作為高速中繼暫存區（預留 5 GiB 餘裕以滿足 `strata-poly` 內建的 `kSessionFreeMib = 4096 MiB` 檢查），空間不足時自動降級至 NVMe `staging/`，並在 `finally` 即時清除暫存檔。
   - 精準對齊 PolyStrata `SAVED <tokens>`（排除未送入 KV 的結尾 EOS token），確保下一輪 `find_longest_prefix` 完美銜接。

---

## 檔案結構

- `storage.py`：`TieredContextStore` 核心實作、`/proc/meminfo` 監控、`zstd` 原子讀寫、SQLite WAL 索引、最長前綴查詢與 TTL Reaper。
- `polystrata_bridge.py`：`PolyStrataContextClient`，自動化 Prefix Lookup → `RESTORE` → `GEN` → `SAVE` → Store 閉環。
- `cli.py`：命令列管理工具（`stats`, `list`, `put`, `get`, `prune`, `bench`）。
- `test_context_storage.py`：完整純 CPU 自動化單元與整合測試。

---

## CLI 快速使用範例

```bash
CLI=/home/ubuntu/PolyStrata/tools/context_storage/cli.py

# 1. 查看 RAM / NVMe 分層狀態、壓縮比與 16 GiB OS RAM 餘裕
python3 "$CLI" stats

# 2. 寫入一筆對話與 KV checkpoint（預設存放於 /opt/dlami/nvme/context_storage）
python3 "$CLI" put \
  --conversation-id conv-001 \
  --model-id glm-5.3-flash \
  --tokens "101,102,103,104,105" \
  --messages-json '[{"role":"user","content":"Hello PolyStrata"}]' \
  --kv-file /path/to/checkpoint.ses

# 3. 列出所有活躍上下文（支援 --model-id / --tier ram|disk / --json）
python3 "$CLI" list --model-id glm-5.3-flash

# 4. 以最長前綴查詢並還原 KV checkpoint
python3 "$CLI" get \
  --prefix-tokens "101,102,103,104,105,201,202" \
  --model-id glm-5.3-flash \
  --show-messages \
  --kv-out /dev/shm/restored.ses

# 5. 清理過期上下文與孤兒 blob 檔案
python3 "$CLI" prune --gc-orphans

# 6. 執行真實 zstd (-3 -T0 / -d -T0) 吞吐量與 RAM<->NVMe 延遲基準測試
python3 "$CLI" bench --bench-dir /opt/dlami/nvme --blob-mib 64 --count 3
```

---

## Python 整合範例

```python
from tools.context_storage import (
    PolyStrataContextClient,
    SamplingParams,
    TieredContextStore,
)

with TieredContextStore(
    root_dir="/opt/dlami/nvme/context_storage",
    ttl_seconds=3 * 86400,           # 3 天 TTL
    os_reserve_bytes=16 * 1024**3,   # 嚴格保留 16 GiB OS RAM
    reaper_interval_seconds=300.0,   # 每 5 分鐘背景清理過期項目
) as store:
    with PolyStrataContextClient(
        store,
        executable="/home/ubuntu/PolyStrata/engine/build/strata-poly",
        model_path="/opt/dlami/nvme/model.gguf",
        extra_args=["--max-context", "32768"],
    ) as client:
        res = client.generate_with_context(
            conversation_id="session-42",
            model_id="glm-5.3-flash",
            messages=[{"role": "user", "content": "解釋 PolyStrata KV cache 架構"}],
            token_ids=[1, 2048, 3091, 412, 99],
            max_new=256,
            sampling=SamplingParams(temperature=0.0),
        )
        print(
            f"tier_hit={res.tier_hit}, reused={res.reused_tokens}, "
            f"generated={len(res.generated_tokens)}, saved={res.saved_context_id}"
        )
```

---

## 執行測試

```bash
python3 -m unittest -v /home/ubuntu/PolyStrata/tools/context_storage/test_context_storage.py
```
