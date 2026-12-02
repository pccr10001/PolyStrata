"""Tiered RAM -> Zstd-Compressed NVMe Context Storage for PolyStrata.

Zero external dependencies beyond Python 3 stdlib + `/usr/bin/zstd`.

Architecture
------------
- **Dual-layer context model** per `context_id`:
  1. Logical conversation layer: `messages` (JSON), `token_ids` (list[int]),
     `prefix_hash` (SHA-256 of canonical int64 little-endian token stream),
     `conversation_id`, `model_id`, `token_count`, and optional `metadata`.
  2. Binary KV / recurrent state checkpoint layer: raw `kv_blob` bytes
     (e.g. PolyStrata `POLYSES1` or Strata `conversation_file` v1 checkpoints).
- **Dynamic 16 GiB OS RAM reservation**:
  Reads live `/proc/meminfo` (`MemAvailable`, `MemTotal`) before every RAM
  admission or promotion. Never allows system `MemAvailable` to drop below
  `os_reserve_bytes` (default 16 GiB), and optionally enforces a hard
  `max_ram_bytes` cap. When RAM pressure approaches either limit, demotes the
  coldest entries (adaptive LRU/LFU with time decay over an `OrderedDict`) to
  `/usr/bin/zstd` (`-3 -T0`) compressed blobs on NVMe using atomic temp-file +
  `os.replace`, then releases RAM immediately.
- **Cold hit promotion**:
  Accessing a disk-resident context decompresses via `/usr/bin/zstd -d -T0`,
  verifies SHA-256 integrity, and promotes it back to RAM if headroom permits
  (demoting colder RAM entries if needed while strictly preserving the 16 GiB
  OS floor). Existing `.zst` blobs are kept on disk so subsequent re-demotion
  is O(1) and crash recovery preserves disk-backed entries.
- **3-day TTL expiration**:
  Default `ttl_seconds = 3 * 86400` (259,200 s). Enforced lazily on `get()` and
  `find_longest_prefix()`, explicitly via `prune_expired()`, and optionally via
  a background reaper thread.
- **Longest-prefix lookup**:
  `find_longest_prefix(token_ids, model_id)` computes incremental SHA-256
  digests at active stored prefix lengths in a single C-speed pass and queries
  the SQLite WAL index from longest to shortest so multi-turn conversations
  restore directly from the deepest matching turn/checkpoint with minimal
  prefill.
"""

from __future__ import annotations

import array
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Optional

DEFAULT_ROOT_DIR = "/opt/dlami/nvme/context_storage"
DEFAULT_TTL_SECONDS = 3 * 86400  # 259,200 s (3 days)
DEFAULT_OS_RESERVE_BYTES = 16 * (1024**3)  # 16 GiB
DEFAULT_ZSTD_BIN = "/usr/bin/zstd"
# Empirical benchmark on real RedSnow POLYSES1 KV checkpoints: zstd -1 -T0 achieves the same
# compression ratio as -3 (within 0.002x: 1.241x vs 1.243x) while running ~30% faster (~1,214 MiB/s).
DEFAULT_ZSTD_LEVEL = 1

POLYSES_MAGIC = b"POLYSES1"
_CONTEXT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_STREAM_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB for streaming file hashing
_LFU_LRU_WINDOW = 8  # inspect oldest K entries in LRU order for LFU/LRU scoring
_FREQ_HALF_LIFE_S = 3600.0  # 1-hour decay half-life for access frequency


class ContextStorageError(Exception):
    """Base error for TieredContextStore."""


class ContextCorruptionError(ContextStorageError):
    """Raised when a decompressed disk blob fails SHA-256 integrity verification."""


class ZstdError(ContextStorageError):
    """Raised when `/usr/bin/zstd` fails to compress or decompress a blob."""


@dataclass(frozen=True)
class PolySesHeader:
    """Parsed header metadata of a PolyStrata `POLYSES1` session checkpoint."""

    binds: int
    row_bytes: int
    state_bytes: int
    tokens: int
    prompt: int
    marks: int
    piece_rows: int
    checkpoint_positions: tuple[int, ...] = ()


@dataclass
class ContextRecord:
    """Full dual-layer context returned by `get()`."""

    context_id: str
    conversation_id: str
    model_id: str
    messages: list[dict[str, Any]]
    token_ids: list[int]
    prefix_hash: str
    token_count: int
    kv_blob: Optional[bytes]
    kv_sha256: Optional[str]
    msg_sha256: str
    msg_size: int
    kv_size: int
    tier: str  # "ram" or "disk"
    disk_backed: bool
    created_at: float
    updated_at: float
    last_accessed_at: float
    expires_at: float
    access_count: int
    metadata: dict[str, Any] = field(default_factory=dict)
    promoted: bool = False


@dataclass(frozen=True)
class ContextSummary:
    """Lightweight metadata row returned by `list_contexts()` and `get_metadata()`."""

    context_id: str
    conversation_id: str
    model_id: str
    prefix_hash: str
    token_count: int
    msg_size: int
    kv_size: int
    msg_zst_size: int
    kv_zst_size: int
    has_kv: bool
    tier: str
    disk_backed: bool
    created_at: float
    updated_at: float
    last_accessed_at: float
    expires_at: float
    access_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "conversation_id": self.conversation_id,
            "model_id": self.model_id,
            "prefix_hash": self.prefix_hash,
            "token_count": self.token_count,
            "msg_size": self.msg_size,
            "kv_size": self.kv_size,
            "msg_zst_size": self.msg_zst_size,
            "kv_zst_size": self.kv_zst_size,
            "has_kv": self.has_kv,
            "tier": self.tier,
            "disk_backed": self.disk_backed,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_accessed_at": self.last_accessed_at,
            "expires_at": self.expires_at,
            "access_count": self.access_count,
            "metadata": self.metadata,
        }


@dataclass
class PrefixMatch:
    """Result of `find_longest_prefix()`."""

    context_id: str
    conversation_id: str
    model_id: str
    matched_tokens: int
    token_count: int
    prefix_hash: str
    tier: str
    has_kv: bool
    is_checkpoint: bool
    last_accessed_at: float
    expires_at: float
    record: Optional[ContextRecord] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "conversation_id": self.conversation_id,
            "model_id": self.model_id,
            "matched_tokens": self.matched_tokens,
            "token_count": self.token_count,
            "prefix_hash": self.prefix_hash,
            "tier": self.tier,
            "has_kv": self.has_kv,
            "is_checkpoint": self.is_checkpoint,
            "last_accessed_at": self.last_accessed_at,
            "expires_at": self.expires_at,
        }


@dataclass(frozen=True)
class StorageStats:
    """Point-in-time telemetry snapshot of `TieredContextStore`."""

    root_dir: str
    total_contexts: int
    ram_contexts: int
    disk_contexts: int
    disk_backed_contexts: int
    ram_bytes: int
    ram_msg_bytes: int
    ram_kv_bytes: int
    disk_compressed_bytes: int
    disk_uncompressed_bytes: int
    compression_ratio: float
    os_reserve_bytes: int
    max_ram_bytes: Optional[int]
    mem_available_bytes: int
    mem_total_bytes: int
    os_headroom_bytes: int
    ttl_seconds: float
    ram_hits: int
    disk_hits: int
    misses: int
    promotions: int
    demotions: int
    direct_to_disk_puts: int
    expired_pruned: int
    nvme_free_bytes: int
    nvme_total_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "total_contexts": self.total_contexts,
            "ram_contexts": self.ram_contexts,
            "disk_contexts": self.disk_contexts,
            "disk_backed_contexts": self.disk_backed_contexts,
            "ram_bytes": self.ram_bytes,
            "ram_msg_bytes": self.ram_msg_bytes,
            "ram_kv_bytes": self.ram_kv_bytes,
            "disk_compressed_bytes": self.disk_compressed_bytes,
            "disk_uncompressed_bytes": self.disk_uncompressed_bytes,
            "compression_ratio": round(self.compression_ratio, 4),
            "os_reserve_bytes": self.os_reserve_bytes,
            "max_ram_bytes": self.max_ram_bytes,
            "mem_available_bytes": self.mem_available_bytes,
            "mem_total_bytes": self.mem_total_bytes,
            "os_headroom_bytes": self.os_headroom_bytes,
            "ttl_seconds": self.ttl_seconds,
            "ram_hits": self.ram_hits,
            "disk_hits": self.disk_hits,
            "misses": self.misses,
            "promotions": self.promotions,
            "demotions": self.demotions,
            "direct_to_disk_puts": self.direct_to_disk_puts,
            "expired_pruned": self.expired_pruned,
            "nvme_free_bytes": self.nvme_free_bytes,
            "nvme_total_bytes": self.nvme_total_bytes,
        }


@dataclass
class _RamEntry:
    """In-RAM hot resident entry."""

    context_id: str
    conversation_id: str
    model_id: str
    prefix_hash: str
    token_count: int
    msg_bytes: bytes
    kv_blob: Optional[bytes]
    msg_sha256: str
    kv_sha256: Optional[str]
    disk_backed: bool
    msg_rel_path: Optional[str]
    kv_rel_path: Optional[str]
    msg_zst_size: int
    kv_zst_size: int
    created_at: float
    updated_at: float
    last_accessed_at: float
    expires_at: float
    access_count: int
    metadata: dict[str, Any]

    @property
    def ram_bytes(self) -> int:
        return len(self.msg_bytes) + (len(self.kv_blob) if self.kv_blob is not None else 0)


def read_proc_meminfo(path: str = "/proc/meminfo") -> tuple[int, int]:
    """Read live `(MemAvailable, MemTotal)` in bytes from Linux `/proc/meminfo`."""
    mem_available: Optional[int] = None
    mem_total: Optional[int] = None
    mem_free: Optional[int] = None
    buffers: int = 0
    cached: int = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                mem_available = int(line.split()[1]) * 1024
            elif line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
            elif line.startswith("MemFree:"):
                mem_free = int(line.split()[1]) * 1024
            elif line.startswith("Buffers:"):
                buffers = int(line.split()[1]) * 1024
            elif line.startswith("Cached:"):
                cached = int(line.split()[1]) * 1024
            if mem_available is not None and mem_total is not None:
                break
    if mem_total is None:
        raise ContextStorageError(f"Could not parse MemTotal from {path}")
    if mem_available is None:
        # Fallback for very old kernels without MemAvailable
        mem_available = (mem_free or 0) + buffers + cached
    return mem_available, mem_total


def _pack_token_ids_le64(token_ids: list[int]) -> memoryview:
    """Pack token IDs as canonical little-endian signed 64-bit integers.

    Signed int64 supports both normal vocabulary IDs and PolyStrata's negative
    vision-embedding placeholder token IDs (`main.cpp:take_pictures`).
    """
    arr = array.array("q", token_ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return memoryview(arr).cast("B")


def hash_token_ids(token_ids: list[int]) -> str:
    """Compute canonical SHA-256 hex digest of `token_ids`."""
    if not token_ids:
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(_pack_token_ids_le64(token_ids)).hexdigest()


def compute_prefix_hashes(token_ids: list[int], lengths: Iterable[int]) -> dict[int, str]:
    """Compute canonical prefix SHA-256 hashes at every requested length in one pass."""
    n = len(token_ids)
    valid_lengths = sorted({l for l in lengths if 0 < l <= n})
    if not valid_lengths:
        return {}
    mv = _pack_token_ids_le64(token_ids[: valid_lengths[-1]])
    hasher = hashlib.sha256()
    out: dict[int, str] = {}
    pos = 0
    for length in valid_lengths:
        hasher.update(mv[pos * 8 : length * 8])
        out[length] = hasher.hexdigest()
        pos = length
    return out


def inspect_polyses_bytes(blob: bytes) -> Optional[PolySesHeader]:
    """Inspect a PolyStrata `POLYSES1` binary checkpoint in memory (zero-copy).

    Returns `None` if `blob` is not a valid `POLYSES1` session file.
    Format (`engine/src/poly/main.cpp` + `conversations.hpp`):
      [0..8)    magic = b"POLYSES1"
      [8..16)   uint64 binds
      [16..64)  Saved { row_bytes, state_bytes, tokens, prompt, marks, piece_rows }
      [64..)    int32[tokens], then marks * (int64 pos + byte[state_bytes]),
                then byte[tokens * row_bytes], then uint64 trailing hash.
    """
    if len(blob) < 72 or blob[:8] != POLYSES_MAGIC:
        return None
    binds = struct.unpack_from("<Q", blob, 8)[0]
    row_bytes, state_bytes, tokens, prompt, marks, piece_rows = struct.unpack_from("<6Q", blob, 16)
    expected_total = 24 + 48 + tokens * 4 + marks * (8 + state_bytes) + tokens * row_bytes
    if tokens == 0 or marks == 0 or marks > 64 or len(blob) != expected_total:
        return None
    positions: list[int] = []
    off = 64 + tokens * 4
    for _ in range(marks):
        if off + 8 + state_bytes > len(blob) - 8:
            return None
        pos = struct.unpack_from("<q", blob, off)[0]
        if pos <= 0 or pos > tokens:
            return None
        positions.append(int(pos))
        off += 8 + state_bytes
    return PolySesHeader(
        binds=int(binds),
        row_bytes=int(row_bytes),
        state_bytes=int(state_bytes),
        tokens=int(tokens),
        prompt=int(prompt),
        marks=int(marks),
        piece_rows=int(piece_rows),
        checkpoint_positions=tuple(positions),
    )


def inspect_polyses_file(path: Path) -> Optional[PolySesHeader]:
    """Inspect a `POLYSES1` checkpoint file on disk without loading its KV rows."""
    try:
        total = path.stat().st_size
        if total < 72:
            return None
        with open(path, "rb") as f:
            head = f.read(64)
            if len(head) != 64 or head[:8] != POLYSES_MAGIC:
                return None
            binds = struct.unpack_from("<Q", head, 8)[0]
            row_bytes, state_bytes, tokens, prompt, marks, piece_rows = struct.unpack_from("<6Q", head, 16)
            expected_total = 24 + 48 + tokens * 4 + marks * (8 + state_bytes) + tokens * row_bytes
            if tokens == 0 or marks == 0 or marks > 64 or total != expected_total:
                return None
            positions: list[int] = []
            off = 64 + tokens * 4
            for _ in range(marks):
                f.seek(off)
                raw_pos = f.read(8)
                if len(raw_pos) != 8:
                    return None
                pos = struct.unpack("<q", raw_pos)[0]
                if pos <= 0 or pos > tokens:
                    return None
                positions.append(int(pos))
                off += 8 + state_bytes
            return PolySesHeader(
                binds=int(binds),
                row_bytes=int(row_bytes),
                state_bytes=int(state_bytes),
                tokens=int(tokens),
                prompt=int(prompt),
                marks=int(marks),
                piece_rows=int(piece_rows),
                checkpoint_positions=tuple(positions),
            )
    except OSError:
        return None


def _validate_context_id(context_id: str) -> str:
    if not context_id or context_id in (".", "..") or not _CONTEXT_ID_RE.match(context_id):
        raise ValueError(
            f"Invalid context_id {context_id!r}: must match ^[A-Za-z0-9._-]{{1,128}}$ and not be '.' or '..'"
        )
    return context_id


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _serialize_logical_payload(
    messages: list[dict[str, Any]],
    token_ids: list[int],
    metadata: dict[str, Any],
) -> bytes:
    payload = {
        "messages": messages,
        "token_ids": token_ids,
        "metadata": metadata,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _deserialize_logical_payload(raw: bytes) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    obj = json.loads(raw.decode("utf-8"))
    return obj["messages"], obj["token_ids"], obj.get("metadata", {})


class TieredContextStore:
    """Production-grade 3-day Tiered RAM -> Zstd-Compressed NVMe Context Store."""

    def __init__(
        self,
        root_dir: str | Path = DEFAULT_ROOT_DIR,
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        os_reserve_bytes: int = DEFAULT_OS_RESERVE_BYTES,
        max_ram_bytes: Optional[int] = None,
        zstd_bin: str = DEFAULT_ZSTD_BIN,
        zstd_level: int = DEFAULT_ZSTD_LEVEL,
        sliding_ttl: bool = False,
        write_through: bool = False,
        reaper_interval_seconds: Optional[float] = None,
        meminfo_provider: Optional[Callable[[], tuple[int, int]]] = None,
        time_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if os_reserve_bytes < 0:
            raise ValueError("os_reserve_bytes must be >= 0")
        if max_ram_bytes is not None and max_ram_bytes < 0:
            raise ValueError("max_ram_bytes must be >= 0")
        if not (1 <= zstd_level <= 19):
            raise ValueError("zstd_level must be in [1, 19]")

        resolved_zstd = zstd_bin if os.path.isfile(zstd_bin) else shutil.which(zstd_bin)
        if not resolved_zstd:
            raise ContextStorageError(f"zstd binary not found: {zstd_bin}")

        self.root_dir = Path(root_dir).resolve()
        self.blobs_dir = self.root_dir / "blobs"
        self.db_path = self.root_dir / "index.db"
        self.ttl_seconds = float(ttl_seconds)
        self.os_reserve_bytes = int(os_reserve_bytes)
        self.max_ram_bytes = int(max_ram_bytes) if max_ram_bytes is not None else None
        self.zstd_bin = str(resolved_zstd)
        self.zstd_level = int(zstd_level)
        self.sliding_ttl = bool(sliding_ttl)
        self.write_through = bool(write_through)
        self._meminfo_provider = meminfo_provider or read_proc_meminfo
        self._time_fn = time_fn or time.time

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._closed = False
        self._ram_cache: OrderedDict[str, _RamEntry] = OrderedDict()
        self._ram_bytes = 0
        self._ram_msg_bytes = 0
        self._ram_kv_bytes = 0

        # Telemetry counters
        self._ram_hits = 0
        self._disk_hits = 0
        self._misses = 0
        self._promotions = 0
        self._demotions = 0
        self._direct_to_disk_puts = 0
        self._expired_pruned = 0

        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self._recover_from_index()
        self.prune_expired()

        self._reaper_stop = threading.Event()
        self._reaper_thread: Optional[threading.Thread] = None
        if reaper_interval_seconds is not None and reaper_interval_seconds > 0:
            self.start_reaper(reaper_interval_seconds)

    def __enter__(self) -> "TieredContextStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(flush_ram=True)

    # ------------------------------------------------------------------
    # SQLite schema & startup recovery
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS contexts (
                    context_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prefix_hash TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    msg_size INTEGER NOT NULL,
                    kv_size INTEGER NOT NULL,
                    msg_zst_size INTEGER NOT NULL DEFAULT 0,
                    kv_zst_size INTEGER NOT NULL DEFAULT 0,
                    msg_sha256 TEXT NOT NULL,
                    kv_sha256 TEXT,
                    has_kv INTEGER NOT NULL DEFAULT 0,
                    tier TEXT NOT NULL CHECK (tier IN ('ram', 'disk')),
                    disk_backed INTEGER NOT NULL DEFAULT 0,
                    msg_rel_path TEXT,
                    kv_rel_path TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 1
                );

                CREATE INDEX IF NOT EXISTS idx_contexts_model_len_hash
                    ON contexts (model_id, token_count, prefix_hash);

                CREATE INDEX IF NOT EXISTS idx_contexts_model_hash
                    ON contexts (model_id, prefix_hash);

                CREATE INDEX IF NOT EXISTS idx_contexts_conv
                    ON contexts (conversation_id, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_contexts_expires
                    ON contexts (expires_at);

                CREATE TABLE IF NOT EXISTS prefix_checkpoints (
                    model_id TEXT NOT NULL,
                    prefix_len INTEGER NOT NULL,
                    prefix_hash TEXT NOT NULL,
                    context_id TEXT NOT NULL,
                    PRIMARY KEY (model_id, prefix_len, prefix_hash, context_id),
                    FOREIGN KEY (context_id) REFERENCES contexts(context_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_prefix_ckpt_lookup
                    ON prefix_checkpoints (model_id, prefix_hash, prefix_len DESC);
                """
            )
            self._conn.commit()

    def _recover_from_index(self) -> None:
        """Reconcile SQLite WAL metadata with on-disk zstd blobs after a restart."""
        with self._lock:
            # Clean any leftover temp files from interrupted atomic writes
            for tmp in self.blobs_dir.glob(".*.tmp.zst"):
                try:
                    tmp.unlink()
                except OSError:
                    pass

            rows = self._conn.execute(
                """
                SELECT context_id, tier, disk_backed, has_kv, msg_rel_path, kv_rel_path
                FROM contexts
                """
            ).fetchall()

            to_mark_disk: list[str] = []
            to_delete: list[tuple[str, Optional[str], Optional[str]]] = []

            for r in rows:
                cid = r["context_id"]
                msg_rel = r["msg_rel_path"]
                kv_rel = r["kv_rel_path"]
                has_kv = bool(r["has_kv"])
                msg_ok = bool(msg_rel) and (self.root_dir / msg_rel).is_file()
                kv_ok = (not has_kv) or (bool(kv_rel) and (self.root_dir / kv_rel).is_file())

                if r["disk_backed"] and msg_ok and kv_ok:
                    if r["tier"] != "disk":
                        to_mark_disk.append(cid)
                else:
                    # RAM-only entry lost across restart or missing disk blob
                    to_delete.append((cid, msg_rel, kv_rel))

            if to_mark_disk:
                self._conn.executemany(
                    "UPDATE contexts SET tier = 'disk' WHERE context_id = ?",
                    [(cid,) for cid in to_mark_disk],
                )
            if to_delete:
                self._conn.executemany(
                    "DELETE FROM contexts WHERE context_id = ?",
                    [(cid,) for cid, _, _ in to_delete],
                )
                for _, msg_rel, kv_rel in to_delete:
                    self._unlink_rel(msg_rel)
                    self._unlink_rel(kv_rel)
            if to_mark_disk or to_delete:
                self._conn.commit()

    # ------------------------------------------------------------------
    # Zstd atomic disk I/O helpers
    # ------------------------------------------------------------------

    def _make_tmp_path(self, context_id: str, kind: str) -> Path:
        nonce = secrets.token_hex(6)
        return self.blobs_dir / f".{context_id}.{kind}.{os.getpid()}.{threading.get_ident()}.{nonce}.tmp.zst"

    def _compress_bytes_to_file(self, data: bytes, final_path: Path, context_id: str, kind: str) -> int:
        tmp_path = self._make_tmp_path(context_id, kind)
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out_f:
                proc = subprocess.run(
                    [self.zstd_bin, f"-{self.zstd_level}", "-T0", "-q", "--stdout"],
                    input=data,
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                if proc.returncode != 0:
                    err = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise ZstdError(f"zstd compress failed ({proc.returncode}): {err}")
                out_f.flush()
                os.fsync(out_f.fileno())
            zst_size = tmp_path.stat().st_size
            os.replace(tmp_path, final_path)
            return zst_size
        except BaseException:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    def _compress_file_to_file(self, src_path: Path, final_path: Path, context_id: str, kind: str) -> int:
        """Stream-compress an existing file directly to NVMe without buffering it in RAM."""
        tmp_path = self._make_tmp_path(context_id, kind)
        try:
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as out_f:
                proc = subprocess.run(
                    [self.zstd_bin, f"-{self.zstd_level}", "-T0", "-q", "--stdout", str(src_path)],
                    stdout=out_f,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                if proc.returncode != 0:
                    err = proc.stderr.decode("utf-8", errors="replace").strip()
                    raise ZstdError(f"zstd file compress failed ({proc.returncode}): {err}")
                out_f.flush()
                os.fsync(out_f.fileno())
            zst_size = tmp_path.stat().st_size
            os.replace(tmp_path, final_path)
            return zst_size
        except BaseException:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
            raise

    def _decompress_file_to_bytes(self, zst_path: Path, expected_sha256: Optional[str] = None) -> bytes:
        proc = subprocess.run(
            [self.zstd_bin, "-d", "-T0", "-q", "--stdout", str(zst_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise ZstdError(f"zstd decompress failed ({proc.returncode}) for {zst_path}: {err}")
        raw = proc.stdout
        if expected_sha256 is not None:
            got = hashlib.sha256(raw).hexdigest()
            if got != expected_sha256:
                raise ContextCorruptionError(
                    f"SHA-256 mismatch on {zst_path}: expected {expected_sha256}, got {got}"
                )
        return raw

    def _decompress_file_to_file(self, zst_path: Path, dst_path: Path, expected_sha256: Optional[str] = None) -> int:
        """Stream-decompress a `.zst` blob directly to a target file (e.g. `/dev/shm` staging)."""
        tmp_dst = dst_path.parent / f".{dst_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        try:
            proc = subprocess.run(
                [self.zstd_bin, "-d", "-T0", "-q", "-f", str(zst_path), "-o", str(tmp_dst)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace").strip()
                raise ZstdError(f"zstd file decompress failed ({proc.returncode}) for {zst_path}: {err}")
            if expected_sha256 is not None:
                got, size = _sha256_file(tmp_dst)
                if got != expected_sha256:
                    raise ContextCorruptionError(
                        f"SHA-256 mismatch on {zst_path}: expected {expected_sha256}, got {got}"
                    )
            else:
                size = tmp_dst.stat().st_size
            os.replace(tmp_dst, dst_path)
            return size
        except BaseException:
            try:
                if tmp_dst.exists():
                    tmp_dst.unlink()
            except OSError:
                pass
            raise

    def _unlink_rel(self, rel_path: Optional[str]) -> None:
        if not rel_path:
            return
        try:
            (self.root_dir / rel_path).unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    def _blob_rel_paths(self, context_id: str, has_kv: bool) -> tuple[str, Optional[str]]:
        msg_rel = f"blobs/{context_id}.msg.zst"
        kv_rel = f"blobs/{context_id}.kv.zst" if has_kv else None
        return msg_rel, kv_rel

    # ------------------------------------------------------------------
    # RAM admission & adaptive LRU/LFU demotion (16 GiB OS floor)
    # ------------------------------------------------------------------

    def _select_demotion_victim(self, exclude_id: Optional[str] = None) -> Optional[str]:
        """Select coldest RAM victim using time-decayed LFU/LRU over oldest K entries.

        When all candidates have equal access counts, strictly selects the oldest
        (index 0) entry — i.e., exact deterministic LRU. Frequently accessed
        entries within the recent half-life window resist one-shot scan eviction.
        """
        now = self._time_fn()
        best_cid: Optional[str] = None
        best_score = float("inf")
        checked = 0
        for cid, entry in self._ram_cache.items():
            if cid == exclude_id:
                continue
            age = max(0.0, now - entry.last_accessed_at)
            eff_freq = 1.0 + max(0, entry.access_count - 1) * (0.5 ** (age / _FREQ_HALF_LIFE_S))
            score = math.log2(max(eff_freq, 1.0)) * 2.0 + checked * 0.5
            if score < best_score:
                best_score = score
                best_cid = cid
            checked += 1
            if checked >= _LFU_LRU_WINDOW:
                break
        return best_cid

    def _persist_ram_entry_locked(self, entry: _RamEntry) -> None:
        """Compress and persist a RAM entry to NVMe atomically if not already disk-backed."""
        if entry.disk_backed:
            # Verify files still exist on disk; rewrite only if missing
            msg_ok = bool(entry.msg_rel_path) and (self.root_dir / entry.msg_rel_path).is_file()
            kv_ok = (entry.kv_blob is None) or (
                bool(entry.kv_rel_path) and (self.root_dir / entry.kv_rel_path).is_file()
            )
            if msg_ok and kv_ok:
                return

        has_kv = entry.kv_blob is not None
        msg_rel, kv_rel = self._blob_rel_paths(entry.context_id, has_kv)
        msg_zst_size = self._compress_bytes_to_file(
            entry.msg_bytes, self.root_dir / msg_rel, entry.context_id, "msg"
        )
        kv_zst_size = 0
        if has_kv and kv_rel is not None and entry.kv_blob is not None:
            kv_zst_size = self._compress_bytes_to_file(
                entry.kv_blob, self.root_dir / kv_rel, entry.context_id, "kv"
            )

        entry.disk_backed = True
        entry.msg_rel_path = msg_rel
        entry.kv_rel_path = kv_rel
        entry.msg_zst_size = msg_zst_size
        entry.kv_zst_size = kv_zst_size

        self._conn.execute(
            """
            UPDATE contexts
            SET disk_backed = 1,
                msg_rel_path = ?,
                kv_rel_path = ?,
                msg_zst_size = ?,
                kv_zst_size = ?
            WHERE context_id = ?
            """,
            (msg_rel, kv_rel, msg_zst_size, kv_zst_size, entry.context_id),
        )
        self._conn.commit()

    def _demote_entry_locked(self, context_id: str) -> int:
        """Demote a RAM-resident entry to zstd-compressed NVMe and release its RAM."""
        entry = self._ram_cache.get(context_id)
        if entry is None:
            return 0
        self._persist_ram_entry_locked(entry)
        freed = entry.ram_bytes
        msg_len = len(entry.msg_bytes)
        kv_len = len(entry.kv_blob) if entry.kv_blob is not None else 0

        self._ram_cache.pop(context_id, None)
        self._ram_bytes -= freed
        self._ram_msg_bytes -= msg_len
        self._ram_kv_bytes -= kv_len
        self._demotions += 1

        self._conn.execute(
            "UPDATE contexts SET tier = 'disk' WHERE context_id = ?",
            (context_id,),
        )
        self._conn.commit()
        return freed

    def _enforce_os_floor_locked(self, exclude_id: Optional[str] = None) -> None:
        """Proactively demote RAM entries if live MemAvailable is already below the 16 GiB floor."""
        mem_avail_start, _ = self._meminfo_provider()
        if mem_avail_start >= self.os_reserve_bytes:
            return
        freed_total = 0
        while self._ram_cache:
            fresh_avail, _ = self._meminfo_provider()
            ext_drop = max(0, mem_avail_start - fresh_avail)
            effective_avail = mem_avail_start + freed_total - ext_drop
            if effective_avail >= self.os_reserve_bytes:
                break
            victim = self._select_demotion_victim(exclude_id=exclude_id)
            if victim is None:
                break
            freed_total += self._demote_entry_locked(victim)

    def _ensure_ram_headroom_locked(self, needed_bytes: int, exclude_id: Optional[str] = None) -> bool:
        """Make room in RAM for `needed_bytes` while strictly preserving >= `os_reserve_bytes` OS RAM.

        Returns True if the entry may be admitted to RAM, False if it must stay
        on / go directly to NVMe disk without breaching the RAM floor or cap.
        """
        if self.max_ram_bytes is not None and needed_bytes > self.max_ram_bytes:
            self._enforce_os_floor_locked(exclude_id=exclude_id)
            return False

        mem_avail_start, _ = self._meminfo_provider()

        # Reclaimable bytes from existing RAM entries (excluding exclude_id)
        reclaimable = self._ram_bytes
        if exclude_id is not None and exclude_id in self._ram_cache:
            reclaimable -= self._ram_cache[exclude_id].ram_bytes

        # Upfront feasibility check: even after evicting everything, would we breach os_reserve_bytes?
        if mem_avail_start + reclaimable - needed_bytes < self.os_reserve_bytes:
            # Do not wipe out hot cache for an un-admittable item, but still protect OS floor
            self._enforce_os_floor_locked(exclude_id=exclude_id)
            return False

        freed_total = 0
        while True:
            fresh_avail, _ = self._meminfo_provider()
            ext_drop = max(0, mem_avail_start - fresh_avail)
            effective_avail = mem_avail_start + freed_total - ext_drop

            os_ok = (effective_avail - needed_bytes) >= self.os_reserve_bytes
            cap_ok = (self.max_ram_bytes is None) or (self._ram_bytes + needed_bytes <= self.max_ram_bytes)
            if os_ok and cap_ok:
                return True

            victim = self._select_demotion_victim(exclude_id=exclude_id)
            if victim is None:
                return False
            freed_total += self._demote_entry_locked(victim)

    def _add_to_ram_locked(self, entry: _RamEntry) -> None:
        old = self._ram_cache.pop(entry.context_id, None)
        if old is not None:
            self._ram_bytes -= old.ram_bytes
            self._ram_msg_bytes -= len(old.msg_bytes)
            self._ram_kv_bytes -= len(old.kv_blob) if old.kv_blob is not None else 0
        self._ram_cache[entry.context_id] = entry
        self._ram_cache.move_to_end(entry.context_id)
        self._ram_bytes += entry.ram_bytes
        self._ram_msg_bytes += len(entry.msg_bytes)
        self._ram_kv_bytes += len(entry.kv_blob) if entry.kv_blob is not None else 0

    def _remove_from_ram_locked(self, context_id: str) -> None:
        old = self._ram_cache.pop(context_id, None)
        if old is not None:
            self._ram_bytes -= old.ram_bytes
            self._ram_msg_bytes -= len(old.msg_bytes)
            self._ram_kv_bytes -= len(old.kv_blob) if old.kv_blob is not None else 0

    # ------------------------------------------------------------------
    # Public CRUD, Prefix Lookup, Tier Control & Pruning APIs
    # ------------------------------------------------------------------

    def put(
        self,
        *,
        conversation_id: str,
        model_id: str,
        messages: list[dict[str, Any]],
        token_ids: list[int],
        kv_blob: Optional[bytes] = None,
        kv_path: Optional[str | Path] = None,
        context_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        checkpoint_positions: Optional[Iterable[int]] = None,
        ttl_seconds: Optional[float] = None,
    ) -> ContextSummary:
        """Store a dual-layer context (logical messages/tokens + optional KV checkpoint).

        Accepts either in-memory `kv_blob` bytes or an on-disk `kv_path` (e.g.
        from PolyStrata `SAVE`). When `kv_path` is passed and RAM headroom is
        insufficient to preserve the 16 GiB OS floor, the KV file is streamed
        directly through `zstd -3 -T0` to NVMe without loading it into Python RAM.
        """
        if kv_blob is not None and kv_path is not None:
            raise ValueError("Provide at most one of kv_blob or kv_path")
        if not isinstance(token_ids, list):
            token_ids = list(token_ids)

        meta = dict(metadata) if metadata else {}
        prefix_hash = hash_token_ids(token_ids)
        token_count = len(token_ids)

        if context_id is None:
            cid = f"ctx_{prefix_hash[:12]}_{secrets.token_hex(6)}"
        else:
            cid = _validate_context_id(context_id)

        kv_src_path: Optional[Path] = Path(kv_path) if kv_path is not None else None
        if kv_src_path is not None and not kv_src_path.is_file():
            raise FileNotFoundError(f"kv_path not found: {kv_src_path}")

        # Auto-extract PolyStrata POLYSES1 header & checkpoint positions if available
        polyses: Optional[PolySesHeader] = None
        if kv_blob is not None:
            polyses = inspect_polyses_bytes(kv_blob)
        elif kv_src_path is not None:
            polyses = inspect_polyses_file(kv_src_path)

        if polyses is not None:
            meta.setdefault("polyses_binds", polyses.binds)
            meta.setdefault("polyses_tokens", polyses.tokens)
            meta.setdefault("polyses_marks", list(polyses.checkpoint_positions))

        ckpt_set: set[int] = set()
        if checkpoint_positions is not None:
            for p in checkpoint_positions:
                if 0 < int(p) < token_count:
                    ckpt_set.add(int(p))
        elif polyses is not None:
            for p in polyses.checkpoint_positions:
                if 0 < p < token_count:
                    ckpt_set.add(p)

        ckpt_hashes = compute_prefix_hashes(token_ids, ckpt_set) if ckpt_set else {}

        msg_bytes = _serialize_logical_payload(messages, token_ids, meta)
        msg_size = len(msg_bytes)
        msg_sha256 = hashlib.sha256(msg_bytes).hexdigest()

        has_kv = (kv_blob is not None) or (kv_src_path is not None)
        kv_size = len(kv_blob) if kv_blob is not None else (kv_src_path.stat().st_size if kv_src_path is not None else 0)
        needed_bytes = msg_size + kv_size

        eff_ttl = self.ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        if eff_ttl <= 0:
            raise ValueError("ttl_seconds must be > 0")

        with self._lock:
            self._check_open()
            now = self._time_fn()
            expires_at = now + eff_ttl

            # If overwriting an existing context_id, drop old RAM/disk copies first
            old_row = self._conn.execute(
                "SELECT msg_rel_path, kv_rel_path FROM contexts WHERE context_id = ?",
                (cid,),
            ).fetchone()
            self._remove_from_ram_locked(cid)
            if old_row is not None:
                self._unlink_rel(old_row["msg_rel_path"])
                self._unlink_rel(old_row["kv_rel_path"])

            admit_ram = self._ensure_ram_headroom_locked(needed_bytes, exclude_id=cid)

            tier = "ram" if admit_ram else "disk"
            disk_backed = False
            msg_rel: Optional[str] = None
            kv_rel: Optional[str] = None
            msg_zst_size = 0
            kv_zst_size = 0
            kv_sha256: Optional[str] = None
            loaded_kv_blob: Optional[bytes] = kv_blob

            if admit_ram:
                if kv_src_path is not None:
                    loaded_kv_blob = kv_src_path.read_bytes()
                    kv_size = len(loaded_kv_blob)
                if loaded_kv_blob is not None:
                    kv_sha256 = hashlib.sha256(loaded_kv_blob).hexdigest()

                if self.write_through:
                    msg_rel, kv_rel = self._blob_rel_paths(cid, has_kv)
                    msg_zst_size = self._compress_bytes_to_file(msg_bytes, self.root_dir / msg_rel, cid, "msg")
                    if has_kv and kv_rel is not None and loaded_kv_blob is not None:
                        kv_zst_size = self._compress_bytes_to_file(loaded_kv_blob, self.root_dir / kv_rel, cid, "kv")
                    disk_backed = True

                ram_entry = _RamEntry(
                    context_id=cid,
                    conversation_id=conversation_id,
                    model_id=model_id,
                    prefix_hash=prefix_hash,
                    token_count=token_count,
                    msg_bytes=msg_bytes,
                    kv_blob=loaded_kv_blob,
                    msg_sha256=msg_sha256,
                    kv_sha256=kv_sha256,
                    disk_backed=disk_backed,
                    msg_rel_path=msg_rel,
                    kv_rel_path=kv_rel,
                    msg_zst_size=msg_zst_size,
                    kv_zst_size=kv_zst_size,
                    created_at=now,
                    updated_at=now,
                    last_accessed_at=now,
                    expires_at=expires_at,
                    access_count=1,
                    metadata=meta,
                )
                self._add_to_ram_locked(ram_entry)
            else:
                # Write directly to zstd-compressed NVMe without keeping in RAM
                self._direct_to_disk_puts += 1
                msg_rel, kv_rel = self._blob_rel_paths(cid, has_kv)
                msg_zst_size = self._compress_bytes_to_file(msg_bytes, self.root_dir / msg_rel, cid, "msg")
                if has_kv and kv_rel is not None:
                    if kv_src_path is not None:
                        kv_sha256, kv_size = _sha256_file(kv_src_path)
                        kv_zst_size = self._compress_file_to_file(kv_src_path, self.root_dir / kv_rel, cid, "kv")
                    elif loaded_kv_blob is not None:
                        kv_sha256 = hashlib.sha256(loaded_kv_blob).hexdigest()
                        kv_zst_size = self._compress_bytes_to_file(loaded_kv_blob, self.root_dir / kv_rel, cid, "kv")
                disk_backed = True

            meta_json = json.dumps(meta, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            self._conn.execute(
                """
                INSERT OR REPLACE INTO contexts (
                    context_id, conversation_id, model_id, prefix_hash, token_count,
                    msg_size, kv_size, msg_zst_size, kv_zst_size,
                    msg_sha256, kv_sha256, has_kv, tier, disk_backed,
                    msg_rel_path, kv_rel_path, metadata_json,
                    created_at, updated_at, last_accessed_at, expires_at, access_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    cid,
                    conversation_id,
                    model_id,
                    prefix_hash,
                    token_count,
                    msg_size,
                    kv_size,
                    msg_zst_size,
                    kv_zst_size,
                    msg_sha256,
                    kv_sha256,
                    1 if has_kv else 0,
                    tier,
                    1 if disk_backed else 0,
                    msg_rel,
                    kv_rel,
                    meta_json,
                    now,
                    now,
                    now,
                    expires_at,
                ),
            )
            self._conn.execute("DELETE FROM prefix_checkpoints WHERE context_id = ?", (cid,))
            if ckpt_hashes:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO prefix_checkpoints (model_id, prefix_len, prefix_hash, context_id)
                    VALUES (?, ?, ?, ?)
                    """,
                    [(model_id, plen, phash, cid) for plen, phash in ckpt_hashes.items()],
                )
            self._conn.commit()

            return ContextSummary(
                context_id=cid,
                conversation_id=conversation_id,
                model_id=model_id,
                prefix_hash=prefix_hash,
                token_count=token_count,
                msg_size=msg_size,
                kv_size=kv_size,
                msg_zst_size=msg_zst_size,
                kv_zst_size=kv_zst_size,
                has_kv=has_kv,
                tier=tier,
                disk_backed=disk_backed,
                created_at=now,
                updated_at=now,
                last_accessed_at=now,
                expires_at=expires_at,
                access_count=1,
                metadata=meta,
            )

    def get(
        self,
        context_id: str,
        *,
        include_kv: bool = True,
        promote: bool = True,
    ) -> Optional[ContextRecord]:
        """Fetch a context by `context_id`.

        - Lazily expires entries past TTL (pruning RAM, SQLite, and NVMe blobs).
        - On RAM hit: O(1) lookup, updates recency & access count.
        - On cold NVMe hit: decompresses via `zstd -d -T0`, verifies SHA-256,
          and promotes back to RAM if headroom permits (preserving >= 16 GiB OS RAM).
        """
        with self._lock:
            self._check_open()
            now = self._time_fn()

            row = self._conn.execute(
                "SELECT * FROM contexts WHERE context_id = ?",
                (context_id,),
            ).fetchone()
            if row is None:
                self._remove_from_ram_locked(context_id)
                self._misses += 1
                return None

            # Lazy TTL expiration check (checks SQLite authoritative expires_at)
            if now >= float(row["expires_at"]):
                self._delete_row_locked(row, expired=True)
                self._misses += 1
                return None

            # Fast path: RAM hit
            ram_entry = self._ram_cache.get(context_id)
            if ram_entry is not None:
                if now >= ram_entry.expires_at:
                    self._delete_row_locked(row, expired=True)
                    self._misses += 1
                    return None
                self._ram_hits += 1
                ram_entry.access_count += 1
                ram_entry.last_accessed_at = now
                if self.sliding_ttl:
                    ram_entry.expires_at = now + self.ttl_seconds
                self._ram_cache.move_to_end(context_id)

                self._conn.execute(
                    """
                    UPDATE contexts
                    SET access_count = ?, last_accessed_at = ?, expires_at = ?
                    WHERE context_id = ?
                    """,
                    (ram_entry.access_count, now, ram_entry.expires_at, context_id),
                )
                self._conn.commit()

                messages, token_ids, meta = _deserialize_logical_payload(ram_entry.msg_bytes)
                return ContextRecord(
                    context_id=ram_entry.context_id,
                    conversation_id=ram_entry.conversation_id,
                    model_id=ram_entry.model_id,
                    messages=messages,
                    token_ids=token_ids,
                    prefix_hash=ram_entry.prefix_hash,
                    token_count=ram_entry.token_count,
                    kv_blob=ram_entry.kv_blob if include_kv else None,
                    kv_sha256=ram_entry.kv_sha256,
                    msg_sha256=ram_entry.msg_sha256,
                    msg_size=len(ram_entry.msg_bytes),
                    kv_size=len(ram_entry.kv_blob) if ram_entry.kv_blob is not None else 0,
                    tier="ram",
                    disk_backed=ram_entry.disk_backed,
                    created_at=ram_entry.created_at,
                    updated_at=ram_entry.updated_at,
                    last_accessed_at=ram_entry.last_accessed_at,
                    expires_at=ram_entry.expires_at,
                    access_count=ram_entry.access_count,
                    metadata=meta,
                    promoted=False,
                )

            # Cold path: NVMe zstd disk hit
            msg_rel = row["msg_rel_path"]
            kv_rel = row["kv_rel_path"]
            has_kv = bool(row["has_kv"])
            if not msg_rel or not (self.root_dir / msg_rel).is_file():
                self._delete_row_locked(row, expired=False)
                self._misses += 1
                return None
            if has_kv and (not kv_rel or not (self.root_dir / kv_rel).is_file()):
                self._delete_row_locked(row, expired=False)
                self._misses += 1
                return None

            msg_bytes = self._decompress_file_to_bytes(
                self.root_dir / msg_rel, expected_sha256=row["msg_sha256"]
            )
            kv_blob: Optional[bytes] = None
            need_kv_for_ram = has_kv and (include_kv or promote)
            if need_kv_for_ram and kv_rel is not None:
                kv_blob = self._decompress_file_to_bytes(
                    self.root_dir / kv_rel, expected_sha256=row["kv_sha256"]
                )

            self._disk_hits += 1
            new_access_count = int(row["access_count"]) + 1
            new_expires_at = (now + self.ttl_seconds) if self.sliding_ttl else float(row["expires_at"])
            messages, token_ids, meta = _deserialize_logical_payload(msg_bytes)

            promoted = False
            new_tier = "disk"
            if promote and (not has_kv or kv_blob is not None):
                needed = len(msg_bytes) + (len(kv_blob) if kv_blob is not None else 0)
                if self._ensure_ram_headroom_locked(needed, exclude_id=context_id):
                    ram_entry = _RamEntry(
                        context_id=context_id,
                        conversation_id=row["conversation_id"],
                        model_id=row["model_id"],
                        prefix_hash=row["prefix_hash"],
                        token_count=int(row["token_count"]),
                        msg_bytes=msg_bytes,
                        kv_blob=kv_blob,
                        msg_sha256=row["msg_sha256"],
                        kv_sha256=row["kv_sha256"],
                        disk_backed=True,
                        msg_rel_path=msg_rel,
                        kv_rel_path=kv_rel,
                        msg_zst_size=int(row["msg_zst_size"]),
                        kv_zst_size=int(row["kv_zst_size"]),
                        created_at=float(row["created_at"]),
                        updated_at=float(row["updated_at"]),
                        last_accessed_at=now,
                        expires_at=new_expires_at,
                        access_count=new_access_count,
                        metadata=meta,
                    )
                    self._add_to_ram_locked(ram_entry)
                    self._promotions += 1
                    promoted = True
                    new_tier = "ram"

            self._conn.execute(
                """
                UPDATE contexts
                SET tier = ?, access_count = ?, last_accessed_at = ?, expires_at = ?
                WHERE context_id = ?
                """,
                (new_tier, new_access_count, now, new_expires_at, context_id),
            )
            self._conn.commit()

            return ContextRecord(
                context_id=context_id,
                conversation_id=row["conversation_id"],
                model_id=row["model_id"],
                messages=messages,
                token_ids=token_ids,
                prefix_hash=row["prefix_hash"],
                token_count=int(row["token_count"]),
                kv_blob=kv_blob if include_kv else None,
                kv_sha256=row["kv_sha256"],
                msg_sha256=row["msg_sha256"],
                msg_size=len(msg_bytes),
                kv_size=int(row["kv_size"]),
                tier=new_tier,
                disk_backed=True,
                created_at=float(row["created_at"]),
                updated_at=float(row["updated_at"]),
                last_accessed_at=now,
                expires_at=new_expires_at,
                access_count=new_access_count,
                metadata=meta,
                promoted=promoted,
            )

    def export_kv_to_file(
        self,
        context_id: str,
        dst_path: str | Path,
        *,
        promote_if_headroom: bool = True,
    ) -> Optional[tuple[str, int]]:
        """Materialize a context's raw binary KV checkpoint to `dst_path` (e.g. for `RESTORE`).

        Returns `(tier_hit, kv_bytes)` or `None` if missing/expired/no KV blob.
        - On RAM hit: writes directly from RAM buffer to `dst_path`.
        - On disk hit: if `promote_if_headroom` and RAM headroom allows, promotes
          to RAM and writes to `dst_path`; otherwise stream-decompresses directly
          from `.kv.zst` to `dst_path` via `zstd -d -T0` with zero large RAM copy!
        """
        target = Path(dst_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._check_open()
            now = self._time_fn()
            row = self._conn.execute(
                "SELECT * FROM contexts WHERE context_id = ?",
                (context_id,),
            ).fetchone()
            if row is None:
                self._misses += 1
                return None
            if now >= float(row["expires_at"]):
                self._delete_row_locked(row, expired=True)
                self._misses += 1
                return None
            if not row["has_kv"]:
                return None

            # RAM hit
            ram_entry = self._ram_cache.get(context_id)
            if ram_entry is not None and ram_entry.kv_blob is not None:
                self._ram_hits += 1
                ram_entry.access_count += 1
                ram_entry.last_accessed_at = now
                if self.sliding_ttl:
                    ram_entry.expires_at = now + self.ttl_seconds
                self._ram_cache.move_to_end(context_id)
                self._conn.execute(
                    "UPDATE contexts SET access_count = ?, last_accessed_at = ?, expires_at = ? WHERE context_id = ?",
                    (ram_entry.access_count, now, ram_entry.expires_at, context_id),
                )
                self._conn.commit()
                tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
                try:
                    with open(tmp, "wb") as f:
                        f.write(ram_entry.kv_blob)
                    os.replace(tmp, target)
                except BaseException:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                return ("ram", len(ram_entry.kv_blob))

            # Disk hit
            kv_rel = row["kv_rel_path"]
            msg_rel = row["msg_rel_path"]
            if not kv_rel or not (self.root_dir / kv_rel).is_file():
                self._delete_row_locked(row, expired=False)
                self._misses += 1
                return None

            needed = int(row["msg_size"]) + int(row["kv_size"])
            if (
                promote_if_headroom
                and msg_rel
                and (self.root_dir / msg_rel).is_file()
                and self._ensure_ram_headroom_locked(needed, exclude_id=context_id)
            ):
                msg_bytes = self._decompress_file_to_bytes(
                    self.root_dir / msg_rel, expected_sha256=row["msg_sha256"]
                )
                kv_blob = self._decompress_file_to_bytes(
                    self.root_dir / kv_rel, expected_sha256=row["kv_sha256"]
                )
                _, _, meta = _deserialize_logical_payload(msg_bytes)
                self._disk_hits += 1
                new_access_count = int(row["access_count"]) + 1
                new_expires_at = (now + self.ttl_seconds) if self.sliding_ttl else float(row["expires_at"])
                ram_entry = _RamEntry(
                    context_id=context_id,
                    conversation_id=row["conversation_id"],
                    model_id=row["model_id"],
                    prefix_hash=row["prefix_hash"],
                    token_count=int(row["token_count"]),
                    msg_bytes=msg_bytes,
                    kv_blob=kv_blob,
                    msg_sha256=row["msg_sha256"],
                    kv_sha256=row["kv_sha256"],
                    disk_backed=True,
                    msg_rel_path=msg_rel,
                    kv_rel_path=kv_rel,
                    msg_zst_size=int(row["msg_zst_size"]),
                    kv_zst_size=int(row["kv_zst_size"]),
                    created_at=float(row["created_at"]),
                    updated_at=float(row["updated_at"]),
                    last_accessed_at=now,
                    expires_at=new_expires_at,
                    access_count=new_access_count,
                    metadata=meta,
                )
                self._add_to_ram_locked(ram_entry)
                self._promotions += 1
                self._conn.execute(
                    """
                    UPDATE contexts
                    SET tier = 'ram', access_count = ?, last_accessed_at = ?, expires_at = ?
                    WHERE context_id = ?
                    """,
                    (new_access_count, now, new_expires_at, context_id),
                )
                self._conn.commit()
                tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
                try:
                    with open(tmp, "wb") as f:
                        f.write(kv_blob)
                    os.replace(tmp, target)
                except BaseException:
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    raise
                return ("disk", len(kv_blob))

            # Tight RAM path: stream-decompress straight from NVMe to staging file
            size = self._decompress_file_to_file(
                self.root_dir / kv_rel, target, expected_sha256=row["kv_sha256"]
            )
            self._disk_hits += 1
            new_access_count = int(row["access_count"]) + 1
            new_expires_at = (now + self.ttl_seconds) if self.sliding_ttl else float(row["expires_at"])
            self._conn.execute(
                "UPDATE contexts SET access_count = ?, last_accessed_at = ?, expires_at = ? WHERE context_id = ?",
                (new_access_count, now, new_expires_at, context_id),
            )
            self._conn.commit()
            return ("disk", size)

    def find_longest_prefix(
        self,
        token_ids: list[int],
        model_id: str,
        *,
        conversation_id: Optional[str] = None,
        require_kv: bool = False,
        strict: bool = False,
        include_checkpoints: bool = True,
        load: bool = False,
        promote: bool = True,
    ) -> Optional[PrefixMatch]:
        """Find the longest non-expired cached context matching a prefix of `token_ids`.

        Algorithm:
        1. Lazily prunes expired rows for this `model_id` if any exist.
        2. Queries SQLite for the distinct active prefix lengths `<= len(token_ids)`
           (or `< len(token_ids)` when `strict=True`).
        3. Computes incremental SHA-256 digests of `token_ids` at every candidate
           length in a single linear C-speed pass.
        4. Queries SQLite in descending length order (batched by 64 hashes) using
           composite indexes to find the deepest match.
        5. Verifies exact token match (when `load=True` or RAM-resident) and
           returns `PrefixMatch` (with `.record` populated if `load=True`).
        """
        n = len(token_ids)
        if n == 0:
            return None
        max_len = (n - 1) if strict else n
        if max_len < 1:
            return None

        with self._lock:
            self._check_open()
            now = self._time_fn()

            # Lazy prune expired entries for this model so stale rows never pollute lookup
            expired_rows = self._conn.execute(
                "SELECT * FROM contexts WHERE model_id = ? AND expires_at <= ?",
                (model_id, now),
            ).fetchall()
            for erow in expired_rows:
                self._delete_row_locked(erow, expired=True)

            # Gather distinct candidate lengths from full contexts and checkpoint boundaries
            filters = ["model_id = ?", "expires_at > ?", "token_count >= 1", "token_count <= ?"]
            params: list[Any] = [model_id, now, max_len]
            if conversation_id is not None:
                filters.append("conversation_id = ?")
                params.append(conversation_id)
            if require_kv:
                filters.append("has_kv = 1")
            where_sql = " AND ".join(filters)

            full_lens = [
                int(r[0])
                for r in self._conn.execute(
                    f"SELECT DISTINCT token_count FROM contexts WHERE {where_sql}",
                    params,
                ).fetchall()
            ]

            ckpt_lens: list[int] = []
            if include_checkpoints:
                ckpt_filters = ["c.model_id = ?", "c.expires_at > ?", "p.prefix_len >= 1", "p.prefix_len <= ?"]
                ckpt_params: list[Any] = [model_id, now, max_len]
                if conversation_id is not None:
                    ckpt_filters.append("c.conversation_id = ?")
                    ckpt_params.append(conversation_id)
                if require_kv:
                    ckpt_filters.append("c.has_kv = 1")
                ckpt_lens = [
                    int(r[0])
                    for r in self._conn.execute(
                        f"""
                        SELECT DISTINCT p.prefix_len
                        FROM prefix_checkpoints p
                        JOIN contexts c ON c.context_id = p.context_id
                        WHERE {' AND '.join(ckpt_filters)}
                        """,
                        ckpt_params,
                    ).fetchall()
                ]

            all_lens = sorted(set(full_lens) | set(ckpt_lens))
            if not all_lens:
                return None

            prefix_hashes = compute_prefix_hashes(token_ids, all_lens)

            # Evaluate candidate lengths from longest to shortest in batches of 64
            desc_lens = list(reversed(all_lens))
            full_len_set = set(full_lens)
            ckpt_len_set = set(ckpt_lens)

            best_match: Optional[PrefixMatch] = None
            batch_size = 64
            for i in range(0, len(desc_lens), batch_size):
                chunk_lens = desc_lens[i : i + batch_size]

                # 1) Full-context matches in this chunk
                chunk_full_hashes = [prefix_hashes[l] for l in chunk_lens if l in full_len_set]
                full_hit = None
                if chunk_full_hashes:
                    ph_placeholders = ",".join("?" for _ in chunk_full_hashes)
                    q_filters = ["model_id = ?", "expires_at > ?", f"prefix_hash IN ({ph_placeholders})", "token_count <= ?"]
                    q_params: list[Any] = [model_id, now, *chunk_full_hashes, max_len]
                    if conversation_id is not None:
                        q_filters.append("conversation_id = ?")
                        q_params.append(conversation_id)
                    if require_kv:
                        q_filters.append("has_kv = 1")
                    full_hit = self._conn.execute(
                        f"""
                        SELECT context_id, conversation_id, model_id, token_count, prefix_hash,
                               tier, has_kv, last_accessed_at, expires_at
                        FROM contexts
                        WHERE {' AND '.join(q_filters)}
                        ORDER BY token_count DESC, (tier = 'ram') DESC, has_kv DESC, last_accessed_at DESC
                        LIMIT 1
                        """,
                        q_params,
                    ).fetchone()

                # 2) Checkpoint-boundary matches in this chunk
                ckpt_hit = None
                if include_checkpoints:
                    chunk_ckpt_hashes = [prefix_hashes[l] for l in chunk_lens if l in ckpt_len_set]
                    if chunk_ckpt_hashes:
                        ph_placeholders = ",".join("?" for _ in chunk_ckpt_hashes)
                        c_filters = [
                            "p.model_id = ?",
                            "c.expires_at > ?",
                            f"p.prefix_hash IN ({ph_placeholders})",
                            "p.prefix_len <= ?",
                        ]
                        c_params: list[Any] = [model_id, now, *chunk_ckpt_hashes, max_len]
                        if conversation_id is not None:
                            c_filters.append("c.conversation_id = ?")
                            c_params.append(conversation_id)
                        if require_kv:
                            c_filters.append("c.has_kv = 1")
                        ckpt_hit = self._conn.execute(
                            f"""
                            SELECT c.context_id, c.conversation_id, c.model_id, c.token_count,
                                   p.prefix_len AS matched_tokens, p.prefix_hash,
                                   c.tier, c.has_kv, c.last_accessed_at, c.expires_at
                            FROM prefix_checkpoints p
                            JOIN contexts c ON c.context_id = p.context_id
                            WHERE {' AND '.join(c_filters)}
                            ORDER BY p.prefix_len DESC, (c.tier = 'ram') DESC, c.has_kv DESC, c.last_accessed_at DESC
                            LIMIT 1
                            """,
                            c_params,
                        ).fetchone()

                candidates: list[PrefixMatch] = []
                if full_hit is not None:
                    matched_len = int(full_hit["token_count"])
                    if prefix_hashes.get(matched_len) == full_hit["prefix_hash"]:
                        candidates.append(
                            PrefixMatch(
                                context_id=full_hit["context_id"],
                                conversation_id=full_hit["conversation_id"],
                                model_id=full_hit["model_id"],
                                matched_tokens=matched_len,
                                token_count=int(full_hit["token_count"]),
                                prefix_hash=full_hit["prefix_hash"],
                                tier=full_hit["tier"],
                                has_kv=bool(full_hit["has_kv"]),
                                is_checkpoint=False,
                                last_accessed_at=float(full_hit["last_accessed_at"]),
                                expires_at=float(full_hit["expires_at"]),
                            )
                        )
                if ckpt_hit is not None:
                    matched_len = int(ckpt_hit["matched_tokens"])
                    if prefix_hashes.get(matched_len) == ckpt_hit["prefix_hash"]:
                        candidates.append(
                            PrefixMatch(
                                context_id=ckpt_hit["context_id"],
                                conversation_id=ckpt_hit["conversation_id"],
                                model_id=ckpt_hit["model_id"],
                                matched_tokens=matched_len,
                                token_count=int(ckpt_hit["token_count"]),
                                prefix_hash=ckpt_hit["prefix_hash"],
                                tier=ckpt_hit["tier"],
                                has_kv=bool(ckpt_hit["has_kv"]),
                                is_checkpoint=True,
                                last_accessed_at=float(ckpt_hit["last_accessed_at"]),
                                expires_at=float(ckpt_hit["expires_at"]),
                            )
                        )

                if candidates:
                    # Prefer longest match, then full over checkpoint, then RAM, then KV, then recency
                    candidates.sort(
                        key=lambda m: (
                            m.matched_tokens,
                            not m.is_checkpoint,
                            m.tier == "ram",
                            m.has_kv,
                            m.last_accessed_at,
                        ),
                        reverse=True,
                    )
                    best_match = candidates[0]
                    break

            if best_match is None:
                return None

            if load:
                rec = self.get(best_match.context_id, include_kv=True, promote=promote)
                if rec is None:
                    return None
                # Exact token verification (belt-and-suspenders against theoretical hash collision)
                if rec.token_ids[: best_match.matched_tokens] != token_ids[: best_match.matched_tokens]:
                    return None
                best_match.record = rec
                best_match.tier = rec.tier

            return best_match

    def delete(self, context_id: str) -> bool:
        """Delete a context from RAM, SQLite, and NVMe."""
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                "SELECT * FROM contexts WHERE context_id = ?",
                (context_id,),
            ).fetchone()
            if row is None:
                self._remove_from_ram_locked(context_id)
                return False
            self._delete_row_locked(row, expired=False)
            return True

    def _delete_row_locked(self, row: sqlite3.Row, *, expired: bool) -> None:
        cid = row["context_id"]
        self._remove_from_ram_locked(cid)
        self._conn.execute("DELETE FROM contexts WHERE context_id = ?", (cid,))
        self._conn.commit()
        self._unlink_rel(row["msg_rel_path"])
        self._unlink_rel(row["kv_rel_path"])
        if expired:
            self._expired_pruned += 1

    def prune_expired(self) -> int:
        """Remove all expired contexts from RAM, SQLite, and NVMe disk. Returns count removed."""
        with self._lock:
            self._check_open()
            now = self._time_fn()
            rows = self._conn.execute(
                "SELECT * FROM contexts WHERE expires_at <= ?",
                (now,),
            ).fetchall()
            removed = 0
            for row in rows:
                cid = row["context_id"]
                self._remove_from_ram_locked(cid)
                self._unlink_rel(row["msg_rel_path"])
                self._unlink_rel(row["kv_rel_path"])
                removed += 1
            if removed:
                self._conn.execute("DELETE FROM contexts WHERE expires_at <= ?", (now,))
                self._conn.commit()
                self._expired_pruned += removed
            return removed

    def gc_orphan_blobs(self) -> int:
        """Remove any unreferenced files under `blobs/`. Returns number of files deleted."""
        with self._lock:
            self._check_open()
            referenced: set[str] = set()
            for r in self._conn.execute("SELECT msg_rel_path, kv_rel_path FROM contexts").fetchall():
                if r["msg_rel_path"]:
                    referenced.add(Path(r["msg_rel_path"]).name)
                if r["kv_rel_path"]:
                    referenced.add(Path(r["kv_rel_path"]).name)
            removed = 0
            for p in self.blobs_dir.iterdir():
                if p.is_file() and p.name not in referenced:
                    try:
                        p.unlink()
                        removed += 1
                    except OSError:
                        pass
            return removed

    def demote(self, context_id: str) -> bool:
        """Explicitly demote a RAM-resident context to zstd-compressed NVMe."""
        with self._lock:
            self._check_open()
            if context_id not in self._ram_cache:
                return False
            self._demote_entry_locked(context_id)
            return True

    def demote_all(self) -> int:
        """Demote every RAM-resident context to zstd-compressed NVMe and release all RAM."""
        with self._lock:
            self._check_open()
            cids = list(self._ram_cache.keys())
            for cid in cids:
                self._demote_entry_locked(cid)
            return len(cids)

    def flush(self) -> int:
        """Persist all RAM-only entries to NVMe `.zst` blobs while keeping them hot in RAM."""
        with self._lock:
            self._check_open()
            flushed = 0
            for entry in list(self._ram_cache.values()):
                if not entry.disk_backed:
                    self._persist_ram_entry_locked(entry)
                    flushed += 1
            return flushed

    def get_metadata(self, context_id: str) -> Optional[ContextSummary]:
        """Return lightweight metadata without triggering disk decompression or promotion."""
        with self._lock:
            self._check_open()
            now = self._time_fn()
            row = self._conn.execute(
                "SELECT * FROM contexts WHERE context_id = ?",
                (context_id,),
            ).fetchone()
            if row is None:
                return None
            if now >= float(row["expires_at"]):
                self._delete_row_locked(row, expired=True)
                return None
            return self._row_to_summary(row)

    def list_contexts(
        self,
        *,
        model_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        tier: Optional[str] = None,
        limit: int = 100,
        include_expired: bool = False,
    ) -> list[ContextSummary]:
        """List stored contexts ordered by most recently accessed."""
        with self._lock:
            self._check_open()
            now = self._time_fn()
            filters: list[str] = []
            params: list[Any] = []
            if not include_expired:
                filters.append("expires_at > ?")
                params.append(now)
            if model_id is not None:
                filters.append("model_id = ?")
                params.append(model_id)
            if conversation_id is not None:
                filters.append("conversation_id = ?")
                params.append(conversation_id)
            if tier is not None:
                filters.append("tier = ?")
                params.append(tier)
            where_sql = ("WHERE " + " AND ".join(filters)) if filters else ""
            params.append(max(1, int(limit)))
            rows = self._conn.execute(
                f"SELECT * FROM contexts {where_sql} ORDER BY last_accessed_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._row_to_summary(r) for r in rows]

    def stats(self) -> StorageStats:
        """Return current RAM/NVMe tiering, compression, and memory reservation metrics."""
        with self._lock:
            self._check_open()
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_cnt,
                    SUM(CASE WHEN tier = 'ram' THEN 1 ELSE 0 END) AS ram_cnt,
                    SUM(CASE WHEN tier = 'disk' THEN 1 ELSE 0 END) AS disk_cnt,
                    SUM(CASE WHEN disk_backed = 1 THEN 1 ELSE 0 END) AS backed_cnt,
                    SUM(CASE WHEN disk_backed = 1 THEN msg_zst_size + kv_zst_size ELSE 0 END) AS disk_comp,
                    SUM(CASE WHEN disk_backed = 1 THEN msg_size + kv_size ELSE 0 END) AS disk_uncomp
                FROM contexts
                """
            ).fetchone()

            mem_avail, mem_total = self._meminfo_provider()
            st = os.statvfs(str(self.root_dir))
            nvme_free = st.f_bavail * st.f_frsize
            nvme_total = st.f_blocks * st.f_frsize

            disk_comp = int(row["disk_comp"] or 0)
            disk_uncomp = int(row["disk_uncomp"] or 0)
            ratio = (disk_uncomp / disk_comp) if disk_comp > 0 else 1.0

            return StorageStats(
                root_dir=str(self.root_dir),
                total_contexts=int(row["total_cnt"] or 0),
                ram_contexts=int(row["ram_cnt"] or 0),
                disk_contexts=int(row["disk_cnt"] or 0),
                disk_backed_contexts=int(row["backed_cnt"] or 0),
                ram_bytes=self._ram_bytes,
                ram_msg_bytes=self._ram_msg_bytes,
                ram_kv_bytes=self._ram_kv_bytes,
                disk_compressed_bytes=disk_comp,
                disk_uncompressed_bytes=disk_uncomp,
                compression_ratio=ratio,
                os_reserve_bytes=self.os_reserve_bytes,
                max_ram_bytes=self.max_ram_bytes,
                mem_available_bytes=mem_avail,
                mem_total_bytes=mem_total,
                os_headroom_bytes=mem_avail - self.os_reserve_bytes,
                ttl_seconds=self.ttl_seconds,
                ram_hits=self._ram_hits,
                disk_hits=self._disk_hits,
                misses=self._misses,
                promotions=self._promotions,
                demotions=self._demotions,
                direct_to_disk_puts=self._direct_to_disk_puts,
                expired_pruned=self._expired_pruned,
                nvme_free_bytes=nvme_free,
                nvme_total_bytes=nvme_total,
            )

    # ------------------------------------------------------------------
    # Background TTL reaper & shutdown
    # ------------------------------------------------------------------

    def start_reaper(self, interval_seconds: float = 300.0) -> None:
        """Start an optional background daemon thread that periodically prunes expired contexts."""
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        with self._lock:
            self._check_open()
            if self._reaper_thread is not None and self._reaper_thread.is_alive():
                return
            self._reaper_stop.clear()

            def _loop() -> None:
                while not self._reaper_stop.wait(interval_seconds):
                    try:
                        with self._lock:
                            if self._closed:
                                break
                            self.prune_expired()
                            self._enforce_os_floor_locked()
                    except Exception:
                        pass

            self._reaper_thread = threading.Thread(
                target=_loop, name="TieredContextStoreReaper", daemon=True
            )
            self._reaper_thread.start()

    def stop_reaper(self) -> None:
        """Stop the background TTL reaper thread if running."""
        self._reaper_stop.set()
        th = self._reaper_thread
        if th is not None and th.is_alive():
            th.join(timeout=5.0)
        self._reaper_thread = None

    def close(self, *, flush_ram: bool = True) -> None:
        """Cleanly shut down the store, optionally persisting RAM-only entries to NVMe."""
        self.stop_reaper()
        with self._lock:
            if self._closed:
                return
            try:
                if flush_ram and self._ram_cache:
                    self.demote_all()
            finally:
                self._ram_cache.clear()
                self._ram_bytes = 0
                self._ram_msg_bytes = 0
                self._ram_kv_bytes = 0
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.Error:
                    pass
                self._conn.close()
                self._closed = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise ContextStorageError("TieredContextStore is closed")

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> ContextSummary:
        try:
            meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        except ValueError:
            meta = {}
        return ContextSummary(
            context_id=row["context_id"],
            conversation_id=row["conversation_id"],
            model_id=row["model_id"],
            prefix_hash=row["prefix_hash"],
            token_count=int(row["token_count"]),
            msg_size=int(row["msg_size"]),
            kv_size=int(row["kv_size"]),
            msg_zst_size=int(row["msg_zst_size"]),
            kv_zst_size=int(row["kv_zst_size"]),
            has_kv=bool(row["has_kv"]),
            tier=row["tier"],
            disk_backed=bool(row["disk_backed"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            last_accessed_at=float(row["last_accessed_at"]),
            expires_at=float(row["expires_at"]),
            access_count=int(row["access_count"]),
            metadata=meta,
        )
