#!/usr/bin/env python3
"""Command-line interface for PolyStrata Tiered Context Storage.

Subcommands:
  stats  - Inspect RAM/NVMe tier counts, byte usage, zstd compression ratio, and 16 GiB OS RAM headroom
  list   - List stored contexts (filterable by model, conversation, tier)
  put    - Store a logical + optional KV checkpoint context
  get    - Fetch a context by `--context-id` or longest-prefix `--prefix-tokens`
  prune  - Prune expired contexts (and optionally garbage-collect orphan blobs)
  bench  - Benchmark zstd (-3 -T0 / -d -T0) throughput, compression ratio, and RAM<->NVMe tiering latency
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import tempfile
import time
from typing import Any, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from context_storage.storage import (  # type: ignore[import-not-found]
        DEFAULT_OS_RESERVE_BYTES,
        DEFAULT_ROOT_DIR,
        DEFAULT_TTL_SECONDS,
        DEFAULT_ZSTD_BIN,
        DEFAULT_ZSTD_LEVEL,
        POLYSES_MAGIC,
        TieredContextStore,
    )
else:
    from .storage import (
        DEFAULT_OS_RESERVE_BYTES,
        DEFAULT_ROOT_DIR,
        DEFAULT_TTL_SECONDS,
        DEFAULT_ZSTD_BIN,
        DEFAULT_ZSTD_LEVEL,
        POLYSES_MAGIC,
        TieredContextStore,
    )


def _fmt_bytes(n: int) -> str:
    sign = "-" if n < 0 else ""
    v = float(abs(n))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if v < 1024.0 or unit == "TiB":
            return f"{sign}{v:.2f} {unit}" if unit != "B" else f"{sign}{int(v)} B"
        v /= 1024.0
    return f"{sign}{v:.2f} TiB"


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _parse_tokens(raw: str) -> list[int]:
    s = raw.strip()
    if not s:
        return []
    if s.startswith("["):
        vals = json.loads(s)
        return [int(x) for x in vals]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def build_realistic_kv_blob(
    token_ids: list[int],
    target_bytes: int,
    *,
    seed: int = 42,
    binds: int = 0x504F4C5953455331,
) -> bytes:
    """Build a realistic synthetic `POLYSES1` KV/recurrent checkpoint blob.

    Models realistic LLM FP16/BF16 KV-cache & recurrent-state entropy:
    - Narrow exponent distributions (IEEE-754 half/bf16 high bytes clustered around
      small activation scales) paired with high-entropy mantissa bytes and modest
      near-zero sparsity (~12%), giving realistic zstd compression ratios (~1.5x-2.3x)
      rather than artificial all-zero or uncompressible pure-random data.
    """
    n_tokens = max(1, len(token_ids))
    # Layout: 16B magic+binds + 48B Saved + n_tokens*4 + 2*(8+state_bytes) + n_tokens*row_bytes + 8B hash
    fixed = 16 + 48 + n_tokens * 4 + 16 + 8
    payload_budget = max(4096, target_bytes - fixed)
    # ~20% recurrent states (2 checkpoints), ~80% KV rows
    state_bytes = max(512, (payload_budget // 10) & ~7)
    row_bytes = max(64, ((payload_budget - 2 * state_bytes) // n_tokens) & ~7)
    piece_rows = max(1, min(n_tokens, (16 << 20) // max(row_bytes, 1)))

    rng = random.Random(seed)

    # 256-byte translation table mapping uniform random bytes to realistic FP16/BF16
    # high-byte (sign + exponent) distributions observed in LLM KV caches & recurrent states:
    # concentrated around magnitudes 2^-6 .. 2^1 with ~10% near-zero values, yielding honest
    # non-repeating ~1.5x-2.0x zstd compressibility (no artificial LZ77 tile repetition).
    weighted_exps = (
        [0x00] * 26  # ~10% zero / subnormal
        + [0x34, 0xB4] * 10
        + [0x35, 0xB5] * 14
        + [0x36, 0xB6] * 20
        + [0x37, 0xB7] * 24
        + [0x38, 0xB8] * 22
        + [0x39, 0xB9] * 14
        + [0x3A, 0xBA] * 8
        + [0x3B, 0xBB] * 3
    )
    exp_table = bytes(weighted_exps[:256])

    def _synth_block(size: int) -> bytearray:
        out = bytearray(size)
        half = size // 2
        if half > 0:
            out[0 : 2 * half : 2] = rng.randbytes(half)
            out[1 : 2 * half : 2] = rng.randbytes(half).translate(exp_table)
        if size & 1:
            out[-1] = rng.randrange(256)
        return out

    mark1 = max(1, n_tokens // 2)
    mark2 = n_tokens
    if mark1 == mark2:
        marks = 1
        mark_list = [mark2]
    else:
        marks = 2
        mark_list = [mark1, mark2]

    header = bytearray()
    header += POLYSES_MAGIC
    header += struct.pack("<Q", binds)
    header += struct.pack("<6Q", row_bytes, state_bytes, n_tokens, n_tokens, marks, piece_rows)
    header += struct.pack(f"<{n_tokens}i", *[int(t) for t in token_ids[:n_tokens]])
    for mpos in mark_list:
        header += struct.pack("<q", mpos)
        header += _synth_block(state_bytes)
    header += _synth_block(n_tokens * row_bytes)
    # Trailing 8-byte checksum placeholder
    header += struct.pack("<Q", 0xCAFEBABEDEADBEEF)
    return bytes(header)


def build_realistic_messages(turn_count: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a senior systems engineer assisting with PolyStrata H100 inference, "
                "tiered KV-cache persistence, and MoE expert scheduling diagnostics."
            ),
        }
    ]
    for t in range(1, turn_count + 1):
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"[Turn {t}] Analyze attention cache compression ratios, PCIe offload latency, "
                    f"and multi-turn prefix reuse for session checkpoint #{t:03d}."
                ),
            }
        )
        msgs.append(
            {
                "role": "assistant",
                "content": (
                    f"[Turn {t} Reply] Checkpoint #{t:03d} retains both QSA K/V rows and recurrent "
                    "KDA/GDN state in POLYSES1 format. Hot turns stay resident in host RAM while "
                    "keeping at least 16 GiB MemAvailable reserved for the Linux OS; colder turns "
                    "spill atomically to zstd-compressed NVMe blobs and promote seamlessly on hit."
                ),
            }
        )
    return msgs


def _make_store(args: argparse.Namespace) -> TieredContextStore:
    max_ram = int(args.max_ram_mib * 1024 * 1024) if args.max_ram_mib is not None else None
    return TieredContextStore(
        root_dir=args.root,
        ttl_seconds=float(args.ttl_days) * 86400.0,
        os_reserve_bytes=int(float(args.os_reserve_gib) * (1024**3)),
        max_ram_bytes=max_ram,
        zstd_bin=args.zstd_bin,
        zstd_level=args.zstd_level,
    )


def cmd_stats(args: argparse.Namespace) -> int:
    with _make_store(args) as store:
        st = store.stats()
        if args.json:
            print(json.dumps(st.to_dict(), indent=2))
            return 0
        print(f"Storage Root     : {st.root_dir}")
        print(f"Contexts         : {st.total_contexts} total (RAM={st.ram_contexts}, Disk={st.disk_contexts}, DiskBacked={st.disk_backed_contexts})")
        print(f"RAM Usage        : {_fmt_bytes(st.ram_bytes)} (msg={_fmt_bytes(st.ram_msg_bytes)}, kv={_fmt_bytes(st.ram_kv_bytes)})")
        print(
            f"NVMe Zstd Usage  : {_fmt_bytes(st.disk_compressed_bytes)} compressed / "
            f"{_fmt_bytes(st.disk_uncompressed_bytes)} raw ({st.compression_ratio:.2f}x)"
        )
        print(
            f"OS RAM Guard     : MemAvailable={_fmt_bytes(st.mem_available_bytes)} / "
            f"MemTotal={_fmt_bytes(st.mem_total_bytes)} | Reserve={_fmt_bytes(st.os_reserve_bytes)} "
            f"(headroom={_fmt_bytes(st.os_headroom_bytes)})"
        )
        if st.max_ram_bytes is not None:
            print(f"Max RAM Cap      : {_fmt_bytes(st.max_ram_bytes)}")
        print(
            f"NVMe Capacity    : {_fmt_bytes(st.nvme_free_bytes)} free / {_fmt_bytes(st.nvme_total_bytes)} total"
        )
        print(f"TTL Policy       : {st.ttl_seconds / 86400.0:.2f} days ({int(st.ttl_seconds)} s)")
        print(
            f"Activity         : ram_hits={st.ram_hits}, disk_hits={st.disk_hits}, misses={st.misses}, "
            f"promotions={st.promotions}, demotions={st.demotions}, expired_pruned={st.expired_pruned}"
        )
        return 0


def cmd_list(args: argparse.Namespace) -> int:
    with _make_store(args) as store:
        items = store.list_contexts(
            model_id=args.model_id,
            conversation_id=args.conversation_id,
            tier=args.tier,
            limit=args.limit,
            include_expired=args.include_expired,
        )
        if args.json:
            print(json.dumps([x.to_dict() for x in items], indent=2))
            return 0
        if not items:
            print("(no contexts stored)")
            return 0
        header = f"{'CONTEXT_ID':<32} {'TIER':<5} {'TOKENS':>7} {'RAW':>10} {'ZST':>10} {'HITS':>5} {'MODEL':<20} {'EXPIRES'}"
        print(header)
        print("-" * len(header))
        for x in items:
            raw_sz = x.msg_size + x.kv_size
            zst_sz = x.msg_zst_size + x.kv_zst_size
            print(
                f"{x.context_id[:32]:<32} {x.tier:<5} {x.token_count:>7} "
                f"{_fmt_bytes(raw_sz):>10} {_fmt_bytes(zst_sz):>10} {x.access_count:>5} "
                f"{x.model_id[:20]:<20} {_fmt_ts(x.expires_at)}"
            )
        return 0


def cmd_put(args: argparse.Namespace) -> int:
    if args.messages_file:
        messages = json.loads(Path(args.messages_file).read_text(encoding="utf-8"))
    elif args.messages_json:
        messages = json.loads(args.messages_json)
    else:
        messages = []
    tokens = _parse_tokens(args.tokens)
    meta = json.loads(args.metadata_json) if args.metadata_json else None

    with _make_store(args) as store:
        summary = store.put(
            conversation_id=args.conversation_id,
            model_id=args.model_id,
            messages=messages,
            token_ids=tokens,
            kv_path=args.kv_file,
            context_id=args.context_id,
            metadata=meta,
            ttl_seconds=args.ttl_seconds,
        )
        # Ensure CLI write is persisted to NVMe so subsequent invocations see it
        store.flush()
        refreshed = store.get_metadata(summary.context_id) or summary
        if args.json:
            print(json.dumps(refreshed.to_dict(), indent=2))
        else:
            print(
                f"Stored context_id={refreshed.context_id} tokens={refreshed.token_count} "
                f"prefix_hash={refreshed.prefix_hash[:16]}... "
                f"raw={_fmt_bytes(refreshed.msg_size + refreshed.kv_size)} "
                f"zst={_fmt_bytes(refreshed.msg_zst_size + refreshed.kv_zst_size)} "
                f"expires={_fmt_ts(refreshed.expires_at)}"
            )
        return 0


def cmd_get(args: argparse.Namespace) -> int:
    with _make_store(args) as store:
        cid = args.context_id
        matched_tokens: Optional[int] = None
        if cid is None:
            if not args.prefix_tokens or not args.model_id:
                raise SystemExit("Provide either --context-id or (--prefix-tokens and --model-id)")
            toks = _parse_tokens(args.prefix_tokens)
            match = store.find_longest_prefix(toks, model_id=args.model_id)
            if match is None:
                if args.json:
                    print(json.dumps({"found": False}))
                else:
                    print("No matching prefix found.")
                return 1
            cid = match.context_id
            matched_tokens = match.matched_tokens

        rec = store.get(cid, include_kv=bool(args.kv_out), promote=not args.no_promote)
        if rec is None:
            if args.json:
                print(json.dumps({"found": False, "context_id": cid}))
            else:
                print(f"Context not found or expired: {cid}")
            return 1

        if args.kv_out and rec.kv_blob is not None:
            out_path = Path(args.kv_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(rec.kv_blob)

        out = {
            "found": True,
            "context_id": rec.context_id,
            "conversation_id": rec.conversation_id,
            "model_id": rec.model_id,
            "token_count": rec.token_count,
            "matched_tokens": matched_tokens if matched_tokens is not None else rec.token_count,
            "prefix_hash": rec.prefix_hash,
            "tier": rec.tier,
            "promoted": rec.promoted,
            "msg_size": rec.msg_size,
            "kv_size": rec.kv_size,
            "access_count": rec.access_count,
            "expires_at": rec.expires_at,
            "messages_count": len(rec.messages),
            "messages": rec.messages if args.show_messages else None,
            "kv_written_to": str(args.kv_out) if (args.kv_out and rec.kv_blob is not None) else None,
        }
        if args.json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(f"Context ID   : {rec.context_id}")
            print(f"Conversation : {rec.conversation_id}  |  Model: {rec.model_id}")
            print(f"Tokens       : {rec.token_count} (prefix_hash={rec.prefix_hash[:16]}...)")
            print(f"Tier         : {rec.tier} (promoted={rec.promoted}, access_count={rec.access_count})")
            print(f"Sizes        : msg={_fmt_bytes(rec.msg_size)}, kv={_fmt_bytes(rec.kv_size)}")
            print(f"Expires      : {_fmt_ts(rec.expires_at)}")
            if args.show_messages:
                print("Messages     :", json.dumps(rec.messages, ensure_ascii=False, indent=2))
            if args.kv_out and rec.kv_blob is not None:
                print(f"KV Exported  : {args.kv_out} ({_fmt_bytes(len(rec.kv_blob))})")
        return 0


def cmd_prune(args: argparse.Namespace) -> int:
    with _make_store(args) as store:
        pruned = store.prune_expired()
        orphans = store.gc_orphan_blobs() if args.gc_orphans else 0
        if args.json:
            print(json.dumps({"expired_pruned": pruned, "orphan_blobs_removed": orphans}, indent=2))
        else:
            print(f"Pruned expired contexts: {pruned}")
            if args.gc_orphans:
                print(f"Removed orphan blob files: {orphans}")
        return 0


def run_benchmark(
    *,
    bench_parent: Optional[str | Path] = None,
    blob_mib: float = 32.0,
    count: int = 3,
    zstd_bin: str = DEFAULT_ZSTD_BIN,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
) -> dict[str, Any]:
    """Run an end-to-end zstd compression & RAM<->NVMe tiering latency benchmark."""
    parent_dir = Path(bench_parent) if bench_parent is not None else None
    if parent_dir is not None:
        parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="polystrata_ctx_bench_", dir=str(parent_dir) if parent_dir else None))
    try:
        blob_bytes = int(blob_mib * 1024 * 1024)
        base_tokens = list(range(1000, 1000 + 2048))
        entries_data: list[tuple[str, list[dict[str, Any]], list[int], bytes]] = []
        for idx in range(count):
            toks = base_tokens + list(range(10000 + idx * 100, 10000 + (idx + 1) * 100))
            msgs = build_realistic_messages(turn_count=6 + idx)
            kv = build_realistic_kv_blob(toks, blob_bytes, seed=100 + idx)
            entries_data.append((f"bench_ctx_{idx}", msgs, toks, kv))

        # Cap RAM so inserting `count` entries forces (count - 1) LRU demotions to NVMe
        single_sz = len(entries_data[0][3]) + 64 * 1024
        max_ram_cap = int(single_sz * 1.5)

        store = TieredContextStore(
            root_dir=tmp_dir,
            max_ram_bytes=max_ram_cap,
            zstd_bin=zstd_bin,
            zstd_level=zstd_level,
        )
        try:
            # 1) Put first entry into hot RAM
            cid0, msgs0, toks0, kv0 = entries_data[0]
            t0 = time.perf_counter()
            s0 = store.put(
                conversation_id="bench_conv",
                model_id="bench-glm5",
                messages=msgs0,
                token_ids=toks0,
                kv_blob=kv0,
                context_id=cid0,
            )
            ram_put_ms = (time.perf_counter() - t0) * 1000.0

            # 2) Hot RAM get latency
            t0 = time.perf_counter()
            rec_hot = store.get(cid0)
            ram_get_ms = (time.perf_counter() - t0) * 1000.0
            assert rec_hot is not None and rec_hot.tier == "ram" and rec_hot.kv_blob == kv0

            # 3) Insert remaining entries -> triggers LRU demotion (zstd -3 -T0 -> NVMe)
            demote_times_ms: list[float] = []
            demoted_raw_bytes = 0
            for cid, msgs, toks, kv in entries_data[1:]:
                t0 = time.perf_counter()
                store.put(
                    conversation_id="bench_conv",
                    model_id="bench-glm5",
                    messages=msgs,
                    token_ids=toks,
                    kv_blob=kv,
                    context_id=cid,
                )
                demote_times_ms.append((time.perf_counter() - t0) * 1000.0)
                demoted_raw_bytes += len(kv)

            st_after_demote = store.stats()
            # cid0 was demoted to NVMe; measure exact cold NVMe hit -> zstd -d -T0 -> RAM promotion
            meta0 = store.get_metadata(cid0)
            assert meta0 is not None and meta0.tier == "disk"
            zst_total_bytes = meta0.msg_zst_size + meta0.kv_zst_size
            raw_total_bytes = meta0.msg_size + meta0.kv_size

            # Isolated pure zstd demotion measurement on newest RAM entry
            newest_cid = entries_data[-1][0]
            newest_meta = store.get_metadata(newest_cid)
            assert newest_meta is not None and newest_meta.tier == "ram"
            newest_raw = newest_meta.msg_size + newest_meta.kv_size
            t0 = time.perf_counter()
            store.demote(newest_cid)
            pure_demote_ms = (time.perf_counter() - t0) * 1000.0
            newest_meta_after = store.get_metadata(newest_cid)
            assert newest_meta_after is not None and newest_meta_after.tier == "disk"
            newest_zst = newest_meta_after.msg_zst_size + newest_meta_after.kv_zst_size

            # Cold disk hit -> zstd decompress & promote back to RAM (cache is currently empty so no eviction cost)
            t0 = time.perf_counter()
            rec_cold = store.get(cid0, promote=True)
            cold_promote_ms = (time.perf_counter() - t0) * 1000.0
            assert rec_cold is not None and rec_cold.tier == "ram" and rec_cold.promoted
            assert rec_cold.kv_blob == kv0

            # Longest-prefix lookup benchmark
            query_toks = entries_data[-1][2] + [99991, 99992, 99993]
            t0 = time.perf_counter()
            match = store.find_longest_prefix(query_toks, model_id="bench-glm5")
            prefix_lookup_ms = (time.perf_counter() - t0) * 1000.0
            assert match is not None and match.context_id == newest_cid

            comp_mb_s = (newest_raw / (1024 * 1024)) / max(pure_demote_ms / 1000.0, 1e-9)
            decomp_mb_s = (raw_total_bytes / (1024 * 1024)) / max(cold_promote_ms / 1000.0, 1e-9)
            ratio = raw_total_bytes / max(zst_total_bytes, 1)
            msg_ratio = meta0.msg_size / max(meta0.msg_zst_size, 1)
            kv_ratio = meta0.kv_size / max(meta0.kv_zst_size, 1)

            return {
                "bench_dir": str(tmp_dir),
                "zstd_level": zstd_level,
                "blob_count": count,
                "single_raw_bytes": raw_total_bytes,
                "single_zst_bytes": zst_total_bytes,
                "msg_raw_bytes": meta0.msg_size,
                "msg_zst_bytes": meta0.msg_zst_size,
                "kv_raw_bytes": meta0.kv_size,
                "kv_zst_bytes": meta0.kv_zst_size,
                "compression_ratio": round(ratio, 3),
                "msg_compression_ratio": round(msg_ratio, 3),
                "kv_compression_ratio": round(kv_ratio, 3),
                "ram_put_ms": round(ram_put_ms, 3),
                "ram_get_ms": round(ram_get_ms, 3),
                "demote_zstd_nvme_ms": round(pure_demote_ms, 2),
                "compress_throughput_mib_s": round(comp_mb_s, 1),
                "cold_nvme_promote_ms": round(cold_promote_ms, 2),
                "decompress_throughput_mib_s": round(decomp_mb_s, 1),
                "prefix_lookup_ms": round(prefix_lookup_ms, 3),
                "demotions_triggered": st_after_demote.demotions,
                "newest_zst_bytes": newest_zst,
                "s0_tier_initial": s0.tier,
            }
        finally:
            store.close(flush_ram=False)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def cmd_bench(args: argparse.Namespace) -> int:
    bench_parent = args.bench_dir
    if bench_parent is None:
        # Prefer NVMe root parent if writable so benchmark measures real NVMe I/O
        root_p = Path(args.root)
        try:
            root_p.mkdir(parents=True, exist_ok=True)
            bench_parent = root_p
        except OSError:
            bench_parent = None

    res = run_benchmark(
        bench_parent=bench_parent,
        blob_mib=args.blob_mib,
        count=args.count,
        zstd_bin=args.zstd_bin,
        zstd_level=args.zstd_level,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print("=== PolyStrata Tiered Context Storage Benchmark ===")
    print(f"Blob Size (raw)          : {_fmt_bytes(res['single_raw_bytes'])} x {res['blob_count']} entries (zstd -{res['zstd_level']} -T0)")
    print(
        f"Blob Size (zstd NVMe)    : {_fmt_bytes(res['single_zst_bytes'])} "
        f"(overall={res['compression_ratio']:.2f}x | KV={res['kv_compression_ratio']:.2f}x | "
        f"messages={res['msg_compression_ratio']:.2f}x)"
    )
    print(f"Hot RAM put latency      : {res['ram_put_ms']:.3f} ms")
    print(f"Hot RAM get latency      : {res['ram_get_ms']:.3f} ms")
    print(
        f"RAM -> NVMe demote       : {res['demote_zstd_nvme_ms']:.2f} ms "
        f"({res['compress_throughput_mib_s']:.1f} MiB/s end-to-end incl. atomic fsync)"
    )
    print(
        f"NVMe -> RAM cold promote : {res['cold_nvme_promote_ms']:.2f} ms "
        f"({res['decompress_throughput_mib_s']:.1f} MiB/s end-to-end incl. SHA-256 verify)"
    )
    print(f"Longest-prefix lookup    : {res['prefix_lookup_ms']:.3f} ms")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="context-storage",
        description="PolyStrata 3-day Tiered RAM -> Zstd-Compressed NVMe Context Storage CLI",
    )
    p.add_argument("--root", default=DEFAULT_ROOT_DIR, help=f"Storage root directory (default: {DEFAULT_ROOT_DIR})")
    p.add_argument(
        "--os-reserve-gib",
        type=float,
        default=DEFAULT_OS_RESERVE_BYTES / (1024**3),
        help="Minimum OS MemAvailable reserved in GiB (default: 16.0)",
    )
    p.add_argument("--max-ram-mib", type=float, default=None, help="Optional hard cap on RAM cache in MiB")
    p.add_argument(
        "--ttl-days",
        type=float,
        default=DEFAULT_TTL_SECONDS / 86400.0,
        help="Context TTL in days (default: 3.0)",
    )
    p.add_argument("--zstd-bin", default=DEFAULT_ZSTD_BIN, help=f"Path to zstd binary (default: {DEFAULT_ZSTD_BIN})")
    p.add_argument("--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL, help=f"zstd level 1-19 (default: {DEFAULT_ZSTD_LEVEL})")
    p.add_argument("--json", action="store_true", help="Emit JSON output")

    sub = p.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="Show storage tiering, compression, and OS RAM reserve stats")
    p_stats.set_defaults(func=cmd_stats)

    p_list = sub.add_parser("list", help="List stored contexts")
    p_list.add_argument("--model-id", default=None)
    p_list.add_argument("--conversation-id", default=None)
    p_list.add_argument("--tier", choices=["ram", "disk"], default=None)
    p_list.add_argument("--limit", type=int, default=50)
    p_list.add_argument("--include-expired", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_put = sub.add_parser("put", help="Store a context entry")
    p_put.add_argument("--context-id", default=None)
    p_put.add_argument("--conversation-id", required=True)
    p_put.add_argument("--model-id", required=True)
    p_put.add_argument("--tokens", required=True, help="Comma-separated token IDs or JSON array")
    p_put.add_argument("--messages-json", default=None, help="JSON list of messages")
    p_put.add_argument("--messages-file", default=None, help="Path to JSON file containing messages")
    p_put.add_argument("--kv-file", default=None, help="Optional path to binary KV checkpoint file (e.g. POLYSES1)")
    p_put.add_argument("--metadata-json", default=None, help="Optional JSON object of extra metadata")
    p_put.add_argument("--ttl-seconds", type=float, default=None, help="Optional per-entry TTL override in seconds")
    p_put.set_defaults(func=cmd_put)

    p_get = sub.add_parser("get", help="Retrieve a context by ID or longest token prefix")
    p_get.add_argument("--context-id", default=None)
    p_get.add_argument("--prefix-tokens", default=None, help="Comma-separated token IDs for longest-prefix lookup")
    p_get.add_argument("--model-id", default=None, help="Model ID (required with --prefix-tokens)")
    p_get.add_argument("--kv-out", default=None, help="Optional path to write raw binary KV checkpoint")
    p_get.add_argument("--show-messages", action="store_true", help="Include full messages JSON in output")
    p_get.add_argument("--no-promote", action="store_true", help="Do not promote disk entry to RAM")
    p_get.set_defaults(func=cmd_get)

    p_prune = sub.add_parser("prune", help="Prune expired contexts (and optionally orphan blobs)")
    p_prune.add_argument("--gc-orphans", action="store_true", help="Also delete unreferenced blob files")
    p_prune.set_defaults(func=cmd_prune)

    p_bench = sub.add_parser("bench", help="Benchmark zstd throughput, ratio, and RAM<->NVMe tiering latency")
    p_bench.add_argument("--blob-mib", type=float, default=32.0, help="Size of each synthetic KV blob in MiB (default: 32)")
    p_bench.add_argument("--count", type=int, default=3, help="Number of synthetic contexts (default: 3)")
    p_bench.add_argument("--bench-dir", default=None, help="Optional directory for temporary benchmark files")
    p_bench.set_defaults(func=cmd_bench)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
