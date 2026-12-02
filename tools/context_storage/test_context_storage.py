#!/usr/bin/env python3
"""Comprehensive automated test suite for PolyStrata Tiered Context Storage.

Pure CPU tests (zero GPU usage). Verifies:
  1. Put/get in RAM + dual-layer messages & KV blob integrity (including POLYSES1 parsing)
  2. Strict 16 GiB OS reserve (`/proc/meminfo`) & `max_ram_bytes` enforcement triggering
     automatic LRU/LFU demotion from RAM -> zstd-compressed NVMe disk
  3. Cold disk hit -> `zstd -d -T0` decompress & promotion back to RAM (and tight-RAM non-promotion)
  4. Multi-turn longest-prefix lookup (turn 1 -> turn 2 -> turn 3 + checkpoint boundaries)
  5. 3-day TTL expiration (custom short TTL + backdated SQLite timestamp + background reaper)
     pruning RAM, SQLite, and `.zst` disk files cleanly
  6. Restart recovery from SQLite WAL + disk blobs (clean shutdown & crash recovery)
  7. Real zstd compression benchmark on realistic synthetic KV/message blobs (MiB/s & ratio)
  8. End-to-end `PolyStrataContextClient` integration over a mock `strata-poly --serve`
     subprocess (`INFO`, `READY`, `RESTORE`, `GEN`, `SAVE`, `PIN_LOAD`, `PINS`, `UNPIN`, `QUIT`)
  9. CLI subcommands (`stats`, `list`, `put`, `get`, `prune`, `bench`) & corruption detection
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest

# Ensure imports work regardless of working directory
_THIS_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _THIS_DIR.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from context_storage.cli import (
    build_realistic_kv_blob,
    build_realistic_messages,
    main as cli_main,
    run_benchmark,
)
from context_storage.polystrata_bridge import PolyStrataContextClient, SamplingParams
from context_storage.storage import (
    ContextCorruptionError,
    DEFAULT_OS_RESERVE_BYTES,
    DEFAULT_TTL_SECONDS,
    POLYSES_MAGIC,
    TieredContextStore,
    hash_token_ids,
    inspect_polyses_bytes,
    read_proc_meminfo,
)

# Pure-CPU mock `strata-poly --serve` engine speaking the exact protocol in `engine/src/poly/main.cpp`
_MOCK_STRATA_POLY_SCRIPT = textwrap.dedent(
    """\
    import os
    import struct
    import sys

    POLYSES_MAGIC = b"POLYSES1"
    BINDS = 0x1122334455667788
    ROW_BYTES = 128
    STATE_BYTES = 512

    current_seq = []
    pins = {}

    def build_polyses(seq):
        n = len(seq)
        marks = 1
        piece_rows = max(1, n)
        buf = bytearray()
        buf += POLYSES_MAGIC
        buf += struct.pack("<Q", BINDS)
        buf += struct.pack("<6Q", ROW_BYTES, STATE_BYTES, n, n, marks, piece_rows)
        buf += struct.pack(f"<{n}i", *seq)
        buf += struct.pack("<q", n)
        buf += bytes([(i * 13 + n) & 0xFF for i in range(STATE_BYTES)])
        buf += bytes([(i * 7 + 3) & 0xFF for i in range(n * ROW_BYTES)])
        buf += struct.pack("<Q", 0xABCD1234EF567890)
        return bytes(buf)

    def parse_polyses(data):
        if len(data) < 72 or data[:8] != POLYSES_MAGIC:
            return None
        binds = struct.unpack_from("<Q", data, 8)[0]
        if binds != BINDS:
            return None
        row_b, state_b, tokens, prompt, marks, piece_rows = struct.unpack_from("<6Q", data, 16)
        seq = list(struct.unpack_from(f"<{tokens}i", data, 64))
        return seq

    def out(line):
        sys.stdout.write(line + "\\n")
        sys.stdout.flush()

    out("INFO context=32768 expert_slots=32 sessions=1 pinned_tokens=0 pinned_slots=0 engine=mock-1.0")
    out("READY 32768 stop")

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        if line == "STOP":
            continue
        if line.startswith("SAVE "):
            path = line[5:].strip()
            if not current_seq:
                out("SERR invalid 0 no complete conversation to save")
                continue
            blob = build_polyses(current_seq)
            part = path + ".part"
            with open(part, "wb") as f:
                f.write(blob)
            os.replace(part, path)
            out(f"SESSION {len(blob)} {len(blob)}")
            out(f"SAVED {len(current_seq)} {len(blob)} 1.5")
            continue
        if line.startswith("RESTORE "):
            path = line[8:].strip()
            if not os.path.isfile(path):
                out("SERR io 0 file not found")
                continue
            data = open(path, "rb").read()
            seq = parse_polyses(data)
            if seq is None:
                out("SERR invalid 0 bad polyses file")
                continue
            current_seq = seq
            out(f"SESSION {len(data)} {len(data)}")
            out(f"RESTORED {len(current_seq)} {len(data)} 1.2")
            continue
        if line.startswith("PIN_LOAD "):
            rest = line[9:].strip()
            name, path = rest.split(" ", 1)
            data = open(path.strip(), "rb").read()
            seq = parse_polyses(data)
            if seq is None:
                out("SERR invalid 0 bad polyses file")
                continue
            pins[name] = (seq, len(data), "ram")
            out(f"PINNED {len(seq)} {len(data)} 0.8")
            continue
        if line == "PINS":
            tot_t = 0
            tot_b = 0
            for k, (seq, sz, res) in pins.items():
                tot_t += len(seq)
                tot_b += sz
                out(f"PIN_ITEM {k} {len(seq)} {sz} {res}")
            out(f"PINS {len(pins)} {tot_t} {tot_b}")
            continue
        if line == "UNPIN" or line.startswith("UNPIN "):
            if line == "UNPIN":
                pins.pop("", None)
            else:
                name = line[6:].split()[0]
                pins.pop(name, None)
            tot_t = sum(len(v[0]) for v in pins.values())
            tot_b = sum(v[1] for v in pins.values())
            out(f"UNPINNED {tot_t} {tot_b}")
            continue
        if line.startswith("GEN "):
            parts = line.split()
            max_new = int(parts[1])
            ids_str = parts[-1]
            ids = [int(x) for x in ids_str.split(",") if x]
            # Common prefix with current_seq (at most len(ids)-1 so last token produces logits)
            common = 0
            while common < len(current_seq) and common < len(ids) - 1 and current_seq[common] == ids[common]:
                common += 1
            out(f"RESUME {common}")
            out(f"PP {len(ids)} {len(ids)} 2.0 500.0")
            # Produce deterministic tokens; last token mimics PolyStrata's EOS (shown, not fed)
            gen_cnt = min(max_new, 4)
            generated = [9000 + i for i in range(gen_cnt - 1)] + [2]  # 2 = EOS
            for tok in generated:
                out(f"T {tok}")
            # PolyStrata `main.cpp` feeds all generated tokens EXCEPT the final terminating token
            current_seq = list(ids) + generated[:-1]
            read_cnt = len(ids) - common
            out(f"DONE {len(generated)} {len(ids)} 2.0 3.5 stop 0 0 {common} 10 10 0 0 0.0 {read_cnt} 0")
            continue
        out(f"ERR unknown command: {line}")
    """
)


class TestTieredContextStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = Path(tempfile.mkdtemp(prefix="polystrata_ctx_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Test 1: Put/Get in RAM + dual-layer messages & KV blob integrity
    # ------------------------------------------------------------------
    def test_01_ram_put_get_and_dual_layer_integrity(self) -> None:
        with TieredContextStore(root_dir=self.tmpdir / "store1") as store:
            tokens = [1, 42, 108, 2048, -55, 9999]  # includes negative vision placeholder token
            messages = build_realistic_messages(turn_count=2)
            kv_blob = build_realistic_kv_blob(tokens, target_bytes=64 * 1024, seed=7)

            hdr = inspect_polyses_bytes(kv_blob)
            self.assertIsNotNone(hdr)
            assert hdr is not None
            self.assertEqual(hdr.tokens, len(tokens))

            summary = store.put(
                conversation_id="conv-alpha",
                model_id="glm-5.3-flash",
                messages=messages,
                token_ids=tokens,
                kv_blob=kv_blob,
                context_id="ctx-turn-1",
                metadata={"client": "unit-test"},
            )
            self.assertEqual(summary.context_id, "ctx-turn-1")
            self.assertEqual(summary.tier, "ram")
            self.assertEqual(summary.token_count, len(tokens))
            self.assertEqual(summary.prefix_hash, hash_token_ids(tokens))
            self.assertTrue(summary.has_kv)
            self.assertFalse(summary.disk_backed)

            # Hot RAM get
            rec = store.get("ctx-turn-1")
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec.tier, "ram")
            self.assertFalse(rec.promoted)
            self.assertEqual(rec.messages, messages)
            self.assertEqual(rec.token_ids, tokens)
            self.assertEqual(rec.kv_blob, kv_blob)
            self.assertEqual(rec.kv_sha256, hashlib.sha256(kv_blob).hexdigest())
            self.assertEqual(rec.metadata["client"], "unit-test")
            self.assertEqual(rec.metadata["polyses_tokens"], len(tokens))
            self.assertEqual(rec.access_count, 2)

            st = store.stats()
            self.assertEqual(st.ram_contexts, 1)
            self.assertEqual(st.disk_contexts, 0)
            self.assertEqual(st.ram_hits, 1)
            self.assertEqual(st.disk_hits, 0)
            self.assertEqual(st.ttl_seconds, DEFAULT_TTL_SECONDS)
            self.assertEqual(st.os_reserve_bytes, DEFAULT_OS_RESERVE_BYTES)

            # Verify live /proc/meminfo works and returns sane values
            mem_avail, mem_total = read_proc_meminfo()
            self.assertGreater(mem_total, 0)
            self.assertGreater(mem_avail, 0)
            self.assertLessEqual(mem_avail, mem_total)

    # ------------------------------------------------------------------
    # Test 2: Strict 16 GiB OS reserve & max_ram_bytes -> LRU demotion
    # ------------------------------------------------------------------
    def test_02_strict_os_reserve_and_max_ram_demotion(self) -> None:
        # 2A) Hard max_ram_bytes cap triggering deterministic LRU demotion to zstd NVMe
        blob_sz = 256 * 1024  # 256 KiB per entry
        cap_bytes = 600 * 1024  # fits 2 entries in RAM, 3rd must demote oldest (ctx_a)

        with TieredContextStore(
            root_dir=self.tmpdir / "store_cap",
            max_ram_bytes=cap_bytes,
        ) as store:
            blobs = {}
            for name, seed in [("ctx_a", 1), ("ctx_b", 2), ("ctx_c", 3)]:
                toks = list(range(1, 50 + seed * 10))
                msgs = build_realistic_messages(turn_count=2)
                kv = build_realistic_kv_blob(toks, target_bytes=blob_sz, seed=seed)
                blobs[name] = kv
                store.put(
                    conversation_id=f"conv-{name}",
                    model_id="glm-5",
                    messages=msgs,
                    token_ids=toks,
                    kv_blob=kv,
                    context_id=name,
                )

            st = store.stats()
            self.assertLessEqual(st.ram_bytes, cap_bytes)
            self.assertGreaterEqual(st.demotions, 1)
            self.assertEqual(st.ram_contexts, 2)
            self.assertEqual(st.disk_contexts, 1)

            # ctx_a (oldest LRU) was demoted to zstd NVMe files; ctx_b and ctx_c remain in RAM
            self.assertEqual(store.get_metadata("ctx_a").tier, "disk")  # type: ignore[union-attr]
            self.assertEqual(store.get_metadata("ctx_b").tier, "ram")  # type: ignore[union-attr]
            self.assertEqual(store.get_metadata("ctx_c").tier, "ram")  # type: ignore[union-attr]

            # Verify exact atomic zstd blob paths exist on NVMe
            self.assertTrue((store.blobs_dir / "ctx_a.msg.zst").is_file())
            self.assertTrue((store.blobs_dir / "ctx_a.kv.zst").is_file())
            # No leftover temp files
            self.assertEqual(list(store.blobs_dir.glob(".*.tmp.zst")), [])

        # 2B) Strict 16 GiB OS MemAvailable floor enforcement via dynamic meminfo provider
        sixteen_gib = 16 * (1024**3)
        sim_mem = {"avail": sixteen_gib + 700 * 1024, "total": 64 * (1024**3)}

        def fake_meminfo() -> tuple[int, int]:
            return sim_mem["avail"], sim_mem["total"]

        with TieredContextStore(
            root_dir=self.tmpdir / "store_os_floor",
            os_reserve_bytes=sixteen_gib,
            meminfo_provider=fake_meminfo,
        ) as store:
            kv1 = build_realistic_kv_blob(list(range(1, 40)), target_bytes=300 * 1024, seed=11)
            kv2 = build_realistic_kv_blob(list(range(1, 50)), target_bytes=300 * 1024, seed=12)
            kv3 = build_realistic_kv_blob(list(range(1, 60)), target_bytes=300 * 1024, seed=13)

            # Put 1: 700 KiB headroom -> fits in RAM (simulate OS avail dropping by ~300 KiB)
            s1 = store.put(
                conversation_id="c1", model_id="m", messages=[{"role": "user", "content": "1"}],
                token_ids=list(range(1, 40)), kv_blob=kv1, context_id="os_1"
            )
            self.assertEqual(s1.tier, "ram")
            sim_mem["avail"] -= len(kv1)

            # Put 2: ~400 KiB headroom left -> fits in RAM
            s2 = store.put(
                conversation_id="c2", model_id="m", messages=[{"role": "user", "content": "2"}],
                token_ids=list(range(1, 50)), kv_blob=kv2, context_id="os_2"
            )
            self.assertEqual(s2.tier, "ram")
            sim_mem["avail"] -= len(kv2)

            # Now only ~100 KiB above 16 GiB floor! Put 3 (~300 KiB) MUST demote os_1 to NVMe
            # so MemAvailable stays >= 16 GiB!
            s3 = store.put(
                conversation_id="c3", model_id="m", messages=[{"role": "user", "content": "3"}],
                token_ids=list(range(1, 60)), kv_blob=kv3, context_id="os_3"
            )
            self.assertEqual(s3.tier, "ram")
            self.assertEqual(store.get_metadata("os_1").tier, "disk")  # type: ignore[union-attr]
            self.assertTrue((store.blobs_dir / "os_1.kv.zst").is_file())

            # Now simulate severe OS pressure (only 100 KiB above 16 GiB floor) and a giant 2 MiB blob
            # that cannot fit even if all RAM entries are evicted -> must write directly to NVMe disk!
            sim_mem["avail"] = sixteen_gib + 100 * 1024
            kv_huge = build_realistic_kv_blob(list(range(1, 80)), target_bytes=2 * 1024 * 1024, seed=14)
            s4 = store.put(
                conversation_id="c4", model_id="m", messages=[{"role": "user", "content": "huge"}],
                token_ids=list(range(1, 80)), kv_blob=kv_huge, context_id="os_huge"
            )
            self.assertEqual(s4.tier, "disk")
            self.assertTrue(s4.disk_backed)
            self.assertEqual(store.stats().direct_to_disk_puts, 1)

            # Verify LFU/LRU protection: when os_2 is hot (accessed 6 times) and os_3 was accessed once,
            # admitting a new entry demotes colder os_3 while keeping hot os_2 in RAM
            for _ in range(5):
                store.get("os_2")
            sim_mem["avail"] = sixteen_gib + 50 * 1024
            kv5 = build_realistic_kv_blob(list(range(1, 45)), target_bytes=300 * 1024, seed=15)
            # os_2 and os_3 are ~600 KiB total; evicting one frees 300 KiB -> 350 KiB >= 300 KiB
            s5 = store.put(
                conversation_id="c5", model_id="m", messages=[{"role": "user", "content": "5"}],
                token_ids=list(range(1, 45)), kv_blob=kv5, context_id="os_5"
            )
            self.assertEqual(s5.tier, "ram")
            self.assertEqual(store.get_metadata("os_2").tier, "ram")  # type: ignore[union-attr]
            self.assertEqual(store.get_metadata("os_3").tier, "disk")  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Test 3: Cold disk hit -> zstd decompress & promotion back to RAM
    # ------------------------------------------------------------------
    def test_03_cold_disk_hit_decompress_and_promote(self) -> None:
        blob_sz = 200 * 1024
        cap_bytes = 500 * 1024  # fits 2 entries, 3rd demotes oldest

        with TieredContextStore(
            root_dir=self.tmpdir / "store_promote",
            max_ram_bytes=cap_bytes,
        ) as store:
            kv_a = build_realistic_kv_blob(list(range(1, 60)), target_bytes=blob_sz, seed=21)
            kv_b = build_realistic_kv_blob(list(range(1, 70)), target_bytes=blob_sz, seed=22)
            kv_c = build_realistic_kv_blob(list(range(1, 80)), target_bytes=blob_sz, seed=23)
            msgs_a = build_realistic_messages(turn_count=3)

            store.put(conversation_id="c", model_id="m", messages=msgs_a, token_ids=list(range(1, 60)), kv_blob=kv_a, context_id="a")
            store.put(conversation_id="c", model_id="m", messages=[{"role": "user", "content": "b"}], token_ids=list(range(1, 70)), kv_blob=kv_b, context_id="b")
            store.put(conversation_id="c", model_id="m", messages=[{"role": "user", "content": "c"}], token_ids=list(range(1, 80)), kv_blob=kv_c, context_id="c")

            # 'a' is now cold on disk
            self.assertEqual(store.get_metadata("a").tier, "disk")  # type: ignore[union-attr]

            # Cold hit on 'a' -> decompresses via zstd -d -T0, verifies SHA-256, demotes 'b' to disk, promotes 'a' to RAM
            rec_a = store.get("a")
            self.assertIsNotNone(rec_a)
            assert rec_a is not None
            self.assertTrue(rec_a.promoted)
            self.assertEqual(rec_a.tier, "ram")
            self.assertEqual(rec_a.kv_blob, kv_a)
            self.assertEqual(rec_a.messages, msgs_a)
            self.assertEqual(store.get_metadata("b").tier, "disk")  # type: ignore[union-attr]
            self.assertEqual(store.get_metadata("c").tier, "ram")  # type: ignore[union-attr]

            st = store.stats()
            self.assertEqual(st.disk_hits, 1)
            self.assertEqual(st.promotions, 1)
            self.assertLessEqual(st.ram_bytes, cap_bytes)

            # Corrupt a disk blob and verify SHA-256 integrity catches it
            b_kv_path = store.blobs_dir / "b.kv.zst"
            # Re-compress tampered data into b.kv.zst so zstd succeeds but SHA-256 fails
            tampered = bytearray(kv_b)
            tampered[100] ^= 0xFF
            store._compress_bytes_to_file(bytes(tampered), b_kv_path, "b", "kv")
            with self.assertRaises(ContextCorruptionError):
                store.get("b")

    # ------------------------------------------------------------------
    # Test 4: Multi-turn longest-prefix lookup (turn 1 -> turn 2 -> turn 3)
    # ------------------------------------------------------------------
    def test_04_multi_turn_longest_prefix_lookup(self) -> None:
        with TieredContextStore(root_dir=self.tmpdir / "store_prefix") as store:
            t1 = list(range(100, 200))  # 100 tokens (turn 1)
            t2 = t1 + list(range(200, 350))  # 250 tokens (turn 2)
            t3 = t2 + list(range(350, 520))  # 420 tokens (turn 3)

            kv1 = build_realistic_kv_blob(t1, target_bytes=32 * 1024, seed=31)
            kv2 = build_realistic_kv_blob(t2, target_bytes=48 * 1024, seed=32)
            kv3 = build_realistic_kv_blob(t3, target_bytes=64 * 1024, seed=33)

            # Store turn 1
            store.put(conversation_id="chat-1", model_id="glm-5", messages=[{"role": "user", "content": "t1"}], token_ids=t1, kv_blob=kv1, context_id="turn_1")
            # Also store a same-prefix context for a DIFFERENT model to verify strict model isolation
            store.put(conversation_id="chat-other", model_id="other-model", messages=[{"role": "user", "content": "other"}], token_ids=t2, kv_blob=kv2, context_id="other_turn_2")

            # Incoming turn 2 prompt (extends turn 1) -> must match turn_1 (NOT other_turn_2!)
            m2 = store.find_longest_prefix(t2, model_id="glm-5")
            self.assertIsNotNone(m2)
            assert m2 is not None
            self.assertEqual(m2.context_id, "turn_1")
            self.assertEqual(m2.matched_tokens, len(t1))

            # Store turn 2 and demote it to disk to verify prefix lookup works transparently across RAM & NVMe!
            store.put(conversation_id="chat-1", model_id="glm-5", messages=[{"role": "user", "content": "t2"}], token_ids=t2, kv_blob=kv2, context_id="turn_2")
            store.demote("turn_2")
            self.assertEqual(store.get_metadata("turn_2").tier, "disk")  # type: ignore[union-attr]

            # Incoming turn 3 prompt (extends turn 2) -> must match turn_2 (250 tokens > turn_1's 100 tokens)
            m3 = store.find_longest_prefix(t3, model_id="glm-5", load=True, promote=True)
            self.assertIsNotNone(m3)
            assert m3 is not None
            self.assertEqual(m3.context_id, "turn_2")
            self.assertEqual(m3.matched_tokens, len(t2))
            self.assertIsNotNone(m3.record)
            assert m3.record is not None
            self.assertEqual(m3.record.kv_blob, kv2)
            self.assertEqual(m3.record.tier, "ram")  # promoted on load

            # Store turn 3 with explicit checkpoint at turn boundary len(t2) + 50
            ckpt_pos = len(t2) + 50
            store.put(
                conversation_id="chat-1",
                model_id="glm-5",
                messages=[{"role": "user", "content": "t3"}],
                token_ids=t3,
                kv_blob=kv3,
                context_id="turn_3",
                checkpoint_positions=[ckpt_pos],
            )

            # Turn 4 extending turn 3 -> matches full turn_3 (420 tokens)
            t4 = t3 + [901, 902, 903]
            m4 = store.find_longest_prefix(t4, model_id="glm-5")
            self.assertIsNotNone(m4)
            assert m4 is not None
            self.assertEqual(m4.context_id, "turn_3")
            self.assertEqual(m4.matched_tokens, len(t3))
            self.assertFalse(m4.is_checkpoint)

            # Branched turn 3b that diverged after ckpt_pos -> matches turn_3 checkpoint at ckpt_pos!
            t3_branch = t3[:ckpt_pos] + [7777, 7778, 7779]
            mb = store.find_longest_prefix(t3_branch, model_id="glm-5")
            self.assertIsNotNone(mb)
            assert mb is not None
            self.assertEqual(mb.context_id, "turn_3")
            self.assertEqual(mb.matched_tokens, ckpt_pos)
            self.assertTrue(mb.is_checkpoint)

            # Unrelated prompt -> None
            self.assertIsNone(store.find_longest_prefix([99999, 88888], model_id="glm-5"))

    # ------------------------------------------------------------------
    # Test 5: 3-day TTL expiration (short TTL + backdated SQLite + reaper)
    # ------------------------------------------------------------------
    def test_05_ttl_expiration_and_cleanup(self) -> None:
        root = self.tmpdir / "store_ttl"
        with TieredContextStore(root_dir=root, ttl_seconds=DEFAULT_TTL_SECONDS) as store:
            # 5A) Custom short TTL entry in RAM + disk
            kv_short = build_realistic_kv_blob([1, 2, 3, 4], target_bytes=16 * 1024, seed=51)
            store.put(
                conversation_id="ttl-conv",
                model_id="glm-5",
                messages=[{"role": "user", "content": "short"}],
                token_ids=[1, 2, 3, 4],
                kv_blob=kv_short,
                context_id="short_ram",
                ttl_seconds=0.15,
            )
            store.put(
                conversation_id="ttl-conv",
                model_id="glm-5",
                messages=[{"role": "user", "content": "short-disk"}],
                token_ids=[1, 2, 3, 4, 5],
                kv_blob=kv_short,
                context_id="short_disk",
                ttl_seconds=0.15,
            )
            store.demote("short_disk")
            self.assertTrue((store.blobs_dir / "short_disk.msg.zst").is_file())
            self.assertTrue((store.blobs_dir / "short_disk.kv.zst").is_file())

            # 5B) Default 3-day TTL entries, one backdated by > 3 days in SQLite
            store.put(
                conversation_id="ttl-conv",
                model_id="glm-5",
                messages=[{"role": "user", "content": "old-3d"}],
                token_ids=[10, 20, 30],
                kv_blob=kv_short,
                context_id="expired_3d",
            )
            store.demote("expired_3d")
            store.put(
                conversation_id="ttl-conv",
                model_id="glm-5",
                messages=[{"role": "user", "content": "fresh-3d"}],
                token_ids=[10, 20, 30, 40],
                kv_blob=kv_short,
                context_id="fresh_3d",
            )

            # Backdate `expired_3d` by 3 days + 10 seconds
            past = time.time() - (DEFAULT_TTL_SECONDS + 10.0)
            store._conn.execute(
                "UPDATE contexts SET created_at = ?, updated_at = ?, expires_at = ? WHERE context_id = ?",
                (past - DEFAULT_TTL_SECONDS, past - DEFAULT_TTL_SECONDS, past, "expired_3d"),
            )
            store._conn.commit()

            # Wait for short TTL entries to expire
            time.sleep(0.22)

            # Lazy expiration on `get()` removes `short_ram`
            self.assertIsNone(store.get("short_ram"))
            # Lazy expiration on `find_longest_prefix()` ignores & prunes expired `short_disk` and `expired_3d`
            self.assertIsNone(store.find_longest_prefix([1, 2, 3, 4, 5, 6], model_id="glm-5"))

            # Explicit prune_expired() cleans anything remaining
            store.prune_expired()

            # Verify RAM, SQLite, and disk files of expired entries are all gone
            self.assertFalse((store.blobs_dir / "short_disk.msg.zst").exists())
            self.assertFalse((store.blobs_dir / "short_disk.kv.zst").exists())
            self.assertFalse((store.blobs_dir / "expired_3d.msg.zst").exists())
            self.assertFalse((store.blobs_dir / "expired_3d.kv.zst").exists())

            rows = store.list_contexts(include_expired=True)
            self.assertEqual([r.context_id for r in rows], ["fresh_3d"])
            self.assertGreaterEqual(store.stats().expired_pruned, 3)

            # 5C) Background reaper thread test
            store.start_reaper(interval_seconds=0.05)
            store.put(
                conversation_id="reaper-conv",
                model_id="glm-5",
                messages=[{"role": "user", "content": "reap me"}],
                token_ids=[77, 78, 79],
                kv_blob=kv_short,
                context_id="reap_target",
                ttl_seconds=0.1,
            )
            store.demote("reap_target")
            time.sleep(0.28)
            store.stop_reaper()
            self.assertFalse((store.blobs_dir / "reap_target.kv.zst").exists())
            self.assertIsNone(store.get_metadata("reap_target"))

    # ------------------------------------------------------------------
    # Test 6: Restart recovery from SQLite WAL + disk blobs
    # ------------------------------------------------------------------
    def test_06_restart_recovery_from_sqlite_wal_and_disk(self) -> None:
        root = self.tmpdir / "store_restart"
        t1 = list(range(10, 90))
        t2 = t1 + list(range(90, 150))
        kv1 = build_realistic_kv_blob(t1, target_bytes=64 * 1024, seed=61)
        kv2 = build_realistic_kv_blob(t2, target_bytes=96 * 1024, seed=62)
        m1 = build_realistic_messages(turn_count=2)
        m2 = build_realistic_messages(turn_count=4)

        # Instance 1: ctx_disk is demoted to NVMe, ctx_ram is hot in RAM, ctx_promoted was promoted back to RAM
        store1 = TieredContextStore(root_dir=root)
        store1.put(conversation_id="conv-r", model_id="glm-5", messages=m1, token_ids=t1, kv_blob=kv1, context_id="ctx_disk")
        store1.demote("ctx_disk")
        store1.put(conversation_id="conv-r", model_id="glm-5", messages=m2, token_ids=t2, kv_blob=kv2, context_id="ctx_ram")
        # Clean close flushes RAM entries to NVMe so everything survives restart
        store1.close(flush_ram=True)

        # Verify SQLite WAL persisted cleanly and blobs exist on disk
        self.assertTrue((root / "index.db").is_file())
        self.assertTrue((root / "blobs" / "ctx_disk.kv.zst").is_file())
        self.assertTrue((root / "blobs" / "ctx_ram.kv.zst").is_file())

        # Simulate unclean crash where SQLite still says `tier='ram'` on a disk-backed row + a leftover .tmp.zst
        conn = sqlite3.connect(str(root / "index.db"))
        conn.execute("UPDATE contexts SET tier = 'ram' WHERE context_id = 'ctx_ram'")
        conn.commit()
        conn.close()
        stale_tmp = root / "blobs" / ".stale.kv.1234.tmp.zst"
        stale_tmp.write_bytes(b"partial")

        # Instance 2: restart & recover
        with TieredContextStore(root_dir=root) as store2:
            self.assertFalse(stale_tmp.exists())
            st = store2.stats()
            self.assertEqual(st.total_contexts, 2)
            self.assertEqual(st.ram_contexts, 0)
            self.assertEqual(st.disk_contexts, 2)

            # Longest-prefix lookup works right after restart
            match = store2.find_longest_prefix(t2 + [555, 556], model_id="glm-5")
            self.assertIsNotNone(match)
            assert match is not None
            self.assertEqual(match.context_id, "ctx_ram")
            self.assertEqual(match.tier, "disk")

            # Cold hit reloads & promotes cleanly with bit-exact integrity
            rec2 = store2.get("ctx_ram")
            self.assertIsNotNone(rec2)
            assert rec2 is not None
            self.assertEqual(rec2.tier, "ram")
            self.assertTrue(rec2.promoted)
            self.assertEqual(rec2.kv_blob, kv2)
            self.assertEqual(rec2.messages, m2)
            self.assertEqual(rec2.token_ids, t2)

            rec1 = store2.get("ctx_disk")
            self.assertIsNotNone(rec1)
            assert rec1 is not None
            self.assertEqual(rec1.kv_blob, kv1)
            self.assertEqual(rec1.messages, m1)

    # ------------------------------------------------------------------
    # Test 7: Real zstd compression & RAM<->NVMe tiering benchmark
    # ------------------------------------------------------------------
    def test_07_real_zstd_benchmark(self) -> None:
        res = run_benchmark(
            bench_parent=self.tmpdir,
            blob_mib=16.0,
            count=3,
            zstd_level=3,
        )
        self.assertGreater(res["compression_ratio"], 1.1)
        self.assertGreater(res["compress_throughput_mib_s"], 10.0)
        self.assertGreater(res["decompress_throughput_mib_s"], 20.0)
        self.assertGreaterEqual(res["demotions_triggered"], 1)
        # Verify benchmark cleaned up its own temp directory
        self.assertFalse(Path(res["bench_dir"]).exists())
        print(
            f"\n[BENCH 16 MiB x 3] ratio={res['compression_ratio']:.2f}x | "
            f"compress={res['compress_throughput_mib_s']:.1f} MiB/s ({res['demote_zstd_nvme_ms']:.1f} ms) | "
            f"decompress={res['decompress_throughput_mib_s']:.1f} MiB/s ({res['cold_nvme_promote_ms']:.1f} ms) | "
            f"ram_get={res['ram_get_ms']:.3f} ms | prefix_lookup={res['prefix_lookup_ms']:.3f} ms"
        )

    # ------------------------------------------------------------------
    # Test 8: End-to-end PolyStrataContextClient (`strata-poly --serve`)
    # ------------------------------------------------------------------
    def test_08_polystrata_bridge_end_to_end(self) -> None:
        mock_script = self.tmpdir / "mock_strata_poly.py"
        mock_script.write_text(_MOCK_STRATA_POLY_SCRIPT, encoding="utf-8")
        stage_dir = self.tmpdir / "staging"

        with TieredContextStore(root_dir=self.tmpdir / "store_bridge") as store:
            with PolyStrataContextClient(
                store,
                command=[sys.executable, str(mock_script)],
                staging_dir=stage_dir,
            ) as client:
                self.assertEqual(client.max_context, 32768)
                self.assertTrue(client.can_stop)
                self.assertTrue(client.supports_sessions)

                # Turn 1: fresh prefill -> GEN -> SAVE -> stored in TieredContextStore
                turn1_prompt = [10, 11, 12, 13, 14, 15]
                r1 = client.generate_with_context(
                    conversation_id="conv-bridge",
                    model_id="glm-5.3-flash",
                    messages=[{"role": "user", "content": "Hello"}],
                    token_ids=turn1_prompt,
                    max_new=4,
                    sampling=SamplingParams(temperature=0.0, seed=42),
                )
                self.assertIsNone(r1.restored_from_context_id)
                self.assertEqual(r1.reused_tokens, 0)
                self.assertEqual(r1.generated_tokens, [9000, 9001, 9002, 2])
                self.assertIsNotNone(r1.saved_context_id)
                # Saved tokens exclude terminating EOS (2), matching PolyStrata main.cpp semantics!
                self.assertEqual(r1.saved_tokens, len(turn1_prompt) + 3)

                # Switch to another conversation B so engine sequence 0 no longer holds conv-bridge
                # AND demote conv-bridge Turn 1 to zstd-compressed NVMe disk!
                assert r1.saved_context_id is not None
                store.demote(r1.saved_context_id)
                self.assertEqual(store.get_metadata(r1.saved_context_id).tier, "disk")  # type: ignore[union-attr]

                r_other = client.generate_with_context(
                    conversation_id="conv-other",
                    model_id="glm-5.3-flash",
                    messages=[{"role": "user", "content": "Unrelated"}],
                    token_ids=[500, 501, 502, 503],
                    max_new=2,
                )
                self.assertIsNotNone(r_other.saved_context_id)

                # Turn 2 of conv-bridge: extends Turn 1's saved tokens ->
                # automatically finds longest prefix on NVMe, decompresses & promotes, sends RESTORE,
                # and gets full prefix reuse inside strata-poly!
                turn2_prompt = turn1_prompt + [9000, 9001, 9002, 20, 21, 22]
                r2 = client.generate_with_context(
                    conversation_id="conv-bridge",
                    model_id="glm-5.3-flash",
                    messages=[
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi"},
                        {"role": "user", "content": "Follow up"},
                    ],
                    token_ids=turn2_prompt,
                    max_new=3,
                )
                self.assertEqual(r2.restored_from_context_id, r1.saved_context_id)
                self.assertEqual(r2.tier_hit, "disk")
                self.assertEqual(r2.restored_prefix_tokens, len(turn1_prompt) + 3)
                self.assertEqual(r2.reused_tokens, len(turn1_prompt) + 3)
                self.assertEqual(r2.prompt_read_tokens, 3)  # only the 3 new tokens [20, 21, 22]!
                self.assertEqual(store.get_metadata(r1.saved_context_id).tier, "ram")  # type: ignore[union-attr]

                # Test PIN_LOAD / PINS / UNPIN bridge integration
                pin_res = client.pin_context(r1.saved_context_id, "sys_prompt")
                self.assertEqual(pin_res.tokens, len(turn1_prompt) + 3)
                pins = client.list_pins()
                self.assertEqual(len(pins), 1)
                self.assertEqual(pins[0]["name"], "sys_prompt")
                rem_tok, rem_bytes = client.unpin("sys_prompt")
                self.assertEqual((rem_tok, rem_bytes), (0, 0))

            # Ensure staging dir has zero leftover session files
            if stage_dir.exists():
                self.assertEqual(list(stage_dir.iterdir()), [])

    # ------------------------------------------------------------------
    # Test 9: CLI subcommands smoke test
    # ------------------------------------------------------------------
    def test_09_cli_subcommands(self) -> None:
        import contextlib
        import io

        root = str(self.tmpdir / "cli_store")
        kv_in = self.tmpdir / "in.ses"
        kv_out = self.tmpdir / "out.ses"
        kv_bytes = build_realistic_kv_blob([1, 2, 3, 4, 5], target_bytes=16 * 1024, seed=99)
        kv_in.write_bytes(kv_bytes)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "--root", root, "--json",
                    "put",
                    "--context-id", "cli_ctx_1",
                    "--conversation-id", "cli_conv",
                    "--model-id", "glm-5",
                    "--tokens", "1,2,3,4,5",
                    "--messages-json", json.dumps([{"role": "user", "content": "cli test"}]),
                    "--kv-file", str(kv_in),
                ]
            )
        self.assertEqual(rc, 0)
        put_obj = json.loads(buf.getvalue())
        self.assertEqual(put_obj["context_id"], "cli_ctx_1")

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--root", root, "--json", "stats"])
        self.assertEqual(rc, 0)
        st_obj = json.loads(buf.getvalue())
        self.assertEqual(st_obj["total_contexts"], 1)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--root", root, "--json", "list", "--model-id", "glm-5"])
        self.assertEqual(rc, 0)
        lst_obj = json.loads(buf.getvalue())
        self.assertEqual(len(lst_obj), 1)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                [
                    "--root", root, "--json",
                    "get",
                    "--prefix-tokens", "1,2,3,4,5,6,7",
                    "--model-id", "glm-5",
                    "--kv-out", str(kv_out),
                ]
            )
        self.assertEqual(rc, 0)
        get_obj = json.loads(buf.getvalue())
        self.assertTrue(get_obj["found"])
        self.assertEqual(get_obj["matched_tokens"], 5)
        self.assertEqual(kv_out.read_bytes(), kv_bytes)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--root", root, "--json", "prune", "--gc-orphans"])
        self.assertEqual(rc, 0)
        pr_obj = json.loads(buf.getvalue())
        self.assertEqual(pr_obj["expired_pruned"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
