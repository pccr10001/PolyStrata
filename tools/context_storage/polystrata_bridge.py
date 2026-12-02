"""Native `strata-poly --serve` client bridge for `TieredContextStore`.

Integrates directly with PolyStrata's stdin/stdout line protocol defined in
`engine/src/poly/main.cpp`:
  - Session persistence: `SAVE <path>`, `RESTORE <path>` (`POLYSES1` binary checkpoints)
  - Named prefix pins:   `PIN <path>`, `PIN_CUR <name> ...`, `PIN_LOAD <name> <path>`,
                         `UNPIN`, `PINS`
  - Generation:          `GEN <max_new> [k=v ...] <id,id,...>`, `STOP`, `QUIT`

Automated multi-turn workflow (`generate_with_context`):
  1. `TieredContextStore.find_longest_prefix(token_ids, model_id)`
  2. Materialize matching KV checkpoint to a fast temp path in `/dev/shm`
     (falling back to `<store.root_dir>/staging` on NVMe if `/dev/shm` has < 5 GiB free,
     respecting `strata-poly`'s `kSessionFreeMib = 4096` MiB preflight)
  3. `RESTORE <temp_path>` (skipped automatically if `strata-poly` already holds
     an equally deep or deeper prefix in sequence 0)
  4. `GEN <max_new> ... <token_ids>`
  5. `SAVE <temp_path>` -> store updated `(messages, token_ids, kv_path)` into
     `TieredContextStore` (automatically kept hot in RAM or zstd-compressed to NVMe)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional, Sequence

from .storage import TieredContextStore

# PolyStrata `main.cpp` checks `room.available >= total + (4096 << 20)` on SAVE.
# Require 5 GiB margin on `/dev/shm` before using tmpfs staging.
_SHM_MIN_MARGIN_BYTES = 5 * (1024**3)


class PolyStrataError(Exception):
    """Base error for `PolyStrataContextClient`."""


class PolyStrataProcessError(PolyStrataError):
    """Raised when `strata-poly --serve` fails to start or terminates unexpectedly."""


class PolyStrataSessionError(PolyStrataError):
    """Raised when `strata-poly` replies with `SERR <kind> 0 <reason>`."""

    def __init__(self, kind: str, reason: str) -> None:
        self.kind = kind
        self.reason = reason
        super().__init__(f"PolyStrata session error ({kind}): {reason}")


class PolyStrataFatalError(PolyStrataError):
    """Raised when `strata-poly` replies with `FATAL <reason>`."""


@dataclass(frozen=True)
class SamplingParams:
    """Sampling parameters accepted by `strata-poly --serve` `GEN`."""

    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    penalty_last_n: Optional[int] = None
    penalty_repeat: Optional[float] = None
    penalty_freq: Optional[float] = None
    penalty_present: Optional[float] = None
    seed: Optional[int] = None

    def to_kv_tokens(self) -> list[str]:
        parts: list[str] = []
        mapping = (
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("top_k", self.top_k),
            ("min_p", self.min_p),
            ("penalty_last_n", self.penalty_last_n),
            ("penalty_repeat", self.penalty_repeat),
            ("penalty_freq", self.penalty_freq),
            ("penalty_present", self.penalty_present),
            ("seed", self.seed),
        )
        for key, val in mapping:
            if val is not None:
                parts.append(f"{key}={val}")
        return parts


@dataclass(frozen=True)
class SessionOpResult:
    """Result of `SAVE`, `RESTORE`, `PIN`, `PIN_CUR`, or `PIN_LOAD`."""

    op: str
    tokens: int
    total_bytes: int
    engine_ms: float
    wall_ms: float


@dataclass(frozen=True)
class RawGenResult:
    """Raw output of a single `GEN` request to `strata-poly --serve`."""

    generated_tokens: list[int]
    prompt_tokens: int
    reused_tokens: int
    prompt_read_tokens: int
    prompt_ms: float
    decode_ms: float
    finish_reason: str
    drafts_accepted: int = 0
    drafts_offered: int = 0
    vram_experts: int = 0
    total_experts: int = 0


@dataclass
class GenerateResult:
    """End-to-end result of `generate_with_context()`."""

    generated_tokens: list[int]
    prompt_tokens: int
    reused_tokens: int
    prompt_read_tokens: int
    prompt_ms: float
    decode_ms: float
    finish_reason: str
    restored_from_context_id: Optional[str] = None
    restored_prefix_tokens: int = 0
    tier_hit: Optional[str] = None  # "engine", "ram", "disk", or None
    restore_ms: float = 0.0
    saved_context_id: Optional[str] = None
    saved_tokens: int = 0
    saved_kv_bytes: int = 0
    save_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


class PolyStrataContextClient:
    """High-level `strata-poly --serve` client backed by `TieredContextStore`.

    Can either spawn `strata-poly --serve` automatically (given `command` or
    `executable` + `model_path` + `extra_args`) or wrap an already-spawned
    `subprocess.Popen` pipe process.
    """

    def __init__(
        self,
        store: TieredContextStore,
        *,
        command: Optional[Sequence[str]] = None,
        executable: Optional[str] = None,
        model_path: Optional[str] = None,
        extra_args: Optional[Sequence[str]] = None,
        proc: Optional[subprocess.Popen[str]] = None,
        staging_dir: Optional[str | Path] = None,
        prefer_shm: bool = True,
        ready_timeout_s: float = 600.0,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str | Path] = None,
    ) -> None:
        self.store = store
        self.prefer_shm = bool(prefer_shm)
        self._explicit_staging_dir = Path(staging_dir).resolve() if staging_dir is not None else None
        self._io_lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._closed = False
        self._owned_staging_dirs: list[Path] = []

        self.engine_info: dict[str, Any] = {}
        self.max_context: int = 0
        self.can_stop: bool = False
        self._engine_seq: list[int] = []

        if proc is not None:
            self._proc = proc
        else:
            if command is not None:
                cmd = [str(c) for c in command]
            elif executable is not None and model_path is not None:
                cmd = [str(executable), "--model", str(model_path), "--serve"]
                if extra_args:
                    cmd.extend(str(a) for a in extra_args)
            else:
                raise ValueError("Provide either `proc`, `command`, or (`executable` and `model_path`)")

            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                cwd=str(cwd) if cwd is not None else None,
            )

        if self._proc.stdin is None or self._proc.stdout is None:
            raise PolyStrataProcessError("Engine process must have PIPE stdin and stdout")

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr, name="PolyStrataStderrDrain", daemon=True
            )
            self._stderr_thread.start()
        else:
            self._stderr_thread = None

        self._wait_for_ready(ready_timeout_s)

    def __enter__(self) -> "PolyStrataContextClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)

    @property
    def supports_sessions(self) -> bool:
        return bool(self.engine_info.get("sessions", 1))

    # ------------------------------------------------------------------
    # Startup, stderr draining & staging directory management
    # ------------------------------------------------------------------

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                self._stderr_tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def _read_line(self) -> str:
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if line == "":
            rc = self._proc.poll()
            tail = "\n".join(list(self._stderr_tail)[-10:])
            raise PolyStrataProcessError(
                f"strata-poly stdout closed unexpectedly (returncode={rc}). stderr tail:\n{tail}"
            )
        return line.rstrip("\r\n")

    def _send_line(self, line: str) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as e:
            tail = "\n".join(list(self._stderr_tail)[-10:])
            raise PolyStrataProcessError(f"strata-poly stdin broken pipe. stderr tail:\n{tail}") from e

    def _wait_for_ready(self, timeout_s: float) -> None:
        ready_event = threading.Event()
        err_holder: list[BaseException] = []

        def _reader() -> None:
            try:
                while True:
                    line = self._read_line()
                    if line.startswith("INFO "):
                        for kv in line.split()[1:]:
                            k, sep, v = kv.partition("=")
                            if not sep:
                                continue
                            if v.lstrip("-").isdigit():
                                self.engine_info[k] = int(v)
                            else:
                                self.engine_info[k] = v
                    elif line.startswith("READY"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            self.max_context = int(parts[1])
                        self.can_stop = "stop" in parts[2:]
                        ready_event.set()
                        return
            except BaseException as exc:
                err_holder.append(exc)
                ready_event.set()

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        if not ready_event.wait(timeout=timeout_s):
            self.close(force=True)
            raise PolyStrataProcessError(f"Timed out waiting for strata-poly READY after {timeout_s:.1f}s")
        if err_holder:
            raise err_holder[0]

    def _choose_staging_dir(self, estimated_bytes: int = 0) -> Path:
        if self._explicit_staging_dir is not None:
            self._explicit_staging_dir.mkdir(parents=True, exist_ok=True)
            return self._explicit_staging_dir

        if self.prefer_shm and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
            try:
                st = os.statvfs("/dev/shm")
                free_shm = st.f_bavail * st.f_frsize
                if free_shm >= estimated_bytes + _SHM_MIN_MARGIN_BYTES:
                    d = Path("/dev/shm") / f"polystrata_ctx_{os.getpid()}"
                    d.mkdir(parents=True, exist_ok=True)
                    if d not in self._owned_staging_dirs:
                        self._owned_staging_dirs.append(d)
                    return d
            except OSError:
                pass

        nvme_stage = self.store.root_dir / "staging"
        nvme_stage.mkdir(parents=True, exist_ok=True)
        if nvme_stage not in self._owned_staging_dirs:
            self._owned_staging_dirs.append(nvme_stage)
        return nvme_stage

    def _temp_session_path(self, prefix: str, estimated_bytes: int = 0) -> Path:
        stage_dir = self._choose_staging_dir(estimated_bytes)
        return stage_dir / f"{prefix}_{os.getpid()}_{secrets.token_hex(6)}.ses"

    # ------------------------------------------------------------------
    # Low-level PolyStrata line protocol wrappers
    # ------------------------------------------------------------------

    def restore_session(
        self,
        path: str | Path,
        *,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> SessionOpResult:
        """Send `RESTORE <path>` to `strata-poly --serve`."""
        with self._io_lock:
            self._check_open()
            t0 = time.perf_counter()
            self._send_line(f"RESTORE {path}")
            while True:
                line = self._read_line()
                if line.startswith("SESSION "):
                    parts = line.split()
                    if on_progress is not None and len(parts) >= 3:
                        on_progress(int(parts[1]), int(parts[2]))
                elif line.startswith("RESTORED "):
                    parts = line.split()
                    return SessionOpResult(
                        op="RESTORE",
                        tokens=int(parts[1]),
                        total_bytes=int(parts[2]),
                        engine_ms=float(parts[3]),
                        wall_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                elif line.startswith("SERR "):
                    parts = line.split(" ", 3)
                    kind = parts[1] if len(parts) > 1 else "io"
                    reason = parts[3] if len(parts) > 3 else line
                    raise PolyStrataSessionError(kind, reason)
                elif line.startswith("FATAL "):
                    raise PolyStrataFatalError(line[6:])
                elif line.startswith("ERR "):
                    raise PolyStrataError(line[4:])

    def save_session(
        self,
        path: str | Path,
        *,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> SessionOpResult:
        """Send `SAVE <path>` to `strata-poly --serve`."""
        with self._io_lock:
            self._check_open()
            t0 = time.perf_counter()
            self._send_line(f"SAVE {path}")
            while True:
                line = self._read_line()
                if line.startswith("SESSION "):
                    parts = line.split()
                    if on_progress is not None and len(parts) >= 3:
                        on_progress(int(parts[1]), int(parts[2]))
                elif line.startswith("SAVED "):
                    parts = line.split()
                    return SessionOpResult(
                        op="SAVE",
                        tokens=int(parts[1]),
                        total_bytes=int(parts[2]),
                        engine_ms=float(parts[3]),
                        wall_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                elif line.startswith("SERR "):
                    parts = line.split(" ", 3)
                    kind = parts[1] if len(parts) > 1 else "io"
                    reason = parts[3] if len(parts) > 3 else line
                    raise PolyStrataSessionError(kind, reason)
                elif line.startswith("FATAL "):
                    raise PolyStrataFatalError(line[6:])
                elif line.startswith("ERR "):
                    raise PolyStrataError(line[4:])

    def pin_current(
        self,
        slot_name: str,
        *,
        resident: str = "ram",
        save: Optional[bool] = None,
        path: Optional[str | Path] = None,
    ) -> SessionOpResult:
        """Send `PIN_CUR <name> [resident=ram|spill] [save=0|1] [path=<file>]`."""
        if resident not in ("ram", "spill"):
            raise ValueError("resident must be 'ram' or 'spill'")
        parts = ["PIN_CUR", slot_name, f"resident={resident}"]
        if save is not None:
            parts.append(f"save={1 if save else 0}")
        if path is not None:
            parts.append(f"path={path}")
        with self._io_lock:
            self._check_open()
            t0 = time.perf_counter()
            self._send_line(" ".join(parts))
            line = self._read_line()
            if line.startswith("PINNED "):
                f = line.split()
                return SessionOpResult(
                    op="PIN_CUR",
                    tokens=int(f[1]),
                    total_bytes=int(f[2]),
                    engine_ms=float(f[3]),
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if line.startswith("SERR "):
                f = line.split(" ", 3)
                raise PolyStrataSessionError(f[1] if len(f) > 1 else "io", f[3] if len(f) > 3 else line)
            raise PolyStrataError(f"Unexpected response to PIN_CUR: {line}")

    def pin_load(self, slot_name: str, path: str | Path) -> SessionOpResult:
        """Send `PIN_LOAD <name> <path>` to load a checkpoint into a named host-RAM pin slot."""
        with self._io_lock:
            self._check_open()
            t0 = time.perf_counter()
            self._send_line(f"PIN_LOAD {slot_name} {path}")
            line = self._read_line()
            if line.startswith("PINNED "):
                f = line.split()
                return SessionOpResult(
                    op="PIN_LOAD",
                    tokens=int(f[1]),
                    total_bytes=int(f[2]),
                    engine_ms=float(f[3]),
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if line.startswith("SERR "):
                f = line.split(" ", 3)
                raise PolyStrataSessionError(f[1] if len(f) > 1 else "io", f[3] if len(f) > 3 else line)
            raise PolyStrataError(f"Unexpected response to PIN_LOAD: {line}")

    def unpin(self, slot_name: Optional[str] = None, *, unlink: bool = False) -> tuple[int, int]:
        """Send `UNPIN [<name> [unlink=1]]`. Returns `(remaining_pinned_tokens, remaining_pinned_bytes)`."""
        cmd = "UNPIN" if slot_name is None else f"UNPIN {slot_name}" + (" unlink=1" if unlink else "")
        with self._io_lock:
            self._check_open()
            self._send_line(cmd)
            line = self._read_line()
            if line.startswith("UNPINNED "):
                f = line.split()
                return int(f[1]), int(f[2])
            raise PolyStrataError(f"Unexpected response to UNPIN: {line}")

    def list_pins(self) -> list[dict[str, Any]]:
        """Send `PINS` and return list of active named pin slots."""
        with self._io_lock:
            self._check_open()
            self._send_line("PINS")
            items: list[dict[str, Any]] = []
            while True:
                line = self._read_line()
                if line.startswith("PIN_ITEM "):
                    f = line.split()
                    items.append(
                        {
                            "name": "" if f[1] == "-" else f[1],
                            "tokens": int(f[2]),
                            "bytes": int(f[3]),
                            "resident": f[4],
                        }
                    )
                elif line.startswith("PINS "):
                    return items
                else:
                    raise PolyStrataError(f"Unexpected response to PINS: {line}")

    def gen(
        self,
        token_ids: Sequence[int],
        *,
        max_new: int = 128,
        sampling: Optional[SamplingParams] = None,
        turn_at: Optional[int] = None,
        prefill_only: bool = False,
        on_token: Optional[Callable[[int], None]] = None,
        on_progress: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> RawGenResult:
        """Send `GEN <max_new> [k=v ...] <id,id,...>` and collect generated tokens + metrics."""
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        eff_max_new = 0 if prefill_only else int(max_new)
        parts = ["GEN", str(eff_max_new)]
        if sampling is not None:
            parts.extend(sampling.to_kv_tokens())
        if turn_at is not None and turn_at >= 0:
            parts.append(f"turn_at={int(turn_at)}")
        if prefill_only:
            parts.append("prefill=1")
        parts.append(",".join(str(int(t)) for t in token_ids))

        with self._io_lock:
            self._check_open()
            self._send_line(" ".join(parts))
            generated: list[int] = []
            resume_tokens = 0
            while True:
                line = self._read_line()
                if line.startswith("RESUME "):
                    resume_tokens = int(line.split()[1])
                elif line.startswith("PP "):
                    f = line.split()
                    if on_progress is not None and len(f) >= 5:
                        on_progress(int(f[1]), int(f[2]), float(f[3]), float(f[4]))
                elif line.startswith("T "):
                    tok = int(line.split()[1])
                    generated.append(tok)
                    if on_token is not None:
                        on_token(tok)
                elif line.startswith("DONE "):
                    f = line.split()
                    # DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish>
                    #      <drafts_acc> <drafts_off> <reused> <vram_exp> <tot_exp>
                    #      <ram_blobs> <file_blobs> <file_mb> <prompt_read> <offloaded>
                    prompt_tokens = int(f[2]) if len(f) > 2 else len(token_ids)
                    prompt_ms = float(f[3]) if len(f) > 3 else 0.0
                    decode_ms = float(f[4]) if len(f) > 4 else 0.0
                    finish = f[5] if len(f) > 5 else "stop"
                    drafts_acc = int(f[6]) if len(f) > 6 else 0
                    drafts_off = int(f[7]) if len(f) > 7 else 0
                    reused = int(f[8]) if len(f) > 8 else resume_tokens
                    vram_exp = int(f[9]) if len(f) > 9 else 0
                    tot_exp = int(f[10]) if len(f) > 10 else 0
                    prompt_read = int(f[14]) if len(f) > 14 else max(0, prompt_tokens - reused)
                    return RawGenResult(
                        generated_tokens=generated,
                        prompt_tokens=prompt_tokens,
                        reused_tokens=reused,
                        prompt_read_tokens=prompt_read,
                        prompt_ms=prompt_ms,
                        decode_ms=decode_ms,
                        finish_reason=finish,
                        drafts_accepted=drafts_acc,
                        drafts_offered=drafts_off,
                        vram_experts=vram_exp,
                        total_experts=tot_exp,
                    )
                elif line.startswith("ERR "):
                    self._engine_seq = []
                    raise PolyStrataError(f"strata-poly GEN error: {line[4:]}")
                elif line.startswith("FATAL "):
                    self._engine_seq = []
                    raise PolyStrataFatalError(line[6:])

    def stop(self) -> None:
        """Send out-of-band `STOP` to cancel an in-flight `GEN`."""
        if not self._closed and self._proc.stdin is not None:
            try:
                self._proc.stdin.write("STOP\n")
                self._proc.stdin.flush()
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Integrated Tiered Context Storage <-> PolyStrata Workflows
    # ------------------------------------------------------------------

    def pin_context(self, context_id: str, slot_name: str) -> SessionOpResult:
        """Load a stored context's KV checkpoint from `TieredContextStore` into a PolyStrata named pin slot."""
        meta = self.store.get_metadata(context_id)
        if meta is None or not meta.has_kv:
            raise PolyStrataError(f"Context {context_id!r} not found or has no KV checkpoint")
        stage_path = self._temp_session_path(f"pin_{slot_name}", estimated_bytes=meta.kv_size)
        try:
            exported = self.store.export_kv_to_file(context_id, stage_path, promote_if_headroom=True)
            if exported is None:
                raise PolyStrataError(f"Failed to materialize KV checkpoint for {context_id!r}")
            return self.pin_load(slot_name, stage_path)
        finally:
            try:
                stage_path.unlink()
            except FileNotFoundError:
                pass

    def generate_with_context(
        self,
        *,
        conversation_id: str,
        model_id: str,
        messages: list[dict[str, Any]],
        token_ids: Sequence[int],
        max_new: int = 128,
        sampling: Optional[SamplingParams] = None,
        turn_at: Optional[int] = None,
        save_checkpoint: bool = True,
        assistant_message_builder: Optional[Callable[[list[int]], dict[str, Any]]] = None,
        context_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        ttl_seconds: Optional[float] = None,
        on_token: Optional[Callable[[int], None]] = None,
        on_progress: Optional[Callable[[int, int, float, float], None]] = None,
    ) -> GenerateResult:
        """Run prefix lookup -> conditional RESTORE -> GEN -> SAVE -> TieredContextStore.put.

        Handles PolyStrata's exact KV accounting: `SAVE` persists `ss.kept.seq()`
        (which omits the terminating stop/EOS token that was shown and never fed).
        The exact `SAVED <saved_tokens>` count is used to align stored `token_ids`
        with the binary KV checkpoint so subsequent turns match cleanly.
        """
        prompt_ids = [int(t) for t in token_ids]
        warnings: list[str] = []

        # 1) Longest-prefix lookup in TieredContextStore
        match = self.store.find_longest_prefix(
            prompt_ids,
            model_id=model_id,
            require_kv=True,
            strict=False,
        )

        # 2) Check whether the engine already holds an equally deep or deeper prefix
        live_prefix = _common_prefix_len(self._engine_seq, prompt_ids)
        restored_from: Optional[str] = None
        restored_prefix_tokens = 0
        tier_hit: Optional[str] = None
        restore_ms = 0.0

        if live_prefix > 0 and (match is None or live_prefix >= match.matched_tokens):
            tier_hit = "engine"
            restored_prefix_tokens = live_prefix
        elif match is not None:
            meta_row = self.store.get_metadata(match.context_id)
            est_size = meta_row.kv_size if meta_row is not None else 0
            stage_restore = self._temp_session_path("restore", estimated_bytes=est_size)
            t_r0 = time.perf_counter()
            try:
                exported = self.store.export_kv_to_file(
                    match.context_id, stage_restore, promote_if_headroom=True
                )
                if exported is not None:
                    tier_name, _ = exported
                    try:
                        res_op = self.restore_session(stage_restore)
                        restored_from = match.context_id
                        restored_prefix_tokens = match.matched_tokens
                        tier_hit = tier_name
                        restore_ms = (time.perf_counter() - t_r0) * 1000.0
                        # Sync tracked engine sequence with restored tokens
                        rec = self.store.get(match.context_id, include_kv=False, promote=False)
                        if rec is not None:
                            self._engine_seq = list(rec.token_ids[: res_op.tokens])
                        else:
                            self._engine_seq = list(prompt_ids[: res_op.tokens])
                    except PolyStrataSessionError as exc:
                        # Fail-open fallback: if checkpoint binding mismatches model/engine,
                        # proceed with fresh prefill rather than aborting inference.
                        warnings.append(f"RESTORE fallback ({match.context_id}): {exc}")
                        self._engine_seq = []
            finally:
                try:
                    stage_restore.unlink()
                except FileNotFoundError:
                    pass

        # 3) Run generation on strata-poly --serve
        raw = self.gen(
            prompt_ids,
            max_new=max_new,
            sampling=sampling,
            turn_at=turn_at,
            on_token=on_token,
            on_progress=on_progress,
        )

        full_tokens = prompt_ids + raw.generated_tokens
        updated_messages = list(messages)
        if assistant_message_builder is not None:
            updated_messages.append(assistant_message_builder(raw.generated_tokens))
        else:
            updated_messages.append(
                {
                    "role": "assistant",
                    "token_ids": list(raw.generated_tokens),
                    "finish_reason": raw.finish_reason,
                }
            )

        # 4) SAVE updated checkpoint from strata-poly & persist into TieredContextStore
        saved_cid: Optional[str] = None
        saved_tokens = 0
        saved_kv_bytes = 0
        save_ms = 0.0

        if save_checkpoint and self.supports_sessions:
            stage_save = self._temp_session_path("save", estimated_bytes=0)
            t_s0 = time.perf_counter()
            try:
                save_op = self.save_session(stage_save)
                saved_tokens = save_op.tokens
                saved_kv_bytes = save_op.total_bytes
                # Align stored token_ids to the exact sequence saved in `ss.kept.seq()`
                kv_aligned_tokens = full_tokens[:saved_tokens] if saved_tokens <= len(full_tokens) else full_tokens
                self._engine_seq = list(kv_aligned_tokens)

                store_meta = dict(metadata) if metadata else {}
                store_meta.update(
                    {
                        "finish_reason": raw.finish_reason,
                        "prompt_tokens": raw.prompt_tokens,
                        "generated_tokens_count": len(raw.generated_tokens),
                        "full_token_count": len(full_tokens),
                        "engine_save_ms": save_op.engine_ms,
                    }
                )
                ckpts = [turn_at] if (turn_at is not None and 0 < turn_at < len(kv_aligned_tokens)) else None
                summary = self.store.put(
                    conversation_id=conversation_id,
                    model_id=model_id,
                    messages=updated_messages,
                    token_ids=kv_aligned_tokens,
                    kv_path=stage_save,
                    context_id=context_id,
                    metadata=store_meta,
                    checkpoint_positions=ckpts,
                    ttl_seconds=ttl_seconds,
                )
                saved_cid = summary.context_id
                save_ms = (time.perf_counter() - t_s0) * 1000.0
            except PolyStrataSessionError as exc:
                warnings.append(f"SAVE skipped: {exc}")
            finally:
                try:
                    stage_save.unlink()
                except FileNotFoundError:
                    pass
        else:
            # Keep logical conversation tracked even without SAVE
            self._engine_seq = list(full_tokens[:-1]) if raw.generated_tokens else list(prompt_ids)

        return GenerateResult(
            generated_tokens=raw.generated_tokens,
            prompt_tokens=raw.prompt_tokens,
            reused_tokens=raw.reused_tokens,
            prompt_read_tokens=raw.prompt_read_tokens,
            prompt_ms=raw.prompt_ms,
            decode_ms=raw.decode_ms,
            finish_reason=raw.finish_reason,
            restored_from_context_id=restored_from,
            restored_prefix_tokens=restored_prefix_tokens,
            tier_hit=tier_hit,
            restore_ms=restore_ms,
            saved_context_id=saved_cid,
            saved_tokens=saved_tokens,
            saved_kv_bytes=saved_kv_bytes,
            save_ms=save_ms,
            warnings=warnings,
        )

    def close(self, *, force: bool = False, timeout_s: float = 5.0) -> None:
        """Gracefully shut down `strata-poly --serve` via `QUIT` and clean temp staging dirs."""
        if self._closed:
            return
        self._closed = True
        try:
            if not force and self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
            elif self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        finally:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            for d in self._owned_staging_dirs:
                try:
                    if d.is_dir() and not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass
                except Exception:
                    shutil.rmtree(d, ignore_errors=True)

    def _check_open(self) -> None:
        if self._closed:
            raise PolyStrataError("PolyStrataContextClient is closed")
