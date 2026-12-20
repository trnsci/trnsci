"""Device-run guard: an out-of-memory error, or a stall, ends the run with a record.

In Trn2 window 9 three runs went silent after a device out-of-memory error:
they neither raised nor exited, two sat until the 19-minute ``timeout`` and
one was killed by PID (trnsci/trnsci#198, item 3). ``Guard`` turns each of
these into a JSON record and a non-zero exit:

- **an exception** that is a device OOM (``is_device_oom``: a
  ``torch.OutOfMemoryError``, or a message such as ``out of memory``,
  ``Failed to allocate``, ``RESOURCE_EXHAUSTED``) is recorded with the
  byte counts in its message, and the process exits with ``EXIT_OOM`` (3)
  through ``os._exit``, which skips the interpreter and runtime teardown;
- **the runtime's own log**: with ``tee`` the guard copies fds 1 and 2
  through a pipe and scans each line. ``OOM recovery failed`` arms a short
  deadline, ``oom_grace_s``; a ``Failed to allocate DEVICE memory`` retry
  line (window 9 saw 16 in a run that recovered), or any line mentioning
  ``out of memory``, arms a longer one, ``retry_grace_s``. If the run makes
  no progress by then, it is recorded as an OOM and exits 3;
- **a stall**: no progress for ``stall_s`` exits with ``EXIT_STALL`` (4).

Progress is whatever the run reports through ``Guard.progress()``:
``mace_trnsci_step.py`` reports every step, and ``edge_chunk.py`` every
chunk, forward and backward, so a long compile is the longest silence of a
healthy run. A Python watchdog thread enforces the deadlines; in case the
interpreter itself is stuck, ``faulthandler`` dumps every thread's stack and
exits (code 1) ``backstop_s`` after the stall deadline.

The record is ``record`` (the caller's dict, filled as the run goes) plus
``error`` (kind, message, phase, the OOM log lines and byte counts) and
``guard`` (the log-scan counts), written to ``json_path``.
"""

from __future__ import annotations

import faulthandler
import json
import os
import re
import sys
import threading
import time
import traceback

EXIT_ERROR = 1
EXIT_OOM = 3
EXIT_STALL = 4

# An exception whose message says the device ran out of memory.
OOM_MESSAGE = re.compile(
    r"out of memory|OutOfMemory|Failed to allocate|OOM recovery failed|"
    r"RESOURCE_EXHAUSTED|NRT_RESOURCE|insufficient (?:device )?memory",
    re.IGNORECASE,
)
# Log lines. The runtime gave up on an allocation (window 9: the 4096-atom
# comparison step, which then hung): a short deadline.
LOG_TERMINAL = re.compile(r"OOM recovery failed", re.IGNORECASE)
# The runtime failed an allocation and may retry (window 9: 16 of these in a
# 1728 x 8 run that completed), or a log line that merely mentions memory
# trouble (a compiler can log those too): a long deadline.
LOG_RETRY = re.compile(
    r"Failed to allocate|out of memory|RESOURCE_EXHAUSTED", re.IGNORECASE
)


def is_device_oom(exc: BaseException | None) -> bool:
    """A device out-of-memory error, anywhere in ``exc``'s cause chain."""
    try:
        import torch
    except ImportError:  # the guard itself needs no torch
        torch = None
    oom = getattr(torch, "OutOfMemoryError", None)
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if oom is not None and isinstance(exc, oom):
            return True
        if OOM_MESSAGE.search(f"{type(exc).__name__}: {exc}"):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def byte_counts(text: str) -> list[int]:
    """The integers of at least 1 MB in ``text`` (``1,342,177,280`` too): an
    OOM message's requested and already-allocated bytes, in order."""
    out = []
    for m in re.finditer(r"\d[\d,]{6,}", text):
        v = int(m.group(0).replace(",", ""))
        if v >= 1_000_000:
            out.append(v)
    return out


def _hard_exit(code: int) -> None:
    os._exit(code)


class Guard:
    """See the module docstring. ``stall_s``, ``oom_grace_s``,
    ``retry_grace_s``: seconds, 0 for off. ``memory``: an optional callable
    returning the device memory statistics, tried once at a failure (with a
    timeout, since the runtime may be what is stuck)."""

    def __init__(
        self,
        record: dict,
        json_path: str | None,
        *,
        stall_s: float = 900.0,
        oom_grace_s: float = 60.0,
        retry_grace_s: float = 600.0,
        backstop_s: float = 120.0,
        tee: bool = True,
        memory=None,
        poll_s: float = 0.5,
    ) -> None:
        self.record, self.json_path = record, json_path
        self.stall_s, self.oom_grace_s = float(stall_s), float(oom_grace_s)
        self.retry_grace_s, self.backstop_s = float(retry_grace_s), float(backstop_s)
        self.tee, self.memory, self.poll_s = bool(tee), memory, float(poll_s)
        self.phase_name = "start"
        self._t0 = self._last = time.monotonic()
        self._terminal_t = self._retry_t = None
        self.terminal_lines: list[str] = []
        self.retry_lines: list[str] = []
        self.retry_count = 0
        self._lock = threading.Lock()
        self._failing = None  # monotonic time fail() started
        self._stop = threading.Event()
        self._pumps: list[threading.Thread] = []
        self._fds: list[tuple[int, int, int]] = []  # (fd, saved, pipe read end)
        self._err_fd = None
        self._armed = -1e9  # when the faulthandler backstop was last armed

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> Guard:
        self._err_fd = os.dup(2)
        if self.tee:
            for fd in (1, 2):
                self._tee(fd)
        threading.Thread(target=self._watch, name="run-guard", daemon=True).start()
        self._arm_backstop()
        return self

    def close(self) -> None:
        """Stop watching and restore fds 1 and 2 (the normal end of a run)."""
        self._stop.set()
        faulthandler.cancel_dump_traceback_later()
        self._untee()
        if self._err_fd is not None:
            os.close(self._err_fd)
            self._err_fd = None

    def __enter__(self) -> Guard:
        return self.start()

    def __exit__(self, et, ev, tb) -> None:
        if ev is not None and not isinstance(ev, (KeyboardInterrupt, SystemExit)):
            self.fail_exception(ev)
        self.close()

    # ── progress ─────────────────────────────────────────────────────────
    def phase(self, name: str) -> None:
        self.phase_name = name
        self.progress()

    def progress(self) -> None:
        with self._lock:
            self._last = time.monotonic()
            self._terminal_t = self._retry_t = None  # the run moved on: recovered
        self._arm_backstop()

    def summary(self) -> dict:
        return {
            "oom_retry_lines": self.retry_count,
            "oom_retry_first": self.retry_lines[:4],
            "oom_terminal_lines": self.terminal_lines[:4],
        }

    # ── failure ──────────────────────────────────────────────────────────
    def fail_exception(self, exc: BaseException) -> None:
        """Record ``exc`` and exit: ``EXIT_OOM`` for a device OOM, else ``EXIT_ERROR``."""
        self.progress()  # handling it is progress: the stall deadline must not win
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self._say(tb)
        oom = is_device_oom(exc)
        self.fail(
            "oom" if oom else "exception",
            f"{type(exc).__name__}: {exc}",
            EXIT_OOM if oom else EXIT_ERROR,
        )

    def fail(self, kind: str, message: str, code: int) -> None:
        with self._lock:
            if self._failing is not None:
                return
            self._failing = time.monotonic()
        msg = str(message)[:4000]
        lines = self.terminal_lines + self.retry_lines
        err = {
            "kind": kind,
            "message": msg,
            "phase": self.phase_name,
            "elapsed_s": round(time.monotonic() - self._t0, 3),
            "since_progress_s": round(time.monotonic() - self._last, 3),
            "bytes_in_message": byte_counts(msg + "\n" + "\n".join(lines[:8])),
            "exit_code": code,
        }
        self._write(err)
        self._say(
            f"[run_guard] {kind} in phase {self.phase_name!r}: {msg[:400]}; exit {code}"
        )
        try:
            faulthandler.dump_traceback(
                file=self._err_fd if self._err_fd is not None else 2, all_threads=True
            )
        except Exception:  # noqa: BLE001 - best effort
            pass
        if self.memory is not None:  # the runtime may be stuck: give it 10 s
            box = {}

            def ask():
                try:
                    box["m"] = self.memory()
                except Exception as e:  # noqa: BLE001 - optional statistic
                    box["m"] = {"error": repr(e)[:200]}

            t = threading.Thread(target=ask, daemon=True)
            t.start()
            t.join(10.0)
            if "m" in box:
                err["device_memory"] = box["m"]
                self._write(err)
        self._flush()
        _hard_exit(code)

    # ── internals ────────────────────────────────────────────────────────
    def _write(self, err: dict) -> None:
        if not self.json_path:
            return
        out = dict(self.record)
        out["error"] = err
        out["guard"] = self.summary()
        tmp = f"{self.json_path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w") as fh:
                json.dump(out, fh, indent=1, default=str)
            os.replace(tmp, self.json_path)
        except Exception as e:  # noqa: BLE001 - never mask the failure itself
            self._say(f"[run_guard] could not write {self.json_path}: {e!r}")

    def _say(self, text: str) -> None:
        fd = self._err_fd if self._err_fd is not None else 2
        try:
            os.write(fd, (text.rstrip("\n") + "\n").encode(errors="replace"))
        except OSError:
            pass

    def _flush(self) -> None:
        for f in (sys.stdout, sys.stderr):
            try:
                f.flush()
            except Exception:  # noqa: BLE001
                pass
        time.sleep(0.3)  # let the tee threads drain the pipes

    def _arm_backstop(self) -> None:
        # re-armed at most once a second: progress() runs once per edge chunk
        now = time.monotonic()
        if now - self._armed < 1.0:
            return
        if self.stall_s > 0 and self._err_fd is not None and not self._stop.is_set():
            self._armed = now
            faulthandler.dump_traceback_later(
                self.stall_s + self.backstop_s, exit=True, file=self._err_fd
            )

    def _deadline(self):
        """(seconds left, kind, message) of the nearest deadline, or None."""
        now = time.monotonic()
        with self._lock:
            last, term, retry = self._last, self._terminal_t, self._retry_t
        cands = []
        if term is not None and self.oom_grace_s > 0:
            cands.append(
                (
                    term + self.oom_grace_s - now,
                    "oom",
                    f"no progress {self.oom_grace_s:g} s after the runtime logged: "
                    + (self.terminal_lines[-1] if self.terminal_lines else ""),
                )
            )
        if retry is not None and self.retry_grace_s > 0:
            cands.append(
                (
                    retry + self.retry_grace_s - now,
                    "oom",
                    f"no progress {self.retry_grace_s:g} s after {self.retry_count} "
                    "device allocation retries; last: "
                    + (self.retry_lines[-1] if self.retry_lines else ""),
                )
            )
        if self.stall_s > 0:
            cands.append(
                (
                    last + self.stall_s - now,
                    "stall",
                    f"no progress for {self.stall_s:g} s",
                )
            )
        return min(cands, key=lambda c: c[0]) if cands else None

    def _watch(self) -> None:
        while not self._stop.wait(self.poll_s):
            if self._failing is not None:
                if time.monotonic() - self._failing > 30.0:  # fail() itself stuck
                    _hard_exit(EXIT_STALL)
                continue
            d = self._deadline()
            if d is not None and d[0] <= 0:
                code = EXIT_OOM if d[1] == "oom" else EXIT_STALL
                self.fail(d[1], d[2], code)
                return

    def _scan(self, line: str) -> None:
        line = line.strip()
        if not line or line.startswith("[run_guard]"):
            return
        now = time.monotonic()
        if LOG_TERMINAL.search(line):
            with self._lock:
                self.terminal_lines.append(line[:500])
                if self._terminal_t is None:
                    self._terminal_t = now
        elif LOG_RETRY.search(line):
            with self._lock:
                self.retry_count += 1
                if len(self.retry_lines) < 16:
                    self.retry_lines.append(line[:500])
                if self._retry_t is None:
                    self._retry_t = now

    def _tee(self, fd: int) -> None:
        try:
            saved = os.dup(fd)
        except OSError:
            return
        r, w = os.pipe()
        os.dup2(w, fd)
        os.close(w)
        self._fds.append((fd, saved, r))
        t = threading.Thread(target=self._pump, args=(r, saved), daemon=True)
        t.start()
        self._pumps.append(t)

    def _pump(self, r: int, out: int) -> None:
        buf = b""
        while True:
            try:
                data = os.read(r, 65536)
            except OSError:
                return
            if not data:
                break
            try:
                os.write(out, data)
            except OSError:
                pass
            buf += data
            *lines, buf = buf.split(b"\n")
            for ln in lines:
                self._scan(ln.decode(errors="replace"))
            if len(buf) > 65536:
                self._scan(buf.decode(errors="replace"))
                buf = b""
        if buf:
            self._scan(buf.decode(errors="replace"))

    def _untee(self) -> None:
        self._flush()
        for fd, saved, _r in self._fds:
            os.dup2(saved, fd)  # closes the pipe's write end at fd: EOF for the pump
        for t in self._pumps:
            t.join(2.0)
        self._pumps.clear()
        for _fd, saved, r in self._fds:
            for x in (saved, r):
                try:
                    os.close(x)
                except OSError:
                    pass
        self._fds.clear()
