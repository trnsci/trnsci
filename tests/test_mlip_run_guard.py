"""CPU tests for the device-run guard (``examples/mlip/run_guard.py``).

In Trn2 window 9 three runs hung after a device out-of-memory error instead
of raising or exiting (trnsci/trnsci#198, item 3). The guard turns an OOM
exception, an ``OOM recovery failed`` line in the process's own log, and a
stall into a JSON record and a non-zero exit. The hangs are simulated here
with a sleeping child process; nothing needs a device, MACE or torch (the
last test runs the step script, with them).
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

MLIP_DIR = Path(__file__).resolve().parent.parent / "examples" / "mlip"
sys.path.insert(0, str(MLIP_DIR))

import run_guard  # noqa: E402


def _child(tmp_path, body: str, stall: float = 2.0, tee: bool = True):
    """Run ``body`` in a fresh interpreter with a started guard ``g`` (stall
    deadline ``stall`` s, 1 s after ``OOM recovery failed``, 3 s after a
    retry line); the record goes to ``out.json``. Returns (exit code,
    record, stderr, seconds)."""
    out = tmp_path / "out.json"
    code = textwrap.dedent(
        f"""
        import os, sys, time
        sys.path.insert(0, {str(MLIP_DIR)!r})
        try:
            import torch  # noqa: F401  (as in a step: imported before the guard)
        except ImportError:
            pass
        import run_guard
        rec = {{"structure": "test", "atoms": 3}}
        g = run_guard.Guard(rec, {str(out)!r}, stall_s={stall}, oom_grace_s=1.0,
                            retry_grace_s=3.0, backstop_s=30.0, poll_s=0.05,
                            tee={tee}).start()
        """
    )
    code += textwrap.dedent(body)
    t0 = time.monotonic()
    p = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    dt = time.monotonic() - t0
    rec = json.loads(out.read_text()) if out.exists() else None
    return p.returncode, rec, p.stderr, dt


def test_oom_log_line_then_hang_exits_3(tmp_path):
    """The window-9 hang: the runtime logs the OOM, then nothing happens."""
    body = """
        g.phase("first step")
        os.write(2, b"2026-Nov-29 nrt_tensor_allocate: OOM recovery failed\\n")
        time.sleep(30)
    """
    rc, rec, err, dt = _child(tmp_path, body, stall=0)
    assert rc == run_guard.EXIT_OOM, err
    assert dt < 20
    assert rec["structure"] == "test" and rec["error"]["kind"] == "oom"
    assert rec["error"]["phase"] == "first step"
    assert "OOM recovery failed" in rec["guard"]["oom_terminal_lines"][0]
    assert "OOM recovery failed" in err  # the tee still passes the log through


def test_retry_lines_then_progress_do_not_exit(tmp_path):
    """Window 9's 1728 x 8 run logged 16 allocation retries and completed."""
    body = """
        for i in range(4):
            os.write(2, b"Failed to allocate DEVICE memory: 1610612736 bytes\\n")
            time.sleep(0.5)
            g.progress()
        time.sleep(1.0)
        n = g.summary()["oom_retry_lines"]
        g.close()
        print("RETRIES", n, flush=True)
    """
    rc, rec, err, dt = _child(tmp_path, body, stall=0)
    assert rc == 0, err
    assert rec is None  # no failure record


def test_stall_exits_4(tmp_path):
    body = """
        g.phase("timing")
        time.sleep(30)
    """
    rc, rec, err, dt = _child(tmp_path, body)
    assert rc == run_guard.EXIT_STALL, err
    assert rec["error"]["kind"] == "stall" and rec["error"]["phase"] == "timing"
    assert dt < 20


def test_oom_exception_is_recorded(tmp_path):
    """A raised device OOM: record its bytes, exit 3 without the teardown."""
    body = """
        g.phase("first step")
        try:
            raise RuntimeError(
                "Failed to allocate 4,697,620,480 bytes of DEVICE memory; "
                "23712327168 bytes already allocated"
            )
        except RuntimeError as e:
            g.fail_exception(e)
        time.sleep(30)
    """
    rc, rec, err, dt = _child(tmp_path, body)
    assert rc == run_guard.EXIT_OOM, err
    assert rec["error"]["kind"] == "oom"
    assert rec["error"]["bytes_in_message"][:2] == [4_697_620_480, 23_712_327_168]


def test_other_exception_exits_1(tmp_path):
    body = """
        try:
            raise ValueError("a bug")
        except ValueError as e:
            g.fail_exception(e)
    """
    rc, rec, err, dt = _child(tmp_path, body)
    assert rc == run_guard.EXIT_ERROR
    assert rec["error"]["kind"] == "exception" and "a bug" in rec["error"]["message"]


def test_is_device_oom():
    assert run_guard.is_device_oom(RuntimeError("NRT: RESOURCE_EXHAUSTED"))
    try:
        try:
            raise RuntimeError("Failed to allocate DEVICE memory")
        except RuntimeError as e:
            raise ValueError("wrapped") from e
    except ValueError as e:
        assert run_guard.is_device_oom(e)
    assert not run_guard.is_device_oom(ValueError("shape mismatch"))
    assert run_guard.byte_counts(
        "request 2,684,354,560 B with 21398599936 B, 12 ok"
    ) == [
        2_684_354_560,
        21_398_599_936,
    ]


def test_torch_oom_type():
    torch = pytest.importorskip("torch")
    assert run_guard.is_device_oom(torch.OutOfMemoryError("x"))


def test_step_script_records_an_oom(tmp_path, monkeypatch):
    """``mace_trnsci_step.main`` under the guard: an OOM in the first step
    writes the record (config, layout, error) and exits 3."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("mace")
    pytest.importorskip("trnsparse")
    pytest.importorskip("trntensor")
    import mace_trnsci_step as mts

    def boom(*a, **k):
        raise torch.OutOfMemoryError("Failed to allocate 1342177280 bytes")

    codes = []

    def fake_exit(code):
        codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(mts, "timed", boom)
    monkeypatch.setattr(run_guard, "_hard_exit", fake_exit)
    out = tmp_path / "step.json"
    argv = ["mace_trnsci_step.py", "--structure", "molecule_box_16", "--backend"]
    argv += ["pytorch", "--guard", "on", "--guard-tee", "off", "--json", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        mts.main()
    assert codes == [run_guard.EXIT_OOM]
    rec = json.loads(out.read_text())
    assert rec["error"]["kind"] == "oom" and rec["error"]["phase"] == "first step"
    assert rec["structure"] == "molecule_box_16" and rec["bucket"]
    assert rec["memory_estimate"]["E"] == rec["bucket"][1]
