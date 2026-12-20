#!/usr/bin/env python
"""Window-9 determinism soak: one (library, item) run, one JSONL record.

soak.sh calls this once per device step, under step.sh. Subcommands:

  list            the (lib, item) units, one "lib item" per line
  run             run one unit, harvest its digests, append one record
  probe LIB       the digest probes for libraries whose tests print none
                  (trnrand, trntensor); run as a subprocess by `run`
  record-failure  append a record for a step killed from outside (timeout)

An item is a pytest selection of the library's device-determinism / digest
tests (from the release tag's tests/, against the pip-installed wheel), the
library's own probe script, or the probes below. Digests come from what the
tests already write (TRNBLAS_LNC_DIGEST_DIR, TRNBLAS_FP64_PROBE_DIR,
TRNSPARSE_SEG_DUMP, TRNSPARSE_KMV_DUMP, trnsolver's probe res.json), from the
trnfft test's printed digest line, and from the probes. Outcomes come from
pytest's JUnit XML. soak_summary.py compares records across runs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

VERSIONS = {
    "trnblas": "0.15.0",
    "trnfft": "0.30.0",
    "trnrand": "0.15.0",
    "trnsolver": "0.24.0",
    "trnsparse": "0.18.0",
    "trntensor": "0.27.0",
}
# W9_SOAK_PINS="trnblas=0.18.0,trnfft=0.32.0,..." overrides the pins (soak.sh setup
# installs the same versions).
VERSIONS.update(
    kv.split("=", 1)
    for kv in os.environ.get("W9_SOAK_PINS", "").split(",")
    if "=" in kv
)

CONF = ["--backend", "nki", "--conformance-device", "neuron"]
PYTEST_COMMON = ["-p", "no:cacheprovider", "-q", "-rA", "-s"]

# lib -> [(item, kind, spec)]: kind "pytest" (args after the common ones, env
# names whose value is the item's dump dir), "script" (argv, {OUT} -> dump dir)
# or "probe".
ITEMS: dict[str, list[tuple[str, str, dict]]] = {
    "trnblas": [
        (
            "fp64-lnc-digests",
            "pytest",
            dict(
                args=["tests/test_fp64_neuron.py::test_lnc_digests"],
                dump_env=["TRNBLAS_FP64_PROBE_DIR"],
            ),
        ),
        (
            "ozaki-lnc-digest",
            "pytest",
            dict(
                args=[
                    "tests/test_ozaki_neuron.py::test_lnc_digest",
                    "tests/test_ozaki2_neuron.py::test_lnc_digest",
                ],
                dump_env=["TRNBLAS_LNC_DIGEST_DIR"],
            ),
        ),
        (
            "neuron-lnc",
            "pytest",
            dict(
                args=[
                    "tests",
                    "-m",
                    "neuron",
                    "-k",
                    "(determinism or digest or lnc) and not test_lnc_digest",
                    "--deselect",
                    "tests/test_neuron_span_device.py",
                ],
                dump_env=["TRNBLAS_LNC_DIGEST_DIR"],
            ),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(args=["tests/test_conformance.py", "-k", "determinism", *CONF]),
        ),
    ],
    "trnfft": [
        (
            "dw-lnc-digest",
            "pytest",
            dict(args=["tests/test_dw_neuron.py::test_lnc_digest"]),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(args=["tests/test_conformance.py", "-k", "determinism", *CONF]),
        ),
    ],
    "trnrand": [
        ("probe", "probe", {}),
        (
            "neuron-seed-determinism",
            "pytest",
            dict(args=["tests", "-m", "neuron", "-k", "deterministic or determinism"]),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(args=["tests/test_conformance.py", "-k", "determinism", *CONF]),
        ),
    ],
    "trnsolver": [
        # tests/test_block_neuron.py::test_cg_block_lnc1_vs_lnc2_bitwise needs the
        # whole chip (LNC=1 and LNC=2 processes); its probe on this core instead:
        (
            "cg-reduction-probe",
            "script",
            dict(
                argv=[
                    "scripts/probe_cg_reduction.py",
                    "--n",
                    "1e5",
                    "--R",
                    "33",
                    "--out",
                    "{OUT}",
                    "--no-ref",
                    "--micro-reps",
                    "2",
                    "--modes",
                    "pairwise,host64,device",
                ]
            ),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(
                args=[
                    "tests/test_conformance.py",
                    "-k",
                    "determinism or repeatable",
                    *CONF,
                ]
            ),
        ),
    ],
    "trnsparse": [
        (
            "segment-kmv-determinism",
            "pytest",
            dict(
                args=[
                    "tests/test_segment_neuron.py::test_determinism_and_lnc_dump",
                    "tests/test_kernel_matmul_neuron.py::test_bitwise_deterministic",
                ],
                dump_env=["TRNSPARSE_SEG_DUMP", "TRNSPARSE_KMV_DUMP"],
            ),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(args=["tests/test_conformance.py", "-k", "determinism", *CONF]),
        ),
    ],
    "trntensor": [
        ("probe", "probe", {}),
        (
            "edge-reruns",
            "pytest",
            dict(
                args=["tests/test_edge_neuron.py", "-k", "reruns_are_bitwise_identical"]
            ),
        ),
        (
            "conformance-determinism",
            "pytest",
            dict(
                args=[
                    "tests/test_conformance.py",
                    "-k",
                    "determinism or repeatable",
                    *CONF,
                ]
            ),
        ),
    ],
}

FFT_LINE = re.compile(r"test_lnc_digest LNC=(\S+) ((?:[0-9a-f]{8,64} ?)+)")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(path: str, rec: dict) -> None:
    """One line, under an exclusive flock: lanes on other cores share the file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    line = json.dumps(rec, sort_keys=True) + "\n"
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _sha_tensor(t) -> str:
    """sha256 of the tensor's bytes (any dtype, 0-d included)."""
    import torch

    b = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


_LNC_TOKEN = re.compile(r"lnc(?:\d|default)")


def _norm(rel: str) -> str:
    """Dump-file names carry the LNC (lnc2.json, ozaki_lnc2.sha256); drop it so
    the same digest has the same key at either LNC."""
    return _LNC_TOKEN.sub("lncX", rel)


def _walk_json(obj, prefix: str, out: dict) -> None:
    """Every string under a key starting with "sha" or inside a "digests" dict."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}{k}"
            if isinstance(v, str) and (
                k.startswith("sha") or prefix.endswith("digests.")
            ):
                out[key] = v
            else:
                _walk_json(v, key + ".", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_json(v, f"{prefix}{i}.", out)


def _walk_tensors(obj, prefix: str, out: dict) -> None:
    import torch

    if isinstance(obj, torch.Tensor):
        out[prefix.rstrip(".:")] = _sha_tensor(obj)
    elif isinstance(obj, dict):
        for k in sorted(obj):
            _walk_tensors(obj[k], f"{prefix}{k}.", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk_tensors(v, f"{prefix}{i}.", out)


def harvest(dump: str, stdout: str) -> dict:
    """Digests from the dump dir (*.sha256, *.json, *.pt) and the printed lines."""
    out: dict[str, str] = {}
    for p in sorted(glob.glob(os.path.join(dump, "**", "*"), recursive=True)):
        rel = _norm(os.path.relpath(p, dump))
        if p.endswith(".sha256"):
            out[rel] = open(p).read().strip()
        elif p.endswith(".json"):
            try:
                _walk_json(json.load(open(p)), rel + ":", out)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
        elif p.endswith(".pt"):
            import torch

            try:
                _walk_tensors(torch.load(p, weights_only=True), rel + ":", out)
            except Exception as exc:  # noqa: BLE001
                out[rel + ":load_error"] = repr(exc)[:200]
    for m in FFT_LINE.finditer(stdout):
        for i, d in enumerate(m.group(2).split()):
            out[f"dw_lnc_digest.{i}"] = d
    return out


def junit_outcomes(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    res = {}
    for tc in ET.parse(path).getroot().iter("testcase"):
        name = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        state = "passed"
        for child in tc:
            if child.tag in ("failure", "error"):
                state = "failed" if child.tag == "failure" else "error"
            elif child.tag == "skipped":
                state = "skipped"
        res[name] = state
    return res


def _run(argv, cwd, env, budget_s, log):
    t0 = time.time()
    try:
        p = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=budget_s,
        )
        rc, text = p.returncode, p.stdout
    except subprocess.TimeoutExpired as exc:
        rc = "timeout"
        text = (
            exc.stdout
            if isinstance(exc.stdout, str)
            else (exc.stdout or b"").decode("utf-8", "replace")
        )
    sys.stdout.write(text)
    sys.stdout.flush()
    with open(log, "w") as f:
        f.write(text)
    return rc, text, time.time() - t0


def cmd_list(a) -> None:
    libs = a.libs.split(",") if a.libs else list(ITEMS)
    for lib in libs:
        if lib not in ITEMS:
            sys.exit(f"unknown library {lib}")
        for item, _, _ in ITEMS[lib]:
            print(lib, item)


def _base_record(a) -> dict:
    from importlib import metadata

    try:
        ver = metadata.version(a.lib)
    except metadata.PackageNotFoundError:
        ver = None
    return dict(
        ts=_now(),
        run=a.run_id,
        cycle=a.cycle,
        lane=a.lane,
        core=a.core,
        lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG", str(a.lnc)),
        visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
        lib=a.lib,
        item=a.item,
        version=ver,
        pinned=VERSIONS[a.lib],
    )


def cmd_run(a) -> None:
    spec = {i: (k, s) for i, k, s in ITEMS[a.lib]}
    if a.item not in spec:
        sys.exit(f"{a.lib} has no item {a.item}")
    kind, s = spec[a.item]
    rec = _base_record(a)
    if rec["version"] != VERSIONS[a.lib]:
        rec.update(status="wrong-version", rc=None)
        _append(a.jsonl, rec)
        sys.exit(
            f"{a.lib} {rec['version']} installed, soak pins {VERSIONS[a.lib]} (rerun soak.sh setup)"
        )
    src = os.path.join(a.src, a.lib)
    work = a.work
    dump = os.path.join(work, "dump")
    os.makedirs(dump, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    py = [sys.executable, "-P"]
    if kind == "pytest":
        for name in s.get("dump_env", []):
            env[name] = dump
        junit = os.path.join(work, "junit.xml")
        argv = [
            *py,
            "-m",
            "pytest",
            *PYTEST_COMMON,
            f"--junitxml={junit}",
            f"--basetemp={os.path.join(work, 'pytest-tmp')}",
            *s["args"],
        ]
    elif kind == "script":
        junit = None
        argv = [*py, *[x.replace("{OUT}", dump) for x in s["argv"]]]
    else:
        junit = None
        argv = [*py, os.path.abspath(__file__), "probe", a.lib, "--out", dump]
    rec["argv"] = argv[2:]
    rc, text, el = _run(argv, src, env, a.budget_s, os.path.join(work, "output.log"))
    rec.update(rc=rc, elapsed_s=round(el, 1), digests=harvest(dump, text))
    if junit:
        oc = junit_outcomes(junit)
        rec["outcomes"] = oc
        rec["counts"] = {
            k: sum(1 for v in oc.values() if v == k)
            for k in ("passed", "failed", "error", "skipped")
        }
    if rc == "timeout":
        rec["status"] = "timeout"
    elif kind == "pytest":
        # pytest: 0 all passed, 1 some failed, 5 nothing collected / all deselected
        rec["status"] = {0: "ok", 1: "test-failures", 5: "no-tests"}.get(rc, f"rc{rc}")
    else:
        rec["status"] = "ok" if rc == 0 else f"rc{rc}"
    rec["tail"] = text[-1500:] if rec["status"] not in ("ok", "no-tests") else ""
    _append(a.jsonl, rec)
    print(
        f"soak: {a.lib}/{a.item} {rec['status']} in {el:.0f}s, {len(rec['digests'])} digests",
        flush=True,
    )
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)


def cmd_record_failure(a) -> None:
    rec = _base_record(a)
    rec.update(
        status=a.status,
        rc=a.rc,
        digests={},
        note="step ended from outside (step.sh rc)",
    )
    _append(a.jsonl, rec)


# ── probes (run on the device in their own process) ─────────────────────────


def _probe_trnrand(cpu: bool) -> dict:
    import trnrand

    trnrand.set_backend("pytorch" if cpu else "nki")

    def gen(seed):
        g = trnrand.Generator()
        g.manual_seed(seed)
        return g

    return {
        "uniform_2^20_s42": lambda: trnrand.uniform(1 << 20, generator=gen(42)),
        "normal_2^20_s42": lambda: trnrand.normal(1 << 20, generator=gen(42)),
        "exponential_2^18_s7": lambda: trnrand.exponential(1 << 18, generator=gen(7)),
        "truncated_normal_4096_s42": lambda: trnrand.truncated_normal(
            4096, generator=gen(42)
        ),
        "gamma_4096_k3_s5": lambda: trnrand.gamma(4096, shape=3.0, generator=gen(5)),
        "sobol_4096x8_s3": lambda: trnrand.sobol(4096, 8, seed=3),
        "halton_4096x5": lambda: trnrand.halton(4096, 5),
    }


def _probe_trntensor(cpu: bool) -> dict:
    import torch
    import trntensor

    trntensor.set_backend("pytorch" if cpu else "nki")
    g = torch.Generator().manual_seed(11)
    A, B = torch.randn(512, 1024, generator=g), torch.randn(1024, 384, generator=g)
    C, D = torch.randn(8, 128, 256, generator=g), torch.randn(8, 256, 192, generator=g)
    E = torch.randn(64, 32, 48, generator=g)
    Ad, Bd, Cd, Dd, Ed = (t.to("cpu" if cpu else "neuron") for t in (A, B, C, D, E))
    return {
        "einsum_ij,jk->ik": lambda: trntensor.einsum("ij,jk->ik", Ad, Bd),
        "einsum_bij,bjk->bik": lambda: trntensor.einsum("bij,bjk->bik", Cd, Dd),
        "einsum_ijk,ljk->il": lambda: trntensor.einsum("ijk,ljk->il", Ed, Ed),
        "einsum_ij,jk->ik_dd": lambda: trntensor.einsum(
            "ij,jk->ik", Ad, Bd, precision="dd"
        ),
    }


def cmd_probe(a) -> None:
    import torch

    try:
        import torch_neuronx  # noqa: F401
    except ImportError:
        pass
    fns = {"trnrand": _probe_trnrand, "trntensor": _probe_trntensor}[a.lib](a.cpu)
    out = {"digests": {}, "errors": {}, "repeat_equal": {}, "device": {}}
    for name, fn in fns.items():
        try:
            x = fn()
            y = fn()
            xc, yc = x.detach().cpu(), y.detach().cpu()
            out["digests"][name] = _sha_tensor(xc)
            out["repeat_equal"][name] = bool(torch.equal(xc, yc))
            out["device"][name] = str(x.device)
        except Exception as exc:  # noqa: BLE001
            out["errors"][name] = repr(exc)[:300]
        print(name, out["digests"].get(name) or out["errors"].get(name), flush=True)
    with open(os.path.join(a.out, "probe.json"), "w") as f:
        json.dump(out, f, indent=1)
    if any(v is False for v in out["repeat_equal"].values()):
        sys.exit(3)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--libs", default="")
    for name in ("run", "record-failure"):
        p = sub.add_parser(name)
        p.add_argument("--lib", required=True, choices=list(ITEMS))
        p.add_argument("--item", required=True)
        p.add_argument("--run-id", required=True)
        p.add_argument("--cycle", type=int, default=0)
        p.add_argument("--lane", required=True)
        p.add_argument("--core", type=int, required=True)
        p.add_argument("--lnc", type=int, default=2)
        p.add_argument("--jsonl", required=True)
        if name == "run":
            p.add_argument("--src", required=True, help="dir of the release test trees")
            p.add_argument("--work", required=True)
            p.add_argument("--budget-s", type=float, default=1080.0)
            p.add_argument("--keep", action="store_true", help="keep the work dir")
        else:
            p.add_argument("--status", required=True)
            p.add_argument("--rc", type=int, required=True)
    p = sub.add_parser("probe")
    p.add_argument("lib", choices=["trnrand", "trntensor"])
    p.add_argument("--out", required=True)
    p.add_argument(
        "--cpu", action="store_true", help="pytorch backends on the host (a dry run)"
    )
    a = ap.parse_args()
    {
        "list": cmd_list,
        "run": cmd_run,
        "probe": cmd_probe,
        "record-failure": cmd_record_failure,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
