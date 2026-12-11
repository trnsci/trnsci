#!/usr/bin/env python
"""Window-9 GP re-run helpers (trnsci/trnsci#173, trnblas#142 / #145, trnsolver#153).

Run by gp_rerun.sh, one device step per call, under step.sh. Subcommands:

  reductions  block-CG reduction cost per iteration (_cdot + _cdot_and_norm, as
              cg_block calls them) for pairwise, ff per column (the old loop,
              TRNSOLVER_FF_COLS=loop) and ff dot_cols (the patched _ff_cols), and
              whether the two ff paths give the same bits on the device.
  prep        build and cache the rank-1024 factor L for one n, time one operator
              and preconditioner apply, and plan the iteration count that keeps a
              conv step under the step budget (the "chunked" case: fewer than 20).
  summary     host only: the table of the conv RESULT lines (ms per iteration,
              iterations, true residual, sha of X), the ff / pairwise ratio against
              the 1.05 target, and the ff-loop vs ff-dot_cols bitwise check.

--cpu runs reductions / prep on the host (pytorch backends) as a dry run.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import re
import statistics
import sys
import time

W8_ITER_MS = 319.5  # window-8 GP conv iteration at n = 1e5, R = 33, pairwise
TARGET = 1.05  # trnblas#142: ff ms / iteration <= 1.05 x pairwise


def _sync():
    import torch

    if hasattr(torch, "neuron") and hasattr(torch.neuron, "synchronize"):
        torch.neuron.synchronize()


def _device(cpu: bool):
    if cpu:
        return "cpu"
    import torch_neuronx  # noqa: F401  (registers the neuron device)

    return "neuron"


def _sha(t) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _emit(rec: dict, path: str | None) -> None:
    line = json.dumps(rec)
    print("RESULT " + line, flush=True)
    if path:
        with open(path, "w") as f:
            f.write(line + "\n")


def _patched_block():
    from trnsolver import block

    if not hasattr(block, "_ff_cols_loop"):
        sys.exit(
            "trnsolver is not patched (no block._ff_cols_loop): "
            "run gp_rerun.sh setup (applies trnsolver-ff-cols-dot_cols.patch)"
        )
    return block


# ── reductions ───────────────────────────────────────────────────────────────


def cmd_reductions(a) -> None:
    import torch

    block = _patched_block()
    dev = _device(a.cpu)
    n, R = int(a.n), a.R
    g = torch.Generator().manual_seed(9)
    X = torch.randn(n, R, generator=g).to(dev)
    Y = torch.randn(n, R, generator=g).to(dev)
    variants = [
        ("pairwise", "pairwise", None),
        ("ff-loop", "ff", "loop"),
        ("ff-dotcols", "ff", "batched"),
    ]
    rec = dict(
        kind="reductions",
        n=n,
        R=R,
        device=dev,
        lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
        cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
        modes={},
    )
    vals = {}
    deadline = time.perf_counter() + a.budget_s
    for name, red, cols in variants:
        if cols is None:
            os.environ.pop("TRNSOLVER_FF_COLS", None)
        else:
            os.environ["TRNSOLVER_FF_COLS"] = cols

        def one(red=red):
            d = block._cdot(X, Y, red)
            rz, nr = block._cdot_and_norm(X, Y, red)
            return d.cpu(), rz.cpu(), nr.cpu()

        t0 = time.perf_counter()
        out = one()
        _sync()
        first = time.perf_counter() - t0
        ts = []
        for _ in range(a.reps):
            if time.perf_counter() > deadline:
                break
            t0 = time.perf_counter()
            one()
            _sync()
            ts.append(time.perf_counter() - t0)
        ms = 1e3 * statistics.median(ts) if ts else None
        vals[name] = out
        rec["modes"][name] = dict(
            first_s=round(first, 3),
            reps=len(ts),
            ms_per_iter=None if ms is None else round(ms, 3),
            sha_cdot=_sha(out[0])[:16],
            sha_rz=_sha(out[1])[:16],
            sha_norm=_sha(out[2])[:16],
        )
        print(name, json.dumps(rec["modes"][name]), flush=True)
    os.environ.pop("TRNSOLVER_FF_COLS", None)
    lo, hi = vals["ff-loop"], vals["ff-dotcols"]
    rec["ff_dotcols_bitwise_loop"] = all(torch.equal(x, y) for x, y in zip(lo, hi))
    p = rec["modes"]["pairwise"]["ms_per_iter"]
    for name in ("ff-loop", "ff-dotcols"):
        m = rec["modes"][name]["ms_per_iter"]
        if p is not None and m is not None:
            rec["modes"][name]["minus_pairwise_ms"] = round(m - p, 3)
            rec["modes"][name]["pct_of_w8_iter"] = round(100 * (m - p) / W8_ITER_MS, 2)
    _emit(rec, a.json)


# ── prep ─────────────────────────────────────────────────────────────────────


def _load_bench(path: str):
    spec = importlib.util.spec_from_file_location("bench_gp_precond", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_prep(a) -> None:
    import torch
    import trnsparse

    import trnsolver

    bench = _load_bench(a.bench)
    dev = _device(a.cpu)
    trnsparse.set_backend("pytorch" if a.cpu else "nki")
    if a.threads:
        torch.set_num_threads(a.threads)
    n = int(a.n)
    t = {}
    t0 = time.perf_counter()
    X, y, Xt, _ft = bench.synthetic_field(n, 3, noise=a.noise)
    op = trnsparse.KernelOperator(X, "rbf", bench.LS, bench.OS, a.noise, device=dev)
    B = torch.cat([y[:, None], bench._rademacher(n, 32, 1)], 1).to(
        device=dev, dtype=torch.float32
    )
    t["setup_s"] = time.perf_counter() - t0
    built = False
    if a.L_cache and os.path.exists(a.L_cache):
        t0 = time.perf_counter()
        L = torch.load(a.L_cache)
        t["load_s"] = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        dr = bench.DeviceRows(X, dev)
        L = trnsolver.pivoted_cholesky(
            op.diag, dr.rows_fn, a.rank, block=a.block, relax=a.relax, sub_fn=dr.sub_fn
        )
        t["build_s"] = time.perf_counter() - t0
        built = True
        if a.L_cache:
            t0 = time.perf_counter()
            tmp = a.L_cache + ".part"
            torch.save(L, tmp)
            os.replace(tmp, a.L_cache)
            t["save_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            L = torch.load(a.L_cache)  # what every conv step will pay
            t["load_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    Ld = L.to(device=dev, dtype=torch.float32)
    M = trnsolver.PivotedLowRankPreconditioner(
        Ld, a.noise, apply="projected", reduction="pairwise"
    )
    _sync()
    t["factor_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    op(B).cpu()
    t["op_first_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    op(B).cpu()
    t["op_s"] = time.perf_counter() - t0
    M(B).cpu()
    t0 = time.perf_counter()
    M(B).cpu()
    t["m_s"] = time.perf_counter() - t0
    # The conv step's host epilogue: posterior mean and the sampled fp64 residual.
    t0 = time.perf_counter()
    alpha = y.clone()
    trnsparse.kernel_matmul_reference(Xt, X, alpha, "rbf", bench.LS, bench.OS)
    bench.sampled_residual(X, y, alpha, a.noise, n)
    t["post_s"] = time.perf_counter() - t0
    red_ms = 0.0
    if a.red_json and os.path.exists(a.red_json):
        r = json.load(open(a.red_json))
        red_ms = max(v["ms_per_iter"] or 0.0 for v in r["modes"].values())
    per_iter = t["op_s"] + t["m_s"] + red_ms / 1e3
    # Fixed cost of a conv step: setup, L load, factor, time_apply (4 M applies),
    # the epilogue, plus a margin for process start, imports and NEFF loads.
    fixed = (
        t["setup_s"]
        + t.get("load_s", 0.0)
        + t["factor_s"]
        + 4 * t["m_s"]
        + t["post_s"]
        + a.margin_s
    )
    # A solve of k iterations costs (k + 1) applies (the true-residual apply).
    k = int((a.budget_s - fixed) / per_iter) - 1 if per_iter > 0 else a.iters
    iters = max(0, min(a.iters, k))
    warm = iters == a.iters and fixed + 2 * (iters + 1) * per_iter <= a.budget_s
    rec = dict(
        kind="prep",
        n=n,
        device=dev,
        lnc=os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
        cores=os.environ.get("NEURON_RT_VISIBLE_CORES"),
        rank=int(L.shape[1]),
        built_L=built,
        L_cache=a.L_cache,
        red_ms=red_ms,
        per_iter_s=round(per_iter, 3),
        fixed_s=round(fixed, 1),
        budget_s=a.budget_s,
        iters=iters,
        warm=bool(warm),
        chunked=iters < a.iters,
        feasible=iters >= a.min_iters,
        **{k2: round(v, 2) for k2, v in t.items()},
    )
    _emit(rec, a.json)


# ── summary ──────────────────────────────────────────────────────────────────


def _results(path: str) -> list[dict]:
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("RESULT "):
                try:
                    out.append(json.loads(line[7:]))
                except json.JSONDecodeError:
                    pass
    return out


def cmd_summary(a) -> None:
    rows = []
    for log in sorted(glob.glob(os.path.join(a.out, "conv-*.log"))):
        step = os.path.basename(log)[:-4]
        conv = [r for r in _results(log) if r.get("kind") == "conv"]
        if not conv:
            rows.append(dict(step=step, missing=True))
            continue
        r = conv[-1]
        ends = re.findall(r"end: rc=(\d+) elapsed=(\d+)s", open(log).read())
        rows.append(
            dict(
                step=step,
                step_s=int(ends[-1][1]) if ends else None,
                n=r["n"],
                reduction=r["reduction"],
                variant=step.split("-", 2)[2],
                ms_per_iter=r["ms_per_iter"],
                iterations=r["iterations"],
                converged=r["converged"],
                true_res_y=r["true_res_y"],
                true_res_max=r["true_res_max"],
                sampled_res=r["sampled_res"],
                sha_X=r["sha_X"],
                sha_mean=r["sha_mean"],
                solve_s=r["solve_s"],
                apply_ms=r["apply_ms"],
                rmse=r["rmse"],
                lnc=r.get("lnc"),
            )
        )
    red = {}
    for f in sorted(glob.glob(os.path.join(a.out, "red-*.json"))):
        r = json.loads(open(f).read().strip().splitlines()[-1])
        red[r["n"]] = r
    prep = {}
    for f in sorted(glob.glob(os.path.join(a.out, "prep-*.json"))):
        r = json.loads(open(f).read().strip().splitlines()[-1])
        prep[r["n"]] = r
    hdr = f"{'step':28} {'ms/iter':>9} {'iters':>5} {'true res (y)':>12} {'true res max':>12} {'sha_X':>16}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.get("missing"):
            print(f"{r['step']:28} {'(no RESULT line: step failed or not run)':>40}")
            continue
        print(
            f"{r['step']:28} {r['ms_per_iter']:9.1f} {r['iterations']:5d} {r['true_res_y']:12.3e} "
            f"{r['true_res_max']:12.3e} {r['sha_X']:>16}"
        )
    verdict = {}
    byn = {}
    for r in rows:
        if not r.get("missing"):
            byn.setdefault(r["n"], {})[r["variant"]] = r
    print()
    for n, v in sorted(byn.items()):
        p = v.get("pairwise")
        line = [f"n={n}:"]
        for name in ("ff-loop", "ff-dotcols"):
            if p and name in v:
                ratio = v[name]["ms_per_iter"] / p["ms_per_iter"]
                line.append(f"{name}/pairwise = {ratio:.3f}")
                verdict[f"{n}:{name}"] = dict(
                    ratio=round(ratio, 4),
                    target_met=ratio <= TARGET,
                    same_iterations=v[name]["iterations"] == p["iterations"],
                )
        if "ff-loop" in v and "ff-dotcols" in v:
            same = v["ff-loop"]["sha_X"] == v["ff-dotcols"]["sha_X"]
            line.append(f"sha_X ff-loop == ff-dotcols: {same}")
            verdict[f"{n}:ff_bitwise"] = same
        if "ff-dotcols" in v and "ff-dotcols-tc0" in v:
            # The #219 control row: trace cache on vs off must not change a bit.
            same = v["ff-dotcols"]["sha_X"] == v["ff-dotcols-tc0"]["sha_X"]
            line.append(f"sha_X trace cache on == off: {same}")
            line.append(
                f"step s cached / fresh (cold): {v['ff-dotcols']['step_s']} / {v['ff-dotcols-tc0']['step_s']}"
            )
            verdict[f"{n}:trace_cache_bitwise"] = same
        if "ff-dotcols" in v and f"{n}:ff-dotcols" in verdict:
            ok = verdict[f"{n}:ff-dotcols"]["target_met"]
            line.append(f"target <= {TARGET}: {'MET' if ok else 'MISSED'}")
        print("  ".join(line))
    for n, r in sorted(red.items()):
        m = r["modes"]
        print(
            f"reductions n={n}: "
            + ", ".join(f"{k} {v['ms_per_iter']} ms" for k, v in m.items())
            + f"; dot_cols bitwise loop: {r['ff_dotcols_bitwise_loop']}"
        )
    for n, r in sorted(prep.items()):
        print(
            f"prep n={n}: iters {r['iters']} warm {r['warm']} chunked {r['chunked']} "
            f"per_iter {r['per_iter_s']} s fixed {r['fixed_s']} s"
        )
    out = dict(rows=rows, verdict=verdict, reductions=red, prep=prep)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {os.path.join(a.out, 'summary.json')}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reductions")
    p.add_argument("--n", type=float, required=True)
    p.add_argument("--R", type=int, default=33)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument(
        "--budget-s", type=float, default=900.0, help="stop timing reps after this"
    )
    p.add_argument("--json", default=None)
    p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("prep")
    p.add_argument(
        "--bench", required=True, help="trnsolver scripts/bench_gp_precond.py"
    )
    p.add_argument("--n", type=float, required=True)
    p.add_argument("--noise", type=float, default=1e-2)
    p.add_argument("--rank", type=int, default=1024)
    p.add_argument("--block", type=int, default=512)
    p.add_argument("--relax", type=float, default=0.5)
    p.add_argument("--L-cache", default=None)
    p.add_argument(
        "--red-json", default=None, help="the reductions step's JSON at this n"
    )
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--min-iters", type=int, default=5)
    p.add_argument("--budget-s", type=float, default=1080.0)
    p.add_argument("--margin-s", type=float, default=90.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--json", default=None)
    p.add_argument("--cpu", action="store_true")
    p = sub.add_parser("summary")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"reductions": cmd_reductions, "prep": cmd_prep, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
