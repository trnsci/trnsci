#!/usr/bin/env python
"""Summarise the window-9 determinism soak (soak.sh / soak_run.py records).

  soak_summary.py --jsonl ~/w9/soak/results/digests.jsonl [--json out.json] [--brief]

For every (library, version, item, digest key) it counts the runs and the
distinct digest values:

  DIFFERS     more than one value at the same LNC: a run-to-run (or
              core-to-core) difference. This is what the soak looks for.
  LNC-VARIANT one value per LNC, but they differ across LNC settings.
  missing     the key is absent from some runs that otherwise produced digests.

It also lists tests whose outcome changed between runs (FLAKY), and runs that
did not finish (timeout, crash, wrong version). Exit status 1 if anything is
flagged DIFFERS or FLAKY, else 0. Host only; reads the JSONL, never the device.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys


def load(path: str) -> list[dict]:
    recs = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                print(
                    f"warning: line {i} is not JSON (partial write?); skipped",
                    file=sys.stderr,
                )
    return recs


def summarise(recs: list[dict]) -> dict:
    digests = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    where = collections.defaultdict(lambda: collections.defaultdict(set))
    runs_with = collections.Counter()
    outcomes = collections.defaultdict(collections.Counter)
    status = collections.Counter()
    bad_runs = []
    lanes = collections.Counter()
    for r in recs:
        unit = (r["lib"], r.get("version"), r["item"])
        status[(unit, r.get("status"))] += 1
        lanes[r.get("lane")] += 1
        if r.get("status") not in ("ok", "test-failures", "no-tests"):
            bad_runs.append(
                dict(
                    run=r["run"],
                    lib=r["lib"],
                    item=r["item"],
                    status=r.get("status"),
                    rc=r.get("rc"),
                    tail=(r.get("tail") or "")[-300:],
                )
            )
        d = r.get("digests") or {}
        if d:
            runs_with[unit] += 1
        for k, v in d.items():
            lnc = str(r.get("lnc"))
            digests[unit + (k,)][lnc][v] += 1
            where[unit + (k,)][(lnc, v)].add(f"c{r.get('core')}")
        for t, o in (r.get("outcomes") or {}).items():
            outcomes[unit + (t,)][o] += 1
    keys = []
    for key, by_lnc in sorted(
        digests.items(), key=lambda kv: tuple(str(x) for x in kv[0])
    ):
        unit = key[:3]
        n = sum(sum(c.values()) for c in by_lnc.values())
        flag = "ok"
        if any(len(c) > 1 for c in by_lnc.values()):
            flag = "DIFFERS"
        elif len({next(iter(c)) for c in by_lnc.values()}) > 1:
            flag = "LNC-VARIANT"
        elif n < runs_with[unit]:
            flag = "missing"
        keys.append(
            dict(
                lib=key[0],
                version=key[1],
                item=key[2],
                key=key[3],
                runs=n,
                flag=flag,
                values={
                    lnc: {
                        v[:16]: dict(count=cnt, cores=sorted(where[key][(lnc, v)]))
                        for v, cnt in c.items()
                    }
                    for lnc, c in by_lnc.items()
                },
            )
        )
    flaky = [
        dict(lib=k[0], version=k[1], item=k[2], test=k[3], outcomes=dict(c))
        for k, c in sorted(
            outcomes.items(), key=lambda kv: tuple(str(x) for x in kv[0])
        )
        if len(c) > 1
    ]
    always_failing = [
        dict(lib=k[0], item=k[2], test=k[3], outcomes=dict(c))
        for k, c in outcomes.items()
        if len(c) == 1 and next(iter(c)) in ("failed", "error")
    ]
    return dict(
        records=len(recs),
        lanes=dict(lanes),
        keys=keys,
        flaky=flaky,
        always_failing=always_failing,
        bad_runs=bad_runs,
        status={
            f"{u[0]}/{u[2]}:{s}": c
            for (u, s), c in sorted(status.items(), key=lambda kv: str(kv[0]))
        },
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--json", default=None, help="write the full summary here")
    ap.add_argument(
        "--brief", action="store_true", help="only the flagged keys and the counts"
    )
    a = ap.parse_args()
    s = summarise(load(a.jsonl))
    differs = [k for k in s["keys"] if k["flag"] == "DIFFERS"]
    print(f"{s['records']} records; lanes {s['lanes']}")
    print(
        f"{len(s['keys'])} digest keys: {len(differs)} DIFFERS, "
        f"{sum(k['flag'] == 'LNC-VARIANT' for k in s['keys'])} LNC-VARIANT, "
        f"{sum(k['flag'] == 'missing' for k in s['keys'])} missing; "
        f"{len(s['flaky'])} flaky tests, {len(s['always_failing'])} always failing, "
        f"{len(s['bad_runs'])} unfinished runs"
    )
    for k in s["keys"]:
        if a.brief and k["flag"] == "ok":
            continue
        vals = "; ".join(
            f"LNC={lnc}: "
            + ", ".join(
                f"{v} x{d['count']} {','.join(d['cores'])}" for v, d in c.items()
            )
            for lnc, c in k["values"].items()
        )
        print(
            f"  [{k['flag']:11}] {k['lib']} {k['version']} {k['item']} {k['key']} ({k['runs']} runs) {vals}"
        )
    for f in s["flaky"]:
        print(f"  [FLAKY      ] {f['lib']} {f['item']} {f['test']} {f['outcomes']}")
    for f in s["always_failing"]:
        print(f"  [failing    ] {f['lib']} {f['item']} {f['test']} {f['outcomes']}")
    if not a.brief:
        for b in s["bad_runs"]:
            print(
                f"  [unfinished ] {b['run']} {b['lib']}/{b['item']} {b['status']} rc={b['rc']}"
            )
        for k, c in s["status"].items():
            print(f"  status {k}: {c}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=1)
    return 1 if differs or s["flaky"] else 0


if __name__ == "__main__":
    sys.exit(main())
