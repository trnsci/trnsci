"""The CPU reference for the MLIP step scripts, and the comparison against it.

Every device result is compared against unmodified MACE on the host CPU,
one structure at a time and unpadded. ``cpu_reference`` runs it and records
how long it took (``cpu_ref_s``). ``compare`` refuses to report an error
without a reference: a missing, empty, mis-shaped or non-finite reference
energy or force array raises ``MissingReferenceError`` rather than turning
into an error of 0.

Why this exists (trnsci/trnsci#178): in window 7 the 1728-atom JSONs reported
``forces_rel = 0.0`` next to an empty ``cpu_ref_s``, while their energy error
was non-zero. So those runs had a reference energy but no reference forces,
and the harness wrote a number anyway. The scripts as pushed allowed exactly
that: they computed ``forces_rel`` from whatever ``f_ref`` held and recorded
nothing about whether, or how long, the reference ran, so a skipped or
defaulted force reference was indistinguishable from a perfect match. Now
every per-structure error comes from ``compare``, which needs the reference
forces and the reference's own run time.

**Reference cache (``MLIP_REF_CACHE=<dir>``, opt-in).** At 1728 atoms the
reference takes ~39 s per structure on 2 threads, so a batch of 32 needs
~21 min of CPU before the device step starts. With the variable set, each
``Reference`` is stored under a key built from the inputs (atomic numbers,
positions, cell, pbc), the model parameters, the dtype, the thread count,
``stress`` and the torch release. A later run with the same key loads it
instead of recomputing, so the references can be filled in a separate
CPU-only process (``python cpu_ref.py --structure tic_bulk_6 --seeds 0-63``),
on another machine if need be. A cached reference keeps the ``cpu_ref_s`` it
was measured with, and ``compare`` reports ``cpu_ref_cached`` so a reader can
tell it was not measured in the same process.

**The key carries across machines** (trnsci/trnsci#198, item 2). The
rattled positions are not bitwise portable: ``RandomState.normal`` goes
through libm, and in Trn2 window 9 a macOS arm64 build and the x86_64 box
differed in 156 of 24,000 coordinates of the 8000-atom cell, by at most
7.1e-15 Å. So the key hashes the positions and the cell on a
``KEY_QUANTUM_A`` (1e-4 Å) grid, where a ULP-level difference changes a
cell of the grid with probability about 1e-10 per coordinate, and the entry
stores the exact positions and cell, which a hit must match to
``POSITION_TOL_A`` (1e-9 Å): a near miss is recomputed, never reused. The
torch version enters as its public release (``2.14.0`` for
``2.14.0+cpu``). Entries written before this key format never hit.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass

import torch


class MissingReferenceError(RuntimeError):
    """A comparison was asked for without a usable CPU reference."""


@dataclass
class Reference:
    """Unmodified MACE on the host CPU for one structure."""

    energy: float
    forces: torch.Tensor  # [N, 3] fp64 on the host
    cpu_ref_s: float  # wall time of the reference step
    threads: int
    stress: torch.Tensor | None = None  # [3, 3], when asked for
    cached: bool = False  # loaded from MLIP_REF_CACHE, not measured in this process


_WARMED_THREADS: set[int] = set()


def warm_host_math() -> None:
    """Call the host elementwise ops and one sgemm once, at the current thread
    count, before the first reference of the process (trnsci/trnsci#218).

    On the Trn2 host (Xeon 8488C, AVX-512, torch 2.14.0+cpu), the first MACE
    forward of a fresh process at 2 threads sometimes differs from every later
    one. It happened in 11 of 142 processes, about -1 eV and 7.6e-4 in the
    forces at 1728 atoms. The first module output that differs is
    ``BesselBasis`` (sin, div), and the second forward in the same process is
    always right. After this warm-up it happened in 0 of 72 processes, and in
    0 of 68 after a small reference was run first. The cost is ~0.1 s. Only
    torch's global RNG is left alone: the inputs come from a local generator.
    """
    t = torch.get_num_threads()
    if t in _WARMED_THREADS:
        return
    g = torch.Generator().manual_seed(0)
    x = torch.linspace(-6.0, 6.0, 1 << 21)
    xp = torch.linspace(1e-3, 6.0, 1 << 21)
    for f in (
        torch.sin,
        torch.cos,
        torch.exp,
        torch.tanh,
        torch.sigmoid,
        torch.nn.functional.silu,
        torch.erf,
    ):
        f(x)
    for f in (torch.log, torch.sqrt, torch.rsqrt, torch.reciprocal):
        f(xp)
    torch.pow(x, 3)
    torch.sin(3.0 * xp) / xp
    torch.randn(4096, 256, generator=g) @ torch.randn(256, 512, generator=g)
    _WARMED_THREADS.add(t)


def _model_fingerprint(model_cpu) -> str:
    fp = getattr(model_cpu, "_mlip_ref_fingerprint", None)
    if fp is None:
        h = hashlib.sha256()
        for name, p in sorted(model_cpu.state_dict().items()):
            h.update(name.encode())
            h.update(str(p.dtype).encode())
            h.update(
                p.detach()
                .cpu()
                .contiguous()
                .view(-1)
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
        fp = h.hexdigest()
        model_cpu._mlip_ref_fingerprint = fp
    return fp


KEY_VERSION = 2
KEY_QUANTUM_A = 1e-4  # the key's position / cell grid (Å)
POSITION_TOL_A = 1e-9  # a cached entry's positions and cell must match to this (Å)


def torch_release(version: str | None = None) -> str:
    """``torch.__version__`` without its local label: ``2.14.0+cpu`` -> ``2.14.0``."""
    return str(torch.__version__ if version is None else version).split("+", 1)[0]


def _grid(a, quantum: float = KEY_QUANTUM_A):
    """``a`` (float64) as int64 cells of ``quantum``: exact, platform independent."""
    import numpy as np

    return np.floor(np.asarray(a, dtype=np.float64) / quantum + 0.5).astype(np.int64)


def _cache_key(model_fp: str, atoms, threads: int, stress: bool) -> str:
    import numpy as np

    h = hashlib.sha256(f"mlip-ref-v{KEY_VERSION};".encode())
    h.update(model_fp.encode())
    h.update(np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(_grid(atoms.get_positions())).tobytes())
    h.update(np.ascontiguousarray(_grid(atoms.cell.array)).tobytes())
    h.update(np.ascontiguousarray(atoms.pbc, dtype=np.int8).tobytes())
    h.update(
        f"threads={threads};stress={bool(stress)};torch={torch_release()}".encode()
    )
    return h.hexdigest()


def _geometry(atoms) -> dict:
    import numpy as np

    return {
        "numbers": torch.from_numpy(
            np.ascontiguousarray(atoms.get_atomic_numbers(), dtype=np.int64)
        ),
        "positions": torch.from_numpy(
            np.ascontiguousarray(atoms.get_positions(), dtype=np.float64)
        ),
        "cell": torch.from_numpy(
            np.ascontiguousarray(atoms.cell.array, dtype=np.float64)
        ),
    }


def _geometry_mismatch(d: dict, atoms) -> str | None:
    """Why a cached entry's geometry is not ``atoms`` (None: it is, to tolerance)."""
    if "positions" not in d:
        return "the entry stores no positions"
    g = _geometry(atoms)
    if not torch.equal(d["numbers"].to(torch.int64), g["numbers"]):
        return "atomic numbers differ"
    for k in ("positions", "cell"):
        a, b = d[k].to(torch.float64), g[k]
        if a.shape != b.shape:
            return f"{k}: shape {tuple(a.shape)} against {tuple(b.shape)}"
        dx = float((a - b).abs().max()) if a.numel() else 0.0
        if not dx <= POSITION_TOL_A:
            return f"{k} differ by up to {dx:.3e} Å (tolerance {POSITION_TOL_A:g} Å)"
    return None


def _cache_load(path: str, atoms=None):
    if not os.path.exists(path):
        return None
    d = torch.load(path, map_location="cpu", weights_only=True)
    if atoms is not None:
        why = _geometry_mismatch(d, atoms)
        if why is not None:
            print(
                f"MLIP_REF_CACHE: {os.path.basename(path)} not used: {why}", flush=True
            )
            return None
    return Reference(
        energy=float(d["energy"]),
        forces=d["forces"],
        cpu_ref_s=float(d["cpu_ref_s"]),
        threads=int(d["threads"]),
        stress=d.get("stress"),
        cached=True,
    )


def _cache_store(path: str, ref: Reference, atoms=None) -> None:
    import platform

    d = {
        "energy": ref.energy,
        "forces": ref.forces,
        "cpu_ref_s": ref.cpu_ref_s,
        "threads": ref.threads,
        "key_version": KEY_VERSION,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
    }
    if atoms is not None:
        d.update(_geometry(atoms))
    if ref.stress is not None:
        d["stress"] = ref.stress
    tmp = f"{path}.{os.getpid()}.tmp"
    torch.save(d, tmp)
    os.replace(tmp, path)


def cache_key(model_cpu, atoms, threads: int | None = None, stress=False) -> str:
    """The ``MLIP_REF_CACHE`` key of one structure (``threads``: default the
    current torch thread count, as ``cpu_reference`` uses)."""
    t = torch.get_num_threads() if threads is None else int(threads)
    return _cache_key(_model_fingerprint(model_cpu), atoms, t, stress)


def cpu_reference(
    model_cpu, atoms_list, threads=None, stress=False, require_cached=False
) -> list:
    """One ``Reference`` per structure: unmodified MACE on the host CPU, each
    structure alone and unpadded (``mace_setup.atoms_to_batch``).

    ``require_cached``: raise ``MissingReferenceError`` instead of computing
    a reference that ``MLIP_REF_CACHE`` does not hold."""
    import mace_setup as ms

    old = torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    cache = os.environ.get("MLIP_REF_CACHE") or None
    if require_cached and not cache:
        raise MissingReferenceError("require_cached needs MLIP_REF_CACHE=<dir>")
    try:
        refs = []
        for atoms in atoms_list:
            path = None
            if cache:
                os.makedirs(cache, exist_ok=True)
                key = cache_key(model_cpu, atoms, stress=stress)
                path = os.path.join(cache, key + ".pt")
                hit = _cache_load(path, atoms)
                if hit is not None:
                    refs.append(hit)
                    continue
                if require_cached:
                    raise MissingReferenceError(
                        f"{len(atoms)} atoms: no MLIP_REF_CACHE entry {key[:16]}"
                    )
            b = ms.atoms_to_batch(atoms, model_cpu)
            b["positions"] = b["positions"].detach().clone()
            warm_host_math()  # trnsci/trnsci#218: the first forward of a process can differ
            t0 = time.perf_counter()
            out = model_cpu(
                b, compute_force=True, compute_stress=stress, training=False
            )
            dt = time.perf_counter() - t0
            s = out.get("stress") if stress else None
            ref = Reference(
                energy=float(out["energy"].detach().sum()),
                forces=out["forces"].detach().double().clone(),
                cpu_ref_s=dt,
                threads=torch.get_num_threads(),
                stress=None if s is None else s.detach().double()[0].clone(),
            )
            if path is not None:
                _cache_store(path, ref, atoms)
            refs.append(ref)
        return refs
    finally:
        torch.set_num_threads(old)


def _require(ref, n_atoms: int, what: str) -> None:
    if ref is None:
        raise MissingReferenceError(f"{what}: no CPU reference")
    e = getattr(ref, "energy", None)
    if e is None or not math.isfinite(float(e)):
        raise MissingReferenceError(f"{what}: reference energy missing or not finite")
    f = getattr(ref, "forces", None)
    if not torch.is_tensor(f) or f.numel() == 0:
        raise MissingReferenceError(f"{what}: reference forces missing")
    if tuple(f.shape) != (n_atoms, 3):
        raise MissingReferenceError(
            f"{what}: reference forces are {tuple(f.shape)}, the structure has "
            f"{n_atoms} atoms"
        )
    if not bool(torch.isfinite(f).all()):
        raise MissingReferenceError(f"{what}: reference forces are not finite")
    t = getattr(ref, "cpu_ref_s", None)
    if t is None or not t > 0:
        raise MissingReferenceError(f"{what}: the reference step did not run")
    if float(f.double().norm()) == 0.0:
        raise MissingReferenceError(
            f"{what}: reference forces are all zero (relative error undefined)"
        )


def compare(energy, forces, ref, what: str = "structure") -> dict:
    """Errors of one structure's ``energy`` (eV) and ``forces`` ([N, 3]) against
    its ``Reference``. Raises ``MissingReferenceError`` instead of reporting
    an error without a reference."""
    if forces is None or not torch.is_tensor(forces):
        raise ValueError(f"{what}: no candidate forces to compare")
    n = int(forces.shape[0])
    _require(ref, n, what)
    f = forces.detach().to("cpu").double()
    fr = ref.forces.double()
    if not bool(torch.isfinite(f).all()):
        raise ValueError(f"{what}: candidate forces are not finite")
    e = float(energy)
    return {
        "atoms": n,
        "energy": e,
        "energy_ref_cpu": float(ref.energy),
        "dE_per_atom_meV": 1e3 * abs(e - float(ref.energy)) / n,
        "forces_rel": float((f - fr).norm() / fr.norm()),
        "forces_max_abs_eV_A": float((f - fr).abs().max()),
        "cpu_ref_s": float(ref.cpu_ref_s),
        "cpu_ref_threads": int(ref.threads),
        "cpu_ref_cached": bool(getattr(ref, "cached", False)),
    }


def worst(rows: list) -> dict:
    """The worst per-structure errors of a batch."""
    if not rows:
        raise MissingReferenceError("no per-structure comparisons")
    return {
        "dE_per_atom_meV": max(r["dE_per_atom_meV"] for r in rows),
        "forces_rel": max(r["forces_rel"] for r in rows),
        "forces_max_abs_eV_A": max(r["forces_max_abs_eV_A"] for r in rows),
        "cpu_ref_s": sum(r["cpu_ref_s"] for r in rows),
    }


def _seeds(spec: str) -> list:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main(argv=None) -> None:
    """Fill ``MLIP_REF_CACHE`` (CPU only): one reference per structure and seed."""
    import argparse
    import platform

    import mace_setup as ms

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--structure", required=True)
    ap.add_argument("--seeds", required=True, help="e.g. 0-63 or 0,1,5")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument(
        "--require-cached",
        action="store_true",
        help="compute nothing: exit 1 if any reference is not in the cache "
        "(checks a cache built elsewhere)",
    )
    args = ap.parse_args(argv)
    cache = os.environ.get("MLIP_REF_CACHE")
    if not cache:
        raise SystemExit("set MLIP_REF_CACHE=<dir>")
    model = ms.load_model(args.checkpoint)
    missing = 0
    for s in _seeds(args.seeds):
        atoms = ms.build_structure(args.structure, s)
        old = torch.get_num_threads()
        if args.threads:
            torch.set_num_threads(args.threads)
        key = cache_key(model, atoms, stress=args.stress)
        torch.set_num_threads(old)
        try:
            (r,) = cpu_reference(
                model, [atoms], args.threads, args.stress, args.require_cached
            )
        except MissingReferenceError:
            missing += 1
            print(f"{args.structure} seed {s}: key {key[:16]} MISSING", flush=True)
            continue
        print(
            f"{args.structure} seed {s}: key {key[:16]} cpu_ref_s {r.cpu_ref_s:.2f} "
            f"threads {r.threads} cached {r.cached}",
            flush=True,
        )
        if not r.cached:
            with open(os.path.join(cache, "MANIFEST.txt"), "a") as fh:
                fh.write(
                    f"{args.structure} seed {s}: {key}.pt atoms {len(atoms)} "
                    f"cpu_ref_s {r.cpu_ref_s:.2f} threads {r.threads} "
                    f"stress {args.stress} torch {torch.__version__} "
                    f"{platform.machine()}\n"
                )
    if missing:
        raise SystemExit(f"{missing} reference(s) not in {cache}")


if __name__ == "__main__":
    main()
