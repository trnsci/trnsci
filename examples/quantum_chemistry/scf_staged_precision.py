"""
Staged-precision DF-RHF / DF-RKS SCF: fp64-class everywhere vs staged vs
residual-driven precision (trnsci#172, step E4 of the fp64-emulation plan
trnsci#169).

One SCF loop, run in several precision modes on the same integrals:

    a   fp64-class everywhere: every matrix product of the iteration (the
        density-fitted J/K, the density step, the DIIS commutator and the
        purification) through ``trnblas.gemm_fp64`` (Ozaki I, 8 slices), and
        host fp64 reductions (energies and norms).
    b   staged by iteration: fp32 on the device (``trntensor`` DF J/K, SP2
        purification by ``trnsolver.density_purification`` with
        ``transforms="host64"``, or ``"device"`` with ``--transforms device``)
        until the density change falls below
        ``--switch-dd``, then mode a's fp64-class iteration. With
        ``--lo-jk fp64`` the fp32 stage keeps J/K in fp64-class (level
        ``fp32p``): only the purification and the commutator run in fp32.
    c   residual-driven: the precision follows the orthonormal-basis
        commutator ``||X^T (F P S - S P F) X||_max``: fp32 while
        ``--c-factor * r`` is above ``--c-fp32-eps``, then ``gemm_fp64`` with
        the fewest slices whose error bound is below ``--c-factor * r``
        (never fewer than before), and at least ``--c-final-slices`` slices
        before convergence is declared.
    fp32  (optional) fp32 every iteration: the floor that b and c lift.

The reference is a host fp64 SCF on the same integrals (``eigh`` of the
orthonormal-basis Fock matrix, torch fp64 J/K), plus PySCF's own DF-SCF
energy as a cross-check when PySCF builds the system.

Per iteration (closed shell, D = 2 P, P = L L^T):

    J/K      fp32: trntensor.df_coulomb / df_exchange on packed fp32 B
             (on the device only while an fp32-J/K level runs)
             fp64-class: aux-chunked GEMMs, d = B^T w(P), J = B d,
             Y = L^T B_chunk, K = 2 Y^T Y, each through the level's GEMM
    XC       (--xc) PySCF numint on the host in fp64, the same in every mode
    Fock     F = H + J - (hyb / 2) K + Vxc; E = tr D H + tr D J / 2 - hyb tr D K / 4 + Exc
    DIIS     Pulay on e = X^T (F P S - S P F) X = M - M^T, M = (F X)^T (P (S X)):
             three products through the level's GEMM (S X once), host fp64 solve
    density  P = X P' X^T, P' = SP2 purification of X^T F X
             (trnsolver.density_purification, fixed iteration count, set
             from the previous call's convergence)
    factor   L (n, nocc) from a rank-nocc pivoted Cholesky of P (host fp64,
             O(n nocc^2)), for the exchange half-transform

X = S^{-1/2} is computed once per geometry in host fp64 (fixed Newton-Schulz,
the same X in every mode).

Systems:
    pyscf:water | pyscf:benzene | pyscf:alkane<k>   PySCF cc-pVDZ / cc-pvdz-jkfit
    pyscf:<name>@<basis>                            another basis, <basis>-jkfit
    h2-lattice:<n_mol>                              synthetic s-Gaussian basis,
                                                    closed-form integrals, no PySCF
                                                    (n_ao = 8 n_mol, naux <= 16 n_mol)

Usage:
    python examples/quantum_chemistry/scf_staged_precision.py --system pyscf:water
    python examples/quantum_chemistry/scf_staged_precision.py --system h2-lattice:8 --ozaki emulate
    python examples/quantum_chemistry/scf_staged_precision.py --system pyscf:benzene \\
        --device neuron --modes a b c --json scf9.jsonl

On the CPU ``--ozaki emulate`` runs every fp64-class product through
``trnblas.ozaki.reference_gemm``, the host replica of the device kernel's
arithmetic (bit for bit), so the CPU energies are those the device should
give; ``--ozaki native`` calls ``trnblas.gemm_fp64`` (host fp64 matmul off
the device). CPU wall times say nothing about the device.

Cost: ``$`` per converged SCF is the mode's wall time at the trn2.3xlarge
rate (``--rate-per-day``, default $53.64 / 24 h).

Needs trnsolver with ``density_purification(..., transforms=)`` (trnsolver#154).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field

import torch

F64 = torch.float64
F32 = torch.float32
HOST = torch.device("cpu")


def dev32(x: torch.Tensor, device) -> torch.Tensor:
    """fp32 copy on ``device``, rounded on the host (no device fp64 op)."""
    return x.to(HOST).to(F32).to(device)


def host64(x: torch.Tensor) -> torch.Tensor:
    """fp64 host copy (downloaded first, widened on the host)."""
    return x.to(HOST).to(F64)


RATE_PER_DAY = 53.64  # trn2.3xlarge, $ / 24 h
MODES = ("a", "b", "c", "fp32")

# gemm_fp64 (Ozaki I) error bound by slice count k, normwise:
# max |C - AB| / max (|A| |B|). On the SCF operands of water and benzene
# (purification iterates, X^T F, the J GEMV, the K half-transform and Y^T Y;
# trnblas.ozaki.reference_gemm, bitwise the device kernel) the largest
# measured error was 8e-6 / 2e-6 / 9e-10 / 5e-10 / 7e-14 / 4e-14 at
# k = 3 / 4 / 5 / 6 / 7 / 8 (typical: 100x per slice, 1e-15 at k = 8).
# eps(k) = 2^-(6k - 4) bounds all of those but two (K at k = 4 and 6, within
# 2x); mode c also adds a slice when the residual stalls.
MIN_SLICES = 4


def slice_eps(k: int) -> float:
    return 2.0 ** -(6 * k - 4)


def slices_for(target: float) -> int:
    """Fewest Ozaki I slices (MIN_SLICES..8) whose error bound is <= target."""
    for k in range(MIN_SLICES, 9):
        if slice_eps(k) <= target:
            return k
    return 8


# ----------------------------------------------------------------------
# Systems
# ----------------------------------------------------------------------


@dataclass
class System:
    name: str
    H: torch.Tensor  # (n, n) core Hamiltonian, fp64 host
    S: torch.Tensor  # (n, n) overlap
    B: (
        torch.Tensor
    )  # (npair, naux) packed DF integrals (pack_tril row order), fp64 host
    nocc: int
    e_nuc: float
    mol: object = None  # PySCF Mole (XC grid, minao guess, reference), or None
    auxbasis: str | None = None
    build_s: float = 0.0

    @property
    def nao(self) -> int:
        return self.H.shape[0]

    @property
    def naux(self) -> int:
        return self.B.shape[1]


def _benzene_atoms():
    atoms = []
    for i in range(6):
        t = math.radians(60 * i)
        atoms.append(("C", (1.39 * math.cos(t), 1.39 * math.sin(t), 0.0)))
        atoms.append(("H", (2.48 * math.cos(t), 2.48 * math.sin(t), 0.0)))
    return atoms


def _alkane_atoms(k: int):
    """C_k H_{2k+2}, all-trans zigzag (Angstrom), tetrahedral angles (the
    trnsolver DF-RHF driver's geometry)."""
    if k < 2:
        raise ValueError("alkane needs k >= 2")
    cc, ch = 1.54, 1.09
    half = math.radians(109.47) / 2
    dx, dy = cc * math.sin(half), cc * math.cos(half) / 2
    carbons = [(i * dx, dy if i % 2 else -dy, 0.0) for i in range(k)]
    atoms = [("C", c) for c in carbons]
    ct, st = math.cos(math.radians(54.735)), math.sin(math.radians(54.735))
    for i, (x, y, _) in enumerate(carbons):
        s = 1.0 if y > 0 else -1.0
        hs = [(0.0, s * ct, st), (0.0, s * ct, -st)]
        bonds = []
        for j in (i - 1, i + 1):
            if 0 <= j < k:
                bonds.append(((carbons[j][0] - x) / cc, (carbons[j][1] - y) / cc, 0.0))
        if len(bonds) == 1:  # chain end: the fourth tetrahedral direction
            hs.append(tuple(-(bonds[0][t] + hs[0][t] + hs[1][t]) for t in range(3)))
        for h in hs:
            atoms.append(("H", (x + ch * h[0], y + ch * h[1], ch * h[2])))
    return atoms


def molecule_atoms(name: str):
    if name == "water":
        return "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"
    if name == "benzene":
        return _benzene_atoms()
    if name.startswith("alkane"):
        return _alkane_atoms(int(name[len("alkane") :]))
    raise ValueError(f"unknown molecule {name!r} (water, benzene, alkane<k>)")


def pyscf_system(
    name: str, basis: str = "cc-pvdz", auxbasis: str | None = None
) -> System:
    from pyscf import df, gto, lib

    t0 = time.perf_counter()
    auxbasis = auxbasis or f"{basis}-jkfit"
    mol = gto.M(atom=molecule_atoms(name), basis=basis, verbose=0)
    H = torch.from_numpy(
        mol.intor_symmetric("int1e_kin") + mol.intor_symmetric("int1e_nuc")
    )
    S = torch.from_numpy(mol.intor_symmetric("int1e_ovlp"))
    cderi = df.incore.cholesky_eri(mol, auxbasis=auxbasis)  # (naux, npair)
    B = torch.from_numpy(lib.transpose(cderi))  # (npair, naux), contiguous
    tag = name if basis.lower() == "cc-pvdz" else f"{name}@{basis}"
    return System(
        name=f"pyscf:{tag}",
        H=H,
        S=S,
        B=B,
        nocc=mol.nelectron // 2,
        e_nuc=float(mol.energy_nuc()),
        mol=mol,
        auxbasis=auxbasis,
        build_s=time.perf_counter() - t0,
    )


# Synthetic s-Gaussian basis on a lattice of H2 molecules (closed-form
# integrals through the Boys function F0), for CPU tests without PySCF. A
# compact copy of the trnsolver DF-RHF driver's builder.
_H_AO_EXP = (0.12, 0.45, 1.7, 6.4)
_H_AUX_EXP = (0.2, 0.5, 1.2, 3.0, 7.5, 18.0, 45.0, 110.0)


def _boys0(t: torch.Tensor) -> torch.Tensor:
    small = t < 1e-8
    ts = torch.where(small, torch.ones_like(t), t)
    return torch.where(
        small, 1.0 - t / 3.0, 0.5 * torch.sqrt(math.pi / ts) * torch.erf(ts.sqrt())
    )


def h2_lattice(
    n_mol: int, seed: int = 0, spacing: float = 4.5, bond: float = 1.4
) -> System:
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(seed)
    side = math.ceil(n_mol ** (1.0 / 3.0))
    sites = [(i, j, k) for i in range(side) for j in range(side) for k in range(side)][
        :n_mol
    ]
    centres = []
    for site in sites:
        c = torch.tensor(site, dtype=F64) * spacing
        ax = torch.randn(3, generator=g, dtype=F64)
        ax = ax / ax.norm()
        centres += [c - 0.5 * bond * ax, c + 0.5 * bond * ax]
    centres = torch.stack(centres)
    charges = torch.ones(centres.shape[0], dtype=F64)

    def shells(exps):
        return centres.repeat_interleave(len(exps), 0), torch.tensor(
            exps, dtype=F64
        ).repeat(centres.shape[0])

    def norm(a):
        return (2.0 * a / math.pi) ** 0.75

    cen, a = shells(_H_AO_EXP)
    na = norm(a)
    p = a[:, None] + a[None, :]
    mu = a[:, None] * a[None, :] / p
    r2 = ((cen[:, None] - cen[None]) ** 2).sum(-1)
    kab = torch.exp(-mu * r2)
    nn = na[:, None] * na[None, :]
    S = nn * (math.pi / p) ** 1.5 * kab
    T = mu * (3.0 - 2.0 * mu * r2) * S
    Pc = (a[:, None, None] * cen[:, None] + a[None, :, None] * cen[None]) / p[..., None]
    V = torch.zeros_like(S)
    for c, z in zip(centres, charges, strict=True):
        V -= z * nn * (2.0 * math.pi / p) * kab * _boys0(p * ((Pc - c) ** 2).sum(-1))
    H = 0.5 * ((T + V) + (T + V).T)
    S = 0.5 * (S + S.T)
    xc, gq = shells(_H_AUX_EXP)
    ng = norm(gq)
    gs = gq[:, None] + gq[None, :]
    rq = ((xc[:, None] - xc[None]) ** 2).sum(-1)
    M = (
        ng[:, None]
        * ng[None, :]
        * 2.0
        * math.pi**2.5
        / (gq[:, None] * gq[None, :] * gs.sqrt())
    ) * _boys0(gq[:, None] * gq[None, :] / gs * rq)
    w, U = torch.linalg.eigh(0.5 * (M + M.T))
    keep = w > 1e-10 * w.max()
    Minv_half = U[:, keep] / w[keep].sqrt()
    tri = torch.tril_indices(a.shape[0], a.shape[0])
    pp = p[tri[0], tri[1]][:, None]
    pre = (nn * kab)[tri[0], tri[1]][:, None]
    d2 = ((Pc[tri[0], tri[1]][:, None] - xc[None]) ** 2).sum(-1)
    rho = pp * gq[None] / (pp + gq[None])
    three = (
        pre * ng[None] * 2.0 * math.pi**2.5 / (pp * gq[None] * (pp + gq[None]).sqrt())
    ) * _boys0(rho * d2)
    zz = charges[:, None] * charges[None]
    iu = torch.triu_indices(len(charges), len(charges), 1)
    e_nuc = float(
        (zz[iu[0], iu[1]] / torch.cdist(centres, centres)[iu[0], iu[1]]).sum()
    )
    return System(
        name=f"h2-lattice:{n_mol}",
        H=H,
        S=S,
        B=(three @ Minv_half).contiguous(),
        nocc=n_mol,
        e_nuc=e_nuc,
        build_s=time.perf_counter() - t0,
    )


def make_system(spec: str, cache_dir: str | None = None) -> System:
    kind, _, arg = spec.partition(":")
    if kind == "h2-lattice":
        return h2_lattice(int(arg))
    if kind != "pyscf":
        raise ValueError(
            f"system must be pyscf:<name>[@basis] or h2-lattice:<n>; got {spec!r}"
        )
    name, _, basis = arg.partition("@")
    basis = basis or "cc-pvdz"
    path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, spec.replace(":", "_").replace("@", "_") + ".pt")
        if os.path.exists(path):
            from pyscf import gto

            t0 = time.perf_counter()
            d = torch.load(path, weights_only=False)
            mol = gto.M(atom=molecule_atoms(name), basis=basis, verbose=0)
            return System(mol=mol, build_s=time.perf_counter() - t0, **d)
    sysm = pyscf_system(name, basis)
    if path:
        d = dict(
            name=sysm.name,
            H=sysm.H,
            S=sysm.S,
            B=sysm.B,
            nocc=sysm.nocc,
            e_nuc=sysm.e_nuc,
            auxbasis=sysm.auxbasis,
        )
        torch.save(d, path)
    return sysm


# ----------------------------------------------------------------------
# GEMM routes (each (A, B) -> A @ B as host fp64), counted and timed
# ----------------------------------------------------------------------


class Gemms:
    """Matrix-product routes. Operands and results are host fp64; each route
    moves what it needs to the device. ``stats[name] = [calls, seconds]``."""

    def __init__(self, device: str, ozaki: str):
        self.device = torch.device(device)
        self.ozaki = ozaki  # "native" (trnblas.gemm_fp64) or "emulate" (reference_gemm)
        self.stats: dict[tuple, list] = defaultdict(lambda: [0, 0.0])
        self.tag = "other"  # the SCF stage issuing the products

    def _timed(self, name, fn):
        def g(A, B):
            t0 = time.perf_counter()
            C = fn(A, B)
            s = self.stats[(name, self.tag)]
            s[0] += 1
            s[1] += time.perf_counter() - t0
            return C

        return g

    def host64(self):
        return self._timed("host64", lambda A, B: torch.matmul(host64(A), host64(B)))

    def fp32(self):
        dev = self.device

        def g(A, B):
            return host64(torch.matmul(dev32(A, dev), dev32(B, dev)))

        return self._timed("fp32", g)

    def ozaki_k(self, k: int):
        import trnblas

        if self.ozaki == "emulate":
            from trnblas import ozaki

            def g(A, B):
                return ozaki.reference_gemm(A, B, slices=k)
        else:

            def g(A, B):
                return host64(trnblas.gemm_fp64(A, B, slices=k))

        return self._timed(f"ozaki{k}", g)


@dataclass(frozen=True)
class Level:
    """One iteration's precision: ``fp32`` (device fp32 J/K, purification and
    commutator), ``fp32p`` (fp32 purification and commutator, J/K through
    gemm_fp64 with 8 slices), ``ozaki<k>`` (gemm_fp64 with k slices for every
    product) or ``host64`` (the reference)."""

    name: str
    slices: int = 0  # gemm_fp64 slices for ozaki levels

    @property
    def fp32(self) -> bool:
        """An fp32 (low) level: fp32 purification and commutator."""
        return self.name.startswith("fp32")

    @property
    def eps(self) -> float:
        if self.fp32:
            return 2.0**-23
        if self.name == "host64":
            return 2.0**-53
        return slice_eps(self.slices)


FP32 = Level("fp32")
FP32P = Level("fp32p")
HOST64 = Level("host64")


def ozaki_level(k: int) -> Level:
    return Level(f"ozaki{k}", k)


def parse_level(name: str) -> Level:
    """``fp32``, ``fp32p``, ``host64`` or ``ozaki<k>``."""
    if name in ("fp32", "fp32p", "host64"):
        return Level(name)
    if name.startswith("ozaki") and name[len("ozaki") :].isdigit():
        return ozaki_level(int(name[len("ozaki") :]))
    raise ValueError(f"unknown level {name!r} (fp32, fp32p, host64, ozaki<k>)")


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------


def tril_index(n: int) -> torch.Tensor:
    """(n*n,) packed row of each (m, k): max(m,k)(max+1)/2 + min (pack_tril order)."""
    m = torch.arange(n).unsqueeze(1).expand(n, n)
    k = torch.arange(n).unsqueeze(0).expand(n, n)
    hi, lo = torch.maximum(m, k), torch.minimum(m, k)
    return (hi * (hi + 1) // 2 + lo).reshape(-1)


def pack_weighted(P: torch.Tensor) -> torch.Tensor:
    """(npair,) w P[m, k] over m >= k (w = 1 on the diagonal, 2 off it)."""
    n = P.shape[0]
    r = torch.tril_indices(n, n)
    w = torch.where(r[0] == r[1], 1.0, 2.0).to(P.dtype)
    return P[r[0], r[1]] * w


def occ_factor(P: torch.Tensor, rank: int) -> torch.Tensor:
    """L (n, rank) with L L^T = P for a PSD P of that rank: rank steps of
    pivoted Cholesky in host fp64 (O(n rank^2)). For the purified projector
    P = X P' X^T, rank = nocc reproduces P up to its distance from rank nocc."""
    P = P.to(HOST, F64)
    n = P.shape[0]
    L = torch.zeros(n, rank, dtype=F64)
    d = P.diagonal().clone()
    for k in range(rank):
        p = int(torch.argmax(d))
        if d[p] <= 0:
            break
        col = P[:, p] - L[:, :k] @ L[p, :k]
        L[:, k] = col / d[p].sqrt()
        d -= L[:, k] ** 2
        d[p] = 0.0
    return L


class DFJK:
    """Density-fitted J and K for D = 2 L L^T (L: n x r), two ways.

    - ``fp32``: trntensor.df_coulomb / df_exchange on packed fp32 B resident
      on the device while an fp32-J/K level runs (the library's NKI kernels
      there; aten on the CPU).
    - a GEMM route ``g`` (fp64-class or host64): aux-chunked products, so
      every product's operands stay under ``chunk_bytes``:
      d = B_c^T w(P), J = sum_c B_c d_c (packed); Y = L^T B_c (r, n w),
      K = 2 sum_c Y_c^T Y_c with Y_c regrouped to (r w, n).
    """

    def __init__(
        self, system: System, device: str, chunk_bytes: float, cache_bytes: float
    ):
        self.n = system.nao
        self.B = system.B
        npair, naux = self.B.shape
        n = self.n
        self.w = max(1, min(naux, int(chunk_bytes // (8 * n * n))))
        self.chunks = [(q0, min(naux, q0 + self.w)) for q0 in range(0, naux, self.w)]
        self.idx = tril_index(n)
        self._sq: dict[int, torch.Tensor] = {}
        self.cache_sq = 8 * n * n * naux <= cache_bytes
        self.device = torch.device(device)
        self._B32 = None
        self._Bc: list[torch.Tensor] | None = None

    def chunk(self, i: int) -> torch.Tensor:
        """Aux chunk i of B, (npair, w), contiguous (one host copy of B in
        all, made on first use when there is more than one chunk), so every
        gemm_fp64 operand is a dense matrix or its transpose."""
        if len(self.chunks) == 1:
            return self.B
        if self._Bc is None:
            self._Bc = [self.B[:, q0:q1].contiguous() for q0, q1 in self.chunks]
        return self._Bc[i]

    def B32(self):
        if self._B32 is None:
            self._B32 = dev32(self.B, self.device)
        return self._B32

    def release_fp32(self):
        """Drop the device fp32 copy of B; the next fp32 J/K uploads it again.
        It is resident only while an fp32-J/K level runs: gemm_fp64's J/K
        needs the device memory (at n_ao 970 the copy is 8.8 GB of a 24 GB
        logical core)."""
        if self._B32 is None:
            return
        self._B32 = None
        if self.device.type != "cpu":
            with contextlib.suppress(Exception):
                torch.accelerator.empty_cache()

    def _square(self, i: int, q0: int, q1: int) -> torch.Tensor:
        """B_c as (n, n w) with B_c[m, (nu, Q)] = B[pair(m, nu), q0 + Q]."""
        if i in self._sq:
            return self._sq[i]
        sq = self.chunk(i).index_select(0, self.idx).reshape(self.n, self.n * (q1 - q0))
        if self.cache_sq:
            self._sq[i] = sq
        return sq

    def jk_fp32(self, P: torch.Tensor, L: torch.Tensor):
        import trntensor

        B32 = self.B32()
        # D packed on the host: df_coulomb then needs no device gather and
        # returns packed J (unpacked on the host).
        Jp = trntensor.df_coulomb(B32, dev32(2.0 * pack_weighted(P), self.device))
        K = trntensor.df_exchange(B32, dev32(L, self.device), alpha=2.0)
        return host64(Jp)[self.idx].reshape(self.n, self.n), host64(K)

    def jk_gemm(self, P: torch.Tensor, L: torch.Tensor, g):
        n, r = self.n, L.shape[1]
        pw = (2.0 * pack_weighted(P)).unsqueeze(1)  # D = 2P
        Jp = torch.zeros(self.B.shape[0], 1, dtype=F64)
        K = torch.zeros(n, n, dtype=F64)
        Lt = L.T.contiguous()
        for i, (q0, q1) in enumerate(self.chunks):
            Bc = self.chunk(i)
            d = g(Bc.T, pw)  # (w, 1)
            Jp += g(Bc, d)  # (npair, 1)
            Y = g(Lt, self._square(i, q0, q1))  # (r, n w): Y[i, nu, Q]
            Ym = Y.reshape(r, n, q1 - q0).permute(0, 2, 1).reshape(r * (q1 - q0), n)
            K += g(Ym.T, Ym)
        J = Jp[:, 0][self.idx].reshape(n, n)
        return J, 2.0 * K


class DIIS:
    def __init__(self, space: int = 8):
        self.space = space
        self.F: list[torch.Tensor] = []
        self.e: list[torch.Tensor] = []

    def reset(self):
        self.F.clear()
        self.e.clear()

    def extrapolate(self, F: torch.Tensor, e: torch.Tensor, rdot) -> torch.Tensor:
        self.F.append(F)
        self.e.append(e)
        if len(self.F) > self.space:
            self.F.pop(0)
            self.e.pop(0)
        m = len(self.F)
        if m < 2:
            return F
        A = torch.zeros(m + 1, m + 1, dtype=F64)
        for i in range(m):
            for j in range(i + 1):
                A[i, j] = A[j, i] = rdot(self.e[i], self.e[j])
        A[m, :m] = A[:m, m] = -1.0
        rhs = torch.zeros(m + 1, dtype=F64)
        rhs[m] = -1.0
        c = torch.linalg.lstsq(A, rhs.unsqueeze(1)).solution[:m, 0]
        return sum(ci * Fi for ci, Fi in zip(c, self.F, strict=True))


def make_rdot(kind: str, device: str):
    """Reductions <a, b> as a Python float: host fp64, or the trnblas.fp64
    float-float dot (DWTimesDW on fp64 operands) on ``device``."""
    if kind == "host64":
        return lambda a, b: float(
            torch.dot(a.reshape(-1).to(F64), b.reshape(-1).to(F64))
        )
    import trnblas.fp64 as fp64

    dev = torch.device(device)

    def rdot(a, b):
        x = fp64.from_fp64(a.reshape(-1).to(HOST, F64), device=dev)
        y = fp64.from_fp64(b.reshape(-1).to(HOST, F64), device=dev)
        return float(fp64.dot(x, y))

    return rdot


class XC:
    """PySCF numint on the host, fp64: (Exc, Vxc, hybrid fraction) for D."""

    def __init__(self, mol, xc: str, grid_level: int):
        from pyscf import dft

        self.ni = dft.numint.NumInt()
        self.xc = xc
        omega, _, hyb = self.ni.rsh_and_hybrid_coeff(xc, spin=mol.spin)
        if omega != 0:
            raise NotImplementedError(
                f"range-separated functional {xc!r} is not supported here"
            )
        self.hyb = float(hyb)
        self.grids = dft.gen_grid.Grids(mol)
        self.grids.level = grid_level
        self.grids.build()
        self.mol = mol

    def __call__(self, D: torch.Tensor):
        _, exc, vxc = self.ni.nr_rks(self.mol, self.grids, self.xc, D.numpy())
        return float(exc), torch.from_numpy(vxc)


def inv_sqrt_host64(S: torch.Tensor) -> tuple[torch.Tensor, float]:
    """X = S^{-1/2} in host fp64 by trnsolver's fixed Newton-Schulz, with
    ns_cond from the spectrum bound (once per geometry, every mode)."""
    import trnsolver

    lam = torch.linalg.eigvalsh(S)  # O(n^3) once; picks a safe iteration schedule
    s = float(min(torch.linalg.matrix_norm(S), torch.linalg.matrix_norm(S, 1)))
    cond = 2.0 * s / float(lam[0])
    from trnsolver import matfun

    iters = matfun.ns_iteration_count(cond, 50.0 * torch.finfo(F64).eps, "minimax")
    X, _, _ = trnsolver.inv_sqrt_spd_ns(S, iters=iters, polynomial="minimax", cond=cond)
    res = float(torch.linalg.matrix_norm(X @ S @ X - torch.eye(S.shape[0], dtype=F64)))
    return X.to(F64), res


# ----------------------------------------------------------------------
# SCF
# ----------------------------------------------------------------------


@dataclass
class ModeResult:
    mode: str
    system: str
    nao: int
    naux: int
    nocc: int
    converged: bool
    stop: str
    iterations: int
    energy: float
    energy_ref: float | None
    energy_error: float | None
    energy_recheck: float | None
    setup_s: float  # minao guess Fock (host fp64), outside wall_s
    wall_s: float
    wall_warm_s: float
    dollars: float
    dollars_warm: float
    levels: dict
    switch_iter: int | None
    purify_iters: int
    stages: dict
    gemm: dict
    history: list = field(default_factory=list)

    def row(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "history"}


class SCF:
    def __init__(self, system: System, X: torch.Tensor, args, gemms: Gemms):
        self.sys = system
        self.X = X
        self.args = args
        self.gemms = gemms
        self.jk = DFJK(system, args.device, args.chunk_gb * 1e9, args.cache_gb * 1e9)
        self.rdot = make_rdot(args.reduction, args.device)
        self.xc = XC(system.mol, args.xc, args.grid_level) if args.xc else None
        self.hyb = self.xc.hyb if self.xc else 1.0
        self._route: dict[str, object] = {}
        self._initial = None
        self._sx: dict[str, torch.Tensor] = {}
        self._x32 = None  # fp32 X on the device, for --transforms device
        self.setup_s = 0.0

    # -- routes per level --------------------------------------------------
    def gemm(self, level: Level):
        if level.name not in self._route:
            if level.fp32:
                self._route[level.name] = self.gemms.fp32()
            elif level.name == "host64":
                self._route[level.name] = self.gemms.host64()
            else:
                self._route[level.name] = self.gemms.ozaki_k(level.slices)
        return self._route[level.name]

    # -- pieces ------------------------------------------------------------
    def fock(self, P, L, level: Level, t):
        """F, E for D = 2P at ``level``."""
        self.gemms.tag = "jk"
        with t("jk"):
            if level.name == "fp32":
                J, K = self.jk.jk_fp32(P, L)
            elif level.name == "fp32p":
                J, K = self.jk.jk_gemm(P, L, self.gemm(ozaki_level(8)))
            else:
                J, K = self.jk.jk_gemm(P, L, self.gemm(level))
        D = 2.0 * P
        exc, vxc = 0.0, 0.0
        if self.xc is not None:
            with t("xc"):
                exc, vxc = self.xc(D)
        with t("fock"):
            H = self.sys.H
            F = H + J - 0.5 * self.hyb * K + vxc
            G = J - 0.5 * self.hyb * K
            E = self.rdot(D, H) + 0.5 * self.rdot(D, G) + exc + self.sys.e_nuc
        return 0.5 * (F + F.T), E

    def commutator(self, F, P, level: Level):
        """e = X^T (F P S - S P F) X = M - M^T, M = X^T F P S X."""
        S, X = self.sys.S, self.X
        if level.name == "host64":
            M = X.T @ F @ P @ S @ X
        else:
            g = self.gemm(level)
            if level.name not in self._sx:  # S X is fixed: once per level and run
                self._sx[level.name] = g(S, X)
            FX = g(F, X)
            PSX = g(P, self._sx[level.name])
            M = g(FX.T, PSX)
        return M - M.T

    def density(self, F, level: Level, iters: int):
        """P (AO projector, fp64 host) and the purification report."""
        import trnsolver

        n_occ = self.sys.nocc
        if level.name == "host64":  # reference: eigh of X^T F X
            Fo = self.X.T @ F @ self.X
            _, U = torch.linalg.eigh(0.5 * (Fo + Fo.T))
            C = self.X @ U[:, :n_occ]
            return C @ C.T, None
        if level.fp32 and getattr(self.args, "transforms", "host64") == "device":
            # trnsolver's "auto" for fp32 F on a device with X given: F' and
            # P = X P' X^T in fp32 on the device, nothing on the host.
            if self._x32 is None:
                self._x32 = dev32(self.X, self.gemms.device)
            r = trnsolver.density_purification(
                dev32(F, self.gemms.device),
                X=self._x32,
                n_occ=n_occ,
                method="sp2",
                iters=iters,
                transforms="device",
            )
            P = host64(r.P)
        elif level.fp32:
            r = trnsolver.density_purification(
                dev32(F, self.gemms.device),
                X=self.X,
                n_occ=n_occ,
                method="sp2",
                iters=iters,
                transforms="host64",
            )
            Po = host64(r.P_orth)
            P = self.X @ Po @ self.X.T
        else:
            r = trnsolver.density_purification(
                F,
                X=self.X,
                n_occ=n_occ,
                method="sp2",
                iters=iters,
                precision=self.gemm(level),
                transforms="native",
            )
            P = host64(r.P)
        return 0.5 * (P + P.T), r

    # -- the loop ------------------------------------------------------------
    def initial(self):
        """(P, L, F, E) of the minao guess, J/K in host fp64; computed once."""
        if self._initial is None:
            t0 = time.perf_counter()
            P, L = self.guess()
            F, E = self.fock(P, L, HOST64, lambda name: contextlib.nullcontext())
            self._initial = (P, L, F, E)
            self.setup_s = time.perf_counter() - t0
        return self._initial

    def guess(self):
        """Initial (P, L): PySCF minao (natural-orbital factor, host fp64), or
        the core Hamiltonian's projector (host fp64 eigh). Setup, the same
        for every mode."""
        n_occ = self.sys.nocc
        X = self.X
        if self.args.guess == "minao" and self.sys.mol is not None:
            from pyscf import scf as pscf

            D0 = torch.from_numpy(pscf.RHF(self.sys.mol).get_init_guess(key="minao"))
            P0 = 0.5 * D0
            S = self.sys.S
            A = X.T @ S @ P0 @ S @ X
            w, U = torch.linalg.eigh(0.5 * (A + A.T))
            w = w.clamp_min(0.0)
            L = X @ (U * w.sqrt())
            return P0, L
        P, _ = self.density(self.sys.H, HOST64, 0)
        return P, occ_factor(P, n_occ)

    def warmup(self, names, deadline: float | None = None) -> dict[str, float]:
        """One iteration's products at each level, untimed: the commutator,
        a short purification and the J/K build. Their first calls compile
        the device kernels (gemm_fp64 per slice count and K, trntensor's DF
        kernels, the eager fp32 purification ops); the NEFF cache keeps them
        for the timed runs and for later processes. Seconds per level.

        The exchange factor has the SCF's shape, (n, nocc) from occ_factor,
        so the K products' kernel specializations are the ones the modes
        call. The minao guess's natural-orbital factor has n columns, and
        above 512 of them trntensor's fp32 df_exchange leaves its NKI route
        (trntensor#157)."""
        if self.args.guess == "minao" and self.sys.mol is not None:
            P, _, F, _ = self.initial()
            L = occ_factor(P, self.sys.nocc)
        else:
            P, L = self.guess()
            F, _ = self.fock(P, L, HOST64, lambda name: contextlib.nullcontext())
        out = {}
        for name in names:
            if deadline is not None and time.perf_counter() > deadline:
                print(f"  warm-up {name}: skipped, step budget spent", flush=True)
                continue
            level = parse_level(name)
            if level.name != "fp32":
                self.jk.release_fp32()
            t0 = time.perf_counter()
            self.commutator(F, P, level)
            self.density(F, level, self.args.min_purify_iters)
            self.fock(P, L, level, lambda name: contextlib.nullcontext())
            out[name] = round(time.perf_counter() - t0, 2)
            print(f"  warm-up {name}: {out[name]:.1f} s", flush=True)
        self.gemms.stats.clear()
        self._route.clear()
        self._sx.clear()
        return out

    def run(self, mode: str, e_ref: float | None = None) -> ModeResult:
        a = self.args
        minao = a.guess == "minao" and self.sys.mol is not None
        if minao:  # setup, outside the timing: the same start in every mode
            P0, L0, F0, E0 = self.initial()
        self.gemms.stats.clear()
        self._route.clear()
        self._sx.clear()
        stages: dict[str, float] = defaultdict(float)

        class _T:
            def __init__(self, name):
                self.name = name

            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                stages[self.name] += time.perf_counter() - self.t0

        t = _T
        hi = HOST64 if mode == "ref" else ozaki_level(8)
        lo = FP32P if a.lo_jk == "fp64" else FP32
        level = {"ref": HOST64, "a": hi, "b": lo, "c": lo, "fp32": lo}[mode]
        if level.name != "fp32":
            self.jk.release_fp32()
        etol, gtol = (a.ref_etol, a.ref_gtol) if mode == "ref" else (a.etol, a.gtol)
        max_iter = a.max_iter if mode != "ref" else max(a.max_iter, 100)
        diis = DIIS(a.diis_space)
        t_start = time.perf_counter()
        if minao:
            P, L, F, E = P0, L0, F0, E0
        else:  # core guess: the first Fock build runs at the mode's level, timed
            with t("guess"):
                P, L = self.guess()
            F, E = self.fock(P, L, level, t)
        hist = []
        levels: dict[str, int] = defaultdict(int)
        purify_iters = 0
        next_iters = {"fp32": a.purify_iters, "hi": a.purify_iters}
        switch_iter = None
        stop = "max_iter"
        converged = False
        E_prev = None
        dd_hist: list[float] = []
        r_prev = None
        last_iter_s = 0.0
        r_hist: list[tuple[str, float]] = []

        def stall_dd():  # fp32 floor: dD no longer halving over three iterations
            return len(dd_hist) >= 4 and dd_hist[-1] > 0.5 * dd_hist[-4]

        def stall_r(name):  # the last three residuals at this level, not halving
            rs = [r for lv, r in r_hist[-3:] if lv == name]
            return len(rs) == 3 and rs[-1] > 0.5 * rs[0]

        it = 0
        for it in range(1, max_iter + 1):
            if a.budget_s and time.perf_counter() - t_start + last_iter_s > a.budget_s:
                stop = "budget"
                it -= 1
                break
            t_it = time.perf_counter()
            # Precision of this iteration, from what the last one measured.
            if mode == "b" and level.fp32 and dd_hist:
                lo_done = stall_dd() or levels[lo.name] >= a.max_lo_iters
                if dd_hist[-1] < a.switch_dd or lo_done:
                    level, switch_iter = hi, it
            elif mode == "c" and r_prev is not None:
                # GEMM error target from the residual; fp32 while it is loose.
                target = a.c_factor * r_prev
                cand = lo if target > a.c_fp32_eps else ozaki_level(slices_for(target))
                lo_done = stall_dd() or levels[lo.name] >= a.max_lo_iters
                if level.fp32 and cand.fp32 and lo_done:
                    cand = ozaki_level(slices_for(a.c_factor * a.c_fp32_eps))
                if not level.fp32:
                    # The residual stopped falling at this level: one more slice.
                    k = max(cand.slices if not cand.fp32 else 0, level.slices)
                    k += 1 if stall_r(level.name) else 0
                    if r_prev < a.gtol:  # near convergence: the final precision
                        k = max(k, a.c_final_slices)
                    cand = ozaki_level(min(8, k))
                if not cand.fp32 and (level.fp32 or cand.slices > level.slices):
                    if level.fp32:
                        switch_iter = it
                    level = cand
            if switch_iter == it:
                self.jk.release_fp32()  # no fp32 J/K after the switch
                if a.diis_reset:
                    diis.reset()
                # First fp64-class purification: the fp32 count plus a margin.
                next_iters["hi"] = min(a.purify_iters, next_iters["fp32"] + 4)
            levels[level.name] += 1
            # DIIS on the current F, then the density from the extrapolated F.
            self.gemms.tag = "diis"
            with t("diis"):
                e = self.commutator(F, P, level)
                rnorm = float(e.abs().max())
                Fx = F if a.no_diis else diis.extrapolate(F, e, self.rdot)
            key = "fp32" if level.fp32 else "hi"
            self.gemms.tag = "density"
            with t("density"):
                P_new, rep = self.density(Fx, level, next_iters[key])
            pconv = None
            if rep is not None:
                purify_iters += rep.iters
                thr = 50.0 * self.sys.nao * max(level.eps, 2.0**-52)
                below = (host64(rep.history).abs() < thr).nonzero()
                pconv = int(below[0]) if len(below) else None
                margin = 6 if level.fp32 else 3
                next_iters[key] = (
                    a.purify_iters
                    if pconv is None
                    else min(a.purify_iters, max(a.min_purify_iters, pconv + margin))
                )
            with t("factor"):
                L = occ_factor(P_new, self.sys.nocc)
            dP = P_new - P
            dd = math.sqrt(max(self.rdot(dP, dP), 0.0)) / self.sys.nao
            dd_hist.append(dd)
            P = P_new
            F, E_new = self.fock(P, L, level, t)
            dE = E_new - (E if E_prev is None else E_prev)
            E_prev = E_new
            r_prev = rnorm
            r_hist.append((level.name, rnorm))
            last_iter_s = time.perf_counter() - t_it
            hist.append(
                dict(
                    it=it,
                    level=level.name,
                    E=E_new,
                    dE=dE,
                    r=rnorm,
                    dD=dd,
                    purify=None if rep is None else rep.iters,
                    purify_conv=pconv,
                    t=last_iter_s,
                )
            )
            if a.verbose:
                print(
                    f"  [{mode}] it {it:3d} {level.name:>7s} E {E_new:.12f} dE {dE:+.2e} "
                    f"r {rnorm:.2e} dD {dd:.2e} purify {hist[-1]['purify']} "
                    f"({pconv}) {last_iter_s:.2f}s",
                    flush=True,
                )
            final = (
                level.name == "host64"
                or (mode == "a")
                or (mode == "b" and not level.fp32)
                or (mode == "c" and not level.fp32 and level.slices >= a.c_final_slices)
            )
            if final and abs(dE) < etol and rnorm < gtol:
                converged, stop = True, "converged"
                E = E_new
                break
            if mode == "fp32" and it >= 10 and stall_dd():
                stop = "fp32 floor"
                E = E_new
                break
            E = E_new
        wall = time.perf_counter() - t_start
        self.jk.release_fp32()  # each mode uploads its own (in its first fp32 J/K)
        gemm: dict[str, dict] = defaultdict(dict)
        for (route, tag), (calls, sec) in sorted(self.gemms.stats.items()):
            gemm[route][tag] = {"calls": calls, "s": round(sec, 4)}
        gemm = dict(gemm)
        # Compile-excluded estimate: the first iteration at each level pays
        # its kernels' first-call compiles (NEFF cache cold); replace it by
        # the median of that level's other iterations.
        warm = wall
        for name in levels:
            ts = [h["t"] for h in hist if h["level"] == name]
            if len(ts) >= 2:
                rest = sorted(ts[1:])
                warm -= max(0.0, ts[0] - rest[len(rest) // 2])
        recheck = None
        if a.recheck == "on" or (a.recheck == "auto" and self.sys.nao <= 400):
            if mode != "ref":
                _, recheck = self.fock(P, occ_factor(P, self.sys.nocc), HOST64, _T)
        return ModeResult(
            mode=mode,
            system=self.sys.name,
            nao=self.sys.nao,
            naux=self.sys.naux,
            nocc=self.sys.nocc,
            converged=converged,
            stop=stop,
            iterations=it,
            energy=E,
            energy_ref=e_ref,
            energy_error=None if e_ref is None else E - e_ref,
            energy_recheck=recheck,
            setup_s=self.setup_s if minao else 0.0,
            wall_s=wall,
            wall_warm_s=warm,
            dollars=wall * a.rate_per_day / 86400.0,
            dollars_warm=warm * a.rate_per_day / 86400.0,
            levels=dict(levels),
            switch_iter=switch_iter,
            purify_iters=purify_iters,
            stages={k: round(v, 4) for k, v in stages.items()},
            gemm=gemm,
            history=hist,
        )


def pyscf_energy(system: System, xc: str | None, grid_level: int) -> float | None:
    """PySCF's DF-RHF / DF-RKS energy on the same cderi (a cross-check)."""
    if system.mol is None:
        return None
    from pyscf import dft, lib, scf

    if xc:
        mf = dft.RKS(system.mol).density_fit(auxbasis=system.auxbasis)
        mf.xc = xc
        mf.grids.level = grid_level
    else:
        mf = scf.RHF(system.mol).density_fit(auxbasis=system.auxbasis)
    mf.with_df._cderi = lib.transpose(system.B.numpy())
    mf.conv_tol = 1e-12
    mf.verbose = 0
    return float(mf.kernel())


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--system", default="pyscf:water")
    ap.add_argument("--modes", nargs="+", default=["a", "b", "c"], choices=MODES)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--ozaki",
        default=None,
        choices=("native", "emulate"),
        help="fp64-class products: trnblas.gemm_fp64 (native; default on a device) or "
        "trnblas.ozaki.reference_gemm (emulate; default on the CPU)",
    )
    ap.add_argument(
        "--xc", default=None, help="DF-RKS functional (PySCF name), e.g. b3lyp"
    )
    ap.add_argument("--grid-level", type=int, default=3)
    ap.add_argument("--guess", default="minao", choices=("minao", "core"))
    ap.add_argument("--reduction", default="host64", choices=("host64", "ff"))
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument(
        "--etol", type=float, default=1e-10, help="|dE| at convergence (Ha)"
    )
    ap.add_argument(
        "--gtol", type=float, default=1e-6, help="max |X^T [F,PS] X| at convergence"
    )
    ap.add_argument("--ref-etol", type=float, default=1e-12)
    ap.add_argument("--ref-gtol", type=float, default=1e-9)
    ap.add_argument(
        "--purify-iters", type=int, default=80, help="SP2 iterations, first call"
    )
    ap.add_argument("--min-purify-iters", type=int, default=20)
    ap.add_argument(
        "--switch-dd", type=float, default=1e-6, help="mode b: rms dD to switch"
    )
    ap.add_argument(
        "--lo-jk",
        default="fp32",
        choices=("fp32", "fp64"),
        help="J/K in the fp32 stage of b, c, fp32: trntensor fp32, or gemm_fp64 (8 slices)",
    )
    ap.add_argument(
        "--max-lo-iters", type=int, default=20, help="b, c: most fp32 iterations"
    )
    ap.add_argument(
        "--c-factor", type=float, default=1e-2, help="c: GEMM eps = factor * r"
    )
    ap.add_argument(
        "--c-fp32-eps", type=float, default=1e-6, help="c: fp32 while eps above"
    )
    ap.add_argument(
        "--c-final-slices", type=int, default=7, help="c: slices for convergence"
    )
    ap.add_argument(
        "--transforms",
        default="host64",
        choices=("host64", "device"),
        help="fp32 SP2 stage: X^T F X and X P' X^T in host fp64 (host64), or fp32 on "
        "the device (device: trnsolver's default for a device F)",
    )
    ap.add_argument("--diis-space", type=int, default=8)
    ap.add_argument("--no-diis", action="store_true")
    ap.add_argument(
        "--no-diis-reset",
        dest="diis_reset",
        action="store_false",
        help="keep the fp32 DIIS history at the switch",
    )
    ap.add_argument(
        "--chunk-gb", type=float, default=1.0, help="J/K aux chunk operand size"
    )
    ap.add_argument(
        "--cache-gb", type=float, default=8.0, help="keep unpacked B up to this"
    )
    ap.add_argument("--budget-s", type=float, default=1080.0, help="per mode; 0 = none")
    ap.add_argument(
        "--step-budget-s",
        type=float,
        default=0.0,
        help="whole run (build, reference, every mode); modes stop or are skipped to fit",
    )
    ap.add_argument("--recheck", default="auto", choices=("auto", "on", "off"))
    ap.add_argument(
        "--ref-energy", type=float, default=None, help="skip the reference SCF"
    )
    ap.add_argument("--no-ref", action="store_true", help="no reference SCF")
    ap.add_argument(
        "--pyscf-check", action="store_true", help="also run PySCF's DF-SCF"
    )
    ap.add_argument(
        "--cache-dir", default=None, help="cache PySCF integrals (and reference)"
    )
    ap.add_argument("--rate-per-day", type=float, default=RATE_PER_DAY)
    ap.add_argument("--json", default=None, help="append one JSON line per mode")
    ap.add_argument(
        "--history", action="store_true", help="include per-iteration rows in JSON"
    )
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument(
        "--warmup",
        action="store_true",
        help="before the modes, one untimed iteration's products at each --warmup-levels "
        "level (compiles the device kernels)",
    )
    ap.add_argument(
        "--warmup-only",
        action="store_true",
        help="build, warm up (no reference), run no mode: the compile step of a window",
    )
    ap.add_argument(
        "--warmup-levels",
        nargs="+",
        default=["fp32", "ozaki8", "ozaki7", "ozaki6", "ozaki5", "ozaki4"],
        help="levels to warm up, in order (a and b need fp32 and ozaki8; c also 4-7)",
    )
    ap.add_argument(
        "--ref-only",
        action="store_true",
        help="build (and cache) the integrals and the reference, run no mode",
    )
    ap.add_argument(
        "--summarize",
        nargs="+",
        default=None,
        metavar="JSONL",
        help="print a table of earlier --json runs (and the a / b, a / c ratios); run nothing",
    )
    return ap


def table(rows: list[ModeResult]) -> str:
    head = (
        "| mode | converged | iters | levels (switch) | E (Ha) | E err (Ha) | wall (s) "
        "| warm (s) | $ / SCF | gemm_fp64 calls |"
    )
    out = [head, "|" + "---|" * 10]
    for r in rows:
        lv = ", ".join(f"{k} {v}" for k, v in r.levels.items())
        if r.switch_iter:
            lv += f" (at {r.switch_iter})"
        err = "-" if r.energy_error is None else f"{r.energy_error:+.1e}"
        oz = sum(
            c["calls"]
            for k, v in r.gemm.items()
            if k.startswith("ozaki")
            for c in v.values()
        )
        out.append(
            f"| {r.mode} | {'yes' if r.converged else r.stop} | {r.iterations} | {lv} | "
            f"{r.energy:.10f} | {err} | {r.wall_s:.2f} | {r.wall_warm_s:.2f} | {r.dollars:.4f} | {oz} |"
        )
    return "\n".join(out)


def reference_energy(sysm, X, args) -> float:
    path = None
    if args.cache_dir:
        tag = sysm.name.replace(":", "_").replace("@", "_") + (
            f"-{args.xc}" if args.xc else ""
        )
        os.makedirs(args.cache_dir, exist_ok=True)
        path = os.path.join(args.cache_dir, tag + ".ref.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)["energy"]
    ref_args = argparse.Namespace(
        **{**vars(args), "device": "cpu", "reduction": "host64", "budget_s": 0.0}
    )
    ref = SCF(sysm, X, ref_args, Gemms("cpu", "native")).run("ref")
    if not ref.converged:
        raise RuntimeError(
            f"reference SCF did not converge ({ref.stop}, {ref.iterations} its)"
        )
    if path:
        with open(path, "w") as f:
            json.dump({"energy": ref.energy, "iterations": ref.iterations}, f)
    return ref.energy


def ozaki_counts(gemm: dict) -> tuple[dict[int, int], int]:
    """gemm_fp64 calls by slice count, and the bf16 slice GEMMs they imply
    (k (k + 1) / 2 per call: the Tensor Engine work, as opposed to the
    per-call overhead the call count tracks)."""
    calls: dict[int, int] = defaultdict(int)
    for route, tags in gemm.items():
        if route.startswith("ozaki"):
            calls[int(route[len("ozaki") :])] += sum(c["calls"] for c in tags.values())
    return dict(calls), sum(n * k * (k + 1) // 2 for k, n in calls.items())


def lo_cell(r: dict) -> str:
    """The summary's "lo J/K" cell: the fp32 stage's J/K, and its transforms
    when they are not the default host64."""
    if r["mode"] == "a":
        return "-"
    tf = r.get("transforms", "host64")
    return r.get("lo_jk", "fp32") + ("" if tf == "host64" else f", {tf} transforms")


def summarize(paths) -> str:
    """Markdown table of --json rows, with ratios against mode a of the same
    system, functional and device: warm wall time (a / mode), and
    gemm_fp64 calls and bf16 slice GEMMs (mode / a)."""
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    warm_rows = [r for r in rows if r["mode"] == "warmup"]
    rows = [r for r in rows if r["mode"] != "warmup"]

    def key(r):
        return (r["system"], r.get("xc"), r.get("device"))

    base = {key(r): r for r in rows if r["mode"] == "a" and r["converged"]}
    out = [
        "| system | n_ao | naux | xc | device | mode | lo J/K | converged | iters | levels "
        "| E err (Ha) | wall (s) | warm (s) | $ / SCF (warm) | a / mode (warm time) "
        "| gemm_fp64 calls (8/7/6/5 slices) | calls / a | slice GEMMs / a |",
        "|" + "---|" * 18,
    ]
    for r in rows:
        a = base.get(key(r))
        calls, prods = ozaki_counts(r["gemm"])
        ratio = c_ratio = p_ratio = "-"
        if a:
            a_calls, a_prods = ozaki_counts(a["gemm"])
            if r["converged"] and r["wall_warm_s"] > 0:
                ratio = f"{a['wall_warm_s'] / r['wall_warm_s']:.2f}"
            if calls and a_prods:
                c_ratio = f"{sum(calls.values()) / sum(a_calls.values()):.2f}"
                p_ratio = f"{prods / a_prods:.2f}"
        err = "-" if r["energy_error"] is None else f"{r['energy_error']:+.1e}"
        lv = ", ".join(f"{k} {v}" for k, v in r["levels"].items())
        split = " / ".join(str(calls.get(k, 0)) for k in (8, 7, 6, 5))
        out.append(
            f"| {r['system']} | {r['nao']} | {r['naux']} | {r.get('xc') or 'HF'} "
            f"| {r.get('device', '-')} | {r['mode']} "
            f"| {lo_cell(r)} "
            f"| {'yes' if r['converged'] else r['stop']} | {r['iterations']} | {lv} | {err} "
            f"| {r['wall_s']:.1f} | {r['wall_warm_s']:.1f} | {r['dollars_warm']:.4f} | {ratio} "
            f"| {sum(calls.values())} ({split}) | {c_ratio} | {p_ratio} |"
        )
    for r in warm_rows:
        lv = ", ".join(f"{k} {v:.0f} s" for k, v in r["warmup"].items())
        out.append(f"\nwarm-up (compile) {r['system']} on {r.get('device')}: {lv}")
    return "\n".join(out)


@contextlib.contextmanager
def library_backends(device: str):
    """On the CPU, trnblas / trnsolver / trntensor on their pytorch backends,
    so a run on a Trainium box's host never uploads host tensors to a
    NeuronCore; restored afterwards. On a device, the libraries' ``auto``."""
    if device != "cpu":
        yield
        return
    import trnblas
    import trnsolver
    import trntensor

    libs = (trnblas, trnsolver, trntensor)
    saved = [lib.get_backend() for lib in libs]
    for lib in libs:
        lib.set_backend("pytorch")
    try:
        yield
    finally:
        for lib, b in zip(libs, saved, strict=True):
            lib.set_backend(b)


def main(argv=None) -> list[ModeResult]:
    args = parser().parse_args(argv)
    if args.summarize:
        print(summarize(args.summarize))
        return []
    with library_backends(args.device):
        return _main(args)


def _main(args) -> list[ModeResult]:
    t_step = time.perf_counter()
    budget0 = args.budget_s
    if args.ozaki is None:
        args.ozaki = "emulate" if args.device == "cpu" else "native"
    torch.manual_seed(0)
    sysm = make_system(args.system, args.cache_dir)
    print(
        f"{sysm.name}: n_ao {sysm.nao}, naux {sysm.naux}, nocc {sysm.nocc}"
        f"{', ' + args.xc if args.xc else ''} (build {sysm.build_s:.1f} s)",
        flush=True,
    )
    t0 = time.perf_counter()
    X, xres = inv_sqrt_host64(sysm.S)
    print(
        f"X = S^-1/2 (host fp64 Newton-Schulz): ||X S X - I||_F {xres:.1e}, {time.perf_counter() - t0:.2f} s"
    )
    e_ref = args.ref_energy
    if e_ref is None and not args.no_ref and not args.warmup_only:
        t0 = time.perf_counter()
        e_ref = reference_energy(sysm, X, args)
        print(
            f"reference (host fp64, eigh): E {e_ref:.12f} ({time.perf_counter() - t0:.1f} s)"
        )
    if args.pyscf_check:
        e_py = pyscf_energy(sysm, args.xc, args.grid_level)
        if e_py is not None:
            diff = "" if e_ref is None else f", reference - PySCF {e_ref - e_py:+.1e}"
            print(f"PySCF DF-{'RKS' if args.xc else 'RHF'}: E {e_py:.12f}{diff}")
    if args.ref_only:
        return []
    if args.device != "cpu" and args.ozaki == "native":
        from trnblas.nki import dispatch as tbd

        route = tbd._ozaki_route()
        print(f"trnblas.gemm_fp64 route: {route}", flush=True)
        if route != "kernel":
            print(
                "WARNING: gemm_fp64 runs as host fp64 matmul here; mode a/b/c times are not device times"
            )
    gemms = Gemms(args.device, args.ozaki)
    scf = SCF(sysm, X, args, gemms)
    warm = {}
    if args.warmup or args.warmup_only:
        deadline = t_step + args.step_budget_s - 30.0 if args.step_budget_s else None
        print("warm-up:", flush=True)
        warm = scf.warmup(args.warmup_levels, deadline)
        if args.json and args.warmup_only:
            with open(args.json, "a") as f:
                row = dict(
                    mode="warmup",
                    system=sysm.name,
                    nao=sysm.nao,
                    naux=sysm.naux,
                    device=args.device,
                    xc=args.xc,
                    warmup=warm,
                    torch=torch.__version__,
                )
                f.write(json.dumps(row) + "\n")
    if args.warmup_only:
        return []
    rows = []
    for mode in args.modes:
        if (
            args.step_budget_s
        ):  # what is left of the step, less a margin to write results
            left = args.step_budget_s - (time.perf_counter() - t_step) - 30.0
            if left <= 0:
                print(f"mode {mode}: skipped, step budget spent", flush=True)
                continue
            scf.args.budget_s = min(budget0, left) if budget0 else left
        print(f"mode {mode}:", flush=True)
        r = scf.run(mode, e_ref)
        rows.append(r)
        err = "" if r.energy_error is None else f", E err {r.energy_error:+.1e}"
        print(
            f"  {r.stop} in {r.iterations} its{err}, {r.wall_s:.2f} s, ${r.dollars:.4f}, "
            f"levels {r.levels}, gemm {r.gemm}",
            flush=True,
        )
        if args.json:
            row = r.row()
            row.update(
                device=args.device,
                ozaki=args.ozaki,
                xc=args.xc,
                reduction=args.reduction,
                lo_jk=args.lo_jk,
                transforms=args.transforms,
                warmup=warm,
                switch_dd=args.switch_dd,
                c_factor=args.c_factor,
                torch=torch.__version__,
            )
            if args.history:
                row["history"] = r.history
            with open(args.json, "a") as f:
                f.write(json.dumps(row) + "\n")
    print()
    print(table(rows))
    return rows


if __name__ == "__main__":
    main()
