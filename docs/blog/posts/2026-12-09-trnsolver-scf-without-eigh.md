---
date: 2026-12-09
categories: [Deep dive, trnsolver]
comments: true
---

# trnsolver: SCF without an eigensolver, the density from matrix products alone

trnsolver 0.26.0 adds `density_purification`, which builds the SCF density matrix from the Fock and overlap matrices using only matrix products. On one Trn2 logical core, on synthetic SCF-like problems, a density step takes 0.093 s at n = 2048 and 0.231 s at n = 3508. That is 29.9× and 53.5× faster than fp64 `eigh` on the host's two pinned vCPUs. The density is fp32, with 3.65× and 5.5× the energy error of doing the basis transforms in host fp64. That was the first default, and it was only 2.8× faster than `eigh`. The design swaps an algorithm that doesn't map to the hardware for one made only of the hardware's native op. This post is for anyone running SCF or DFT on Trainium.

<!-- more -->

!!! note "Code status"
    `density_purification` is released in [trnsolver 0.26.0](https://github.com/trnsci/trnsolver/releases/tag/v0.26.0) ([trnsolver#154](https://github.com/trnsci/trnsolver/pull/154), the first slice of [#149](https://github.com/trnsci/trnsolver/issues/149)). Window 10 ran the PR head `a29feb3` (0.26.0's `matfun.py` and bench script) with trnblas 0.16.0. Hardware: a trn2.3xlarge on public Neuron SDK 2.33.1 (neuronx-cc 2.28.7631, torch-neuronx 2.14.3.0.1, NKI 0.7.0), one logical core at LNC=2, and the host pinned to 2 vCPUs with `OMP_NUM_THREADS=2`. Windows 8 and 9 used the same SDK and pinning. The window-10 sp2 / gapped rows at n = 2048 and 3508 are quiet, from an exclusive whole-chip block ([re-time](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7513657415)). The other rows ran while other jobs used the chip's other cores ([device check](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7482505396)), where host `eigh` was 5–10% slower. The problems are synthetic (`scripts/bench_purification.py`, κ(S) = 1e4), and host `eigh` is fp64 `torch.linalg.eigh` of S, then of XᵀFX.

!!! note "Update, 2026-12-15 (Trn2 windows 10.5 and 11, SDK 2.34)"
    - **The host is still the device's eigensolver.** On SDK 2.34, `torch.linalg.eigh` and `cholesky` on a `neuron` tensor run as host fallbacks, float32 included. Only `solve_triangular` and matrix products run on the device ([trnsolver#98](https://github.com/trnsci/trnsolver/issues/98#issuecomment-7673258401)).
    - **The staged SCF now runs to alkane40 (970 AOs).** Its fp32 stage is SP2 with `transforms="host64"`, run until the rms density change falls below 1e-6, followed by fp64-class iterations. That is 2.05×, 2.13× and 1.74× cheaper than fp64-class throughout at alkane20, 30 and 40 (trnblas 0.19.0). Each energy is within 1.1e-11 Ha of the reference ([results](https://github.com/trnsci/trnblas/pull/175#issuecomment-7718667001)).
    - **Still open on [#196](https://github.com/trnsci/trnsci/pull/196):** the re-run on the `device` default, and a real SCF at n ≥ 2048.

## The problem

Each SCF iteration needs the density P from the Fock matrix F and the overlap S. The textbook route, cuSOLVER's `syevd` on a GPU, orthonormalizes with X = S⁻¹ᐟ², diagonalizes F′ = XᵀFX and builds P from the n_occ lowest eigenvectors. Every eigenvector gets computed to build one projector.

On Trn2 that route runs on the host, for reasons earlier posts measured:

- Householder tridiagonalization is n − 2 dependent BLAS-2 steps. Batched on the device, it lost to CPU LAPACK by 6–17× ([Jacobi on hardware](2026-10-31-trnsolver-jacobi-on-hardware.md)).
- The tridiagonal solve is a convergence loop. With no loop higher-order op in the Neuron FxImporter, it either syncs with the host every iteration or can't be traced, and `torch.linalg.eigh` on a `neuron` tensor runs on the host ([compile and eigh](2026-10-27-trnsolver-compile-and-eigh.md)).
- trnsolver's device Jacobi wins only when a batch of matrices with n ≤ 128 fills the tile. An SCF has one large matrix.
- At 3508 AOs, the first-call compiles around the solve outlasted two 14.5-minute slots, and the solve went back to host LAPACK at about 15 s per iteration ([3508 ladder](2026-11-05-dfmp2-ladder-3508.md)).

`occupied_subspace`, used in the [fp32-floor post's](2026-11-08-dfmp2-fp32-floor.md) 3508-AO run, keeps a Chebyshev filter on the device, but each pass ends in a float64 Rayleigh–Ritz on the host.

## What the architecture suggests

An SCF doesn't need the eigenvectors. It needs the projector onto the occupied ones, which is a step function of F′: 1 below the gap and 0 above. A matrix polynomial can approximate a step function, and a matrix polynomial is products accumulated in fp32 PSUM over 128-partition tiles. That is the operation the Tensor Engine is built for.

SP2 (Niklasson 2002) uses the simplest polynomials there are. It maps the spectrum of F′ into [0, 1], reversed, then at each step replaces P with P² (pulling eigenvalues toward 0) or 2P − P² (toward 1), whichever trace is closer to n_occ.

The [compile-and-eigh post](2026-10-27-trnsolver-compile-and-eigh.md) drew the line that matters under Trainium's compile model: does the data decide which values move, or how many times a loop runs? Purification keeps every decision on the first side. The choice of P² or 2P − P² is a `torch.where` on 0-d tensors. The iteration count is fixed before the loop starts; the bench uses 50 at gap 0.5 and 75 at gap 1e-2. Shapes never change, and nothing syncs with the host inside the loop. That is rule 4 of the [architecture-native epic](https://github.com/trnsci/trnsci/issues/176): fixed shapes and counts make one static schedule.

It is the move the [fp64 GEMM post](2026-11-10-trnblas-fp64-ozaki.md) made for missing fp64 units, rebuilding fp64 GEMM from bf16 matmuls that PSUM sums exactly. Here what's missing is an eigensolver that fits the tile.

```mermaid
flowchart LR
  subgraph E["host eigh (the bench's reference)"]
    direction TB
    e1["F on the device"] -->|download| e2["host fp64: eigh(S), X = S⁻¹ᐟ²<br/>(once per geometry in a real SCF;<br/>the bench times it every call)"]
    e2 --> e3["host fp64: eigh(XᵀFX)<br/>all n eigenvectors"]
    e3 --> e4["P = C_occ C_occᵀ"] -->|upload| e5["next Fock build"]
  end
  subgraph D["density_purification, device transforms"]
    direction TB
    d0["once per geometry:<br/>device Newton–Schulz X,<br/>host fp64 X ← X(I − R/2)"] --> d1["F′ = XᵀFX: 2 products"]
    d1 --> d2["SP2, fixed count (50 at gap 0.5):<br/>P² on TensorE, two traces,<br/>torch.where picks P² or 2P − P²"]
    d2 --> d3["P = X P′ Xᵀ: 2 products"] --> d4["energy: n fp32 row sums<br/>to the host, summed in fp64"]
  end
```

The price is 50 to 75 n³ products per call, far more arithmetic than `eigh`. None of it is new to chemistry: canonical purification is Palser–Manolopoulos 1998, and a DFT run on TPUs ([arXiv 2202.01255](https://arxiv.org/abs/2202.01255)) ran 9 fp32 purification iterations, then 7 fp64-emulated ones.

## The approach

**X = S⁻¹ᐟ² by a fixed Newton–Schulz, corrected once on the host.** Coupled Newton–Schulz is products too. Minimax "Polar Express" first steps ([arXiv 2505.16932](https://arxiv.org/abs/2505.16932)) halve its iteration count (13 against 24 at κ = 1e6), and `ns_iteration_count` fixes the count from a condition bound. In fp32 it leaves R = XᵀSX − I at 2e-5 to 3e-4 (CPU, κ(S) = 1e4), and that residual cost the all-fp32 mode three digits of energy (below). The `device` mode corrects X once in host fp64, X ← X(I − R/2), which leaves exactly −¾R² + ¼R³. One correction reaches 7e-10 to 3e-7, below the ~4e-7 that rounding X back to fp32 adds, for about five host n³ products against about 33 for a host Newton–Schulz.

**Purification.** SP2 is one product per iteration, canonical (Palser–Manolopoulos) two, with Gershgorin spectral bounds. SP2 is the device choice: in fp64 it converges in 35–42 iterations at gap 0.5 from n = 64 to 2048, while canonical didn't converge in 150 iterations at n = 2048, gap 1e-6.

**`transforms=`** picks where the work around the loop runs:

| mode | X = S⁻¹ᐟ² | F′ = XᵀFX and P = XP′Xᵀ | loop |
|---|---|---|---|
| `"device"` (default for fp32 F on a device) | device Newton–Schulz, one host fp64 correction | fp32, device | fp32, device |
| `"host64"` (opt-in) | host fp64 Newton–Schulz | fp64, host | fp32, device |
| `"native"` | device Newton–Schulz, uncorrected | fp32, device | fp32, device |

**X once per geometry.** An SCF passes S on its first call and `X=result.X` after that, leaving the energy's last sum as the only host work.

**The deliberate tradeoff is fp32 transforms.** At n = 2048, `host64`'s energy error is 3.37e-5 Ha against 1.23e-4 for `device`, but a `host64` call takes 0.948 s against 0.093 s. Transforms through `trnblas.gemm_fp64` on the device were rejected: the [staged SCF](https://github.com/trnsci/trnsci/pull/196) found `gemm_fp64`'s cost dominated by per-call overhead, per-block compiles (1–1.6 h per precision level at 490 AOs) and NEFF loads (270–500 s per level), for accuracy that a staged SCF's final fp64-class iterations supply anyway.

## Implementation

The SP2 loop, from [`trnsolver/matfun.py` at v0.26.0](https://github.com/trnsci/trnsolver/blob/v0.26.0/trnsolver/matfun.py) (docstring dropped):

```python
def _sp2(Fo, n_occ, iters, gemm_k, emin, emax):
    m = Fo.shape[-1]
    eye = torch.eye(m, dtype=Fo.dtype, device=Fo.device)
    P = (emax * eye - Fo) / (emax - emin)
    hist = []
    for k in range(iters):
        P2 = gemm_k(k)(P, P)
        tr = torch.diagonal(P).sum()
        tr2 = torch.diagonal(P2).sum()
        hist.append(tr - tr2)
        square = (tr2 - n_occ).abs() < (2.0 * tr - tr2 - n_occ).abs()
        P = _sym(torch.where(square, P2, 2.0 * P - P2))
    return P, hist
```

The host fp64 correction of X, once per geometry:

```python
def _orth_refine64(X: torch.Tensor, S64: torch.Tensor, tol: float):
    m = X.shape[-1]
    eye = torch.eye(m, dtype=X.dtype)
    for step in range(_REFINE_STEPS + 1):
        R = _sym(X.mT @ (S64 @ X)) - eye
        res = float(torch.linalg.norm(R) / math.sqrt(m))
        if not res < _REFINE_START_MAX:  # also nan / inf
            return X, res, -1
        if res <= tol or step == _REFINE_STEPS:
            return X, res, step
        X = X - 0.5 * (X @ R)
    raise AssertionError("unreachable")
```

The SCF pattern, from the docstring:

```python
r = density_purification(F, S64, n_occ=n_occ, method="sp2")
X = r.X  # on F's device, in F's dtype
while not converged:
    F = fock(r.P)
    r = density_purification(F, X=X, n_occ=n_occ, method="sp2")
```

`gemm_k(k)` is the `precision=` hook: a staged schedule routes each iteration's product through fp32 or `trnblas.gemm_fp64` without changing the loop. The products are eager aten matmuls; there is no NKI kernel yet.

## What didn't work

**Timing the loop and calling it the library.** Window 8's headline had the fp32 SP2 loop 3.2–53× faster than host `eigh` from n = 512 to 3508 ([results](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7205445508)). The bench arm behind it, `fp32orth`, built X and F′ in host fp64 from fp64 F and left them out of the time. The PR's first default, `host64`, did that work on every call. On a quiet chip in window 9 it was only 2.8× faster than `eigh` end to end at 2048 and 3508 ([results](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7256887182), [quiet re-time](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7283737716)). At 3508, 3.9 of its 4.2 s went to four fp64 products on two host threads while the Tensor Engine waited, and its first call, with host Newton–Schulz, took 34.45 s against 12.0 s for `eigh`. The PR was [held](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7310459181).

**Blaming the wrong fp32 step.** The all-device `native` mode lost three digits of energy: 2.9e-3 to 3.2e-3 Ha, against 7e-6 to 1e-5 for `fp32orth`. The fp32 transforms looked guilty, hence `host64`. But on the CPU at n = 1024, native's fp32 X with float64 transforms was just as far off: 6.8e-3 against 6.8e-3 Ha ([analysis](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7462350883)). The error was in X's orthonormality, a per-geometry quantity, so one host correction removes it and the transforms stay on the device.

**Rounding the energy before comparing it.** Summed in fp32, the energy trace was rounded to fp32's spacing at |E|: 6e-5 Ha at |E| = 600 and 1.2e-4 Ha at 1200, the size of the errors under comparison. It is now summed in float64.

**fp64-class purification.** With every product through `gemm_fp64`, window 8 reached E rel ≤ 4e-15 at 30–90× slower than host `eigh`: about 0.9 s per GEMM at 2048, mostly per-call overhead, on a trnblas that still combined on the host.

**Compiling the loop.** `torch.compile(backend="neuron", fullgraph=True)` traces the fixed loop to one unrolled graph. It paid only at n ≤ 1024, and the cold compiles at 2048 and 3508 ran past 19 minutes for no gain (table below), so `density_purification` stays eager. The upstream ask is the compile-and-eigh post's: a loop higher-order op (`scan`, `while_loop`) in the Neuron FxImporter, so that a fixed 50-step loop compiles one step.

**Fit.** Purification suits Trn2 where the products are big. At n ≥ 2048 a `device` call costs about what the loop alone does (0.093 against 0.092 s at 2048). Host `eigh` is still the right call in these cases:

| limit | evidence | so |
|---|---|---|
| small n | n = 1024, shared chip: 1.6–6.0× per call; first call 0.27–0.43 s against `eigh`'s 0.385–0.405 s | at n ≤ 1024, compile the loop or keep `eigh` |
| the fp32 energy depends on the GEMM ([#164](https://github.com/trnsci/trnsolver/issues/164)) | CPU test of `device`: E rel 9.09e-7 (canonical) / 6.00e-7 (sp2) on the trn2 host's AVX-512 MKL, 3.5e-8 / 9.7e-8 on Apple M-series; bound widened from 5e-7 to 2e-6, about 17 fp32 ulps ([#165](https://github.com/trnsci/trnsolver/pull/165)). fp32 TensorE products are [correctly rounded about 75% of the time](2026-11-25-trainium-arithmetic.md) | test host-fp32 tolerances on x86 as well as arm64, and build host references at one thread or under `MKL_CBWR` ([window-10 summary](https://github.com/trnsci/trnsci/issues/35#issuecomment-7540324802)) |
| a fixed count is a bet | under `MKL_CBWR=COMPATIBLE`, sp2 at its fixed gapped count missed idempotency, 2.71e-3 against 1e-3 (canonical passed); on the device sp2 met the bench's threshold at iteration 37–40 of 50 | a few extra iterations or an idempotency-checked stop, a #149 design question open on #164 |
| no orbitals | the staged SCF builds exchange from a pivoted Cholesky factor of P on the host | anything that needs orbitals or orbital energies needs an eigensolver |
| the baseline flatters the device | the host column runs `eigh(S)` every call; the host has 2 vCPUs | window 8 estimated that only about half the host time is avoided per iteration, and that a full socket shrinks the ratios by roughly 5–6×; neither is measured |

The limit that matters most: an fp32 density is an fp32 density. At 2048 and 3508 the energy is off by 1.2e-4 and 3.0e-4 Ha, on an |E| of about 1200 at 2048. The staged SCF showed where that is enough, on real molecules from water to 490 AOs in window 9. All in fp32, J/K included, an SCF stalls 3.5e-6 to 8.9e-5 Ha from the fp64 answer. With fp32 SP2 until the density change drops below 1e-5, then fp64-class products, it converges within 3.6e-12 Ha at 490 AOs, 1.76× cheaper than fp64-class throughout; its fp32 iterations took 0.10–0.13 s against 5.3–5.4 s. That run's fp32 stage used `host64`. Its re-run on the `device` default, planned for window 10.5, is open on [#196](https://github.com/trnsci/trnsci/pull/196), and no real SCF at n ≥ 2048 has used purification yet.

## Numbers

Quiet, exclusive chip, sp2, gapped, two passes ([re-time](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7513657415)). Every `device` row has `x_refinements` = 1, `ns_res` 4.1e-9 at 2048 and 4.8e-9 at 3508, and convergence at iteration 39 / 40 of 50:

| n | `device`, X reused (s) | first call (s) | host fp64 `eigh` (s) | **eigh / device** | E err, Ha (`host64`) | P rel (`host64`) |
|---|---|---|---|---|---|---|
| 2048 | 0.093 / 0.091 | 1.46 / 1.40 | 2.78 / 2.72 | **29.9× / 29.8×** | 1.23e-4 (3.37e-5): 3.65× | 4.08e-5 (1.80e-5): 2.27× |
| 3508 | 0.231 / 0.231 | 5.59 / 5.52 | 12.36 / 12.20 | **53.5× / 52.9×** | 2.96e-4 (5.38e-5): 5.50× | 4.38e-5 (1.86e-5): 2.35× |

Each mode per SCF iteration, sp2 / gapped. The first three rows are from the quiet block, and `native` is from the shared run:

| mode | host work per iteration | 2048 (s) | 3508 (s) | first call 2048 / 3508 (s) | E err 2048 / 3508 (Ha) |
|---|---|---|---|---|---|
| `device` (default) | the energy's n-value sum | 0.093 | 0.231 | 1.46 / 5.59 | 1.23e-4 / 2.96e-4 |
| `host64` | four fp64 n³ products | 0.948 | 4.27 | 7.43 / 34.98 | 3.37e-5 / 5.38e-5 |
| `fp32orth` bench arm: the loop alone, F′ from fp64 F (no library mode given fp32 F reaches it) | untimed | 0.092 | 0.222 | – | 6.93e-6 / 1.05e-5 |
| `native` (shared chip) | the energy's n-value sum | 0.111 | 0.310 | 0.112 / 0.313 | 2.90e-3 / 3.12e-3 |

The shared-chip rows ([device check](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7482505396)), including the weakest cases:

| n | case | method | `device` (s) | first call (s) | host `eigh` (s) | eigh / device | E err (Ha) | `host64` E err (Ha) |
|---|---|---|---|---|---|---|---|---|
| 1024 | gapped | sp2 | 0.068 | 0.428 | 0.405 | 6.0× | 5.76e-5 | 1.16e-5 |
| 1024 | gapped | canonical | 0.132 | 0.336 | 0.405 | 3.1× | 5.60e-5 | 2.80e-5 |
| 1024 | small | sp2 | 0.103 | 0.273 | 0.385 | 3.7× | 3.95e-5 | 6.05e-5 |
| 1024 | small | canonical | 0.248 | 0.405 | 0.385 | 1.6× | 3.61e-5 | 6.80e-5 |
| 2048 | small | sp2 | 0.137 | 1.338 | 2.971 | 21.6× | 5.76e-5 | 5.61e-5 |
| 3508 | small | sp2 | 0.342 | 5.967 | 13.279 | 38.8× | 2.49e-5 | 4.06e-5 |

Compiling the loop alone, window 8, sp2 / gapped ([results](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7205445508), [quiet re-time](https://github.com/trnsci/trnsolver/pull/154#issuecomment-7206309724)). The 1024 and 2048 rows are quiet:

| n | eager (s) | compiled (s) | host `eigh` (s) | cold compile |
|---|---|---|---|---|
| 512 | – | 0.0165 | 0.053 | |
| 1024 | 0.062 | **0.041** | 0.348 | |
| 2048 | **0.091** | 0.121 | 2.587 | > 19 min |
| 3508 | 0.225 | 0.222 | 11.85 | > 19 min |

## What's next

- [trnsolver#164](https://github.com/trnsci/trnsolver/issues/164): sp2's iteration margin, or an idempotency-checked stop.
- [trnsci#196](https://github.com/trnsci/trnsci/pull/196): the staged SCF on the `device` default, for the staged-precision exemplar [trnsci#172](https://github.com/trnsci/trnsci/issues/172). It decides how much of an SCF an fp32 density can carry.
- The rest of [trnsolver#149](https://github.com/trnsci/trnsolver/issues/149):
  - NKI kernels for the inner GEMM chain, since the eager loop still looks launch-bound (0.06–0.23 s from n = 512 to 3508 in window 8);
  - Chebyshev-filtered subspace iteration and fixed-iteration QDWH;
  - real Fock matrices from the [large-basis ladder](https://github.com/trnsci/trnsci/issues/115), in place of synthetic spectra.
- Phase trackers: trnsolver [Phase 3 #28](https://github.com/trnsci/trnsolver/issues/28) and [SCF on large basis sets #15](https://github.com/trnsci/trnsolver/issues/15), the suite's [Phase 2 milestone](https://github.com/trnsci/trnsci/milestone/2), and the [architecture-native epic](https://github.com/trnsci/trnsci/issues/176).

Suite context is at [trnsci.dev](https://trnsci.dev), the [roadmap](https://trnsci.dev/roadmap/) and the [suite tracker](https://github.com/trnsci/trnsci/issues/1).

## Takeaway

The purification loop was fast from its first window; the work around it decided the result. Four fp64 products per call on two host threads outweighed a 50-product loop on the Tensor Engine. One fp64 correction per geometry, aimed at the one quantity whose error mattered, X's orthonormality, kept the loop's speed. On Trainium, precision is something to spend where the error comes from, not a setting to apply everywhere. For small n, for orbitals and for the final fp64 iterations, host `eigh` still wins.
