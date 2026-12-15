---
date: 2026-12-09
categories: [Deep dive, suite]
comments: true
---

# trnsci: the device was deterministic; the host wasn't

In window 9, one pairwise Gaussian-process (GP) solve on Trn2 returned different bits, and the [fp64-reductions post](2026-12-06-gp-fp64-reductions.md) pointed at DMA contention from another workload on the same chip. That lead was wrong. Window 10 saw a differing `sha_X` in 20 of 69 fresh processes and traced it to the solve's input `y`, which the host builds in float64. The first `torch.cos` call in a process, through MKL at 2 threads, can return different bits, and with no device involved, 8 of 31 fresh processes built a different `y`. In all 75 runs that hashed the input, each `y` led to exactly one solution, and with `y` pinned, 19 of 19 solves were bitwise. The device side held: 19,388 soak units across two windows, and no digest changed. This post is for anyone who validates accelerator code against inputs and references built on the host.

<!-- more -->

!!! note "Code status"
    | piece | where | state |
    |---|---|---|
    | the GP bench builds `y` at 1 thread or under `MKL_CBWR`, and records `sha_B` in every result row | [trnsolver#163](https://github.com/trnsci/trnsolver/issues/163) | open; the umbrella's `examples/gp_regression` has the same `synthetic_field`, unchanged |
    | `test_matfun`'s host-fp32 energy bound widened to 2e-6 | [trnsolver#165](https://github.com/trnsci/trnsolver/pull/165), for [#164](https://github.com/trnsci/trnsolver/issues/164) | merged, in [trnsolver v0.26.0](https://github.com/trnsci/trnsolver/releases/tag/v0.26.0); sp2's iteration margin stays open on #164 |
    | the MLIP exemplar's host bitwise test, chunked against unchunked | [trnsci#210](https://github.com/trnsci/trnsci/issues/210) | open |
    | window 10's GP repeat and soak | [trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7520822203), draft PR | the soak runbooks are in the PR; the window-10 probe scripts aren't in the repo |

    Device numbers: trn2.3xlarge, public Neuron SDK 2.33.1 (neuronx-cc 2.28.7631, torch-neuronx 2.14.3, NKI 0.7.0), LNC=2, on a chip shared with other workloads except in whole-chip blocks ([window-10 record](https://github.com/trnsci/trnsci/issues/35#issuecomment-7540324802)). The host CPU is an Intel Xeon Platinum 8488C (AVX-512), with torch 2.14.0+cpu using MKL at 2 torch threads.

!!! note "Update, 2026-12-15"
    The device side kept holding on SDK 2.34:
    - Window 10.5's soak ran 14,413 units with 0 differing digests, and 59 of 59 keys were bitwise identical from SDK 2.33.1 to 2.34 ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7616204646)).
    - Window 11's soak ran 16,284 units on the six released wheels, with 0 differing over 61 keys, all unchanged since window 10.5 ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7729629953)).

    Across four windows, that is 50,085 unit runs. The host-side fixes in the table above (trnsolver#163, #164 and trnsci#210) are still open.

## The problem

The GP exemplar ([trnsci#109](https://github.com/trnsci/trnsci/issues/109)) solves 33 right-hand sides per call with `cg_block`: the data vector `y` and 32 random-sign probes. The trnsolver bench behind its numbers hashes the solution X as `sha_X`, and the suite compares that hash across runs as a determinism check.

In window 9, one of eleven pairwise solves at n = 1e5 returned `sha_X` `3252f805` and a true residual of 9.2789e-5; the other ten gave `7eaea13f` and 9.2624e-5. It was the only solve that ran during another workload's DMA-contention test. The [fp64-reductions post](2026-12-06-gp-fp64-reductions.md) and the [soak post](2026-12-06-suite-determinism-soak.md) both said one sample couldn't settle it, and the first leaned toward contention, with the race hunted in [trnblas#141](https://github.com/trnsci/trnblas/issues/141) as the closest lead. The fp64-reductions post now carries a dated correction (2026-12-09).

What neither post questioned was the comparison itself. Equal outputs mean something only if the inputs were equal, and the bench didn't record a hash of its input.

## What the architecture suggests

A trn2.3xlarge runs one computation on two machines with different arithmetic contracts.

On the NeuronCore, the summation order is written in the kernel. The Tensor Engine adds into PSUM one instruction at a time, in program order, the compiler schedules instructions and DMAs statically, and no suite kernel uses an atomic. The suite's LNC rule keeps that order when a launch is split across two physical cores: every output tile has one writer, a tile runs the same instructions on either core, and a reduction is cut into a fixed number of chunks that programs own whole ([soak post](2026-12-06-suite-determinism-soak.md), [design principle 4](../../trainium_positioning.md#4-determinism-is-structural)). Nothing at run time gets a vote.

On the host, the math library gets several. torch 2.14.0+cpu hands float64 GEMMs and vector math such as `torch.cos` to MKL, which picks code paths for the CPU at run time and splits work across threads. oneMKL's bitwise reproducibility is a mode the program has to ask for, [Conditional Numerical Reproducibility](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2024-1/get-started-with-conditional-num-reproducibility.html), set with `MKL_CBWR`; `COMPATIBLE` forces a single SSE2 code path. The device's order is a construction. The host's is a configuration, and the bench left it at the default.

On a GPU, the atomics in a scatter-add are the usual suspect for a bit that moves, so host noise has somewhere to hide. The suite's kernels have none, which should have made the host the first place to look. It was the last.

```mermaid
flowchart LR
  subgraph HOST["host: Xeon 8488C, MKL, 2 threads<br/>order chosen at run time"]
    direction TB
    h1["seeded draws: X, W, b, a, probes<br/>bitwise in every process"] --> h2["addmm(b, P, Wᵀ), float64<br/>bitwise in every process"]
    h2 --> h3["first torch.cos call, float64<br/>3 variants in 20 processes"]
    h3 --> h4["GEMV C @ a<br/>bitwise whenever C is"]
    h4 --> h5["y, B's column 0: sha_B"]
  end
  subgraph DEV["NeuronCore, LNC=2<br/>order fixed in the kernel source"]
    direction TB
    d1["fused kernel operator, projected<br/>preconditioner, pairwise reductions"] --> d2["bitwise within and<br/>across processes"]
    d2 --> d3["sha_X: one value per sha_B<br/>75 of 75 runs"]
  end
  h5 --> d1
```

## The approach

Window 10 turned the anomaly into a measurement. Every repetition was a fresh process; the soak's one bug, [trntensor#146](https://github.com/trnsci/trntensor/issues/146), had already shown that a seeded result can depend on what ran first in a process. Each run hashed its solution's `y` column apart from the 32 probe columns. After the solve it hashed the pieces on fixed inputs: the right-hand-side block B, B's column 0 as `sha_B`, the operator, the preconditioner and the pairwise reductions. It also logged what else was running on the chip. The counts are under Numbers.

**Contention.** The outlier appeared in a quiet whole-chip block (1 of 6), not next to another device job on a neighbouring core (0 of 6), and not in 60 solves in one process while 60 short device processes started and exited around it. Four GP processes started together raised the rate to 10 of 16. Those are four processes building their inputs on the same CPUs at once, which points at host load, not DMA traffic.

**The device.** The operator, the preconditioner and both pairwise reductions hashed the same within and across processes, shifted device allocations changed nothing, and the 32 probe columns of X were bitwise identical in every run. Only the `y` column ever moved.

**The input.** Each of three `y` values maps to exactly one `sha_X`, including in all 12 unpinned runs that differed. Pinned to the modal field, 19 of 19 solves gave `7eaea13f`, 8 of them four at a time; pinned to either outlier, they reproduced its hash.

**The host alone.** With no device, `synthetic_field` gave a different `y` in 8 of 31 fresh processes, and in none of 20 under `MKL_CBWR=COMPATIBLE` or at 1 thread. Taken apart in 20 processes, `addmm` was bitwise in every one and the GEMV whenever its input was, while `torch.cos` gave three variants. A second `torch.cos` call on the same input in the same process always gave the modal bits. So the variation is in the first float64 `torch.cos` call of a process at 2 threads. The host-only rate is about the device runs' 20 of 69, because the device was only passing the difference through.

**The deliberate tradeoff is which fix.** Three work, and they aren't equivalent. One thread reproduces the modal 2-thread value bit for bit, so every `7eaea13f` recorded in both windows stays a valid reference. `MKL_CBWR=COMPATIBLE` is stable, but it also changes the float64 `y` and other host MKL paths in the solve, giving a new hash, `1cf138a4`, and a new set of references. Shipping `(X, y)` is exact but adds a file to version. [trnsolver#163](https://github.com/trnsci/trnsolver/issues/163#issuecomment-7520896591) proposes 1 thread around `synthetic_field`, or CBWR, plus `sha_B` in every result row. Until then, compare `sha_X` only when `sha_B` matches.

## Implementation

The culprit, in the umbrella's GP example, from [`examples/gp_regression/gp_regression.py` at b735425](https://github.com/trnsci/trnsci/blob/b735425/examples/gp_regression/gp_regression.py#L68-L78). trnsolver's bench copies it verbatim:

```python
    def f(P):
        out = torch.empty(P.shape[0], dtype=torch.float64)
        for i in range(0, P.shape[0], _RFF_BLOCK):
            out[i : i + _RFF_BLOCK] = (
                torch.cos(torch.addmm(b, P[i : i + _RFF_BLOCK], W.T)) @ a
            )
        return out

    X = torch.rand(n, d, generator=g, dtype=torch.float64)
    Xt = torch.rand(n_test, d, generator=g, dtype=torch.float64)
    y = f(X) + math.sqrt(noise) * torch.randn(n, generator=g, dtype=torch.float64)
```

Every random draw is seeded from one `torch.Generator`, and all of them were reproducible. The `torch.cos` inside `f` wasn't, on its first call in a process.

The second case, a test tolerance, after the fix in [`tests/test_matfun.py` at trnsolver v0.26.0](https://github.com/trnsci/trnsolver/blob/v0.26.0/tests/test_matfun.py#L442-L449). The bound now records the hosts it was measured on:

```python
    # The energy against native depends on the host's fp32 GEMM (this Mac's:
    # 70x better; one with exact products and fp32 accumulation: level at
    # n = 1024), so only an absolute bound here. MKL's AVX-512 sgemm (Xeon
    # Platinum 8488C, the trn2 host, and some CI runners) gives 9.1e-7
    # (canonical) and 6.0e-7 (sp2); the Mac gives 3.5e-8 and 9.7e-8. 2e-6 is
    # about 17 fp32 ulps (trnsolver#164).
    E_rel = abs(r.energy - E_ref) / abs(E_ref)
    assert E_rel < 2e-6, E_rel
```

## What didn't work

**The lead.** Contention was half right: load raised the outlier's rate, but the load that mattered was on the host CPUs, not in the DMA queues. The trnblas#141 race was already weak; the soak post's stress found 0 non-bitwise repeats in 2,160 runs.

**The first hypothesis in trnsolver#163.** The issue began by suspecting MKL's float64 `addmm` and the matvec after it, whose reduction order could depend on operand alignment that changes from process to process. Both turned out bitwise stable. The variable step was the one with no reduction in it.

**The ff contrast.** In window 9, ff's bitwise solves made pairwise's device halvings look suspect. ff had been lucky. During window 10's check of [trnsolver#161](https://github.com/trnsci/trnsolver/pull/161), 6 of 40 ff runs gave a different `sha_X`, while every ff run with the common B gave `61746729`.

**The same host, two more tests.** In [trnsolver#164](https://github.com/trnsci/trnsolver/issues/164), `test_matfun`'s host-fp32 energy bound of 5e-7 passes with room on an M-series Mac and fails on the trn2 host's MKL, on `main` itself. Main's CI passed, probably on runners without AVX-512, until #161's CI drew a runner that gives the trn2 host's 9.09e-7. In [trnsci#210](https://github.com/trnsci/trnsci/issues/210), the MLIP exemplar's test that a chunked step is bitwise equal to the unchunked one fails on the trn2 host in one case: energy and stress are bitwise, forces aren't. The issue's likely cause is MKL's AVX-512 row blocking, which can change with a GEMM's row count; the device chunk checks are all bitwise. A test meant to catch a wrong chunk boundary was catching the host's BLAS.

**CBWR isn't free.** Under `MKL_CBWR=COMPATIBLE`, sp2's fixed iteration count in `test_matfun` misses idempotency, 2.71e-3 against 1e-3. It converges on the default GEMM paths but not on every fp32 GEMM, and the device's GEMMs differ again.

**Open, and not measured.** The bench fix ([trnsolver#163](https://github.com/trnsci/trnsolver/issues/163)) is open, with an acceptance check of 100 setup-only processes giving one `sha_B`. [trnsci#210](https://github.com/trnsci/trnsci/issues/210) is open; whether CBWR or 1 thread makes its case pass hasn't been checked. sp2's margin is open on [#164](https://github.com/trnsci/trnsolver/issues/164). Why MKL's first `torch.cos` call differs is unknown, and it hasn't been reported upstream. Other host-built inputs in the suite haven't been audited for first-call variation.

**Fit.** For bitwise validation, Trainium's device side is a good fit: the order lives in the kernel source, and two windows of soak found nothing to fix there. But the host is part of the system, and on trn2 it is an AVX-512 Xeon with MKL, not an arm64 Mac. The GP solve, MLIP's chunking and trnsolver's purification tests all build inputs or references on it. There is no ask for AWS Neuron this time: the device did what its design says.

## Numbers

Host only: the bench's `synthetic_field` in fresh processes, no device, on the trn2 host ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7520822203)):

| configuration | processes | `y`, fp32 column 0 |
|---|---|---|
| default MKL, 2 threads (as the bench) | 31 | `9f4c1c64` ×23, `09546352` ×5, `0963e45c` ×3 |
| `MKL_CBWR=COMPATIBLE`, 2 threads | 20 | `9f4c1c64` ×20; the float64 `y` is `6a66b204`, a different stable value |
| default MKL, 1 thread | 20 | `9f4c1c64` ×20; the float64 `y` is `736b400a`, the modal 2-thread value |
| `f(P)` piece by piece, first block | 20 | `addmm` 1 variant; `torch.cos` 3 at the defaults (15 / 4 / 1), 1 under CBWR; the GEMV identical whenever its input is |

Each input maps to one solution, in all 75 default-MKL runs that hashed B (50 unpinned, 25 pinned):

| `y` (`sha_B`, column 0) | `sha_X` | |
|---|---|---|
| `9f4c1c64` | `7eaea13f` | the modal input |
| `0963e45c` | `3252f805` | window 9's outlier |
| `09546352` | `34159a04` | not among window 9's eleven |

GP solves, `conv`, n = 1e5, R = 33, projected preconditioner, pairwise reductions, 20 iterations, one fresh process per run (same source):

| set | processes | differing `sha_X` |
|---|---|---|
| default, shared chip, one GP process at a time | 30 | 5 |
| default, quiet whole-chip block, one GP process at a time | 6 | 1 |
| default, four GP processes started together, whole chip | 16 | 10 |
| default, next to another device job on a neighbouring core | 6 | 0 |
| all default-settings processes, including 11 other runs and probes | 69 | 20 |
| `MKL_CBWR=COMPATIBLE`, shared chip | 10 | 0 (`1cf138a4` ×10) |
| `y` pinned to the modal field (10 shared, 9 whole chip, 8 of those four at once) | 19 | 0 (`7eaea13f` ×19) |
| `y` pinned to an outlier field | 6 | each gives its field's hash, 6 / 6 |
| one process, 60 solves, while 60 short device processes start and exit on cores 1–3 | 1 | 0 of 60 solves |

Per-iteration time was 321–327 ms in every set, against window 9's 319–322 ms.

Host tolerances by host ([trnsolver#164](https://github.com/trnsci/trnsolver/issues/164), [trnsci#210](https://github.com/trnsci/trnsci/issues/210)):

| check | Apple M-series (Accelerate) | Xeon Platinum 8488C, MKL | bound |
|---|---|---|---|
| `test_matfun` canonical E_rel | 3.5e-8 | 9.09e-7 | 5e-7, now 2e-6 |
| `test_matfun` sp2 E_rel | 9.7e-8 | 6.00e-7 | 5e-7, now 2e-6 |
| sp2 idempotency, `MKL_CBWR=COMPATIBLE` | – | 2.71e-3 | 1e-3 |
| MLIP chunked step, `dF_max` (one case) | – | 1.43e-6 eV/Å | bitwise; today's CI runners pass |

After [trnsolver#165](https://github.com/trnsci/trnsolver/pull/165), `tests/test_matfun.py` passes 88 of 88 on both hosts. Real regressions show up at 1e-5 and above.

The determinism soak, the six libraries' digest and determinism units at LNC=2 on the window-9 wheels, final counts to 12-09 09:08Z ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7546662808), [window-10 record](https://github.com/trnsci/trnsci/issues/35#issuecomment-7540324802)):

| set | unit runs | digest keys | differing | LNC-variant | flaky |
|---|---|---|---|---|---|
| window 10, logical cores 0–3 (4,115 / 4,106 / 3,015 / 2,665) | 13,901 | 59 | 0 | 0 | 0 |
| windows 9 and 10 | 19,388 | 59 | 0 | 0 | 0 |

Every unit exited cleanly, and every digest key has one value across four logical cores and two windows. The one always-failing test is trntensor#146's, 1,208 of 1,208 over both windows; its fix shipped in trntensor 0.27.1. Window 10's soak ran at LNC=2 only, so it adds run-to-run and core-to-core evidence, not LNC evidence.

That is the design paying out. In kernels with a fixed summation order, whole chunks per LNC program, one writer per tile and no atomics, a run has nothing left to choose. The GP solve's device half is the fused operator kernel plus device aten ops that are bitwise at a fixed LNC, so its hash followed `y` and nothing else.

## What's next

- [trnsolver#163](https://github.com/trnsci/trnsolver/issues/163): build `y` at 1 thread around `synthetic_field`, record `sha_B` in every result row, and make the same change in the umbrella's `examples/gp_regression`.
- [trnsolver#164](https://github.com/trnsci/trnsolver/issues/164): sp2's iteration margin, with a couple of extra iterations or an idempotency-checked stop, a design question for [trnsolver#149](https://github.com/trnsci/trnsolver/issues/149).
- [trnsci#210](https://github.com/trnsci/trnsci/issues/210): bound the MLIP forces at a few fp32 ulps where MKL runs on AVX-512, or run the test's GEMMs under CBWR or 1 thread, so that it still fails on a wrong chunk boundary.
- [trnsci#195](https://github.com/trnsci/trnsci/pull/195): the lock-protocol and soak tooling for future windows.
- The [roadmap](https://trnsci.dev/roadmap/), the [suite-wide tracker](https://github.com/trnsci/trnsci/issues/1) and [trnsci.dev](https://trnsci.dev).

## Takeaway

When an accelerator fixes its summation order in the kernel source, a bitwise mismatch is evidence about everything else in the pipeline, and the host is most of everything else. Hash what goes in next to what comes out. Build host inputs and references at 1 thread or under `MKL_CBWR`, so that nothing at run time chooses their order either. And set host tolerances on the x86 host the accelerator actually sits in, not only on an arm64 workstation.
