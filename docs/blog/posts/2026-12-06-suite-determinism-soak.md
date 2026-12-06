---
date: 2026-12-06
categories: [Deep dive, suite]
comments: true
---

# trnsci: 5,487 determinism runs, and the one bug they caught

The trnsci suite promises the same bits for the same call: on every rerun, on every core, and at LNC=1 and LNC=2. In Trn2 window 9, a soak re-ran the digest and determinism tests of all six released libraries on idle logical cores, 5,487 times, and none of the 59 digests changed. The one bug it caught wasn't in a kernel. trntensor's `cp_decompose` draws its starting point from the device RNG, and two seeded calls agree only if something else in the process used that RNG first. In the full conformance suite, something always had. This post explains why determinism comes almost free inside an NKI kernel and where it leaks around them. It is for anyone who expects the same bits back from Trainium.

<!-- more -->

!!! note "Code status"
    The soak's runbooks are in review in [trnsci#195](https://github.com/trnsci/trnsci/pull/195). It tested the wheels current at the start of window 9: trnblas 0.15.0, trnfft 0.30.0, trnrand 0.15.0, trnsolver 0.24.0, trnsparse 0.18.0 and trntensor 0.27.0. trnblas 0.16.0, trnfft 0.31.0 and trnsolver 0.25.0 came later and weren't soaked. [trntensor#146](https://github.com/trnsci/trntensor/issues/146) is open, with a proposed fix and no PR yet. Device numbers: trn2.3xlarge, public Neuron SDK 2.33.1 DLAMI (torch-neuronx 2.14.3, neuronx-cc 2.28.7631, NKI 0.7.0), LNC=2 unless stated, on a box shared with other workloads ([window-9 close](https://github.com/trnsci/trnsci/issues/35#issuecomment-7310484911)).

## The problem

Bitwise reproducibility in the suite means three things: a rerun gives the same bits, any core gives the same bits, and LNC=1 (one physical core per logical core) gives the same bits as LNC=2, where one launch runs as two programs on a pair of physical cores. Each library has tests that hash its outputs across those axes, and a release validation runs them once or a few times.

That catches a wrong order, not a race. Validating the [PSUM fix](2026-11-28-suite-psum-accumulate.md) turned up [trnblas#141](https://github.com/trnsci/trnblas/issues/141): at M = 301, both LNC programs of `gemm_lnc` compute and store overlap row 150, and whichever writes last wins. In the NKI simulator, 2 elements varied by 1 ulp across 12 + 12 runs. On the device, the odd shapes were stable in the few runs window 8 had time for, which doesn't rule a race out.

On a GPU the usual answer is a mode. A scatter-add uses atomic adds, ordered by thread scheduling, and PyTorch lists `torch.index_add` and `scatter_add_` on CUDA among its ["normally-nondeterministic operations"](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html) until `torch.use_deterministic_algorithms(True)`. The suite wants determinism by default and at no extra cost. That works only if each kernel fixes its own order, and the test at volume is to rerun every digest test and watch for one that changes.

## What the architecture suggests

On a NeuronCore, a reduction runs in the order the kernel spells out. The Tensor Engine adds into PSUM, its fp32 accumulator, one matmul instruction at a time, each add fp32 round-to-nearest-even ([arithmetic post](2026-11-25-trainium-arithmetic.md)). The matmuls feeding one PSUM tile come from one engine's instruction stream, in program order, and the compiler schedules instructions and DMAs statically ([design principle 4](../../trainium_positioning.md#4-determinism-is-structural)). No kernel in the suite needs an atomic.

trnsparse's segment sum, the graph block of the MLIP exemplar, shows the difference. On a GPU, `out[idx[e]] += m[e]` is the textbook atomic scatter-add. In [trnsparse#140](https://github.com/trnsci/trnsparse/pull/140) it is a matmul. A host plan sorts the edges by segment and cuts them into 128-row tiles. The kernel multiplies a 0/1 incidence tile by each slot of 128 message rows, accumulates in PSUM over chunks of 8 slots, and adds the chunk partials to an SBUF sum in chunk order ([kernel notes](https://github.com/trnsci/trnsparse/blob/v0.18.0/trnsparse/nki/kernels.py)). The order is a function of the plan.

A kernel stays LNC-invariant only if splitting it across programs never changes any element's summation order. The suite's design rule has three parts: every output tile has one writer, a tile runs the same instructions on either core, and a reduction is cut into a fixed number of chunks that programs own whole. trnblas's fp64 reductions use [4 chunks](https://github.com/trnsci/trnblas/blob/v0.15.0/trnblas/fp64.py), which divide evenly among 1, 2 or 4 programs.

Determinism leaks where the order or the state lives outside the kernel source:

| leak | who chooses | what it does to the bits | the suite's answer |
|---|---|---|---|
| device aten reductions | the compiler's split, per LNC | bitwise within one LNC, not across ([GP post](2026-11-04-gp-million-points.md)) | trnsolver `"pairwise"`: elementwise device halvings, a fixed tree in n, then an fp64 host sum of the leaves |
| device `torch.randn` / `torch.rand` | a stateful generator in the process | first seeded use differs from later ones ([trntensor#146](https://github.com/trnsci/trntensor/issues/146)) | draw on the host (proposed); trnrand's own [counter-based](2026-04-16-trnrand-threefry-byte-tile.md) Threefry and Philox are a function of seed and counter |
| collectives | the collective's tree | differs from a serial sum beyond two ranks ([all-reduce post](2026-10-27-trntensor-real-allreduce.md)) | a reference in the collective's tree order, the follow-up named there |
| stochastic rounding | a per-process stream | starts fixed in each process, advances per launch ([arithmetic post](2026-11-25-trainium-arithmetic.md)) | fp32 kernels unaffected: SR touches only bf16 results |

```mermaid
flowchart LR
  subgraph IN["order fixed in the kernel source"]
    direction TB
    a1["host plan<br/>segment order, chunk count"] --> a2["nc_matmul sequence<br/>PSUM add per instruction, fp32 RNE"]
    a2 --> a3["one writer per output tile,<br/>same instructions on either core"]
    a3 --> a4["same bits: rerun, core, LNC=1 / 2<br/>soak: 0 of 59 keys differ"]
  end
  subgraph OUT["order or state chosen elsewhere"]
    direction TB
    b1["device aten reduction"] --> b2["compiler's split per LNC"] --> b3["bitwise within one LNC only"]
    c1["device torch.randn after manual_seed"] --> c2["generator state in the process"] --> c3["first use differs from later ones<br/>(trntensor#146)"]
  end
```

## The approach

The soak was filler. The [runbooks](https://github.com/trnsci/trnsci/pull/195) wrap each device step in the box's lock protocol: take the core's lock, step aside when a lane asks for the whole chip, and run under a timeout of at most 19 minutes with private caches and a fresh NKI trace-cache directory. The soak pauses on exclusive requests and resumes where it stopped, so it ran only in time the planned work left idle on the box's four logical cores.

Each of its 16 units is one fresh process running one library's determinism selection against the installed wheel:

| library | units: where the digests come from |
|---|---|
| trnblas | fp64 and Ozaki I / II LNC digest tests; other `-m neuron` determinism, digest and LNC tests (pass/fail); conformance `-k determinism` |
| trnfft | the double-word FFT LNC digest test; conformance `-k determinism` |
| trnrand | a probe hashing uniform, normal, exponential, truncated normal, gamma, Sobol and Halton draws with fixed seeds, plus an in-process repeat; seed-determinism tests; conformance |
| trnsolver | `probe_cg_reduction.py` at n = 1e5, R = 33, modes pairwise, host64 and device; conformance `-k "determinism or repeatable"` |
| trnsparse | segment-sum and kernel-matmul dumps, hashed per tensor; conformance |
| trntensor | a probe of four device einsums, including `precision="dd"`; the MLIP edge rerun test; conformance `-k "determinism or repeatable"` |

Digests are hashes of output bytes, so a flipped sign of zero counts as much as a wrong digit. The summary (below) flags keys with two values at one LNC, keys whose values differ between LNCs, flaky tests, and tests that always fail.

**The deliberate tradeoff is what the soak tests.** It ran released wheels against each release tag's tests, with the package source removed so the tests import the wheel. That keeps it honest about what users install, and blind to the three 12-01 releases. Outside whole-chip blocks every lane stays at LNC=2, so the soak is mostly a run-to-run and core-to-core test; LNC=1 comes from a separate conformance pass on physical core 0. The LNC-VARIANT flag fires only for keys that ran at both settings, and the window's summaries don't give the LNC=1 share of runs.

Another lane ran a targeted stress for trnblas#141: `gemm_lnc` and `gemm_lnc_tn` at nine shapes that split unevenly between the two programs, 18 cases.

## Implementation

The kernel side of the LNC rule is small. trnsparse's segment kernels give each program its tiles like this, from [`trnsparse/nki/kernels.py` at v0.18.0](https://github.com/trnsci/trnsparse/blob/v0.18.0/trnsparse/nki/kernels.py):

```python
def _seg_split(count: int, n_prog: int, pid: int):
    """(lo, hi) of program `pid`'s contiguous share of `count` units.

    The host pads `count` to a multiple of `_SEG_PROGRAMS`, so at LNC=1
    and LNC=2 every core runs the same trip count (the same control
    flow, which LNC=2 requires)."""
    per = count // n_prog
    return pid * per, (pid + 1) * per
```

Equal contiguous ranges with no remainder give every tile one owner. `gemm_lnc` at M = 301 breaks the rule: the odd tile becomes an overlap both programs compute.

The soak's verdict, from [`scripts/window9/soak_summary.py`](https://github.com/trnsci/trnsci/blob/29c54a6/scripts/window9/soak_summary.py) (excerpt):

```python
for key, by_lnc in sorted(digests.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
    unit = key[:3]
    n = sum(sum(c.values()) for c in by_lnc.values())
    flag = "ok"
    if any(len(c) > 1 for c in by_lnc.values()):
        flag = "DIFFERS"
    elif len({next(iter(c)) for c in by_lnc.values()}) > 1:
        flag = "LNC-VARIANT"
    elif n < runs_with[unit]:
        flag = "missing"
...
always_failing = [
    dict(lib=k[0], item=k[2], test=k[3], outcomes=dict(c))
    for k, c in outcomes.items()
    if len(c) == 1 and next(iter(c)) in ("failed", "error")
]
```

And what it caught, `cp_decompose`'s initialisation in [`trntensor/decompose.py` at v0.27.0](https://github.com/trnsci/trntensor/blob/v0.27.0/trntensor/decompose.py#L96-L98), with `device` taken from the input:

```python
    elif nonneg:
        factors = [torch.rand(s, rank, dtype=dtype, device=device).clamp(min=1e-10) for s in shape]
    else:
        factors = [torch.randn(s, rank, dtype=dtype, device=device) for s in shape]
```

The conformance test seeds twice and compares bits:

```python
x = torch.randn(4, 5, 3, generator=torch.Generator().manual_seed(39))
torch.manual_seed(5)
f1, w1 = tt.cp_decompose(d(x), 2, max_iter=20)
torch.manual_seed(5)
f2, w2 = tt.cp_decompose(d(x), 2, max_iter=20)
assert all(same_bits(a, b) for a, b in zip(f1, f2, strict=True)) and same_bits(w1, w2)
```

## What didn't work

**The bug was in plain PyTorch, not in a kernel.** `test_cp_decompose_seeded_determinism` failed in [165 of 165](https://github.com/trnsci/trntensor/issues/146) soak runs on the device. [Narrowed down](https://github.com/trnsci/trntensor/issues/146#issuecomment-7306762813), it fails whenever `cp_decompose` makes the first device-RNG draw in its process, alone or under `-k determinism`, and passes after other `cp_` tests and inside full conformance. So release conformance reported 0 NEW for trntensor at both LNCs, while the soak's determinism subset reported a NEW failure. The first device `torch.randn` after `torch.manual_seed` doesn't match later seeded draws. Why isn't known, and the suite hasn't found it documented. Device `torch.randn` is also shape-sensitive ([aws-neuron-sdk#1439](https://github.com/aws-neuron/aws-neuron-sdk/issues/1439)).

It also slipped past the soak's flaky check, which looks for outcomes that change between runs. This one never changed. The one irreproducible result in six libraries failed 165 times out of 165, which is its own kind of reproducibility, and it turned up in the always-failing list instead. The lesson is for the [conformance suites](2026-11-04-suite-silent-wrong-answers.md) the silent-wrong-answer audits produced: a test whose result depends on what ran earlier in the process is testing the process's history.

The proposed fix draws the initial factors on the host from a CPU `torch.Generator`, seeded from `torch.initial_seed()` or a new `generator=` argument, then `.to(device)`, so they match the CPU path's bits for the same seed. trnsolver has a louder relative: without trnrand, `eigh_randomized` falls back to device `torch.randn(generator=)`, which torch-neuronx 2.14.3 rejects ([trnsolver#156](https://github.com/trnsci/trnsolver/issues/156)).

**One GP solve gave different bits, and the suite doesn't know why.** One of five pairwise GP solves at n = 1e5 on core 0 differed in its solution, posterior mean and residual ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658)). It was the only one that ran during another workload's DMA-contention test on core 3, and its residual, 9.2789e-5, is the only one that misses window 8's 9.26e-5. The ff path, which also uses pairwise sums for its preconditioner's QᵀV, stayed bitwise stable through the contention, and the 15 later runs agree ([window-9 close](https://github.com/trnsci/trnsci/issues/35#issuecomment-7310484911)). As far as the suite knows, the pairwise tree has no order for DMA timing to change, and one sample can't say what did. It gets a targeted repeat rather than a shrug.

**The race the stress hunted never showed.** trnblas#141's [hardware stress](https://github.com/trnsci/trnblas/issues/141#issuecomment-7265460438) found 0 non-bitwise repeats in 2,160 runs. Running each LNC=2 program's rows as its own LNC=1 call showed why: both programs' values for the overlap were bitwise equal in all 18 cases, so the order of the two writes doesn't matter. The single-owner fix still makes determinism a property of construction rather than of evidence, but the issue now suggests low priority, or closing with a note. Why the simulator's two writers disagree by 1 ulp, when the device's don't, isn't explained.

**Not measured.** trnsolver's whole-chip `test_cg_block_lnc1_vs_lnc2_bitwise` didn't run, only its per-core probe. Whether the first device draw repeats from one process to the next wasn't checked. Nothing outside the digest and determinism selections was soaked.

**Fit.** Determinism suits Trainium where work runs in the suite's own kernels: the static schedule and named accumulator make a fixed order the default, and the soak found nothing there to fix. It suits it less where work passes through aten or the framework's RNG, whose choices the kernel can't see, and the workarounds cost host round trips. The suite's determinism reaches as far as the share of a workload in its own kernels.

**Asks for AWS Neuron.**

- Document how `torch.manual_seed` seeds the `neuron` device generator in torch-neuronx, and make the first seeded draw in a process match later ones. The reproducer is the conformance test above; it isn't filed upstream yet.
- An LNC-invariant mode for aten reductions, even a slower one, as the [GP post](2026-11-04-gp-million-points.md) asked.
- Say whether `nki.simulate` is meant to match the device bit for bit for multi-program kernels at LNC=2. #141's 1-ulp variation appeared only in the simulator.

## Numbers

The soak: 5,487 unit runs, 59 digest keys, 0 differing between runs, 0 LNC-variant, 0 flaky ([#195 summary](https://github.com/trnsci/trnsci/pull/195#issuecomment-7310460300), [window-9 close](https://github.com/trnsci/trnsci/issues/35#issuecomment-7310484911)). Core 0 alone, 11-29 14:48–21:40Z, ran 627 units (39–40 cycles of 16), with 0 missing keys and 0 unfinished runs ([core-0 results](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658)).

Release conformance on the soaked wheels, `--backend nki --conformance-device neuron`, NKI trace cache on ([same comment](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658)). Counts were identical at LNC=2 and at LNC=1 (physical core 0), matched window 8, and had 0 NEW and 0 XPASS:

| wheel | passed | skipped | xfailed (known device categories) |
|---|---|---|---|
| trnblas 0.15.0 | 4485 | 25 | 2022 |
| trnfft 0.30.0 | 1281 | 85 | 3 |
| trnrand 0.15.0 | 551 | 2 | 5 (Poisson normal approximation) |
| trnsolver 0.24.0 | 617 | 73 | 101 (device fp64 60, complex linalg 41) |
| trnsparse 0.18.0 | 659 | 11 | 85 (complex mv 64, fp64 at fp32 12, harness dense inverse 8, screened fp16 mask 1) |
| trntensor 0.27.0 | 1664 | 132 | 14 |

trnblas#141 stress on trnblas 0.15.0, `gemm_lnc` and `gemm_lnc_tn` at nine odd-split shapes from 129×300×257 to 3267×8400×241 (M×K×N), 2,160 runs (18 cases × 50 + 50 + 20 repeats), 0 non-bitwise ([source](https://github.com/trnsci/trnblas/issues/141#issuecomment-7265460438)):

| run | repeats per case | order | trace cache | non-bitwise repeats | elements differing from the LNC=2 reference |
|---|---|---|---|---|---|
| LNC=2 | 50 | sequential | off | 0 | – |
| LNC=2 | 50 | round-robin across cases | on | 0 | 0 |
| LNC=1 | 20 | sequential | off | 0 | 0 |

GP posterior solve, n = 1e5, R = 33, 20 iterations, core 0 ([shared window](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658), [quiet re-time](https://github.com/trnsci/trnsci/pull/195#issuecomment-7283727400)):

| run | `sha_X` | true residual (y) |
|---|---|---|
| pairwise, 23:31Z, during the DMA-contention test on core 3 | `3252f805` | 9.2789e-5 |
| pairwise, 4 re-runs (trace cache off and on, and a forced re-run) | `7eaea13f` ×4 | 9.2624e-5 |
| pairwise, quiet whole-chip block, 2 runs | `7eaea13f` ×2 | 9.2624e-5 |
| ff, 6 shared-window runs (one during the contention test) and 4 quiet | `61746729` ×10 | 9.2624e-5 |

## What's next

- [trntensor#146](https://github.com/trnsci/trntensor/issues/146): host-side initial factors for `cp_decompose`, and the device case in the test's expectations.
- [trnblas#141](https://github.com/trnsci/trnblas/issues/141): one owning program per output row, with a bitwise test at odd M-tile counts.
- The contended pairwise GP repeat, planned for the next window on the [suite tracker](https://github.com/trnsci/trnsci/issues/35).
- [trnsci#195](https://github.com/trnsci/trnsci/pull/195): generalising the lock-protocol steps and the soak into tooling for future windows.
- [trnsolver#156](https://github.com/trnsci/trnsolver/issues/156): the device-RNG fallback without trnrand.
- The [roadmap](https://trnsci.dev/roadmap/), the [suite-wide tracker](https://github.com/trnsci/trnsci/issues/1) and [trnsci.dev](https://trnsci.dev).

## Takeaway

On Trainium, a kernel's summation order is part of its source. PSUM adds in instruction order, the compiler schedules statically, and a tile with one writer has no race to lose. That is why 5,487 runs of the suite's digest tests changed no bit, and why the race the simulator found in trnblas never appeared on the device. The bits move where order or state lives outside the kernel: aten's split for each LNC, the device RNG and, once, something during a contended GP solve that hasn't been explained. Determinism on this hardware is cheap inside a kernel and has to be defended at every boundary out of it.
