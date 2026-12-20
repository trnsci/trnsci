---
date: 2026-12-06
categories: [Deep dive, trnblas, trnsolver]
comments: true
---

# trnblas and trnsolver: fp64-class reductions for Gaussian-process block CG at nearly the pairwise cost

[trnblas 0.16.0](https://github.com/trnsci/trnblas/releases/tag/v0.16.0) adds `fp64.dot_cols` and `fp64.nrm2_cols`. They compute double-float (ff) dot products and norms for all R columns of an (n, R) block in one kernel launch, and each column is bitwise equal to its own `dot`. With them, block CG on the Gaussian-process (GP) posterior solve at n = 1e5 and R = 33 gets fp64-class inner products for 1.027× the per-iteration time of the fp32 pairwise reduction, down from 1.145× with one launch per column. The arithmetic didn't change; the launch count did. The columns went on the free axis because the fixed summation order already fills the partitions. This post is for anyone running iterative solvers with many right-hand sides on Trainium.

<!-- more -->

!!! note "Code status"
    | piece | PR | release |
    |---|---|---|
    | `dot_cols` / `nrm2_cols`, default `COLS_FREE = 256` | [trnblas#145](https://github.com/trnsci/trnblas/pull/145), for [#142](https://github.com/trnsci/trnblas/issues/142) | [trnblas v0.16.0](https://github.com/trnsci/trnblas/releases/tag/v0.16.0) |
    | `reduction="ff"` / `"exact"` / `"auto"`; `cg` and `gmres` default to `"auto"`, `cg_block` stays `"pairwise"` | [trnsolver#153](https://github.com/trnsci/trnsolver/pull/153) | [trnsolver v0.25.0](https://github.com/trnsci/trnsolver/releases/tag/v0.25.0) |
    | `cg_block`'s ff path calling `dot_cols` | box-only patch in the window-9 runbooks, [trnsci#195](https://github.com/trnsci/trnsci/pull/195) (draft PR, in review) | **not released**: in trnsolver 0.25.0, `cg_block(reduction="ff")` still makes one trnblas call per column |

    All device numbers: trn2.3xlarge, public Neuron SDK 2.33.1 (neuronx-cc 2.28.7631, torch-neuronx 2.14.3, NKI 0.7.0), one logical core at LNC=2, host pinned to 2 vCPUs. "Quiet" means an exclusive whole-chip block; otherwise the chip was shared with work on other cores.


!!! note "Update (2026-12-09)"
    `cg_block`'s ff path now calls `dot_cols` in a release: [trnsolver#161](https://github.com/trnsci/trnsolver/pull/161), in [trnsolver v0.26.0](https://github.com/trnsci/trnsolver/releases/tag/v0.26.0). On Trn2 in window 10 it ran at 1.027× pairwise, the box-only patch's figure, and its `sha_X` equalled the per-column loop's ([results](https://github.com/trnsci/trnsolver/pull/161#issuecomment-7515569160)). The pairwise outlier below has also been explained; see the correction there.

## The problem

CG's step lengths come from inner products. trnsolver's deterministic `"pairwise"` reduction, from the [million-point GP post](2026-11-04-gp-million-points.md), forms fp32 products, folds them in a fixed tree of elementwise halvings on the device, and finishes in host fp64. `"host64"` downloads the fp32 products and sums them in fp64 on the host. On fp32 CG vectors in window 8 they gave 17–25 and 18–29 correct bits; host64 is capped because its products are already rounded ([trnsolver#153](https://github.com/trnsci/trnsolver/pull/153#issuecomment-7206304015)).

`trnblas.fp64` ([trnblas#134](https://github.com/trnsci/trnblas/pull/134), from the [arithmetic post](2026-11-25-trainium-arithmetic.md)) is the fp64-class answer to [trnsci#169](https://github.com/trnsci/trnsci/issues/169). Its ff `dot` forms each product exactly with TwoProd on VectorE, accumulates each lane in AccurateDWPlusDW double-float arithmetic, and sums the 1024 chunk partials exactly on the host. That gives 44–53 correct bits. For single-vector `cg` it was free: at n = 1e6, ff took 35.6 ms per iteration against 37.7 for pairwise.

Block CG was not. The GP exemplar ([trnsci#109](https://github.com/trnsci/trnsci/issues/109)) solves R = 33 right-hand sides with `cg_block`, and trnsolver's `_ff_cols` called `dot` or `nrm2` once per column. Each iteration takes two block dot products and one block norm, so that was 3R calls. In window 8 the GP posterior solve (`conv`, n = 1e5, R = 33, projected preconditioner, 20 iterations) took 365.2 ms per iteration with ff against 319.5 with pairwise. That is +14.3%, over the 5% that [trnblas#142](https://github.com/trnsci/trnblas/issues/142) allows an accuracy-only mode.

On a GPU with fp64 arithmetic the precision half of this problem doesn't arise, although `cublasDdot` is also one vector per call. On Trainium the question is what an emulated reduction costs per call.

## What the architecture suggests

**A small reduction costs a round trip, not arithmetic.** Each ff call is an NKI launch, a download of the partials, a host `math.fsum` and, in block CG, an upload of the result. At n = 1e5, one column's `dot` takes 0.55–0.57 ms, batched or not. 33 separate calls take 17.25 ms. One `dot_cols` call for all 33 takes 6.19 ms at width 512, of which 1.57 ms is the kernel. So the overhead scaled with the number of calls. Some of it is host-side: each `nki_op` call rebuilds its torch handle ([aws-neuron-sdk#1456](https://github.com/aws-neuron/aws-neuron-sdk/issues/1456)). The [launch-cost post](2026-10-27-trnfft-launch-cost.md) found the same on FFTs.

**Pairwise was batched for free.** Its halvings are elementwise aten ops on the whole (n, R) block: two folds per iteration whatever R is. ff runs in a hand-written kernel, where batching has to be designed in.

**The fixed order fills the partitions.** `plan(n)` puts element i at lane (i // F, i % F) across all 128 partitions, in four chunks, so one, two or four LNC programs split the work the same way. Lanes accumulate in tile order, a halving tree folds each tile's W lanes, and the host finishes. The order depends on n alone, so the kernels match the CPU reference, and themselves across LNC settings. Putting the columns on partitions would change column j's layout, so its bits would differ from `dot`'s and change with R. The free axis is the other dimension of every SBUF tile, and VectorE and GpSimd instructions are elementwise along it. A (128, W, rg) tile of rg columns runs the single-column instruction stream, and every lane computes what it did before. Only the fold and the norm scales need to know where a column ends.

**No Tensor Engine.** R column dots are the diagonal of XᵀY. But TensorE's fp32 products aren't correctly rounded, so the exact products ff needs aren't available there, and all but R of its R² outputs would be thrown away. The column kernels use VectorE and GpSimd only, with no PSUM.

```mermaid
flowchart LR
  subgraph LOOP["ff before: one call per column (cg_block in trnsolver 0.25.0)"]
    direction TB
    l1["X (n, R) on the device<br/>transposing copy"] --> l2["column j: layout (128, F)"]
    l2 --> l3["NKI launch: dot kernel<br/>VectorE TwoProd + AccurateDWPlusDW"]
    l3 --> l4["download 1024 partials<br/>host fsum, upload the result"]
    l4 -->|"next column: 3R calls per iteration"| l2
  end
  subgraph COLS["ff with dot_cols (trnblas 0.16.0)"]
    direction TB
    c1["X (n, R) on the device<br/>pad and view: (128, F, R)"] --> c2["columns grouped on the free axis<br/>G groups of rg, rg·W ≤ 256"]
    c2 --> c3["one NKI launch: 4 chunks × G groups<br/>same instructions on (128, W, rg) tiles"]
    c3 --> c4["one download for all R columns<br/>host fsum per column: 3 calls per iteration"]
  end
```

## The approach

`dot_cols(X, Y)` and `nrm2_cols(X)` take (n, R) operands in float32, float64 or float-float, and return R float64 values from one launch and one download ([trnblas#145](https://github.com/trnsci/trnblas/pull/145)). Every `dot` arm is batched, and column j is bitwise equal to `dot(X[:, j], Y[:, j])` with the same arguments.

On the host, `layout_cols` (below) needs no transposing copy. `layout_groups` then gathers the columns into G groups of rg, with rg·W ≤ `COLS_FREE` elements per partition, and makes each group's tile one contiguous run per partition, so the DMA doesn't break into small strided pieces. The fold runs per column, and the nrm2 power-of-two scales stay per (partition, chunk, column), with one `tensor_scalar` each.

**The deliberate tradeoff** is that batching may remove only launches, syncs and copies. The per-column order is the contract, so nothing is shared or reordered across columns. The exact host finish stays, so each iteration still pays three syncs instead of 3R. The group width changes tile shapes but never bits, so it is safe to tune with `TRNBLAS_FP64_COLS_FREE`.

trnsolver 0.25.0's `"auto"` picks by n: host64 below `_FF_AUTO_MIN_N` = 3e5 rows, ff from there. host64 sends every product over the host link, a cost per byte; ff sends 1024 partials and pays a launch, a cost per call. They reach parity per `cg` iteration at 3e5 (14.78 ms each in window 8). `cg` and `gmres` now default to `"auto"`. `cg_block` keeps `"pairwise"`: in window 8 its `"auto"` was 28% slower at 1e5 (as host64) and 16% at 1e6 (as the ff loop), and the batched path isn't wired in yet.

## Implementation

The host layout, from [`trnblas/fp64.py` at v0.16.0](https://github.com/trnsci/trnblas/blob/v0.16.0/trnblas/fp64.py):

```python
def layout_cols(X: torch.Tensor, pl: Plan | None = None) -> torch.Tensor:
    """X (n, R) float32 -> (P, F, R) zero-padded rows (on X's device): element
    (i, j) at (i // F, i % F, j), so [:, :, j] is `layout(X[:, j], pl)`. A
    row-major X needs no copy beyond the padding."""
    n, R = X.shape
    pl = pl or plan(n)
    pad = P * pl.F - n
    if pad:
        X = torch.nn.functional.pad(X, (0, 0, 0, pad))
    return X.reshape(P, pl.F, R)
```

One (chunk, group) of the kernel, from [`trnblas/nki/fp64_kernels.py` at v0.16.0](https://github.com/trnsci/trnblas/blob/v0.16.0/trnblas/nki/fp64_kernels.py). It is the single-column chunk on (128, W, rg) tiles:

```python
def _cv_chunk(ins, out, c, g, W, tpc, rg, kind, mode):
    ncol = 3 if kind[:3] == "nrm" else 2
    i0 = c * tpc
    shape = (128, W, rg)
    scale = None
    if ncol == 3:
        scale = _cv_scale(ins[0], i0, g, W, tpc, rg, out, ncol * c + 2)
    Ah = _fv_t(shape)
    Al = _fv_t(shape)
    nisa.memset(dst=Ah, value=0.0)
    nisa.memset(dst=Al, value=0.0)
    for t in nl.sequential_range(tpc):
        tiles = [nl.load(v[0:128, i0 + t, g, 0:W, 0:rg]) for v in ins]
        th, tl = _fv_term(kind, mode, tiles, scale, shape)
        _fv_accumulate(Ah, Al, th, tl, mode, shape)
    _fv_fold(Ah, Al, W, mode, rg)
    j0 = g * rg
    nl.store(out[0:128, ncol * c : ncol * c + 1, j0 : j0 + rg], value=Ah[:, 0:1, :])
    nl.store(out[0:128, ncol * c + 1 : ncol * c + 2, j0 : j0 + rg], value=Al[:, 0:1, :])
```

The memsets zero SBUF accumulators, not PSUM, so the [PSUM accumulation rule](2026-11-28-suite-psum-accumulate.md) doesn't apply. The zeros are needed for bitwise equality, down to the sign of zero.

## What didn't work

**The first default width missed the target, and two numbers said it hadn't.** #145 first set `COLS_FREE = 512`, the widest tile the single-column kernels used. At 512 the kernel microbenchmark reported `target_met`, with the reductions 10.98 ms (3.4% of the iteration) above pairwise, and a shared-chip GP re-run gave 1.035×. The quiet block gave 1.06× twice. The sweep had shown 256 and 4096 both 21% faster per call than 512 at this shape, and at 256 the quiet solve ran at 1.027×, so 256 became the default before the merge. Inside trnsolver the same reductions took 23.0 ms per iteration against the microbenchmark's 16.99, a gap the sources don't explain.

**No width wins everywhere.** At n = 1e6, widths from 1024 up are 1.7–1.8× slower. At R = 129, 1024 is best, and at 512 the reductions sit 31.33 ms above pairwise, 9.8% of the R = 33 iteration: a miss. At the GP shape 512 is slower than both 256 and 4096, also unexplained. At 256 each group is one column, so the fastest setting runs single-column tiles: the win at the GP shape comes from fewer launches and syncs, not wider instructions.

**The layout is now the biggest part of a call.** At width 512 a call spent 3.54 ms on layout, against 1.57 ms in the kernel and 0.89 ms on download and finish. A solver that kept its blocks in the kernel's layout across iterations could skip that step. None does yet.

**ff isn't free in block CG; the operator hides it.** At 1e5 the bare reductions cost 6.3 ms per iteration with pairwise and 23.0 ms with `dot_cols`. A block solve with a cheaper operator would see the difference.

!!! warning "Correction (2026-12-09)"
    The different bits came from the solve's input, not from contention.

    - **Cause:** the bench builds `y` on the host with `synthetic_field`, and in Trn2 window 10 that `y` differed between fresh processes. The first float64 `torch.cos` call per process goes through MKL's vector math library at 2 threads.
    - **Host only:** 8 of 31 processes gave a different `y`. With `MKL_CBWR=COMPATIBLE` or one thread, 20 of 20 were identical.
    - **On the device:** each `y` gave exactly one `sha_X`, in all 75 runs whose input was hashed. `3252f805` is the solve for one of the variant inputs. With the common `y` pinned, 19 of 19 runs gave `7eaea13f`, including runs with four GP processes started at once.

    So pairwise's device halvings were not sensitive to contention ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7520822203), [trnsolver#163](https://github.com/trnsci/trnsolver/issues/163)).

**One pairwise solve gave different bits.** Under heavy DMA contention from another workload on the same chip, one pairwise GP solve at 1e5 returned `sha_X` `3252f805` and a residual of 9.2789e-5. The ten pairwise solves after it gave `7eaea13f` and 9.2624e-5. The ff solve in the same slot was bitwise stable, like every ff run, even though ff also uses pairwise for the preconditioner's QᵀV. One sample can't tell a contention-sensitive result in pairwise's device halvings from something else in that run. It needs a targeted repeat, with the race stress for [trnblas#141](https://github.com/trnsci/trnblas/issues/141) as the closest lead. The window's determinism soak found no differing digest in 5,487 unit runs over 59 digest keys ([trnsci#195](https://github.com/trnsci/trnsci/pull/195#issuecomment-7310460300)).

**Not measured:** a released trnsolver calling `dot_cols` (the end-to-end numbers use the box-only patch), `cg_block` with `"auto"` on the batched path, the GP solve at R = 129 or at LNC=1, gmres at 3e5 on a quiet chip or its host64 and ff modes at 1e6, the batched `exact` arm's timing, and more than one logical core.

**Fit.** VectorE and GpSimd round to nearest even, which the E0 gate re-checks every window, so the error-free transformations are exact. NKI lets a library pin the summation order to n, so the bits don't depend on LNC. The awkward part is the finish: with no fp64 on the device, an exactly rounded result needs a host sum, so every reduction pays a launch and a sync. That is why host64 still wins below 3e5 rows, and why block CG paid 3R times. The asks for AWS Neuron:

- a lower per-call cost for `nki_op` kernels ([aws-neuron-sdk#1456](https://github.com/aws-neuron/aws-neuron-sdk/issues/1456)), which reductions pay in full however little they compute;
- for future silicon, even a slow fp64 add on VectorE or GpSimd, so the exact finish could stay on the device.

## Numbers

GP posterior solve, `conv`, R = 33, projected preconditioner, 20 iterations ([quiet](https://github.com/trnsci/trnsci/pull/195#issuecomment-7283727400), [shared](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658)):

| n, chip | run | ms / iteration | / pairwise (quiet: mean 320.1 ms) | `sha_X` | true residual |
|---|---|---|---|---|---|
| 1e5, quiet | pairwise | 319.1, 321.1 (repeat) | – | `7eaea13f` | 9.2624e-5 |
| 1e5, quiet | ff, per-column loop | 366.4 | 1.145 | `61746729` | 9.2624e-5 |
| 1e5, quiet | ff, `dot_cols`, width 512 | 340.3, 339.9 (repeat) | 1.063, 1.062 | `61746729` | 9.2624e-5 |
| 1e5, quiet | **ff, `dot_cols`, width 256 (the 0.16.0 default)** | **328.8** | **1.027** | `61746729` | 9.2624e-5 |
| 1e5, shared | ff, `dot_cols`, 512 / 256 | 330.8 / 325.5 | 1.035 / 1.018 (against 319.7) | `61746729` | 9.2624e-5 |
| 2^18, shared | ff, `dot_cols`; operator apply 1.3 s, run-to-run noise ±10% | 1383.8, 1592.1 | 0.825, 1.040 (each against its paired pairwise run) | – | – |
| 2^20, shared | ff, `dot_cols`; operator apply about 25 s, noise ±10% | 25 841 | 0.955, 1.021 (against two pairwise runs) | – | – |

At 2^18 and 2^20, every pairing is within ±5% except one, which favoured ff.

Bare block-CG reductions (`_cdot` + `_cdot_and_norm`), ms per iteration, shared chip, width 512 ([source](https://github.com/trnsci/trnsci/pull/195#issuecomment-7266515658)):

| n | pairwise | ff, per-column loop | ff, `dot_cols` (bitwise equal to the loop) |
|---|---|---|---|
| 1e5 | 6.3 | 52.2 | 23.0 |
| 2^18 | 4.8 | 36.8 | 15.5 |
| 2^20 | 13.1 | 57.1 | 31.0 |

Per call, ms, shared chip, width 512 ([source](https://github.com/trnsci/trnblas/pull/145#issuecomment-7256387768)):

| (n, R) | groups × columns | `dot_cols` | per-column `dot` loop | `nrm2_cols` | per-column `nrm2` loop |
|---|---|---|---|---|---|
| 1e5, 1 | 1 × 1 | 0.55 | 0.57 | 0.47 | 0.48 |
| 1e5, 33 | 17 × 2 | 6.19 | 17.25 | 4.73 | 15.84 |
| 1e6, 33 | 33 × 1 | 22.41 | 46.58 | 16.15 | 34.11 |
| 1e5, 129 | 65 × 2 | 13.07 | 67.82 | 12.10 | 61.72 |
| 2048, 33 | 2 × 17 | 1.92 | 16.21 | 1.87 | 14.15 |

`COLS_FREE` sweep, `dot_cols` ms, warm median, shared chip; every cell in a row has the same bits ([source](https://github.com/trnsci/trnblas/pull/145#issuecomment-7256387768)):

| n, R | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| 1e5, 33 (two runs) | **4.86, 4.82** (33 × 1) | 6.16, 6.13 (17 × 2) | 5.83, 5.79 | 5.65, 5.63 | **4.81, 4.81** (2 × 17) |
| 1e6, 33 | 22.46 | **22.42** | 39.50 | 37.17 | 39.11 |
| 1e5, 129 | 14.63 | 12.97 | **11.99** | 12.33 | 12.18 |

Device checks ([source](https://github.com/trnsci/trnblas/pull/145#issuecomment-7256387768)):

| check | result |
|---|---|
| E0 gate (VectorE / GpSimd / ScalarE round to nearest, TwoSum and TwoProd exact) | pass |
| `-k cols`: every column kernel against the CPU reference; the public API against R separate device calls | 3 passed, bitwise |
| `lnc_digests` at LNC=1 and LNC=2, two of them column kernels | 20 of 20 equal |

trnsolver by reduction mode. `cg` takes 89 iterations and `gmres` 390 matvecs in every mode; `"auto"` gmres reaches pairwise's true residual (6.66e-7 at 1e5) ([window 8](https://github.com/trnsci/trnsolver/pull/153#issuecomment-7206304015), [window 9](https://github.com/trnsci/trnsolver/pull/153#issuecomment-7256809376), [quiet re-time](https://github.com/trnsci/trnsolver/pull/153#issuecomment-7283736993)):

| solver, n | unit (ms) | chip | pairwise | host64 | ff | `"auto"` (resolves to) |
|---|---|---|---|---|---|---|
| `cg`, 1e5 | per iteration | quiet, w8 | 10.33 | 7.53 | 7.96 | 7.48 (host64) |
| `cg`, 3e5 | per iteration | quiet, w9 | 17.44 | 14.85 | 14.79 | 14.81 (ff) |
| `cg`, 1e6 | per iteration | quiet, w8 | 37.67 | 36.87 | 35.60 | 35.60 (ff) |
| `gmres`, 1e5 | per matvec | quiet, w9 | 36.1 | – | – | **24.0** (host64), −34% |
| `gmres`, 3e5 | per matvec | shared, w9 | 63.0 | 52.9 | 52.8 | **53.5** (ff), −15% |
| `gmres`, 1e6 | per matvec | quiet, w9 | 147.7 | – | – | **139.9** (ff), −5% |
| `cg_block` R = 33, 1e5 (ff as the per-column loop) | per iteration | quiet, w8 | **53.2** | 67.9 | 99.0 | 68.0 (host64) |
| `cg_block` R = 33, 1e6 (ff as the per-column loop) | per iteration | quiet, w8 | **477** | 1068 | 553 | 553 (ff) |

## What's next

- **trnsolver:** switch `cg_block`'s `_ff_cols` to `dot_cols`, as the patch in [trnsci#195](https://github.com/trnsci/trnsci/pull/195) does, then re-time `"auto"` as the `cg_block` default. The [quiet re-time](https://github.com/trnsci/trnsolver/pull/153#issuecomment-7283736993) suggests taking ff from 1e5 up. Block CG is tracked in [trnsolver#97](https://github.com/trnsci/trnsolver/issues/97).
- **trnblas:** a group width chosen from n and R instead of one constant, and a layout reused across iterations.
- **The pairwise outlier:** a targeted repeat under the same contention, alongside [trnblas#141](https://github.com/trnsci/trnblas/issues/141).
- **Fewer rounds:** [trnsolver#150](https://github.com/trnsci/trnsolver/issues/150) proposes s-step block CG with one high-precision Gram GEMM per s steps: fewer reductions, not cheaper ones.
- The fp64 emulation plan in [trnsci#169](https://github.com/trnsci/trnsci/issues/169), the [roadmap](https://trnsci.dev/roadmap/), the [suite tracker](https://github.com/trnsci/trnsci/issues/1) and [trnsci.dev](https://trnsci.dev).

## Takeaway

On Trainium, a small reduction is priced in launches and host round trips, not flops. trnblas's double-float `dot` cost no more than fp32 pairwise for one vector; in block CG it cost 14.5% only because it ran 3R times per iteration. `dot_cols` keeps every column's summation order across all 128 partitions and lays the columns along the free axis, where VectorE instructions are elementwise, so a column can join a tile or a launch without changing any lane's arithmetic. Block CG goes from 3R calls per iteration to 3, and fp64-class reductions cost 2.7% at the GP shape. When the summation order is the contract, batch on the free axis.
