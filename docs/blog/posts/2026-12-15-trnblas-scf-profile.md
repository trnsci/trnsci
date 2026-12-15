---
date: 2026-12-15
categories: [Deep dive, trnblas]
comments: true
---

# trnblas: the matrix multiplies weren't the bottleneck

In the fp64-class iterations of trnsci's DF-SCF exemplar, `trnblas.gemm_fp64` took 91–94% of the time, and the obvious suspect was its 36 bf16 slice-pair products per call. A Trn2 profile put them at 21% of that time at alkane20 and 30% at alkane40. The rest went to moving fp64 bits over the host link, cutting them into digits on VectorE, downloading padding and launching kernels. Where the products did matter, GpSimd issuing DMAs bounded them, not the Tensor Engine. Placing the matrix-vector products on the host made the fp64-class SCF 1.62–2.65× faster, and those products less accurate on long-K vectors. This post is for anyone emulating a precision their hardware lacks, and for anyone about to tune the matmul first.

<!-- more -->

!!! note "Code status"
    The LNC=2 split fixes are released in [trnblas 0.18.1](https://github.com/trnsci/trnblas/releases/tag/v0.18.1) ([#167](https://github.com/trnsci/trnblas/pull/167), [#169](https://github.com/trnsci/trnblas/pull/169), [#171](https://github.com/trnsci/trnblas/pull/171)), the host placement of matrix-vector products in [trnblas 0.19.0](https://github.com/trnsci/trnblas/releases/tag/v0.19.0) ([#175](https://github.com/trnsci/trnblas/pull/175)), and the live-row download and launches on views in [trnblas 0.19.1](https://github.com/trnsci/trnblas/releases/tag/v0.19.1) ([#179](https://github.com/trnsci/trnblas/pull/179), [#180](https://github.com/trnsci/trnblas/pull/180)). The rolled split loops ([#163](https://github.com/trnsci/trnblas/pull/163)) are an open PR, held for rework as an opt-in. Hardware: a trn2.3xlarge on public Neuron SDK 2.34 (neuronx-cc 2.29.16866, torch-neuronx 2.14.3.1.4, NKI 0.8.0), eager, one logical core at LNC=2, the host pinned to 2 vCPUs. The chip was shared with other workloads, except for the LNC=1 digest runs and the #163 gate, which had the whole chip. Per-call rows use synthetic operands in the exemplar's layouts; SCF rows, real integrals. Window summary: [trnsci#226](https://github.com/trnsci/trnsci/issues/226#issuecomment-7729774369).

## The problem

The draft exemplar [trnsci#196](https://github.com/trnsci/trnsci/pull/196) runs one DF-SCF on PySCF integrals in three precision modes ([trnsci#172](https://github.com/trnsci/trnsci/issues/172)). In mode a, every J/K product, the density purification and the DIIS commutator go through `gemm_fp64`, Ozaki I with 8 slices. Mode b runs fp32 iterations first ([SCF post](2026-12-09-trnsolver-scf-without-eigh.md)), and mode c picks slice counts from a residual. The systems are alkane chains in cc-pVDZ: alkane20 (490 AOs), alkane30 (730) and alkane40 (970).

With trnblas 0.18.1, an ozaki8 iteration took 3.98, 15.50 and 47.51 s, and `gemm_fp64` was 91% (alkane20) to 94% (alkane40) of it ([phase-c rows](https://github.com/trnsci/trnsci/pull/196#issuecomment-7713434818)). Each chunk of the auxiliary basis makes four J/K products:

| call | product | (M, K, N), alkane20 | (M, K, N), alkane40 | calls per iteration, alkane20 / alkane40 |
|---|---|---|---|---|
| d | `Bc^T pw` | (520, 120295, 1) | (132, 470935, 1) | 4 + 1 / 35 + 1 |
| J | `Bc d` | (120295, 520, 1) | (470935, 132, 1) | same |
| Y | `Lt sq` | (81, 490, 254800) | (161, 970, 128040) | same |
| K | `Ym^T Ym` | (490, 42120, 490) | (970, 21252, 970) | same |

The window had already fixed the split once. With one full 512-column tile and a tail, both LNC=2 programs computed every tile, so alkane20's largest split operand took 129.6 ms at LNC=2 and 129.3 ms at LNC=1. Two bitwise fixes made that split 3.08× faster and a third sped up the per-row split 1.45×. The SCF iteration got only 5–10% faster.

The cuBLAS-shaped reading is a matmul problem. Ozaki I at k = 8 runs k(k+1)/2 = 36 bf16 GEMMs per product, so the levers are fewer GEMMs, as in Ozaki scheme II ([trnblas#132](https://github.com/trnsci/trnblas/issues/132)), or faster ones, and the plan for `scheme="auto"` ([#138](https://github.com/trnsci/trnblas/issues/138)) counted GEMMs. [trnblas#173](https://github.com/trnsci/trnblas/issues/173) profiled the calls before changing any code.

## What the architecture suggests

On Trainium an Ozaki GEMM is a pipeline, and each stage has its own bound. The raw fp64 bits cross the host link, 8 bytes per element. VectorE cuts every element into 8 bf16 digits with bit operations and exact fp32 ([first Ozaki post](2026-11-10-trnblas-fp64-ozaki.md)). DMAs load digit tiles into SBUF, TensorE multiplies slice pairs, and PSUM sums them exactly. VectorE folds the sums into TwoSum pairs and float64 words, which cross the host link back.

Only the products scale with M·N·K. Everything else scales with the elements of the operands and the result. At 4096³ the products dominate; in an earlier window that kernel ran at 96 TFLOP/s of bf16. But d and J are matrix-vector products, which read each matrix element once for two flops. Each element of Y's large operand is used in only 81 multiply-adds. On those shapes the bytes, the per-element instructions and the engine that issues the loads should decide the cost.

A GPU port starts from the products, because that is where an emulated GEMM spends its arithmetic. On Trn2 the operands start on the host, the per-element work is a long VectorE chain, and TensorE waits on loads another engine issues. The useful question is which engine is busy, not how many GEMMs there are.

```mermaid
flowchart LR
  subgraph G["the GPU-port picture"]
    direction TB
    g1["fp64 operands"] --> g2["36 bf16 slice GEMMs<br/>the part to tune"] --> g3["fp64 result"]
  end
  subgraph T["one gemm_fp64 call on Trn2: share of an iteration, alkane20 / alkane40"]
    direction TB
    t1["host fp64 operands"] -->|"upload raw bits, about 14 GB/s<br/>24 % / 15 %"| t2["VectorE: exponents and split<br/>8 bf16 digits per element, 98 % busy<br/>29 % / 30 %"]
    t2 --> t3["slice-pair kernel, 36 products<br/>GpSimd issues 72 DMAs per K tile, 99 % busy<br/>TensorE 16–68 % active, PSUM never the bound<br/>21 % / 30 %"]
    t3 --> t4["VectorE: combine into float64 words<br/>5.5 % / 5 %"]
    t4 -->|"joins and download of Rp + 128 rows<br/>12 % / 12 %"| t5["host float64 result"]
    t6["launch copies and host launch time<br/>7 % / 6 %"] -.-> t3
  end
```

## The approach

The profile timed every upload, launch, split, combine and download with a device sync on each side, and captured each kernel's NEFF with `neuron-explorer` for per-engine active time, DMA counts and PSUM groups. The isolated calls cover 86–88% of the J/K `gemm_fp64` time inside the SCF. Four findings, each on a different engine:

- **The split is VectorE-bound.** The split kernels keep VectorE 98% busy at most shapes, at about 130 instructions per 128 × 512 tile, while ScalarE is about 10% busy and GpSimd 12%. Upload plus split is 53% of the time at alkane20 and 45% at alkane40.
- **Where the products matter, GpSimd bounds them.** The slice-pair kernel loads each pair's digit tiles separately for every K tile: 72 software DMAs per K tile, each issued by GpSimd at about 775 ns. GpSimd is 99% active, HBM reads are 5–11× the unique digit bytes, and TensorE is 16–68% active. PSUM drain bounds nothing.
- **The two matrix-vector calls are 47% and 70% of the time.** The kernel pads the single row to 128, so at most 1/128 of TensorE's work is useful, and each call uploads and splits a 500 MB chunk of the DF tensor.
- **The download and launches carry padding.** The combine downloads Rp + 128 rows of words to deliver M: 81 of 256 rows for alkane20's Y, and 246 MB for J's one result row. Y makes 249 launches, each about 0.1 ms outside the device.

The profile also bounded the GPU-shaped fix: Ozaki II's kernel, at its measured 0.55× of Ozaki I's time, would save at most 10% at alkane20 and 14% at alkane40, almost all on the matrix-vector calls.

Three of its six ranked changes went in, each with a deliberate tradeoff:

| change | release | what it does | the tradeoff |
|---|---|---|---|
| matrix-vector placement ([#175](https://github.com/trnsci/trnblas/pull/175)) | 0.19.0 | min(M, N) == 1 with host operands runs host fp64 `torch.matmul` | the host BLAS's accuracy and bits, not the Ozaki route's; `vector="ozaki"` keeps the old route |
| live rows ([#179](https://github.com/trnsci/trnblas/pull/179)) | 0.19.1 | the combine downloads the M result rows and a small flag block per launch | the flag copy costs 0.3–0.4 ms, so bands saving under 8 MB keep one download |
| views ([#180](https://github.com/trnsci/trnblas/pull/180)) | 0.19.1 | strided views of the resident digit stack, no 2.09 GB restack; small M × K launches widen from 1024 to 4096 columns | capped at 4096 because a fresh process traces each launch shape |

The placement is the architectural change: a matrix-vector product reads its matrix once, so the device route's 36 ms upload of a 500 MB chunk alone costs about what the host's whole 35 ms product does. The 0.19.1 changes keep the bits: every Y and K result's sha256 equals 0.19.0's, and so do the 27 shared kernel digests.

## Implementation

The placement, from [`trnblas/level3.py` at v0.19.1](https://github.com/trnsci/trnblas/blob/v0.19.1/trnblas/level3.py). It runs before any device work, so the call makes no launch and pays no first-call trace:

```python
# excerpt from gemm_fp64, after the argument checks
route = _vector_route(vector)
device = A.device
host_operands = A.device.type == "cpu" and B.device.type == "cpu"
a = a.detach().to("cpu", torch.float64)
b = b.detach().to("cpu", torch.float64)
if route == "host" and host_operands and min(a.shape[0], b.shape[1]) == 1:
    # placement, not a fallback (#174): the product is memory-bound on
    # the matrix, which is already here; uploading it costs as much
    return torch.matmul(a, b)
```

The live rows, from [`trnblas/nki/fp64_kernels.py` at v0.19.1](https://github.com/trnsci/trnblas/blob/v0.19.1/trnblas/nki/fp64_kernels.py). Each combine launch writes its words in rows 0 to Rp − 1 and its flags in the 128 rows after them:

```python
# excerpt from combine_bits_device
if 8 * N * (Rp + 128 - M) >= LIVE_ROWS_MIN_BYTES:
    # the M live rows of words, and the (128, rt) flag blocks (#177)
    if len(outs) == 1:
        live, fl = outs[0][:M], outs[0][Rp : Rp + 128, :rt].contiguous()
    else:
        live = torch.cat([r[:M] for r in outs], dim=1)
        fl = torch.cat([r[Rp : Rp + 128, :rt] for r in outs], dim=1)
```

And the step the profile found DMA-bound, unchanged in 0.19.1, from [`trnblas/nki/dispatch.py`](https://github.com/trnsci/trnblas/blob/v0.19.1/trnblas/nki/dispatch.py). Each call loads one A and one B slice tile for one K tile, so the 36 pairs load 16 distinct slice tiles 72 times:

```python
def _oz_mm(at, b, ps, s, t, k0, m0, TM, n0, nsizes, acc):
    """One K tile (rows k0 .. k0 + 127) of slice pair (s, t) into PSUM,
    accumulating iff `acc`."""
    W = sum(nsizes)
    a_t = nl.load(at[s, k0 : k0 + 128, m0 : m0 + 128 * TM])
    b_t = nl.load(b[t, k0 : k0 + 128, n0 : n0 + W])
    off = 0
    for j in range(len(nsizes)):
        for i in range(TM):
            nisa.nc_matmul(
                dst=ps[i][j],
                stationary=a_t[0:128, i * 128 : (i + 1) * 128],
                moving=b_t[0:128, off : off + nsizes[j]],
                accumulate=acc,
            )
        off += nsizes[j]
```

## What didn't work

**Rolling the split's loops (#163).** NKI 0.8's `nl.affine_range` and `nl.sequential_range` are Python ranges in the tracer, so the split kernel's trace grows with the operand's tile count, and with the trace cache off every fresh process pays it. #163 rolled the loops with `nl.fori_loop(unroll=False)`. For alkane10's six specializations, `get_cache_key` fell from 54.4 s to 0.75 s on the CI runner, bitwise. But the rolled kernel ran 1.28–1.33× slower even at four tiles per trip, against a 5% gate, so unrolled stays the default ([decision](https://github.com/trnsci/trnblas/pull/163#issuecomment-7686001256)).

The written hypothesis was runtime-offset DMA, and [#165's profile](https://github.com/trnsci/trnblas/issues/165#issuecomment-7694246402) ruled it out: both arms issue the same loads (18,000 against 18,498), and GpSimd's busy time doesn't move. The cost is on VectorE, bound in both arms. At (490, 254800), 65.5 ms became 86.7 ms:

- **SBUF rotation is lost.** Unrolled, neuronx-cc spreads tile inputs over 87 SBUF buffers; rolled, 4 are reused every trip, so the next tile can't load ahead. VectorE ALU instructions waiting on an earlier VectorE result rise from 51% to 79%.
- **Casts move to VectorE.** ScalarE runs 92.5% of the casts unrolled and 44% rolled.
- **Every trip ends in a drain:** 250 gaps of 13–15 µs.

That is the [address-rotation post's](2026-12-06-trnblas-address-rotation.md) mechanism from the other side: the compiler rotates buffers across straight-line code, and a rolled body leaves nothing to rotate. Nor does the trace saving stack with a persistent trace cache ([trnsci#219](https://github.com/trnsci/trnsci/issues/219)): cached, alkane20 mode a's first iteration took 19.4 s, against 413 s uncached.

**A wrong accuracy claim.** [#174](https://github.com/trnsci/trnblas/issues/174) promised the host route would be "at least as accurate" as 8-slice Ozaki. On the long-K d calls the Ozaki route is 6–26× tighter, because its exact integer sums don't grow with K. On the short-K J calls the host is tighter, because Ozaki's per-row scaling loses relative precision on small entries. Both are fp64-class. The [correction](https://github.com/trnsci/trnblas/issues/174#issuecomment-7716068417) landed before the merge.

**Estimates that ran high.** Both 0.19.1 changes saved 65–78% of their estimates (table below); the placement's held.

**Below the gate.** Part (b) of [#170](https://github.com/trnsci/trnblas/issues/170#issuecomment-7701517091), a row split of the column-exponent kernel, would save at most 1.2% of the alkane20 split pass, under a 2% gate. Closed.

**A loose end.** The alkane20 K kernel spent 88% of its span under `throttle_activity_1` (TensorE utilization limit 0.5), unexplained.

**Fit.** The large products fit: alkane40's K kernel keeps TensorE 68% active with the DMA queues at 206 GB/s per core. Host operands with little arithmetic per element fit badly: a matrix-vector product is the limit case, and short-K, very wide products like Y come next. Keeping the constant DF tensors' digits resident would fit at alkane20 (about 9.5 GB) but not at alkane40 (35 GB per orientation).

**Asks for AWS Neuron:**

- [aws-neuron-sdk#1510](https://github.com/aws-neuron/aws-neuron-sdk/issues/1510): derive the NEFF-cache key without a full trace and allocation pass in every fresh process, the cost #163 was written to avoid.
- A rolled loop that keeps SBUF buffers rotating across trips, or a partial unroll that `nki.simulate` runs. In NKI 0.8.0, `nl.fori_loop`'s `unroll` is a bool, and `nki.experimental.fori_loop(unroll=k)` unrolls in a compiler pass the simulator skips, so its digits can't be checked off the device.

## Numbers

Per iteration, by category, from the [#173 profile](https://github.com/trnsci/trnblas/issues/173#issuecomment-7715625859) (trnblas 0.18.1, phases timed with syncs):

| category | alkane20 | alkane40 |
|---|---|---|
| upload of raw fp64 bits (host link, about 14 GB/s) | 24% | 15% |
| emax and split kernels (VectorE) | 29% | 30% |
| **slice-pair kernel (the 36 products)** | **21%** | **30%** |
| launch block copies and launch host time | 7% | 6% |
| combine kernel | 5.5% | 5% |
| combine joins and download of words | 12% | 12% |
| other host time | 2% | 2% |

Selected kernels, engine active time per physical core as a share of the kernel's span:

| kernel | from | device ms | TensorE | VectorE | GpSimd | DMA queues | bound |
|---|---|---|---|---|---|---|---|
| slice-pair | K, alkane20 | 18.5 | 58% | 20% | 99.4% | 88%, 140 GB/s | GpSimd DMA issue |
| slice-pair | K, alkane40 | 18.8 | 68% | 43% | 99.2% | 98%, 206 GB/s | DMA issue and bandwidth |
| slice-pair | d, alkane20 | 52.5 | 26% | 7% | 99.7% | 59–62%, 105 GB/s | GpSimd DMA issue |
| slice-pair, 249 launches | Y, alkane20 | 0.097 each | 47% | 40% | 67% | – | launch: 0.19 ms each with a sync |
| split col (490, 254800) | Y, alkane20 | 65.4 | – | 97.8% | 12% | 11% | VectorE, 0.52 ns per element |
| split col (470935, 132) | d, alkane40 | 85.8 | – | 82% | 15–17% | – | VectorE, 1.38 ns per element |

Matrix-vector placement, per call ([#175 device rows](https://github.com/trnsci/trnblas/pull/175#issuecomment-7716466971)). The error is max \|C − ref\| / (\|A\|\|B\|):

| call | (M, K, N) | Ozaki route ms | host ms | Ozaki error | host error |
|---|---|---|---|---|---|
| d, alkane20 | (520, 120295, 1) | 153.4 | 35.3 | 3.1e-17 | 1.8e-16 |
| J, alkane20 | (120295, 520, 1) | 145.4 | 33.9 | 5.8e-16 | 8.8e-17 |
| d, alkane40 | (132, 470935, 1) | 406.7 | 40.8 | 1.1e-17 | 1.3e-16 |
| J, alkane40 | (470935, 132, 1) | 335.1 | 42.3 | 1.1e-15 | 1.3e-16 |

The SCF end to end, Ozaki route (0.18.1 behaviour) against host route (0.19.0), warm processes ([results](https://github.com/trnsci/trnblas/pull/175#issuecomment-7718667001)). Iterations, switch points and precision levels are unchanged in all nine pairs:

| system | mode | warm s | speed-up | ozaki8 s per iteration | \|ΔE\| host − Ozaki (Ha) |
|---|---|---|---|---|---|
| alkane20 | a | 35.9 → 22.1 | 1.62× | 3.951 → 2.456 | 1.4e-12 |
| alkane20 | b | 16.8 → 10.8 | 1.56× | 3.954 → 2.429 | 9.1e-13 |
| alkane30 | a | 138.5 → 69.1 | 2.00× | 15.374 → 7.647 | 4.5e-13 |
| alkane30 | b | 63.1 → 32.5 | 1.94× | 15.297 → 7.635 | 3.6e-12 |
| alkane40 | a | 423.4 → 159.5 | 2.65× | 47.033 → 17.696 | 4.5e-12 |
| alkane40 | b | 238.2 → 91.4 | 2.61× | 46.988 → 17.631 | 7.3e-12 |
| alkane40 | c | 273.4 → 112.2 | 2.44× | – | 6.5e-11 |

Mode a's host-route energies are within 1.4e-11 Ha of the PySCF reference. Staged mode b still wins, by less: a/b went from 2.14 / 2.20 / 1.78 to 2.05 / 2.13 / 1.74.

The Y and K calls per iteration, 0.19.0 against 0.19.1's two changes ([#179](https://github.com/trnsci/trnblas/pull/179#issuecomment-7720383314), [#180](https://github.com/trnsci/trnblas/pull/180#issuecomment-7721991682)), all bitwise:

| system | Y full-chunk call, 0.19.0 → both (ms) | Y + K, 0.19.0 (s) | live rows (s) | views (s) | both (s) |
|---|---|---|---|---|---|
| alkane20 | 280.6 → 226.5 | 1.595 | 1.48 | 1.459 | **1.348** |
| alkane40 | 254.8 → 208.0 | 11.538 | 10.93 | 10.485 | **9.879** |

Estimated against measured savings per iteration, alkane20 / alkane40 (s):

| change | #173 estimate | measured |
|---|---|---|
| matrix-vector placement (d and J calls) | 1.06 / 23.6 | 1.09 / 23.7 |
| live rows | 0.17 / 0.78 | 0.12 / 0.61 |
| views | 0.21 / 1.45 | 0.14 / 1.05 |

The launch-width cap, alkane20 full-chunk Y call; the last column is a fresh process's first-call time in kernel launches, with the trace cache off:

| launch width (launches) | steady ms | first-call kernel launches (s) |
|---|---|---|
| 1024, 0.19.0 (249) | 280.6 | 0.75 |
| **4096, 0.19.1 (63)** | 251.0 | 1.55 |
| 8192 (32) | 244.9 | 2.01 |
| 32768, uncapped (8) | 238.3 | 9.45 |

The 8192 and 32768 rows are from an earlier runner, whose 0.19.0 row was 280.8 ms. No end-to-end SCF has run on 0.19.1 yet.

## What's next

- The rest of [trnblas#173's ranked list](https://github.com/trnsci/trnblas/issues/173#issuecomment-7715625859), with its estimates per iteration (alkane20 / alkane40):
    - move about a third of the split's VectorE chain to ScalarE and GpSimd: −0.13 / −1.0 s;
    - split `Ym` once in `K = Ym^T Ym`: −0.11 / −0.87 s;
    - load each slice tile once per K tile and reuse it across the diagonals: 16–32 loads instead of 72, taking the alkane20 K kernel from 18.5 ms toward its TensorE floor of about 11 ms. Only −0.04 / −0.2 s here, but it would remove most of Ozaki II's kernel-time advantage.
- [trnblas#163](https://github.com/trnsci/trnblas/pull/163) needs rework that keeps input buffers rotating and casts on ScalarE before any re-gate. [#164](https://github.com/trnsci/trnblas/issues/164), rolling the GEMM kernel's loops, stays gated on [#165](https://github.com/trnsci/trnblas/issues/165).
- [trnblas#138](https://github.com/trnsci/trnblas/issues/138): `scheme="auto"` needs split, transfer and launch terms, not a GEMM count.
- [trnsci#196](https://github.com/trnsci/trnsci/pull/196): the SCF hasn't run on 0.19.1, and each iteration still uploads and splits the constant DF tensors, which #173 left as exemplar or API work.
- Trackers: trnblas [Phase 3](https://github.com/trnsci/trnblas/milestone/14), the suite's [Phase 3 milestone](https://github.com/trnsci/trnsci/milestone/3), the [architecture-native epic](https://github.com/trnsci/trnsci/issues/176), the [roadmap](https://trnsci.dev/roadmap/), the [suite tracker](https://github.com/trnsci/trnsci/issues/1) and [trnsci.dev](https://trnsci.dev).

## Takeaway

On Trainium, an emulated-precision GEMM is data movement and engine balance, and the arithmetic is the cheap part. Inside an SCF, the 36 slice-pair products took 21–30% of `gemm_fp64`'s time, and even they were bound by GpSimd issuing loads, not by TensorE. The host link, the VectorE split, the padded download and the launch count took the rest. The fixes that paid were placement and fewer bytes: a matrix-vector product stays where its matrix lives, and only live rows come back. Profile the engines before counting GEMMs.
