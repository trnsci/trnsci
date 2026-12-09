---
date: 2026-12-06
categories: [Deep dive, trnblas]
comments: true
---

# trnblas: the 3–4× that wasn't, and the 1.17× that was

In Trn2 window 9, a standalone-NKI build study found that forcing NKI's address rotation on made trnblas's tiled GEMM kernels 3.03–4.28× faster, bitwise equal, with no kernel change. The measurement was right and the baseline was wrong. Those NEFFs were built with `CompileOptions`, where NKI's own allocator fixes the tile addresses and by default opts them out of rotation. trnblas launches through torch-neuronx, where neuronx-cc allocates and rotation is already on, so forcing it compiles the identical kernel. What did move was the allocator: NKI's linear-scan allocator makes the DF-MP2 pair-energy kernel 1.17× faster at LNC=2, bitwise, and slows most other kernels. This post is for NKI kernel authors who benchmark outside the launch path they ship.

<!-- more -->

!!! note "Code status"
    No trnblas release changes. The address-rotation knob and the device probe are in review in [trnblas#147](https://github.com/trnsci/trnblas/pull/147), at default `auto`, which launches every kernel as before. Double buffering ([trnblas#143](https://github.com/trnsci/trnblas/issues/143)) is held, and per-kernel linear-scan allocation for `pair_energy_sym` ([trnblas#148](https://github.com/trnsci/trnblas/issues/148)) is open. The sweep ran on the #147 branch, which is trnblas 0.15.0 plus the knob. The GEMM, SYRK, DF-MP2 energy and Ozaki kernels it timed are unchanged in [trnblas 0.16.0](https://github.com/trnsci/trnblas/releases/tag/v0.16.0). Device numbers are from a trn2.3xlarge on public Neuron SDK 2.33.1 (neuronx-cc 2.28.7631, NKI 0.7.0, torch-neuronx 2.14.3): one logical core at LNC=2 on an exclusive whole chip unless stated, device-resident operands, medians of interleaved single-call repeats (20 at LNC=2) with a device sync per call. "Bitwise" means SHA-256 equality of the output bytes. Sources: [the #143 window-9 measurement](https://github.com/trnsci/trnblas/issues/143#issuecomment-7290481404), [the host BIR check](https://github.com/trnsci/trnblas/pull/147#issuecomment-7291782013), [the LNC=2 device results](https://github.com/trnsci/trnblas/pull/147#issuecomment-7301218734), [the final table with LNC=1](https://github.com/trnsci/trnblas/pull/147#issuecomment-7302015255), [the #143 decision](https://github.com/trnsci/trnblas/issues/143#issuecomment-7302020301) and [its addendum](https://github.com/trnsci/trnblas/issues/143#issuecomment-7302119987), and [#148](https://github.com/trnsci/trnblas/issues/148).


!!! note "Update (2026-12-09)"
    Per-kernel allocation shipped in [trnblas v0.17.0](https://github.com/trnsci/trnblas/releases/tag/v0.17.0) ([trnblas#152](https://github.com/trnsci/trnblas/pull/152)). The default, `TRNBLAS_ALLOCATOR=auto`, runs `pair_energy_sym_kernel` on NKI's linear-scan allocator and launches every other kernel as before. In Trn2 window 10 the DF-MP2 energy step at (64, 512, 2048) went from 126.7 to 108.0 ms (1.174×) on a quiet chip at LNC=2, and ran 1.206× faster at LNC=1. The (128, 512, 4096) shape gained only 1.03–1.06×. Every shape was bitwise, with the same bits at both LNCs ([window-10 results](https://github.com/trnsci/trnblas/pull/152#issuecomment-7515557515)). The address-rotation knob ([trnblas#147](https://github.com/trnsci/trnblas/pull/147)) is still in review, and double buffering ([trnblas#143](https://github.com/trnsci/trnblas/issues/143)) was closed as not planned.

## The problem

trnblas's tiled GEMM kernels are written the plain way: for each output tile, a loop over K that loads an A tile and a B tile into SBUF and accumulates their product in PSUM, one tile per operand per k-step. [#143](https://github.com/trnsci/trnblas/issues/143) opened on window-8 profiles of the 0.14.0 tile kernel. The loads for step k+1 waited on the Tensor Engine's semaphore for step k, exposing about 2–3.5 µs of DMA latency per step, and the Tensor Engine was busy for about a third of the kernel span. A scheduling model rebuilt from those semaphores predicted 1.71–1.81× from double-buffering the loads.

That is the cuBLAS reflex, and on a GPU it is the right one: a multi-stage shared-memory pipeline in the kernel, so the next K slice is in flight while the current one is multiplied. In window 9 the standalone-NKI build study measured it on 12 configurations (square 1024 and the DF-MP2 half-transform shape, times the six `_TILE_CANDIDATES`), by profiled kernel span, with run-to-run spread under 2%:

| variant, standalone builds | against | speed-up | outputs |
|---|---|---|---|
| PSUM fix ([#140](https://github.com/trnsci/trnblas/pull/140)) | the 0.14.0 kernel | 0.999–1.003× | bitwise |
| PSUM fix + hand double buffering | PSUM fix | 1.68–2.10× (1.77–2.04× at `tile_k = 64`) | bitwise, 12/12 |
| PSUM fix kernel unchanged, address rotation forced on | PSUM fix | **3.03–4.28×** | bitwise |

The first row matches the [PSUM post](2026-11-28-suite-psum-accumulate.md): the fix is free in this build too. Double buffering met #143's decision rule (at least 1.2× on both shapes, bitwise), and rotation beat it with no kernel change. With rotation on, the 64-row tiles became bound by DMA issue on GpSimd (91% busy) and their k-step fell from 3.4 µs to 0.69 µs. Trying rotation on every trnblas kernel came next, and that is where the 3–4× went.

## What the architecture suggests

A NeuronCore's engines and DMA queues run separate instruction streams that synchronise on semaphores. Whether a k-step's load overlaps the previous step's matmul depends on an address. If step k+1's tile is written to the same SBUF bytes that step k's matmul is reading, the DMA must wait for the matmul. That write-after-read wait is the serialisation the profiles showed.

Address rotation is the compiler's double buffering. A tile that every iteration reuses gets more than one SBUF address, and successive iterations cycle through them, so the DMA for step k+1 lands in a slot the Tensor Engine isn't reading. The source doesn't change; the allocation does. The cost is SBUF capacity, an extra copy of each rotating tile, which a hand double-buffered kernel pays too.

So the question is who assigns the addresses, and NKI 0.7.0 has two answers:

- **A standalone build**, `CompileOptions(target="trn2", lnc=2)`, runs NKI's default pipeline. NKI's linear-scan allocator gives each per-k-step tile a fixed address, and the default `AddressRotation.AUTO` opts fixed-address memory locations out of rotation. `ENABLE` overrides that.
- **A torch-neuronx launch**, which is what trnblas does, goes through `CompileKernel`. Unless `NKI_COMPILE_MODE` is set, it calls `disable_backend_optimizations()`, which turns off NKI's linear-scan allocation and instruction scheduling. neuronx-cc allocates and schedules, nothing has a fixed address, and `AUTO` already leaves rotation on.

```mermaid
flowchart LR
  subgraph SA["standalone build: CompileOptions(target, lnc)"]
    direction TB
    s1["NKI default pipeline<br/>NKI linear-scan allocator"] --> s2["per-k-step tiles get<br/>fixed SBUF addresses"]
    s2 --> s3["AUTO: fixed addresses opted out of rotation<br/>DMA k+1 waits for matmul k"]
    s2 --> s4["ENABLE: rotated<br/>2.3–5.1× faster than AUTO"]
  end
  subgraph TN["trnblas: torch-neuronx launch"]
    direction TB
    t1["CompileKernel:<br/>disable_backend_optimizations()"] --> t2["neuronx-cc allocates<br/>and schedules"]
    t2 --> t3["no fixed addresses:<br/>AUTO already rotates"]
    t3 --> t4["ENABLE: same BIR, same NEFF"]
  end
```

The 3.03–4.28× therefore compared the standalone pipeline under `AUTO` with the same pipeline under `ENABLE`, and neither is what `trnblas.gemm` launches. A CUDA GEMM usually spells its pipeline out in the kernel source. On Trainium the same NKI source becomes a serialised or an overlapped NEFF depending on the allocator, and the launch path picks the allocator.

## The approach

[#147](https://github.com/trnsci/trnblas/pull/147) tested rotation across the library. It adds a policy (`TRNBLAS_ADDRESS_ROTATION`, or `trnblas.set_address_rotation(policy, kernels=...)`), applied at every launch route with nki 0.7's `Kernel.with_address_rotation`, and a probe that records a bitwise digest, warm medians, a steady state and the NKI BIR cache hash per launch and setting. The hash was the cheapest measurement and the decisive one: if it doesn't change, the setting never reached the compiler.

The host check ran first, with no device. On the torch-neuronx path, `AUTO` and `ENABLE` gave identical BIR for all 41 probe launches, every kernel except the `gemm_fp64` pipeline's. Under NKI's linear-scan allocator they differed for every one. So the device run asked whether shipped trnblas is already at the rotated speed, with these settings:

| setting | compile path | role |
|---|---|---|
| shipped (`auto`) | torch-neuronx, neuronx-cc allocation | what trnblas launches today |
| `ENABLE` | the same | control: expected to be the same NEFF |
| standalone `AUTO` / `ENABLE` | NKI default pipeline, as a `CompileOptions` build | the #143 baseline and fast arm |
| linear-scan `AUTO` / `ENABLE` | `NKI_COMPILE_MODE=enable-alloc=linear`, ring mode | the allocator on its own |

The NKI-allocated settings turn off the allocator's silent fallback, so failures are recorded. A setting becomes a kernel's default only if it is bitwise and at least 5% faster than shipped at every measured shape.

The deliberate tradeoff is the knob itself. It does nothing on the shipped path, and #147 keeps it at `auto` anyway, as an experiment hook for `NKI_COMPILE_MODE` and standalone builds, where it does change kernels. The cost is a public setting that is inert by default; review decides whether it stays.

## Implementation

The k-loop of the default 128/128/512 tile kernel, from [`trnblas/nki/dispatch.py` at v0.16.0](https://github.com/trnsci/trnblas/blob/v0.16.0/trnblas/nki/dispatch.py). Nothing in it says how many SBUF addresses `a_t` and `b_tile` get:

```python
# excerpt from _gemm_kernel_128_128_512; k-step 0 is peeled above (trnsci#185)
for k in nl.affine_range(K // TILE_K - 1):
    k_off = (k + 1) * TILE_K
    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
```

The probe's settings, from [`scripts/probe_rotation.py` on the #147 branch](https://github.com/trnsci/trnblas/blob/b4fa88e4be740c0c7e92d2cdc1b24fc0ad898914/scripts/probe_rotation.py). The standalone pipeline is reached by building the eager handle with NKI's backend optimizations left on:

```python
ARM_SPECS = {  # (rotation policy, compile mode)
    "auto": ("auto", None),
    "enable": ("enable", None),
    "linear": ("auto", "enable-alloc=linear"),
    "linear_enable": ("enable", "enable-alloc=linear"),
    "bopt": ("auto", "bopt"),
    "bopt_enable": ("enable", "bopt"),
}
...
    if mode == "bopt" and not SELFTEST:
        import torch_neuronx

        wrap = torch_neuronx.wrap_nki
        D._wrap_nki = lambda k: wrap(k, _enable_backend_opt=True)
```

## What didn't work

**The 3–4× belonged to a build trnblas doesn't ship.** For all 26 rows of the sweep (24 kernels and two end-to-end calls), `ENABLE` on the shipped path gave the same BIR hash as `AUTO`, and its first call was a NEFF cache hit. Outputs were bitwise equal, the steady state within ±1%, and single-call medians 0.96–1.00× (on sub-millisecond kernels, 10–30 µs of host launch time for the second eager handle). The same held on the custom-op route, where checked, and in LNC=1 spot checks on 14 launches, each bitwise equal to its LNC=2 output. The effect itself reproduced: on the GEMM family, standalone `ENABLE` was 2.3–5.1× faster than standalone `AUTO`. But on those kernels standalone `AUTO` was 3–12× slower than shipped, and even with `ENABLE` the standalone build ran at 0.33–1.03× the shipped speed. The one case above 1.00× is `gemm_lnc_tn`, at 1.03× and only under contention.

**The decision rule was met, and it was the wrong rule.** #143's rule compared three standalone builds of the kernel with one another, and none of them was the NEFF trnblas launches. When a rewrite and a compiler flag both beat one baseline, by up to 2.1× and 4.3×, look at the baseline first. #147 states its rule against the shipped launch.

**Double buffering is held.** Its 1.68–2.10× was against the same standalone `AUTO` baseline. In the same data, the double-buffered kernel is 1.51–2.13× slower (median 1.82×) than the rotated build, which on the tile kernels is slower than shipped. A double-buffered kernel compiled through torch-neuronx was never timed, so its gain against production trnblas is unmeasured and may be negative. No kernel gets rewritten until a window times one.

**The probe's first guess at the baseline was wrong too.** The host check named the linear-scan setting as #143's baseline. On the device, rotation made no difference under it, although the BIR differed. The standalone settings that do reproduce #143 were added mid-block, so the first timing pass has four settings and later passes six. Put together: where `ENABLE` changes the BIR, it doesn't change the time, and where it changes the time, trnblas doesn't launch.

**The allocator win is one kernel wide.** NKI's linear-scan allocator makes `pair_energy_sym` 1.17× faster at LNC=2 and 1.21× at LNC=1, bitwise. It is slower on the GEMM tiles, ragged and LNC GEMMs (0.32–0.99×), `fused_gemm_energy` (0.48×), SYRK (0.87×) and the Ozaki GEMM (0.93×). The fp64 vector and combine kernels and the Ozaki exponent, split and CRT kernels land at 0.96–1.04×, short of the 5% rule. `NKI_COMPILE_MODE` is process-wide, so a library can't pick NKI's allocator for one kernel and neuronx-cc's for the next. Why `pair_energy_sym` is the exception wasn't profiled. It keeps its operands resident in SBUF ([DF-MP2 correction post](2026-10-31-trnblas-dfmp2-correction.md)), where the GEMM tiles stream a new tile every k-step; whether that is the cause is open.

**A loose end.** Window 9 captured no profile of the torch-neuronx NEFF, and #143 doesn't record which compile path its window-8 captures used. "neuronx-cc already overlaps the k-step loads" is inferred from the times, not read from a trace.

**Fit.** A tiled GEMM's streaming loop is the shape the Tensor Engine and DMA queues were built for, and on the shipped path, at the shapes measured, the compiler's own allocation was at least as fast as either form of explicit pipelining tried. That is a good-fit result that reads as a non-result, and it lands on kernels that aren't trnblas's device value: under `auto` on the native device, plain GEMMs go to aten, apart from the LNC-split GEMM in the DF-MP2 half-transform region, where rotated standalone reached only 0.81–1.03× of shipped. The tile kernels run under `set_backend("nki")`, so even a real 3× would have reached users only by opt-in. The awkward fit is the controls: the one lever with a measured win can't be chosen per kernel.

**Asks for AWS Neuron:**

- A per-kernel allocation option on the torch-neuronx path, in the style of `Kernel.with_address_rotation`, rather than a process-wide `NKI_COMPILE_MODE`. trnblas#148 is a measured case for it.
- A record of which allocator and scheduler compiled a kernel, as a compile-log line or a NEFF metadata field. trnblas learned that a standalone build and a torch-neuronx launch use different pipelines by reading `CompileKernel._compile_opts` in nki 0.7.0, after the 3–4× had been reported.
- A sentence next to `AddressRotation` saying that `AUTO` opts out only fixed-address memory locations, so its effect depends on which allocator ran.

## Numbers

Speed-ups are shipped time divided by the setting's time, so above 1 is faster than what trnblas launches today. LNC=2. Rows marked † take their standalone columns from shared passes on core 0 or 1, with the settings interleaved in one process. The full 26-row table is in [#147](https://github.com/trnsci/trnblas/pull/147#issuecomment-7302015255).

| kernel | shapes | shipped ms | ENABLE, shipped path | standalone AUTO | standalone ENABLE | ENABLE gain, standalone | linear-scan |
|---|---|---|---|---|---|---|---|
| GEMM tile 128/128/512 | DF-MP2 ×2, 1024³, 4096³ | 0.309–11.282 | 0.97–1.00× | 0.18–0.32× | 0.59–0.77× | 2.30–3.28× | 0.57–0.75× |
| GEMM tile 64/128/128 † | DF-MP2 ×2, 1024³, 4096³ | 0.444–48.448 | 0.98–1.00× | 0.08–0.21× | 0.33–0.98× | 3.84–4.58× | 0.32–0.91× |
| `gemm_ragged` | DF-MP2 ×2 | 1.464–1.811 | 0.99–1.00× | 0.19–0.25× | 0.59–0.76× | 3.11–3.20× | 0.58–0.72× |
| `gemm_lnc` † | DF-MP2 ×2, 1024³, 4096³ | 0.204–3.994 | 0.96–0.99× | 0.17–0.61× | 0.84–0.98× | 1.60–5.09× | 0.83–0.97× |
| `gemm_lnc_tn` † | DF-MP2 ×2, 1024³, 4096³ | 0.209–3.774 | 0.99–1.00× | 0.19–0.60× | 0.81–1.03× | 1.72–4.20× | 0.80–0.99× |
| SYRK | 2048×4096 | 3.934 | 1.00× | 0.28× | 0.89× | 3.15× | 0.87× |
| `fused_gemm_energy` | 512×2048 | 0.360 | 0.96× | 0.16× | 0.50× | 3.09× | 0.48× |
| `pair_energy_sym` | 64×512×2048 | 1.986 | 1.00× | 0.65× | 0.90× | 1.40× | **1.17×** |
| Ozaki GEMM | 4096³ | 3.475 | 1.00× | 0.24× | 0.87× | 3.70× | 0.93× |
| Ozaki II GEMM, b7 | 4096³ | 1.908 | 0.99× | 0.28× | 0.97× | 3.53× | 0.92× |
| Ozaki exponent max | 4096 | 0.481 | 0.99× | 0.68× | 1.02× | 1.49× | 1.04× |
| fp64 `dotff` | 1e6 | 0.409 | 0.96× | 0.87× | 1.00× | 1.15× | 0.96× |
| DF-MP2 energy step, end to end | 64×512×2048, 64 launches | 127.146 | 1.00× | – | – | – | 1.17× |
| `gemm_fp64`, end to end | 4096³, k = 8 | 113.465 | 1.00× | – | – | – | 0.96× |

The DF-MP2 shapes are the half-transform's (3267, 8400, 241) and (8192, 3508, 241). Every setting gave the same output bytes for every kernel and shape. The linear-scan `ENABLE` column is left out because rotation made no difference under that allocator.

The allocator result at (nocc, nvir, naux) = (64, 512, 2048), from [#148](https://github.com/trnsci/trnblas/issues/148):

| | shipped | linear-scan | speed-up | outputs |
|---|---|---|---|---|
| one `pair_energy_sym` launch, LNC=2, exclusive chip | 1.986 ms | 1.696 ms | 1.17× | bitwise |
| energy step, 64 launches, LNC=2 | 127.1 ms | 108.3 ms | 1.17× | bitwise |
| one launch, LNC=1, physical core 0, shared chip | 3.767 ms | 3.124 ms | 1.21× | bitwise |
| energy step, LNC=1 | 242.1 ms | 199.9 ms | 1.21× | bitwise |

The energy step launches the kernel once per occupied row, so its speed-up matches the single launch's. Not measured: other DF-MP2 sizes, or more than one logical core.

## What's next

- [trnblas#148](https://github.com/trnsci/trnblas/issues/148): linear-scan allocation for `_pair_energy_sym_kernel` alone, one candidate being a dedicated eager handle built while `NKI_COMPILE_MODE` is set (the mode is read at the first-call compile). Then the custom-op route, nocc 128 / naux 4096, `set_cores`, and a bitwise check against the shipped kernel.
- [trnblas#147](https://github.com/trnsci/trnblas/pull/147) stays in review: the knob as an experiment hook at `auto`, or the probe alone.
- [trnblas#143](https://github.com/trnsci/trnblas/issues/143): double buffering waits for a timing against the torch-neuronx NEFF.
- The [Phase 3 milestone](https://github.com/trnsci/trnblas/milestone/14), the [roadmap](https://trnsci.dev/roadmap/), the [suite tracker](https://github.com/trnsci/trnsci/issues/1) and [trnsci.dev](https://trnsci.dev).

## Takeaway

On Trainium, whether a GEMM's next load overlaps its current matmul is decided by whatever assigns the SBUF addresses, and the launch path decides that, not the kernel source. A standalone build and a torch-neuronx launch of the same NKI function run different allocators, so a speedup on one says little about the other. trnblas's 3–4× was the gap between two builds it doesn't ship; its 1.17× is the gap between the allocator it ships and one it could choose for a single kernel. Measure against the production compile path, and compare BIR hashes before timing anything: if the hash doesn't move, the clock won't either.
