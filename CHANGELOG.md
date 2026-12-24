# Changelog

All notable changes to the trnsci umbrella package.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `conda-recipes/trnsci` pins trnsci 0.2.11 (sdist sha256 from PyPI), as the
  0.2.10 recipe followed its release.

## [0.2.11] — 2026-12-24

### Added

- `examples/quantum_chemistry/scf_staged_precision.py`: staged-precision
  DF-RHF / DF-RKS SCF ([#172](https://github.com/trnsci/trnsci/issues/172),
  step E4 of [#169](https://github.com/trnsci/trnsci/issues/169)). One SCF
  on PySCF integrals runs in three modes: (a) fp64-class everywhere through
  `trnblas.gemm_fp64`, (b) fp32 until the density settles, then fp64-class,
  (c) precision from the commutator residual, including fewer Ozaki slices.
  Each run records the final energy error against a host fp64 reference, the
  iterations, the wall time and the $ per converged SCF. It uses
  trnsolver's `density_purification(..., transforms=)` (trnsolver#154,
  released in 0.26.0), and `--transforms device` runs the fp32 SP2 stage's
  transforms on the device (#237). It ran on Trn2 in windows 9–13; window
  12's `host64` energies are bitwise equal to window 11's (#226, #236).
  `WINDOW9_SCF.md` is the Trn2 runbook. Window 13 measured trnblas 0.21.0
  in it (#241).

### Changed

- Extras require trnblas>=0.21.0 (2026-12-23), validated on Trn2 in window
  13 (#241). `gemm_fp64` (Ozaki I) runs two diagonals per pass from K = 4096
  on, so one streamed chunk of slices feeds both diagonals' pairs
  (trnblas#192, #193). The bits change against 0.20.0 for K ≥ 4096, and
  `TRNBLAS_OZAKI_DIAG_PASS=1` restores 0.20.0's. On the device the K kernel
  is 30 % faster at alkane20 and 15 % at alkane40, and the DF-SCF exemplar's
  K call 5.5 %, with iteration counts unchanged.
- `conda-recipes/trnsci` pins trnsci 0.2.10 (sdist sha256 from PyPI), as the
  0.2.9 recipe followed its release.
- `conda-recipes/trnblas` builds 0.21.0 (sdist sha256 from PyPI), and the
  trnsci recipe's run minimum matches `[all]`.
- `docs/nki_validation_status.md` and `docs/roadmap.md` describe trnblas
  0.21.0's device validation and window 13's release conformance: 0 NEW at
  LNC 2 and 1 for trnblas 0.20.0 and 0.21.0, trnsolver 0.28.0, trnsparse
  0.19.1 and trntensor 0.29.0 (#241). Window 13's determinism soak ran
  16,219 units with 0 DIFFERS, all 61 keys unchanged since window 12 (#195).

## [0.2.10] — 2026-12-20

### Changed

- Extras require the window-12 releases (2026-12-20), all validated on Trn2
  in window 12 (#236):
  - trnblas>=0.20.0: three `gemm_fp64` device-path changes, with bits
    unchanged (trnblas#183, #185, #187). Each Gram product's operand is split
    once. The split kernel's exact steps and casts run on ScalarE, with small
    integers in bf16. The slice loads go in K chunks on the hardware DGE.
    Together they take the #196 DF-SCF exemplar's Y + K calls per iteration
    from 1.342 to 1.104 s at alkane20 and from 9.925 to 8.374 s at alkane40.
    The whole-SCF warm time at alkane40 drops by 10 %.
  - trnsolver>=0.28.0: float64/complex128 `eigh` on the device is 15–94×
    faster (contiguous host results, trnsolver#176). SP2's last two steps take
    a fixed branch (trnsolver#164).
  - trntensor>=0.29.0: `df_exchange` runs the column-grouped kernels above 512
    orbitals under `"auto"`, 2.5–2.7× faster than the blocked aten route
    (trntensor#158). The aten route is blocked over aux columns
    (trntensor#157), and device gathers past 2^24 rows work (trntensor#134).
  - trnsparse>=0.19.1: launches keep no kernel results in frame locals
    (trnsparse#154).
- `conda-recipes/trnsci` pins trnsci 0.2.9 (sdist sha256 from PyPI), as the
  0.2.8 recipe followed its release.
- `conda-recipes/trnblas`, `trnsolver`, `trnsparse` and `trntensor` build
  0.20.0, 0.28.0, 0.19.1 and 0.29.0 (sdist sha256 from PyPI), and the trnsci
  recipe's run minimums match `[all]`.
- `docs/nki_validation_status.md` and `docs/roadmap.md` describe the four
  window-12 releases and their device validation (#236). Window 12's
  determinism soak ran 17,420 units with 0 DIFFERS, all 61 keys unchanged
  since window 11 (#195).

## [0.2.9] — 2026-12-15

### Changed

- Extras require trnblas>=0.19.1 (2026-12-15). It includes 0.18.1's LNC=2
  ozaki device-split fixes (trnblas#167, #169, #171) and adds 0.19.0's
  placement of `gemm_fp64` matrix-vector products on the host (trnblas#175).
  On Trn2 in window 11 (#226), the #196 DF-SCF exemplar's mode a runs 1.62x
  faster at alkane20, 2.00x at alkane30 and 2.65x at alkane40, against
  trnblas 0.18.1. Iterations are unchanged and |ΔE| is at most 6.5e-11 Ha.
  0.19.1 adds two `gemm_fp64` device-path changes, with bits unchanged.
  The combine downloads only the live result rows (trnblas#179). Small-K
  products launch on views, with fewer, wider launches (trnblas#180).
  Together they take the DF-SCF Y + K calls per iteration from 1.595 to
  1.348 s at alkane20 and from 11.538 to 9.879 s at alkane40.
- `conda-recipes/trnsci` pins trnsci 0.2.8 (sdist sha256 from PyPI), as
  the 0.2.7 recipe followed its release.
- `conda-recipes/trnblas` builds trnblas 0.19.1 (sdist sha256 from PyPI), and
  the trnsci recipe's run minimum is trnblas >=0.19.1, matching `[all]`.
- `docs/nki_validation_status.md` and `docs/roadmap.md` describe trnblas
  0.19.1 and its window-11 validation (#226). The other five validation rows
  name the `nki>=0.8.0` floor releases (trnfft 0.32.0, trnrand 0.16.0,
  trnsolver 0.27.0, trnsparse 0.19.0, trntensor 0.28.0), which window 11's
  determinism soak ran on the device with 0 DIFFERS over 61 keys (#195).
- The `[torchneuron]` extra requires `nki>=0.8.0` (Neuron SDK 2.34), matching
  every library's own `[torchneuron]` extra since 2026-12-11; it had `nki>=0.6`.

## [0.2.8] — 2026-12-11

### Changed

- Extras require the 2026-12-11 releases: trnblas>=0.18.0, trnfft>=0.32.0,
  trnrand>=0.16.0, trnsolver>=0.27.0, trnsparse>=0.19.0 and trntensor>=0.28.0.
  Each library's `[torchneuron]` extra now requires `nki>=0.8.0` (Neuron SDK
  2.34), validated on Trn2 in window 10.5
  ([#205](https://github.com/trnsci/trnsci/issues/205)). SDK 2.33 is no longer
  supported on the native path; the `[neuron]` (PyTorch/XLA, Trn1) extras are
  unchanged. These releases change packaging, CI and docs only.
- `conda-recipes`: the six library recipes pin the new releases (sdist sha256
  from PyPI); the trnsci recipe's run minimums match `[all]`. The trnsci recipe
  itself pins trnsci 0.2.7 (sdist sha256 from PyPI), as the 0.2.6 recipe
  followed its release, and moves to 0.2.8 after this sdist is published.
- docs: roadmap versions; a validation-status note on the floor releases.

## [0.2.7] — 2026-12-11

### Changed

- `[all]`, `[solver]` and `[tensor]` extras: trnsolver>=0.26.1 and
  trntensor>=0.27.2, the window-10.5 releases (SDK 2.34 / NKI 0.8.0,
  [#205](https://github.com/trnsci/trnsci/issues/205)). trnsolver 0.26.1 fixes
  `gmres_ir` with float64 input on SDK 2.34; trntensor 0.27.2 resolves
  lazy-conj operands before `einsum` on the device.
- `conda-recipes`: the trnsolver and trntensor recipes pin the new releases
  (sdist sha256 from PyPI); the trnsci recipe's run minimums match `[all]`.
  The trnsci recipe itself pins trnsci 0.2.6 (sdist sha256 from PyPI), as the
  0.2.5 recipe followed its release, and moves to 0.2.7 after this sdist is
  published.
- docs: validation-status and roadmap rows for trnsolver 0.26.1 and
  trntensor 0.27.2 (window 10.5).

### Fixed

- `examples/mlip`: warm the host math ops before a process's first CPU
  reference, so the fp32 reference is no longer intermittently wrong by
  about −1 eV in a fresh process
  ([#218](https://github.com/trnsci/trnsci/issues/218),
  [#220](https://github.com/trnsci/trnsci/pull/220)).

## [0.2.6] — 2026-12-09

### Added

- `examples/mlip`: chain chunks, `mace_trnsci_step.py --edge-chunk-chain on`
  (the default with `--edge-chunk`): each interaction's radial weights are
  formed per edge chunk inside the chunked conv_tp + message sum, so the
  `[E, 512 + 1280]` radial weights, the next per-edge limit after the
  messages, are never materialised
  ([#198](https://github.com/trnsci/trnsci/issues/198)). Bitwise against the
  unchunked step with the same radial functions. `edge_chunk.memory_estimate`
  and `--plan-only` give the per-logical-core device memory estimate.
- `examples/mlip/run_guard.py` and `mace_trnsci_step.py --guard`: a device
  out-of-memory error, or a stall after one, is recorded in `--json` and
  exits 3 or 4 instead of hanging (#198).

### Fixed

- `examples/mlip`: `--split-check` runs each isolated structure in the
  batch's own edge chunks (it ran them unchunked, and out of memory at
  216 × 32), and the `MLIP_REF_CACHE` key carries across machines: positions
  on a 1e-4 Å grid with the exact positions verified on a hit, and the torch
  release without its local label (#198). Entries written by earlier
  versions never hit. `cpu_ref.py --require-cached` checks a cache.

### Changed

- Extras minimums: `trnblas>=0.17` (per-kernel NKI allocator, `gemm_fp64`
  device combine at any N), `trnsolver>=0.26` (`density_purification`,
  batched `cg_block` reductions), `trnsparse>=0.18.1` (feature-split
  `segment_sum` / `gather` in 2^29-byte row blocks) and `trntensor>=0.27.1`
  (seeded `cp_decompose` reproducible on the device). trnfft and trnrand are
  unchanged. The trnsci conda recipe's `run` minimums follow, and the four
  library recipes pin the new releases (sdist sha256 from PyPI);
  trnsolver's recipe now needs `trnblas >=0.16`.
- `docs/nki_validation_status.md` and `docs/roadmap.md`: window-10 rows
  ([#35](https://github.com/trnsci/trnsci/issues/35#issuecomment-7540324802)).
- `conda-recipes/trnsci` pins trnsci 0.2.5 (sdist sha256 from PyPI), as
  the 0.2.4 recipe followed its release.

## [0.2.5] — 2026-12-01

`pip install "trnsci[all]==0.2.5"` requires the three releases from Trn2
window 9 ([#35](https://github.com/trnsci/trnsci/issues/35#issuecomment-7310484911)):
trnblas 0.16.0, trnfft 0.31.0 and trnsolver 0.25.0.

### Added

- `examples/mlip/edge_chunk.py` and `mace_trnsci_step.py --edge-chunk E`:
  conv_tp and the receiver message sum in chunks of whole receiver tiles, so
  the `[E, 5120]` per-edge messages that capped one Trn2 logical core at about
  300k edges are never materialised
  ([#178](https://github.com/trnsci/trnsci/issues/178)). The results are
  bitwise equal to the unchunked step. `--chunk-check` compares the two in
  one process, and `out_sha256` compares them across runs.
  The Trn2 window-9 device results are on [#197](https://github.com/trnsci/trnsci/pull/197).

### Changed

- Extras minimums: `trnblas>=0.16` (column-batched `fp64.dot_cols` /
  `nrm2_cols`), `trnfft>=0.31` (`precision="dw"` for mixed-radix lengths)
  and `trnsolver>=0.25` (`reduction="auto"` by default in `cg` and
  `gmres`). trnrand, trnsparse and trntensor are unchanged. The trnsci
  conda recipe's `run` minimums follow, and the three library recipes pin
  the new releases (sdist sha256 from PyPI); the trnsolver recipe adds its
  new `trnblas >=0.14` run dependency. The trnsci recipe itself moves to
  0.2.5 after the sdist is published.
- docs: validation-status and roadmap rows for the three releases.
- `conda-recipes/trnsci` pins trnsci 0.2.4 (sdist sha256 from PyPI), as
  the 0.2.3 recipe followed its release.

## [0.2.4] — 2026-11-28

`pip install "trnsci[all]==0.2.4"` requires the five releases from Trn2
window 8 ([#35](https://github.com/trnsci/trnsci/issues/35#issuecomment-7236349813)):
trnblas 0.15.0, trnfft 0.30.0, trnsolver 0.24.0, trnsparse 0.18.0 and
trntensor 0.27.0.

### Added

- `examples/mlip/`: MACE-style MLIP exemplar, CPU step
  ([#170](https://github.com/trnsci/trnsci/issues/170)). It profiles energy +
  forces of the public MACE-MP-0b2 medium model, gives plain-PyTorch
  references for the two block contracts (equivariant contraction:
  trnsci/trntensor#138; graph gather / segment sum: trnsci/trnsparse#139), a
  capture script and a candidate checker, and commits a 335 KiB fixture.
  The tests run on CPU without MACE.
- `examples/mlip/`: fused ops for the aten remainder of the MACE step
  ([#178](https://github.com/trnsci/trnsci/issues/178), item 1).
  `mace_trnsci_step.py --fuse sh,edge,zbl,linear,skip` (or `all`) swaps in
  `trnsci_fused.py`, which uses trntensor's `spherical_harmonics`,
  `edge_chain` and `equivariant_linear` plus an exemplar-side ZBL pair
  energy per edge with an analytic backward. They work with the batched,
  bucket-padded `Step`: padding edges contribute exactly zero. With
  `--region-backend neuron` their bodies run as compiled graphs.
  `--count-ops` estimates the device dispatches per step, counting each
  block or fused call as one launch per direction. At 216 atoms
  (bucket 224 / 10,752) the estimate is 1,523 unfused and 230 with every
  fusion. Unpadded, the estimate is 1,474; Trn2 measured 1,530.
  `check_fused.py` checks each fused op against MACE at the six exemplar
  captures. It compares the output and the input gradient for the real
  force-step cotangent against MACE fp32 and fp64.
- `examples/mlip/cpu_ref.py`: opt-in CPU-reference cache
  (`MLIP_REF_CACHE=<dir>`, filled with `python cpu_ref.py --structure …
  --seeds 0-63`), keyed by the exact inputs, the model parameters, the
  thread count and `stress`. A cached reference keeps its measured
  `cpu_ref_s` and is reported as `cpu_ref_cached`. At 1728 atoms the
  reference takes ~40 s per structure on 2 threads, which alone exceeded a
  device-run slot at batch 32 (window 8).
- `mace_trnsci_step.py --count-ops` also records `measured_dispatches`: the
  top-level host dispatches of one step from the PyTorch profiler, one per
  compiled-region call plus every operator outside one (`total`, and
  `non_view` without views and copy-free composites). The dispatch-mode
  counts now run with the region backend off, because TorchDynamo does not
  trace under a dispatch mode; before, `--fuse … --region-backend neuron
  --count-ops` failed after the timing.
- `CITATION.cff` (Citation File Format 1.2.0) so the suite can be cited; GitHub shows a "Cite this repository" entry.

### Changed

- Extras minimums: `trnblas>=0.15` (device combine for `gemm_fp64`),
  `trnfft>=0.30` (`precision="dw"` FFT), `trnsolver>=0.24`, `trnsparse>=0.18`
  and `trntensor>=0.27` (fused MLIP ops for the
  [MLIP exemplar](https://github.com/trnsci/trnsci/issues/178)); all five carry the
  PSUM accumulation fix ([#185](https://github.com/trnsci/trnsci/issues/185)).
  trnrand is unchanged. The trnsci conda recipe's `run` minimums follow, and
  the five library recipes pin the new releases (sdist sha256 from PyPI). The
  trnsci recipe itself moves to 0.2.4 after the sdist is published.
- docs: validation-status and roadmap rows for the five releases.
- `conda-recipes/trnsci` pins trnsci 0.2.3 (sdist sha256 from PyPI), as
  the 0.2.2 recipe followed its release.

## [0.2.3] — 2026-11-25

`pip install "trnsci[all]==0.2.3"` requires the four releases from Trn2
window 7 ([#35](https://github.com/trnsci/trnsci/issues/35#issuecomment-7134816917)):
trnblas 0.14.0, trnrand 0.15.0, trnsparse 0.17.0 and trntensor 0.26.0.

### Changed

- Extras minimums: `trnblas>=0.14` (`gemm_fp64(scheme="ozaki2")`, an Ozaki
  scheme II prototype, and `trnblas.fp64`, fp64-class vector arithmetic on
  the device, [#169](https://github.com/trnsci/trnsci/issues/169)),
  `trnrand>=0.15` (the dormant XLA deprecation hook, as in the other five
  libraries, [#136](https://github.com/trnsci/trnsci/issues/136)),
  `trnsparse>=0.17` (`segment_sum` / `gather` / `segment_plan` for the MLIP
  exemplar, [#170](https://github.com/trnsci/trnsci/issues/170), and an
  exact `kernel_matmul` square-operator diagonal) and `trntensor>=0.26`
  (`trntensor.equivariant`: `conv_tp` and `symmetric_contraction` with
  registered backwards). trnfft and trnsolver are unchanged. The trnsci
  conda recipe's `run` minimums follow, and the four library recipes pin the
  new releases (sdist sha256 from PyPI). The trnsci recipe itself moves to
  0.2.3 after the sdist is published.
- docs: validation-status and roadmap rows for the four releases.
- `conda-recipes/trnsci` pins trnsci 0.2.2 (sdist sha256 from PyPI), as
  the 0.2.1 recipe followed its release.

## [0.2.2] — 2026-11-10

`pip install "trnsci[all]==0.2.2"` requires the two silent-correctness patch
releases validated on Trn2
([#35](https://github.com/trnsci/trnsci/issues/35#issuecomment-6761384230)):
trnsparse 0.16.1 and trntensor 0.25.2, both from the int32/int64 device audit
([#135](https://github.com/trnsci/trnsci/issues/135)).

### Changed

- Extras minimums: `trnsparse>=0.16.1` (device `from_dense` returned wrong
  indices and values above 2^24 elements) and `trntensor>=0.25.2` (integer
  einsum on the device rounded above 2^24, and int32/int64 `out=` copies of
  transposed results were rounded). The others are unchanged. The trnsci
  conda recipe's `run` minimums follow, and the trnsparse and trntensor
  recipes pin the new releases (sdist sha256 from PyPI). The trnsci recipe
  itself moves to 0.2.2 after the sdist is published.
- docs: validation-status and roadmap rows for trnsparse 0.16.1 and trntensor
  0.25.2.
- `conda-recipes/trnsci` pins trnsci 0.2.1 (sdist sha256 from PyPI), as
  the 0.2.0 recipe followed its release.

## [0.2.1] — 2026-11-10

`pip install "trnsci[all]==0.2.1"` requires the window-6 releases validated
on Trn2 ([#35](https://github.com/trnsci/trnsci/issues/35)): trnblas 0.13.0
(`gemm_fp64`), trnsolver 0.23.0 and trnsparse 0.16.0.

### Added

- `scripts/check_docs_drift.py` and the weekly `docs-drift.yml` workflow
  ([#151](https://github.com/trnsci/trnsci/issues/151)). The script reports
  `[[described:]]` site rows older than PyPI, extras minimums below a
  library's latest minor, a published meta-package that trails the repo, and
  `[torchneuron]` extras that differ from the libraries'. On drift the
  workflow opens or updates one `docs-stale` issue; it doesn't touch the docs
  build.
- The drift check also compares each `conda-recipes/*/recipe.yaml` with
  PyPI: version, sdist `sha256` and `run` requirements, the `trnsci`
  recipe's `run` minimums with `[all]` in `pyproject.toml`, and any
  `python_min` override with conda-forge's global minimum
  ([#159](https://github.com/trnsci/trnsci/issues/159)).

### Changed

- Extras minimums: `trnblas>=0.13` (0.13.0 adds `gemm_fp64`, an fp64-class
  Ozaki GEMM on the Tensor Engine) and `trnsparse>=0.16` (0.16.0 fixes two
  silent wrong results: complex V in `kernel_matmul`, and fused BSR CG at
  65,536 or more blocks), and `trnsolver>=0.23` (0.23.0: LNC-invariant
  `cg` / `gmres` / `cg_block` reductions; `solve_spd` reads `B.shape ==
  A.shape[:-1]` as a batch of vectors, as `torch.linalg.solve` does). The
  others are unchanged. The trnsci conda
  recipe's `run` minimums follow, and the trnblas, trnsolver and trnsparse
  recipes pin the new releases.
- The `trnsci` conda recipe depends on all six libraries (trnblas >=0.12.1,
  trnfft >=0.29.0, trnrand >=0.14.0, trnsolver >=0.22.1, trnsparse >=0.15.0,
  trntensor >=0.25.1). Conda has no extras, so `conda install trnsci` now
  installs the full suite, like `pip install trnsci[all]`
  ([#159](https://github.com/trnsci/trnsci/issues/159)).
- The conda recipes use the v1 `recipe.yaml` format, which
  conda-forge/staged-recipes requires for new recipes, and conda-forge's
  global `python_min` instead of a 3.10 override
  ([#159](https://github.com/trnsci/trnsci/issues/159)).

### Fixed

- `conda-recipes/` pinned trnsci 0.1.0, trnblas 0.4.0 and similarly old
  releases of the other five. They now pin trnsci 0.2.0, trnblas 0.12.1,
  trnfft 0.29.0, trnrand 0.14.0, trnsolver 0.22.1, trnsparse 0.15.0 and
  trntensor 0.25.1, with `setuptools >=77` in `host` (the SPDX `license`
  string needs it) and no `import trnsci` test, since the meta-package has
  no module ([#159](https://github.com/trnsci/trnsci/issues/159)).

## [0.2.0] — 2026-11-08

First meta-package release since 0.1.0. `pip install "trnsci[all]==0.2.0"`
now requires the releases validated on Trn2 (#35, #152).

### Changed

- Extras minimums raised to the current releases: `trnfft>=0.29`,
  `trnblas>=0.12.1`, `trnrand>=0.14`, `trnsolver>=0.22.1`, `trnsparse>=0.15`,
  `trntensor>=0.25.1` (0.1.0 required `trnfft>=0.7`, `trnblas>=0.3` and
  `>=0.1` for the rest). An existing environment upgrading to 0.2.0 now moves
  past the releases with known silent wrong results.
- Installation page and README: dropped the "PyPI meta-package is still
  0.1.0" caveat; document `trnsci[all,torchneuron]` for Trn2/Trn3.

### Fixed

- `examples/quantum_chemistry/df_mp2_synthetic.py`: the pair-energy stage
  computed only the direct term `Σ T²/Δ` (about 30% off the closed-shell
  DF-MP2 energy on the demo system). It now calls `trntensor.mp2_energy`,
  `Σ T(2T − Tᵀ)/Δ`, which matches a float64 reference to ~1e-7. This also
  removes the per-(i, j) Python loop, which synced the device once per pair.
- The metric stage built its identity on the host; it now follows `J`'s device.

### Added

- `[torchneuron]` extra for the Trn2/Trn3 native PyTorch backend
  (`torch>=2.14`, `torch-neuronx>=2.14`, `nki>=0.6`), matching each library's
  own `[torchneuron]` extra. `[neuron]` stays the Trn1/Inf2 PyTorch/XLA
  lineage.
- `scripts/warm_neuron_cache.py`: compiles Neuron NEFF caches off-box
  ([#118](https://github.com/trnsci/trnsci/issues/118)). `manifest` records
  the box toolchain, and `check` refuses on any mismatch. `capture` runs
  `pytest -m neuron` in compile-only mode on a CPU host, with parallel
  workers. `recompile` replays recorded `module.mlir` files. `pack` /
  `unpack` produce a tarball plus a JSON index, and `verify` reports the
  persistent-hit rate on the box. The pytest plugin is
  `scripts/neuron_cache_plugin.py`, and the usage notes and limits are in
  `docs/developing_kernels.md`. The `[dev]` extra now includes `xxhash`.
- `--device neuron` for the DF-MP2 example. Inputs are built on the host and
  copied to the device once.
- `examples/quantum_chemistry/df_mp2_profile.py`: an end-to-end profile across
  a size ladder. It reports per-stage time, the route each library's `auto`
  dispatch picked, and error against float64, in `cpu` / `host-auto` /
  `neuron` modes.
- Integration test pinning the example energy to the float64 closed-shell
  reference.

## [0.1.0] — 2026-04-13

Initial umbrella release.

### Added

- **Meta-package** that coordinates installation of the six trnsci sub-projects:
  `trnfft`, `trnblas`, `trnrand`, `trnsolver`, `trnsparse`, `trntensor`.
- **Optional extras**: `[fft]`, `[blas]`, `[rand]`, `[solver]`, `[sparse]`,
  `[tensor]`, `[all]`, `[neuron]`, `[dev]`. `pip install trnsci[all]` pulls
  in every sub-project.
- **Cross-project DF-MP2 integration example** at
  `examples/quantum_chemistry/df_mp2_synthetic.py`, composing `trnrand` +
  `trnsparse` + `trnsolver` + `trnblas` + `trntensor` in one pipeline.
- **NVIDIA CUDA sample ports** under `examples/nvidia_samples/`: direct ports
  of `cuFFT/2d_r2c_c2r`, `cuda-samples/batchCUBLAS`, `MC_EstimatePi{P,Q}`,
  `cuSOLVER/syevd`, `cuda-samples/conjugateGradient`, and
  `cuTENSOR/contraction` against trnsci APIs, each citing the upstream
  sample by URL.
- **Speech-enhancement workflow** at `examples/speech_enhancement/demo.py` —
  synthetic cIRM pipeline exercising trnfft's STFT, ComplexTensor, and
  complex NN layers.
- **Unified documentation site** at https://trnsci.dev/ — landing,
  `why.md` essay, `cuda_rosetta.md` (CUDA → trnsci mapping table with
  per-library deep dives), `trainium_positioning.md` (placing Trainium
  between NVIDIA SMs and Google TPUs), and workflow pages for speech
  enhancement and quantum chemistry. Sub-project docs are composed under
  `trnsci.dev/<name>/` via `mkdocs-monorepo-plugin`.
- **Canonical contribution norms**: `CONTRIBUTING.md` and
  `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1) mirrored across all
  seven repos.
- **CI workflows** (`test.yml`, `docs.yml`, `publish.yml`) on Node.js 24
  (actions/checkout@v6, actions/setup-python@v6). `docs.yml` clones all
  six sub-projects at build time and publishes the combined site; daily
  cron + repository_dispatch keeps the site fresh.

### Notes

- All sub-projects pinned to the same neuronxcc floor (`>=2.24`) and the
  same torch-neuronx floor (`>=2.9`).
- Sub-projects remain independent repos with independent releases. The
  umbrella tracks minimum sub-project versions via the extras above.
- PyTorch fallback works end-to-end for every sub-project on any hardware.
  NKI kernels are scaffolded; on-hardware validation on trn1 / trn2 is
  the next milestone across the suite.

[0.2.0]: https://github.com/trnsci/trnsci/releases/tag/v0.2.0
[0.1.0]: https://github.com/trnsci/trnsci/releases/tag/v0.1.0
