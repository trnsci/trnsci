# Window 9 runbook: staged-precision DF-SCF on Trn2 (trnsci#172, E4)

`scf_staged_precision.py` runs one DF-RHF (or DF-RKS) SCF in three precision modes on the same PySCF integrals:

- **a**: fp64-class everywhere;
- **b**: fp32 until the density settles, then fp64-class;
- **c**: precision driven by the residual.

Each run records the final energy error against a host fp64 reference, the iteration count, the wall time, and the $ per converged SCF at $53.64 / 24 h.

The **deciding number** is the cost ratio of mode a to mode c (and to mode b) at equal final energy error. On the CPU every converged mode lands within 4.5e-11 Ha of the reference (a and b within 6.8e-12); the table is at the end of this file.

**Mode a will be slow.**
- In window 8, fp64-class purification (`ozaki`) ran 30–90× slower than host `eigh`, mostly from per-GEMM split, combine and transfer overhead (trnsolver#154).
- trnblas 0.15.0 moves the combine onto the device (trnblas#137). The split still runs every call, and the constant DF tensor B is re-split every iteration.
- The sizes below are chosen so that every step fits 19 minutes under the window-8 per-call cost. Each mode also stops itself at `--budget-s` (1080 s), and a step stops at `--step-budget-s`.
- Kernel compiles happen on the box, as the first device steps (2 and 8).

## 0. Setup (about 5 min)

Trn2 trn2.3xlarge, DLAMI with SDK 2.33.1 (torch-neuronx 2.14.3, neuronx-cc 2.28, nki 0.7.0), LNC=2.

Window 10.5 re-ran this on the SDK 2.34 DLAMI (nki 0.8.0) with the released wheels trnblas 0.17.0, trnsolver 0.26.0 and trntensor 0.27.1, in a private venv layered on the DLAMI venv; its setup is in trnsci#196's window-10.5 comment. Set `SDK` below to the DLAMI's Neuron SDK version: it names the trace-cache directory.

```bash
export W=~/scf9; mkdir -p $W && cd $W
git clone -q https://github.com/trnsci/trnsci    && git -C trnsci checkout -q feat-172-staged-scf
git clone -q https://github.com/trnsci/trnsolver && git -C trnsolver checkout -q d3a1831   # feat-149-purification (#154)
git clone -q https://github.com/trnsci/trnblas   && git -C trnblas checkout -q v0.15.0
git clone -q https://github.com/trnsci/trntensor && git -C trntensor checkout -q v0.27.0
/opt/aws_neuronx_venv_torch_neuronx_2_14_0/bin/python -m venv --system-site-packages $W/venv
source $W/venv/bin/activate
pip install -q pyscf==2.11.0 pytest
pip install -q --no-deps -e trnblas -e trntensor -e trnsolver
cd $W/trnsci
python -c "import inspect, trnsolver; assert 'transforms' in inspect.signature(trnsolver.density_purification).parameters"
export S=examples/quantum_chemistry/scf_staged_precision.py C=$W/cache J=$W/scf9.jsonl J0=$W/scf9-tc0.jsonl
# NKI trace cache for the timed runs (trnsci#219): lane-private, one directory per SDK and NKI version.
export SDK=2.34
export TC=$W/trace-cache/sdk$SDK-nki$(python -c 'import importlib.metadata as m; print(m.version("nki"))')
mkdir -p $TC
# Timed runs: one logical core, host pinned to 2 vCPUs, as in window 8, with the trace cache on.
# OpenBLAS is pinned to 1 thread in every SCF run, on the device and on the host (see below).
export RUN="env NEURON_RT_VISIBLE_CORES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TRNBLAS_REQUIRE_NKI=1 NKI_ENABLE_TRACE_CACHE=1 NKI_TRACE_CACHE_URL=$TC taskset -c 4,10"
# The control rows (step 10b): the same with the trace cache off, so every kernel is traced anew.
export RUN0="env NEURON_RT_VISIBLE_CORES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TRNBLAS_REQUIRE_NKI=1 NKI_ENABLE_TRACE_CACHE=0 taskset -c 4,10"
# Host-only SCF runs whose energies are compared with device rows (CPU emulation, step 1).
export CPU="env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1"
# Host-only builds and references: every vCPU is fine when the box is otherwise idle.
export HOST="env OMP_NUM_THREADS=12"
```

- **`OPENBLAS_NUM_THREADS=1` in `RUN` and `CPU`.**
  - The minao guess is host fp64 through PySCF and numpy, so it goes through OpenBLAS. OpenBLAS's thread count changes the guess's last bits, and with them the converged energy at the 1e-12 Ha level.
  - Pinning it in both the device runs and the host-only SCF runs makes them compare bit for bit.
  - In window 10.5 the device steps ran at 1 thread and the host-only runs at 2 (from `OMP_NUM_THREADS`). That accounts for alkane10's small energy difference against CPU emulation (trnsci#196, window-10.5 comment, section 5).
  - Window 9 did not set the variable.
  - `HOST` builds the cached inputs and references once; every later run reads the same files (their sha256 is recorded), so it keeps all vCPUs.

- **The NKI trace cache in `RUN` (trnsci#219).**
  - On SDK 2.34 (NKI 0.8.0) a fresh process with the cache off re-traces every `gemm_fp64` kernel specialization to get its NEFF-cache key: 420 s of a 460 s fresh alkane20 mode-a run in window 10.5. With the cache on and already filled, the same run took 93 s, with the same energy bit for bit.
  - `$TC` is lane-private and named for the SDK and NKI version. It carries over to a later window only on the same SDK, NKI version and install path (`$W`), because its keys include the kernels' file paths; a new SDK or NKI version starts an empty directory. Archive it with `$C` and the NEFF cache.
  - The first process to trace a kernel stores it and pays the full cost, so the compile steps (2 and 8) still measure the cold first run, now with each trace paid once.
  - Correctness runs keep the cache off: the libraries' conformance and determinism suites and `-m neuron`. Step 1 runs on the host and traces nothing.
  - `RUN0` is the cache-off control (step 10b). Its rows go to `$J0`, so `--summarize $J` reports only cached rows.
- `TRNBLAS_REQUIRE_NKI=1` makes a failed `gemm_fp64` kernel raise instead of silently falling back to host fp64.
- On a device the script prints `trnblas.gemm_fp64 route: kernel`. If it prints `host`, stop: the a/b/c times would not be device times.

## Steps

Each step fits 19 minutes. The outer `timeout` is a hard stop. JSON rows are appended to `$J` as each mode finishes, so a step that is cut off keeps its finished modes.

Nothing in this PR was compiled for the device beforehand: there was no NKI simulator or neuronx-cc run off the box. **Compiles are therefore the first device step.**

`--warmup-only` runs one untimed iteration's products at each precision level, in this order:
- `fp32`: trntensor's DF kernels and the eager fp32 SP2 ops;
- `ozaki8`, then `ozaki7` down to `ozaki4`: the `gemm_fp64` NEFFs for every K of that system.

The NEFF cache keeps them, so the timed modes later run warm. It records the seconds per level, which is the cold-compile cost, as a `warmup` row.

| # | command | est. | decides / records |
|---|---|---|---|
| 1 | `$CPU pytest -q tests/test_scf_staged_precision.py` | 1 min | the box's CPU reproduces the CPU table below (emulated Ozaki, libraries pinned to their pytorch backends) |
| 2 | **compile:** `for s in water benzene alkane10; do timeout 1140 $RUN python $S --system pyscf:$s --device neuron --cache-dir $C --warmup-only --json $J --step-budget-s 1080; done` | 5–19 min each (cold) | compile cost per level and system. The first call through each route doubles as the device smoke test: fp32 SP2 with `transforms="host64"`, trntensor fp32 DF J/K, and `gemm_fp64` at 4–8 slices. |
| 3 | `timeout 1140 $RUN python $S --system pyscf:water --device neuron --modes a b c fp32 --json $J --step-budget-s 1080 -v` | 1–3 min warm (a ≈ 440 `gemm_fp64` calls) | energies must match the CPU table to 1e-10 (a) and 1e-9 (b, c) |
| 4 | `timeout 1140 $RUN python $S --system pyscf:benzene --device neuron --modes a b c fp32 --json $J --step-budget-s 1080 -v` | 2–6 min (a ≈ 410 calls) | first real E4 row (n_ao 114) |
| 5 | `timeout 1140 $RUN python $S --system pyscf:benzene --device neuron --modes b c --lo-jk fp64 --json $J --step-budget-s 1080` | 2–5 min | is the switch cost from fp32 J/K? On the CPU, fp64-class J/K in the fp32 stage cut b's fp64-class iterations from 6 to 4. |
| 6 | `timeout 1140 $RUN python $S --system pyscf:water --xc b3lyp --device neuron --modes a b c fp32 --json $J --step-budget-s 1080`, then the same with `pyscf:benzene` | 1–6 min each | DF-RKS (XC on the host in fp64, the same in every mode); the shapes are the RHF ones, already compiled |
| 7 | `timeout 1140 $RUN python $S --system pyscf:alkane10 --device neuron --cache-dir $C --modes a b c fp32 --json $J --step-budget-s 1080` | 3–10 min | n_ao 250 |
| 8 | `timeout 1140 $HOST python $S --system pyscf:alkane20 --cache-dir $C --ref-only`, then **compile:** `timeout 1140 $RUN python $S --system pyscf:alkane20 --device neuron --cache-dir $C --warmup-only --json $J --step-budget-s 1080` | 2–5 min, then up to 19 min | integrals and host fp64 reference (cached in `$C`), then the alkane20 NEFFs. If the warm-up hits its budget before `ozaki4`, c compiles its remaining levels inside step 10. |
| 9 | `timeout 1140 $RUN python $S --system pyscf:alkane20 --device neuron --cache-dir $C --modes a --json $J --step-budget-s 1080 -v` | 2–10 min | **the largest planned size** (n_ao 490): mode a alone (CPU: 9 iterations, 594 `gemm_fp64` calls, 180 of them J/K) |
| 10 | `timeout 1140 $RUN python $S --system pyscf:alkane20 --device neuron --cache-dir $C --modes b c fp32 --json $J --step-budget-s 1080 -v` | 2–8 min | b and c at n_ao 490 |
| 10b | **trace-cache control** (trnsci#219), once per system run this window: `time timeout 1140 $RUN0 python $S --system pyscf:<system> --device neuron --cache-dir $C --modes <mode> --json $J0 --step-budget-s 1080`, then the same mode with `$RUN` (and `--json $J0`), also under `time` | 1–19 min each | the energy must be bitwise the same with the cache off and on (check below); the cache-off `real` time is the cold first-run cost to report next to the cached one. `<mode>`: c for water, benzene and alkane10 (it visits the most levels; alkane10 cache off took 288 s in window 10.5); b for alkane20 and alkane30 (cache-off c stopped on budget at alkane20). A control that stops on budget gives no bitwise check, only a lower bound on the cold time: record it as that. |
| 11 | stretch, gated on step 9 (below): `$HOST ... --system pyscf:alkane30 --cache-dir $C --ref-only`; `$RUN ... --warmup-only`; then `$RUN ... --modes a` and `... --modes b c`, each with `--cache-gb 20` | 19 min each | n_ao 730 |
| 12 | stretch: the same for `pyscf:alkane40`, with `--cache-gb 40` | 19 min each | n_ao 970 |
| 13 | `python $S --summarize $J` | – | the table to post on trnsci#172 |

Steps 2–6 are the minimum useful set. Steps 7–10 give the size trend.

### Gates

- **After step 2.** Anything that raises is a library bug on the device path. File it, then continue with what works:
  - `--modes b c` with `--warmup-levels fp32` if only `gemm_fp64` fails;
  - `--lo-jk fp64` if only trntensor's fp32 DF kernels fail.
- **Mode-a energy (step 3).** If it differs from the CPU value by more than 1e-10, record it. `gemm_fp64` is bitwise `reference_gemm`, and the host steps are identical.
- **Stretch (step 11).** Go only if a fresh alkane20 mode-a process (step 9, `$RUN`, the trace cache filled) takes at most 5 min. Flop scaling gives (730/490)³ = 3.3×, so 5 min becomes 16.5 min.
  - Window 10.5 met it with the trace cache on: 93 s (460 s with it off). **alkane30 is a go for the next window, with `$RUN`** (trnsci#219). Re-check it by running step 9 under `time`.
  - Its warm-up (the first `$RUN ... --warmup-only`) fills `$TC` for alkane30, so the timed steps after it start from stored traces.
- **Trace-cache control (step 10b).** For each system, compare the cache-off row with the cache-on row of the same mode:

  ```bash
  python - $J0 <<'EOF'
  import json, sys
  rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
  seen = {}
  for r in rows:
      if r.get("converged"):
          seen.setdefault(tuple(r.get(k) for k in ("system", "xc", "mode", "lo_jk", "switch_dd", "c_factor")), set()).add(float(r["energy"]).hex())
  for k, v in sorted(seen.items(), key=str):
      print(k, "bitwise equal" if len(v) == 1 else f"DIFFER: {sorted(v)}")
  EOF
  ```

  A difference is a finding: a stored trace changed a result. Record it on trnsci#219 and run the remaining timed steps with `$RUN0`.
- **Stretch (step 12).** Go only if step 9's `wall_s` is at most 2 min ((970/490)³ = 7.8×) and step 8 built alkane20 in under 3 min. The alkane40 build holds about 35 GB in two copies, and its host fp64 reference is estimated at 4–6 min on 12 threads.
- **Budget stop.** A mode that stops on `budget` is still a result. Record its per-iteration time with `--history` and the projected iteration count from the CPU table.
- **Spare time.** Sweep the switch knobs on benzene and alkane20:
  - `--switch-dd 1e-4 1e-6` (mode b);
  - `--c-factor 1e-1 1e-3` and `--c-final-slices 8` (mode c).

**Times after a warm-up.** `wall_s` is the steady-state time, and $ per converged SCF uses it. Without a warm-up, `wall_warm_s` estimates the compile-free time: the first iteration at each level is replaced by the median of that level's later iterations.

## Where the time goes (per SCF iteration)

`gemm_fp64` calls per iteration in mode a:

- **density step:** SP2 iterations (80 on the first call, then the last converged count plus 3, which is 30–33 here) plus 5 for the basis transforms and the idempotency check;
- **DIIS commutator:** 3 (S X once per level);
- **J/K:** 4 per aux chunk. The chunk width is set so that each operand stays under 1 GB.

The CPU runs count these per stage (the `gemm` field of each JSON row).

| system | n_ao | naux | nocc | aux chunks | Y-product launches / it (1024² blocks) | fp64 operand bytes uploaded for J/K / it |
|---|---|---|---|---|---|---|
| water | 24 | 116 | 5 | 1 | 3 | < 0.01 GB |
| benzene | 114 | 558 | 21 | 1 | 63 | 0.14 GB |
| alkane10 | 250 | 1206 | 41 | 1 | 295 | 1.4 GB |
| alkane20 | 490 | 2366 | 81 | 5 | 1133 | 10.6 GB |
| alkane30 | 730 | 3526 | 121 | 16 | 2517 | 35 GB |
| alkane40 | 970 | 4686 | 161 | 36 | 4473 | 82 GB |

How the estimates above were made:

- **n³ products.** Each `gemm_fp64` call on an n ≤ 512 square product is costed at 15–55 ms. The low end assumes the 0.15 device combine (unmeasured at these sizes). The high end is the window-8 per-call cost, 53 ms at n = 512 before trnblas#137.
- **K half-transform.** The Y product is costed at 2–5 ms per launch.
- **Uploads** at 5–10 GB/s.
- **fp32 iterations** at 0.1–0.5 s each: SP2 on the device took 0.06–0.1 s in window 8, plus the DF kernels and the host transforms.

On that basis:
- alkane20 mode a costs about 5–11 s per iteration, about 1–2 min warm, plus a cold compile;
- at alkane20 and above, J/K is the larger share of mode a's time;
- the split of B on every call is the obvious fix (it is constant): keep it in split form across iterations, as trnsolver#154's next step proposes for the purification operands.

## What to record on trnsci#172

1. The `--summarize` table: final E err, iterations, levels, wall time and warm wall time, $ per SCF, the a/b and a/c ratios, and `gemm_fp64` call counts. Note whether the NEFF cache and the trace cache (`$TC`) were cold.
2. The compile cost per level (the `warmup` rows) and the per-stage split for mode a and the best of b and c: the `stages` field (jk / density / diis / fock / factor / xc), and `gemm` per route and stage.
3. Device energies against the CPU table: equal for a; for b and c, within 1e-9 of the reference.
4. Whether `--lo-jk fp64` changes b's fp64-class iteration count on the device as it did on the CPU.
5. The largest size run, and the projected size for a 19-minute mode-a step.
6. The trace-cache control (step 10b), per system: bitwise equal or not, and the fresh-process time with the cache off next to the time with it on. The cache-off time is the honest first-run cost.

## CPU reference results

Every fp64-class product here goes through `trnblas.ozaki.reference_gemm` (`--ozaki emulate`), which is the device kernel's arithmetic bit for bit. The CPU fp32 stage stands in for device fp32, so modes b and c on the device can differ in their fp32 iterations.

- The reference is a host fp64 `eigh` SCF on the same integrals. It agrees with PySCF's DF-SCF on the same `_cderi` to ≤ 5.5e-12 Ha (RHF, water to alkane20) and 1.5e-10 Ha (B3LYP, PySCF's grid screening).
- Convergence criteria: |ΔE| < 1e-10 Ha and max |X^T[F, PS]X| < 1e-6.
- CPU wall times are emulation times, so they are not shown.
- "calls / a" tracks per-call overhead (what dominated in window 8).
- "slice GEMMs / a", the sum of calls × k(k+1)/2, tracks Tensor Engine work.

| system (n_ao / naux) | xc | mode | lo J/K | iters | levels (switch at) | E − E_ref (Ha) | gemm_fp64 calls (8 / 7 / 6 / 5 slices) | calls / a | slice GEMMs / a |
|---|---|---|---|---|---|---|---|---|---|
| h2-lattice:16 (128 / 256) | HF | a | - | 11 | ozaki8 11 | +6.5e-13 | 575 (575 / 0 / 0 / 0) | 1.00 | 1.00 |
| h2-lattice:16 (128 / 256) | HF | b | fp32 | 12 | fp32 9, ozaki8 3 (10) | +9.7e-13 | 126 (126 / 0 / 0 / 0) | 0.22 | 0.22 |
| h2-lattice:16 (128 / 256) | HF | c | fp32 | 14 | fp32 9, ozaki5 3, ozaki7 2 (10) | -3.4e-13 | 201 (0 / 79 / 0 / 122) | 0.35 | 0.20 |
| h2-lattice:16 (128 / 256) | HF | fp32 | fp32 | 16, fp32 floor | fp32 16 | +4.1e-05 | 0 | - | - |
| h2-lattice:16 (128 / 256) | HF | b | fp64 | 12 | fp32p 9, ozaki8 3 (10) | +5.7e-13 | 166 (166 / 0 / 0 / 0) | 0.29 | 0.29 |
| h2-lattice:16 (128 / 256) | HF | c | fp64 | 14 | fp32p 9, ozaki5 3, ozaki7 2 (10) | -3.4e-13 | 241 (40 / 79 / 0 / 122) | 0.42 | 0.26 |
| water (24 / 116) | HF | a | - | 9 | ozaki8 9 | +3.1e-13 | 441 (441 / 0 / 0 / 0) | 1.00 | 1.00 |
| water (24 / 116) | HF | b | fp32 | 10 | fp32 7, ozaki8 3 (8) | +5.4e-13 | 134 (134 / 0 / 0 / 0) | 0.30 | 0.30 |
| water (24 / 116) | HF | c | fp32 | 12 | fp32 7, ozaki5 3, ozaki7 2 (8) | -1.0e-12 | 215 (0 / 85 / 0 / 130) | 0.49 | 0.27 |
| water (24 / 116) | HF | fp32 | fp32 | 12, fp32 floor | fp32 12 | +2.5e-05 | 0 | - | - |
| water (24 / 116) | HF | b | fp64 | 10 | fp32p 7, ozaki8 3 (8) | +1.6e-13 | 162 (162 / 0 / 0 / 0) | 0.37 | 0.37 |
| water (24 / 116) | HF | c | fp64 | 11 | fp32p 7, ozaki5 2, ozaki6 1, ozaki7 1 (8) | -1.1e-12 | 202 (28 / 43 / 42 / 89) | 0.46 | 0.28 |
| benzene (114 / 558) | HF | a | - | 8 | ozaki8 8 | +9.1e-13 | 409 (409 / 0 / 0 / 0) | 1.00 | 1.00 |
| benzene (114 / 558) | HF | b | fp32 | 12 | fp32 6, ozaki8 6 (7) | +1.7e-13 | 274 (274 / 0 / 0 / 0) | 0.67 | 0.67 |
| benzene (114 / 558) | HF | c | fp32 | 14 | fp32 6, ozaki5 3, ozaki6 3, ozaki7 2 (7) | -1.1e-12 | 354 (0 / 89 / 131 / 134) | 0.87 | 0.49 |
| benzene (114 / 558) | HF | fp32 | fp32 | 10, fp32 floor | fp32 10 | +1.9e-04 | 0 | - | - |
| benzene (114 / 558) | HF | b | fp64 | 10 | fp32p 6, ozaki8 4 (7) | +5.7e-14 | 209 (209 / 0 / 0 / 0) | 0.51 | 0.51 |
| benzene (114 / 558) | HF | c | fp64 | 12 | fp32p 6, ozaki5 3, ozaki6 1, ozaki7 2 (7) | -1.2e-12 | 290 (24 / 89 / 43 / 134) | 0.71 | 0.43 |
| alkane10 (250 / 1206) | HF | a | - | 9 | ozaki8 9 | +2.7e-12 | 454 (454 / 0 / 0 / 0) | 1.00 | 1.00 |
| alkane10 (250 / 1206) | HF | b | fp32 | 12 | fp32 6, ozaki8 6 (7) | -1.5e-12 | 274 (274 / 0 / 0 / 0) | 0.60 | 0.60 |
| alkane10 (250 / 1206) | HF | c | fp32 | 14 | fp32 6, ozaki5 3, ozaki6 3, ozaki7 2 (7) | +4.1e-12 | 352 (0 / 89 / 130 / 133) | 0.78 | 0.44 |
| alkane10 (250 / 1206) | HF | fp32 | fp32 | 10, fp32 floor | fp32 10 | -2.0e-03 | 0 | - | - |
| alkane10 (250 / 1206) | HF | b | fp64 | 10 | fp32p 6, ozaki8 4 (7) | -2.3e-13 | 208 (208 / 0 / 0 / 0) | 0.46 | 0.46 |
| alkane10 (250 / 1206) | HF | c | fp64 | 12 | fp32p 6, ozaki5 4, ozaki7 2 (7) | +1.6e-11 | 334 (24 / 135 / 0 / 175) | 0.74 | 0.44 |
| water (24 / 116) | b3lyp | a | - | 8 | ozaki8 8 | -7.1e-14 | 417 (417 / 0 / 0 / 0) | 1.00 | 1.00 |
| water (24 / 116) | b3lyp | b | fp32 | 9 | fp32 6, ozaki8 3 (7) | -5.7e-14 | 144 (144 / 0 / 0 / 0) | 0.35 | 0.35 |
| water (24 / 116) | b3lyp | c | fp32 | 10 | fp32 7, ozaki5 1, ozaki6 1, ozaki7 1 (8) | +1.2e-12 | 143 (0 / 46 / 45 / 52) | 0.34 | 0.20 |
| water (24 / 116) | b3lyp | fp32 | fp32 | 11, fp32 floor | fp32 11 | +2.3e-06 | 0 | - | - |
| benzene (114 / 558) | b3lyp | a | - | 7 | ozaki8 7 | -1.1e-13 | 376 (376 / 0 / 0 / 0) | 1.00 | 1.00 |
| benzene (114 / 558) | b3lyp | b | fp32 | 12 | fp32 7, ozaki8 5 (8) | -2.8e-13 | 241 (241 / 0 / 0 / 0) | 0.64 | 0.64 |
| benzene (114 / 558) | b3lyp | c | fp32 | 14 | fp32 6, ozaki5 3, ozaki6 3, ozaki7 2 (7) | +2.1e-11 | 372 (0 / 93 / 136 / 143) | 0.99 | 0.56 |
| benzene (114 / 558) | b3lyp | fp32 | fp32 | 10, fp32 floor | fp32 10 | +1.5e-04 | 0 | - | - |
| alkane20 (490 / 2366) | HF | a | - | 9 | ozaki8 9 | +6.8e-12 | 594 (594 / 0 / 0 / 0) | 1.00 | 1.00 |
| alkane20 (490 / 2366) | HF | b | fp32 | 11 | fp32 6, ozaki8 5 (7) | +6.4e-12 | 307 (307 / 0 / 0 / 0) | 0.52 | 0.52 |
| alkane20 (490 / 2366) | HF | c | fp32 | 13 | fp32 6, ozaki5 3, ozaki6 2, ozaki7 2 (7) | -4.5e-11 | 422 (0 / 121 / 119 / 182) | 0.71 | 0.40 |
| alkane20 (490 / 2366) | HF | fp32 | fp32 | 12, fp32 floor | fp32 12 | -7.6e-03 | 0 | - | - |
