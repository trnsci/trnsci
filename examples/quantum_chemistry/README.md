# Example workflow: quantum chemistry

Synthetic, end-to-end DF-MP2 plumbing demo. Uses `trnrand` + `trnsparse` + `trnsolver` + `trnblas` + `trntensor` in one pipeline — see [`../../docs/workflows/quantum_chemistry.md`](../../docs/workflows/quantum_chemistry.md) for workflow context.

## `df_mp2_synthetic.py`

Density-fitted MP2 correlation energy on a small synthetic system.

| Stage | Library | APIs |
|---|---|---|
| Random MO coefficients | `trnrand` | `manual_seed`, `normal` |
| AO-pair Schwarz screening (report only) | `trnsparse` | `schwarz_bounds`, `sparsity_stats` |
| Cholesky of DF metric J | `trnsolver` | `cholesky` |
| Half-transform (μν\|P) → (ia\|P) | `trnblas` | `gemm`, `batched_gemm`, `trsm` |
| Closed-shell MP2 energy Σ T(2T − Tᵀ)/Δ, T_iajb = Σ_P B_iaP B_jbP | `trntensor` | `mp2_energy`, `estimate_flops` |

```bash
python examples/quantum_chemistry/df_mp2_synthetic.py --demo
python examples/quantum_chemistry/df_mp2_synthetic.py --demo --device neuron   # Trn2/Trn3, TorchNeuron
```

With `--device neuron` the inputs are built on the host and copied to the device once; each library's `auto` dispatch then picks an NKI kernel or aten for the device-resident tensors. The first call per shape includes compilation.

The inputs are random; the energy number is not physically meaningful. This is a **plumbing** demo that exercises the API surfaces across five libraries end-to-end. For a chemistry-valid calculation, drive the pipeline with AO integrals and SCF MO coefficients from a real quantum-chemistry driver (see `pyscf_bridge_sketch.md` for notes on what that looks like).

## `df_mp2_profile.py`

End-to-end profile of the pipeline above across a ladder of synthetic sizes: per-stage time, the route each library's `auto` dispatch picked, and stage-output and energy error against a float64 host reference. Modes `cpu` (all libraries on their pytorch backend), `host-auto` (host tensors, `auto` backends) and `neuron` (device-resident). Pipelines `example` (this example's stage functions), `fused` (`trntensor.ao_to_mo_transform`, `trnblas.metric_inv_half`, `trntensor.mp2_energy`) and `packed` (as `fused`, with the integrals packed to their μ≥ν lower triangle on the host first). Routes are recorded while each stage runs, so host inputs that a library uploads to the device show as `upload+aten` / `upload -> ...`.

```bash
NEURON_RT_VISIBLE_CORES=2 OMP_NUM_THREADS=2 taskset -c 4,10 \
    python examples/quantum_chemistry/df_mp2_profile.py \
    --sizes s,m,l,xl --modes cpu,host-auto,neuron --json df_mp2_profile.jsonl
```

## `scf_staged_precision.py`

Staged-precision DF-RHF / DF-RKS SCF (trnsci#172, step E4 of the fp64-emulation plan #169): one SCF, run in three precision modes on the same integrals, scored by final energy error against a host fp64 reference, iterations, wall time and $ per converged SCF.

| mode | J/K | density | DIIS commutator | reductions |
|---|---|---|---|---|
| `a` fp64-class everywhere | aux-chunked GEMMs through `trnblas.gemm_fp64` (8 slices) | SP2 `trnsolver.density_purification`, every product through `gemm_fp64` | `gemm_fp64` | host fp64 (or `--reduction ff`: `trnblas.fp64.dot`) |
| `b` staged by iteration | fp32 `trntensor.df_coulomb` / `df_exchange` until the density change falls below `--switch-dd`, then as `a` | fp32 SP2 on the device with `transforms="host64"`, then as `a` | fp32, then `gemm_fp64` | host fp64 |
| `c` residual-driven | fp32 while `--c-factor` × the commutator norm is above `--c-fp32-eps`, then `gemm_fp64` with the fewest slices whose error bound meets it (rising, ≥ `--c-final-slices` at convergence) | as for J/K | as for J/K | host fp64 |
| `fp32` (optional) | fp32 every iteration: the floor that `b` and `c` lift | | | |

PySCF (CPU) supplies the integrals, the DF tensor, the minao guess and, with `--xc`, the XC potential (host fp64, the same in every mode); `h2-lattice:<n>` is a closed-form synthetic system for running without PySCF. On the CPU, `--ozaki emulate` (the default there) runs each fp64-class product through `trnblas.ozaki.reference_gemm`, which matches the device kernel bit for bit, so CPU energies and iteration counts are the ones the device should give. CPU wall times do not predict device times.

```bash
python examples/quantum_chemistry/scf_staged_precision.py --system pyscf:benzene --modes a b c fp32
python examples/quantum_chemistry/scf_staged_precision.py --system pyscf:water --xc b3lyp
python examples/quantum_chemistry/scf_staged_precision.py --system pyscf:alkane20 --device neuron \
    --modes a --cache-dir ~/scf9-cache --json scf9.jsonl          # Trn2; see WINDOW9_SCF.md
```

Needs trnsolver with `density_purification(..., transforms=)` (trnsolver#154); `tests/test_scf_staged_precision.py` skips without it. Device runbook: [`WINDOW9_SCF.md`](WINDOW9_SCF.md).

## `pyscf_bridge_sketch.md`

Notes on how a PySCF-driven pipeline would feed real integrals into this demo. Documentation only — not code.
