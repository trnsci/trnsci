# Trn2 window 9: MLIP edge chunks (device runbook)

Window 9 is a Trn2 block starting 2026-11-29 11:30Z. These steps take the
MACE-MP-0b2 medium step past the window-8 device-memory limit
(trnsci/trnsci#178, #171). The limit is about 300k edges per logical core,
set by the `[E, 5120]` fp32 interaction-1 messages, which take 20,480 bytes
per padded edge. The fix is `mace_trnsci_step.py --edge-chunk E` (`edge_chunk.py`).

Each step below fits a 19-minute slot. Run them in order. The later steps
depend on what the earlier ones show.

## What is being tested

- **Bitwise.** A chunked step must equal the unchunked step bit for bit,
  energies and forces, where the unchunked step fits: 216 and 1728 atoms.
  `--chunk-check bitwise` runs both in one process, at the same shapes, writes
  the JSON, then raises on any difference. The chunks hold whole 128-node receiver tiles,
  so every node sum runs over the step's own `segment_plan` slots, in the
  same order (`edge_chunk.py` docstring). The trnsparse and trntensor kernels
  are the released ones, unchanged.
- **LNC.** The same chunked step at `NEURON_LOGICAL_NC_CONFIG=1` and at `=2`
  must give the same `out_sha256` (sha256 of the energies and forces).
- **Scale.** 4096, 8000 and 16,000 atoms in one step; B = 32 at 216 atoms
  and B = 8 at 1728. The 8000-atom forces are checked against CPU MACE from
  the prebuilt reference cache.
- **Time.** The chunked step against the window-8 numbers.

## Window-8 numbers to compare against

trn2.3xlarge, SDK 2.33.1, LNC = 2, logical core 0, host pinned to 2 CPUs,
fp32. The clean rows come from an exclusive whole-chip block at 19:00Z,
30 reps, median.

| config | 216 × 1 | 216 × 8 | 1728 × 1 (shared box) |
|---|---|---|---|
| kernels only (`K`) | 92.9 ms | 235.4 ms | 229 ms |
| `--fuse all` as compiled regions (`F`) | 39.8 ms | 168.4 ms | 166 ms |

Forces against CPU MACE were 1.07e-5 to 1.21e-5 relative. These runs went
out of device memory, every time on one `[E_pad, 5120]` allocation:
- 216 × 32 (344,064 edges): a 7.38 GB request, with 16.2 GB already allocated;
- 8000 × 1 (458,752 edges): a 9.40 GB request;
- 1728 × 8 (786,432 edges): a 16.1 GB request.

## Setup (step 0, no device work, about 10 min)

```bash
# --- on the box -------------------------------------------------------------
export W=~/w9 && mkdir -p $W && cd $W
git clone -q https://github.com/trnsci/trnsci.git && cd trnsci
git fetch -q origin mlip-edge-chunk && git checkout -q mlip-edge-chunk && git log --oneline -1
# the window-8 venv (Neuron SDK 2.33.1, torch 2.14.0), then
# the released libraries (window 8 ran 0.17.0 / 0.26.0 + #142 + #143; these contain both)
pip install -q --no-deps "trnsparse==0.18.0" "trntensor==0.27.0"
pip install -q "mace-torch==0.3.15" ase   # if the venv does not have them
python -c "import torch, trnsparse, trntensor; print(torch.__version__, trnsparse.__version__, trntensor.__version__)"

export MLIP=$W/trnsci/examples/mlip
export MLIP_CKPT_DIR=$W/ckpt            # or the window-8 checkpoint dir
export MLIP_REF_CACHE=$W/refcache
export TRNTENSOR_REQUIRE_NKI=1 TRNSPARSE_REQUIRE_NKI=1
export NEURON_RT_VISIBLE_CORES=0        # one logical core, as in window 8
unset NEURON_LOGICAL_NC_CONFIG          # LNC = 2 (default) except in step 5
cd $MLIP && mkdir -p $W/out
python mace_setup.py --dest $MLIP_CKPT_DIR    # sha256 a90be07c...

# every device step: 19-minute cap, host pinned to CPUs 0-1 (2 threads)
run() { timeout 1140 taskset -c 0,1 python $MLIP/mace_trnsci_step.py \
          --device neuron --threads 2 --cpu-threads 2 "$@"; }
K="--backend nki"                                          # kernels only
F="--backend auto --fuse all --region-backend neuron"      # window-8 fused row
```

**CPU reference cache.** It was built before the window, on a macOS arm64
host with torch 2.14.0 and 2 threads. It has 43 references, each unmodified
fp32 MACE run alone and unpadded:
- `tic001_slab_216` seeds 0-31;
- `tic_bulk_6` (1728 atoms) seeds 0-7;
- `tic_bulk_8` (4096) seed 0;
- `tic_bulk_10` (8000) seeds 0-1.

The files are in `~/.xtmp/mlip9-refcache/` on the coordinating Mac
(`MANIFEST.txt` lists each key), packed as `~/.xtmp/mlip9-refcache.tgz`
(566 KB, sha256 `9f286784c2cfc4eab13473b64cb2cbb5b61606aeba3fbd947d9e8bf6bc3fc7d6`).
Copy the tarball to the box and unpack it as `$MLIP_REF_CACHE`:

```bash
mkdir -p $MLIP_REF_CACHE && tar xzf mlip9-refcache.tgz -C $MLIP_REF_CACHE --strip-components 1
ls $MLIP_REF_CACHE/*.pt | wc -l     # 43
# the key includes torch.__version__ ("2.14.0"), the thread count (2) and the model bytes:
taskset -c 2,3 python cpu_ref.py --structure tic_bulk_10 --seeds 0-1 --threads 2
#   expect "cached True" twice, within seconds of the model load
```

A hit reports the reference's own `cpu_ref_s`, measured on the Mac, and sets
`cpu_ref_cached: true`. If it prints `cached False`, the box's torch version
string differs, and the run computes the reference as it goes (about 200 to
300 s at 8000 atoms on 2 CPUs). Then fill the cache on the free CPUs in the
background right away. The device steps do not wait for it, except
steps 7 to 10:

```bash
( for a in "tic_bulk_10 0-1" "tic_bulk_8 0" "tic_bulk_6 0-7" "tic001_slab_216 0-31"; do
    set -- $a; taskset -c 4,5 python cpu_ref.py --structure $1 --seeds $2 --threads 2
  done ) > $W/out/refcache-fill.log 2>&1 &
```

**CPU gate.** This runs on CPUs 2-11 while step 1 compiles:
```bash
(cd $W/trnsci && taskset -c 2-11 python -m pytest -q -m "not neuron" \
   tests/test_mlip_edge_chunk.py tests/test_mlip_batching.py) > $W/out/cpu-gate.log 2>&1 &
# expect: all passed, 4 skipped (the simulator rows; CI's nki-simulator job runs them)
```

**Memory.** If the runtime reports memory statistics, `device_memory` in
each JSON holds them. If it is null, keep `neuron-top` open in a second
terminal and write down the peak for core 0 next to each step. On an OOM,
copy the error's requested bytes and its "already allocated" figure into the
record: those two numbers give the per-edge cost below.

## Steps

The `chunks` field in each JSON has the layout: chunk count, tiles per
chunk, fill, and the kernel shapes (edges, tiles, slots, compact). The
chunked kernels compile once per shape. With a warm NEFF cache from earlier
steps, a repeat run of the same bucket skips the compile.

| # | what | command | expected |
|---|---|---|---|
| 1 | **bitwise, 216 × 1, K.** Also neuronx-cc's first compile of the chunk shapes | `run --structure tic001_slab_216 $K --edge-chunk 8192 --chunk-check bitwise --reps 30 --json $W/out/w9-01.json` | 2 chunks × 1 tile, shapes slots 40 / 48. `chunk_check.bitwise: true`. Cold compile of both variants: about 5 to 8 min (window 8: 203 s unchunked). Memory below 1 GB per core. `step_ms` against 92.9 |
| 2 | **bitwise, 216 × 1, F** | `run --structure tic001_slab_216 $F --edge-chunk 8192 --chunk-check bitwise --reps 30 --json $W/out/w9-02.json` | as 1; `step_ms` against 39.8. Expect slower: 2 chunks double the conv_tp / gather launches and the backward recomputes the conv_tp forward. Chunks are for size, not for B = 1 |
| 3 | **bitwise, 1728 × 1, F** | `run --structure tic_bulk_6 $F --edge-chunk 32768 --chunk-check bitwise --reps 20 --json $W/out/w9-03.json` | 4 chunks × 4 tiles (the last has 2), slots 56. `bitwise: true`, `forces_rel` about 1.2e-5 (reference cached). `step_ms` against 166. Unchunked peak about 7 GB (it fitted in window 8) |
| 4 | **bitwise, 1728 × 1, K** | as 3 with `$K`, `--json $W/out/w9-04.json` | as 3; `step_ms` against 229 |
| 5 | **LNC = 1**, 1728 × 1, F | `NEURON_LOGICAL_NC_CONFIG=1 run --structure tic_bulk_6 $F --edge-chunk 32768 --chunk-check report --reps 10 --json $W/out/w9-05.json` | `out_sha256` equal to step 3's, and `chunk_check.sha256_unchunked` equal to step 3's. Full recompile at LNC = 1 (new NEFFs), so this is the slowest small step. At LNC = 1 a logical core has half the memory |
| 6 | **4096 atoms, F** | `run --structure tic_bulk_8 $F --edge-chunk 65536 --chunk-check report --reps 10 --json $W/out/w9-06.json` | 4 chunks × 9 tiles, bucket (4352, 229,376). The unchunked step should still fit (about 229k edges), so `chunk_check` gives a third bitwise size; if it does not finish in the slot, rerun with `--chunk-check off`. Forces about 1.2e-5 (cached) |
| 7 | **8000 atoms, F: the target** | `run --structure tic_bulk_10 $F --edge-chunk 65536 --reps 10 --json $W/out/w9-07.json` | 8 chunks × 8 tiles, one shape, bucket (8192, 458,752). Forces against the cached CPU reference with `cpu_ref_cached: true`, `forces_rel` about 1.2e-5. Step about 0.8 to 1.0 s (166 ms × 4.7 for the edges, plus the recompute). Memory: below |
| 7b | if 7 OOMs | as 7 with `--edge-chunk 32768` | 16 chunks × 4 tiles. Saves about 1.2 GB of chunk transients |
| 8 | **B = 32 at 216, F** | `run --structure tic001_slab_216 --batch 32 $F --edge-chunk 65536 --split-check report --reps 10 --json $W/out/w9-08.json` | 6 chunks × 10 tiles (the last is compact), bucket (7168, 344,064). 32 per-structure rows (cached). `per_structure_ms` against 21.05 (B = 8). The split check reruns each structure alone, 32 isolated runs at the batch's shapes. If the slot runs short, use `--split-check off` |
| 9 | **B = 8 at 1728, F** | `run --structure tic_bulk_6 --batch 8 $F --edge-chunk 65536 --split-check off --reps 10 --json $W/out/w9-09.json` | 13 chunks × 9 tiles (the last is padding only), bucket (14,336, 786,432). Edges 1.7× the 8000-atom step: it OOMs if the per-edge cost is at the high end (below) |
| 10 | **16,000 atoms (2 × 8000), F** | `run --structure tic_bulk_10 --batch 2 $F --edge-chunk 131072 --split-check off --reps 5 --json $W/out/w9-10.json` | 8 chunks × 16 tiles, bucket (16,384, 917,504). A stretch goal: run it only if 9 fits. Retry at `--edge-chunk 65536` (15 chunks) on OOM |
| 11 | keep against recompute, 8000 atoms | as 7 with `--edge-chunk-mode keep`, `--json $W/out/w9-11.json` | no conv_tp forward recompute in the backward; uses about 5.2 KB more per edge (chunk copies of y and w), about 2.4 GB more at 8000 atoms. Faster if it fits |
| 12 | same-day unchunked baseline (optional) | steps 2 and 3 without `--edge-chunk`/`--chunk-check`, `--json $W/out/w9-12-{216,1728}.json` | the window-8 rows, re-measured in this block, for a like-for-like timing comparison |

`--reps` and `--budget` (60 s by default) bound the timing loop. Every step
records `first_s` (the compile), `step_ms`, `per_structure_ms`, `chunks`,
`out_sha256`, `device_memory`, and the CPU comparison for each structure.

## Expected memory, and how to read an OOM

Per logical core (24 GiB, 25.8 GB at LNC = 2), for `E` padded edges, the
peak is estimated at about

    P · E  +  10 KB · E  +  35 KB · edge_chunk

- `P · E` is the per-edge state that stays alive through the backward.
  Examples: the radial weights of both layers (`[E, 512 + 1280]`), the
  spherical harmonics, and whatever the edge chain and the aten remainder
  save for the backward. On the CPU, fused path, the live tensors at the
  layer-1 conv_tp call come to 10.2 KB per edge (kernels only: 16.2). On the
  device, window 8 had 47 KB per edge allocated before the layer-1 message
  at 216 × 32. That figure includes conv_tp's row-padded copies of x, y and
  w (about 9.8 KB per edge), which the chunked path does not make. So `P` on
  the device lies between about 10 and 37 KB per edge.
- `10 KB · E`: the backward's gradient buffers. The chunk gradients are
  written in chunk order and put back into edge order one at a time.
- `35 KB · edge_chunk` (an estimate from the tensor sizes, not a measurement):
  one chunk's layer-1 inputs, messages, cotangent and conv_tp backward output. That is 2.3 GB at 65,536 edges, 1.15 GB at 32,768
  and 4.6 GB at 131,072.

| step | E | P = 10 KB | P = 37 KB | verdict |
|---|---|---|---|---|
| 216 × 1 / 1728 × 1 | 10,752 / 98,304 | < 3 GB | < 5.8 GB | fits |
| 4096 (6) | 229,376 | 6.9 GB | 13.1 GB | fits |
| 216 × 32 (8) | 344,064 | 9.2 GB | 18.5 GB | fits |
| **8000 (7)** | 458,752 | 11.5 GB | 23.9 GB | fits, tight at the high end (7b: 22.7 GB) |
| 1728 × 8 (9) | 786,432 | 18.0 GB | 39.3 GB | fits only if `P` is below about 20 KB |
| 16,000 (10) | 917,504 | 23.0 GB | 47.8 GB | fits only if `P` is below about 13 KB (15 KB at `--edge-chunk 65536`) |

On the CPU, the measured live peak of a whole step falls from 111 KB to
33 KB per edge at 1728 atoms (`--edge-chunk 16384`). The largest single
tensor falls from 20,480 to 5,120 bytes per edge, the width of the layer-1
weight gradient. Peak memory is not independent of E: what remains is
`P + 10 KB` per edge, and the chunking removes the messages. If 9 or 10 runs
out of memory, `requested + already allocated` at the failure, divided by E,
measures the device's `P`. That number decides the next step: chunk the edge
chain (the radial weights) inside the same receiver-tile loop. It is the
largest remaining per-edge state, about 7 KB per edge, and is not done here.

## Recording

- Post one comment on trnsci/trnsci#178 with the JSONs' key fields:
  - `chunk_check.bitwise`;
  - `out_sha256` at LNC = 1 and LNC = 2;
  - `first_s`, `step_ms`, `per_structure_ms`;
  - `forces_rel` / `dE_per_atom_meV` with `cpu_ref_s` and `cpu_ref_cached`;
  - `chunks.shapes`;
  - the memory figures, or the OOM bytes.
- Compare against the window-8 table above. Archive `$W/out/` with the
  window's other artifacts.
- Do not merge the draft PR. Stop rules:
  - any `chunk_check.bitwise: false` at 216 or 1728;
  - an LNC hash mismatch in which the unchunked hashes match but the chunked
    ones do not;
  - forces above 2e-5 relative at 8000 atoms.

  Any of these blocks the PR. Record the JSON and continue with the
  remaining steps for data.
