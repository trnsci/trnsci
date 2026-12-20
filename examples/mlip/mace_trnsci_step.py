"""One MACE-MP-0b2 energy + forces step with the trnsci kernels in all three blocks.

The model is the public MACE-MP-0b2 medium checkpoint (``mace_setup.py``).
``--mode trnsci`` swaps, inside MACE's own forward:

- A1 ``conv_tp``: ``trntensor.conv_tp`` (spec read from each e3nn ``TensorProduct``);
- A2 ``symmetric_contraction``: ``trntensor.symmetric_contraction``;
- B  every edge gather and edge -> node sum: ``trnsparse.gather`` /
  ``trnsparse.segment_sum`` with one ``SegmentPlan`` per index (senders,
  receivers), built once per neighbour list. That covers ``node_feats[sender]``,
  the density and message sums, the ZBL pair sum and the edge vectors
  ``pos[receiver] - pos[sender]``, whose backward is the force assembly.

Everything else (radial MLP, spherical harmonics, e3nn ``Linear`` /
``FullyConnectedTensorProduct``, readouts, ZBL) stays MACE's code, run as
aten on the same device, unless ``--fuse`` swaps it for the fused library
ops in ``trnsci_fused.py`` (trnsci/trnsci#178): ``sh`` (spherical
harmonics), ``edge`` (radial basis + both layers' radial and density MLPs),
``zbl`` (ZBL per edge), ``linear`` (e3nn ``Linear``s) and ``skip`` (one-hot
``skip_tp``), or ``all``. ``--region-backend neuron`` runs the fused ops'
PyTorch bodies as one compiled graph per direction; ``--backend nki`` puts
the spherical harmonics and the edge chain on their NKI kernels. Forces are
``-dE/dpositions`` by autograd through the registered backwards.
``--mode mace`` runs the unmodified model.

    python mace_trnsci_step.py --structure tic001_slab_216 --mode mace --device cpu
    python mace_trnsci_step.py --structure tic001_slab_216 --mode trnsci --device neuron \
        --shares --json step.json
    python mace_trnsci_step.py --mode trnsci --device neuron --fuse all \
        --region-backend neuron --count-ops --json fused.json

``--batch B`` evaluates B structures (the ``--structure`` list cycled, seeds
``seed .. seed+B-1``) in one step, as one block-diagonal graph
(``batching.make_batch``): atoms and edges concatenated with offset indices,
one sender and one receiver ``segment_plan`` for the whole batch, and the
totals padded to a shape bucket so a new geometry or batch of similar size
reuses the compiled shapes (``--pad``, ``--bucket-shift``). The padding edges
are masked out of every segment sum (``segment_plan(..., padding=mask)``).
The batch is split back into per-structure energies and forces;
``--split-check`` reruns each structure alone at the batch's own shapes and
compares (bitwise for the trnsci path on the CPU).

    python mace_trnsci_step.py --structure tic001_slab_216 --batch 8 --device neuron

Each structure is checked against the unmodified model on the host CPU
(fp32), run alone and unpadded (``cpu_ref.py``): energy difference per atom
and the relative Frobenius error of the forces. A missing reference raises.
``--shares`` replays every block call of one step in isolation (forward +
the input gradients the step needed, at the step's own shapes and values)
and reports each block family's share of the step time.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import statistics
import time

import mace_setup as ms
import torch


def sync(dev: torch.device) -> None:
    if dev.type == "neuron":
        torch.neuron.synchronize()


def to_dev(batch: dict, dev: torch.device) -> dict:
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


class Graph:
    """Per-neighbour-list state: indices on the device and their plans.

    ``edge_chunk > 0`` also builds the receiver-tile edge chunks
    (``edge_chunk.EdgeChunks``) the interactions then use for conv_tp + the
    message sum; ``chunked`` switches them on and off (``--chunk-check``).
    ``chunk_chain`` also forms each interaction's radial weights per chunk
    (the edge chain, ``edge_chunk.py``), so no ``[E, 512 + 1280]`` tensor
    exists. The chunks are built when ``edge_chunk`` is below the real edge
    count, or always when ``tiles_per_chunk`` fixes their layout (a batch's
    structure run alone, ``Step.isolated``: trnsci/trnsci#198)."""

    def __init__(
        self,
        batch_host: dict,
        batch_dev: dict,
        edge_padding=None,
        edge_chunk: int = 0,
        edge_chunk_mode: str = "recompute",
        chunk_chain: bool = True,
        tiles_per_chunk: int | None = None,
    ) -> None:
        import trnsparse

        ei = batch_host["edge_index"]
        self.N = int(batch_host["positions"].shape[0])
        self.E = int(ei.shape[1])
        self.edge_padding = edge_padding
        dev = batch_dev["edge_index"].device
        t0 = time.perf_counter()
        kw = {} if edge_padding is None else {"padding": edge_padding}
        self.splan = trnsparse.segment_plan(ei[0], self.N, **kw).to(dev)
        self.rplan = trnsparse.segment_plan(ei[1], self.N, **kw).to(dev)
        self.plan_s = time.perf_counter() - t0
        self.edge_index = batch_dev["edge_index"]
        self.sender = self.edge_index[0]
        self.receiver = self.edge_index[1]
        self.species = batch_host["node_attrs"].argmax(-1).to(dev)
        self.chunks, self.chunk_mode, self.chunked = None, edge_chunk_mode, False
        self.chunk_chain = False
        self.chunk_s = 0.0
        real = self.E - (0 if edge_padding is None else int(edge_padding.sum()))
        if edge_chunk and (tiles_per_chunk is not None or edge_chunk < real):
            import edge_chunk as ec

            t0 = time.perf_counter()
            self.chunks = ec.EdgeChunks(
                ei[1],
                ei[0],
                self.N,
                edge_padding,
                edge_chunk,
                dev,
                sender_dev=self.sender,
                splan=self.splan,
                tiles_per_chunk=tiles_per_chunk,
            )
            self.chunk_s = time.perf_counter() - t0
            self.chunked = True
            self.chunk_chain = bool(chunk_chain)


def _progress() -> None:
    import edge_chunk

    edge_chunk._progress()


@contextlib.contextmanager
def backend(lib, name: str | None):
    if name is None:
        yield
        return
    old = lib.get_backend()
    lib.set_backend(name)
    try:
        yield
    finally:
        lib.set_backend(old)


def _recorder(rec: list):
    """``blk(family, name, fn, *tensors)`` recording into ``rec`` (as ``install``)."""

    def blk(family, name, fn, *ts):
        out = fn(*ts)
        e = {
            "family": family,
            "name": name,
            "fn": fn,
            "inputs": [t.detach() for t in ts],
            "need": [bool(t.requires_grad) for t in ts],
            "grad_out": None,
        }
        rec.append(e)
        if out.requires_grad:
            out.register_hook(lambda go, e=e: e.__setitem__("grad_out", go.detach()))
        return out

    return blk


def install(model, g: Graph, rec: list | None = None, torch_path=()):
    """Patch the three blocks of ``model`` to the trnsci kernels; returns an undo.

    Families in ``torch_path`` ("A1", "A2", "B") call the library with its
    ``pytorch`` backend instead (the library's own aten formulation, on the
    same device)."""
    import trnsparse as B
    import trntensor as A
    from mace.modules import radial
    from mace.modules import utils as mutils

    undo = []
    lib = {"A1": A, "A2": A, "B": B}

    def blk(family, name, fn, *ts):
        # "F": a fused op called from here (the split edge chain), no backend switch
        def run(*a, fn=fn, family=family):
            with backend(lib.get(family), "pytorch" if family in torch_path else None):
                out = fn(*a)
            _progress()  # a device-run guard's liveness signal (run_guard.py)
            return out

        out = run(*ts)
        fn = run
        if rec is not None:
            e = {
                "family": family,
                "name": name,
                "fn": fn,
                "inputs": [t.detach() for t in ts],
                "need": [bool(t.requires_grad) for t in ts],
                "grad_out": None,
            }
            rec.append(e)
            if out.requires_grad:
                out.register_hook(
                    lambda go, e=e: e.__setitem__("grad_out", go.detach())
                )
        return out

    def gather_s(h):
        return B.gather(h, g.sender, plan=g.splan)

    def gather_r(h):
        return B.gather(h, g.receiver, plan=g.rplan)

    def segsum_r(m):
        return B.segment_sum(m, g.receiver, g.N, plan=g.rplan)

    # edge vectors: gathers of positions; their backward is the force assembly
    orig_gev = mutils.get_edge_vectors_and_lengths

    def gev(positions, edge_index, shifts, normalize=False, eps=1e-9):
        vr = blk("B", "gather pos[receiver] (F=3)", gather_r, positions)
        vs = blk("B", "gather pos[sender] (F=3)", gather_s, positions)
        vectors = vr - vs + shifts
        lengths = torch.linalg.norm(vectors, dim=-1, keepdim=True)
        if normalize:
            return vectors / (lengths + eps), lengths
        return vectors, lengths

    mutils.get_edge_vectors_and_lengths = gev
    undo.append(lambda: setattr(mutils, "get_edge_vectors_and_lengths", orig_gev))

    # ZBL pair energy: edge -> receiver sum
    orig_ss = radial.scatter_sum

    def zbl_ss(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        # MACE 0.3.15 sums v_edges [E, 1] over dim 0 (an [E] src over dim -1 in
        # older versions); both are the receiver segment sum.
        if (
            ((src.dim() == 1 and dim in (0, -1)) or (src.dim() == 2 and dim == 0))
            and src.shape[0] == g.E
            and index.data_ptr() == g.receiver.data_ptr()
            and out is None
            and reduce == "sum"
        ):
            return blk("B", "segment_sum ZBL (F=1)", segsum_r, src)
        return orig_ss(src, index, dim=dim, out=out, dim_size=dim_size, reduce=reduce)

    radial.scatter_sum = zbl_ss
    undo.append(lambda: setattr(radial, "scatter_sum", orig_ss))

    # interactions: gather -> conv_tp -> segment_sum (+ density sum)
    for li, it in enumerate(model.interactions):
        kind = type(it).__name__
        if kind not in (
            "RealAgnosticDensityInteractionBlock",
            "RealAgnosticDensityResidualInteractionBlock",
        ) or hasattr(it, "conv_fusion"):
            raise NotImplementedError(f"interaction {li}: {kind} not covered")
        residual = kind.endswith("ResidualInteractionBlock")
        spec = A.conv_tp_spec(module=it.conv_tp)

        def tp(x, y, w, spec=spec):
            return A.conv_tp(x, y, w, spec)

        def fwd(
            node_attrs,
            node_feats,
            edge_attrs,
            edge_feats,
            edge_index,
            cutoff=None,
            lammps_class=None,
            lammps_natoms=(0, 0),
            first_layer=False,
            it=it,
            li=li,
            residual=residual,
            tp=tp,
            F_out=spec.dim_out,
        ):
            if lammps_class is not None:
                raise NotImplementedError("LAMMPS path not covered")
            sc = it.skip_tp(node_feats, node_attrs) if residual else None
            h = it.linear_up(node_feats)
            chunked = g.chunks is not None and g.chunked
            # chain chunks (g.chunk_chain): this layer's radial weights per chunk
            z = zk = radial = None
            fused = getattr(it, "_trnsci_edge", None)  # trnsci_fused "edge"
            if fused is not None:
                tp_w, dens = fused()
                if tp_w is None:  # the split edge chain: tp_w from the lengths
                    z, zk, radial = it._trnsci_radial()
                    if not chunked:  # the same function on all E rows
                        tp_w = blk(
                            "F",
                            f"edge_chain tp_w{li}",
                            lambda r, zk=zk, radial=radial: radial(r, zk),
                            z,
                        )
            elif chunked and g.chunk_chain:
                if cutoff is not None:
                    raise NotImplementedError(
                        "chain chunks with a separate cutoff (apply_cutoff=False)"
                    )
                # MACE's own radial MLP on each chunk's edge_feats rows. The
                # density MLP runs after the messages, so the gradient
                # contributions to edge_feats accumulate in the unchunked
                # graph's order (bitwise; see edge_chunk.py).
                tp_w, dens = None, None
                z, radial = edge_feats, (lambda e, _k, m=it.conv_tp_weights: m(e))
            else:
                tp_w = it.conv_tp_weights(edge_feats)
                dens = torch.tanh(it.density_fn(edge_feats) ** 2)
            if cutoff is not None:
                tp_w = tp_w * cutoff
                dens = dens * cutoff
            density = None
            if dens is not None:
                density = blk("B", f"segment_sum density L{li} (F=1)", segsum_r, dens)
            if chunked:
                # edge_chunk.py: conv_tp + receiver sum by receiver tiles; the
                # [E, F] messages never exist (bitwise equal to the branch below),
                # nor, with chain chunks, the [E, W] radial weights
                def chunked_sum(h, y, w, tp=tp, F=F_out, radial=radial, zk=zk):
                    import edge_chunk as ec

                    return ec.chunked_conv_sum(
                        h, y, w, tp, g.chunks, F, g.chunk_mode, radial=radial, const=zk
                    )

                what = (
                    "radial + conv_tp + segment_sum"
                    if radial
                    else "conv_tp + segment_sum"
                )
                message = blk(
                    "A1",
                    f"{what} L{li} (F={F_out}, {len(g.chunks.chunks)} chunks)",
                    chunked_sum,
                    h,
                    edge_attrs,
                    tp_w if radial is None else z,
                )
            else:
                x = blk(
                    "B",
                    f"gather node_feats[sender] L{li} (F={h.shape[1]})",
                    gather_s,
                    h,
                )
                mji = blk("A1", f"conv_tp L{li}", tp, x, edge_attrs, tp_w)
                message = blk(
                    "B", f"segment_sum messages L{li} (F={mji.shape[1]})", segsum_r, mji
                )
            if density is None:
                dens = torch.tanh(it.density_fn(edge_feats) ** 2)
                density = blk("B", f"segment_sum density L{li} (F=1)", segsum_r, dens)
            message = it.linear(message) / (density + 1)
            if not residual:
                message = it.skip_tp(message, node_attrs)
            return it.reshape(message), sc

        it.forward = fwd
        undo.append(lambda it=it: delattr(it, "forward"))

    for li, p in enumerate(model.products):
        sc_mod = p.symmetric_contractions
        spec = A.symmetric_contraction_spec(module=sc_mod)

        def symcon(x, spec=spec):
            return A.symmetric_contraction(x, g.species, spec)

        def sc_fwd(x, y, symcon=symcon, li=li):
            return blk("A2", f"symmetric_contraction L{li}", symcon, x)

        sc_mod.forward = sc_fwd
        undo.append(lambda m=sc_mod: delattr(m, "forward"))

    def restore():
        for u in reversed(undo):
            u()

    return restore


def step(model, batch, dev):
    e, f = ms.energy_forces(model, batch)
    return float(e.detach().to("cpu").sum()), f.detach().to("cpu")


def step_outputs(model, batch, stress=False, keys=("energy", "forces")) -> dict:
    """One energy + forces (+ stress) step; the outputs in ``keys`` on the host.

    ``energy`` is per structure of the batch (the padding structure last),
    ``node_energy`` per atom (MACE returns it in fp64), ``stress`` per
    structure when ``stress``."""
    b = dict(batch)
    b["positions"] = b["positions"].detach().clone()
    out = model(b, compute_force=True, compute_stress=stress, training=False)
    host = {}
    for k in keys:
        v = out.get(k)
        host[k] = None if v is None else v.detach().to("cpu")
    return host


def bucket_kwargs(args) -> dict:
    """``batching.make_batch`` options from the shared command-line flags."""
    return {
        "pad": args.pad != "none",
        "shift": args.bucket_shift,
        "atom_multiple": args.atom_multiple,
        "edge_multiple": args.edge_multiple,
    }


def add_batch_args(ap) -> None:
    """The batching / bucket flags shared by the step scripts and accept.py."""
    ap.add_argument(
        "--batch",
        type=int,
        default=1,
        help="structures per step (block-diagonal graph; seeds seed..seed+B-1)",
    )
    ap.add_argument(
        "--pad",
        choices=["bucket", "none"],
        default="bucket",
        help="pad atoms and edges to a shape bucket (masked padding edges)",
    )
    ap.add_argument(
        "--bucket-shift",
        type=int,
        default=4,
        help="bucket quantum 2^(floor(log2 n) - shift): padding <= 2^-shift",
    )
    ap.add_argument("--atom-multiple", type=int, default=0, help="fixed atom bucket")
    ap.add_argument("--edge-multiple", type=int, default=0, help="fixed edge bucket")


class Step:
    """B structures as one padded block-diagonal batch on ``dev``, ready to run.

    ``mode="trnsci"`` builds one ``Graph`` (a sender and a receiver
    ``segment_plan``, with the padding mask) for the whole batch and patches
    the three blocks while the step runs (``with step:``); ``mode="mace"``
    runs MACE unmodified. ``batch_host`` / ``info`` come from
    ``batching.make_batch``, or are passed in (``isolate``).
    """

    def __init__(
        self,
        model,
        atoms_list,
        dev,
        *,
        mode="trnsci",
        torch_path=(),
        stress=False,
        node_energy=False,
        batch=None,
        fuse=(),
        model_cpu=None,
        edge_chunk=0,
        edge_chunk_mode="recompute",
        chunk_chain=True,
        tiles_per_chunk=None,
        **bucket,
    ):
        import batching

        self.model, self.dev, self.mode = model, torch.device(dev), mode
        self.torch_path, self.stress = set(torch_path), stress
        if fuse and mode != "trnsci":
            raise ValueError("fused ops (--fuse) need mode='trnsci'")
        # trnsci_fused builds its specs from a host copy of the model, once
        self.fuse, self.model_cpu, self._fuse_ctx = list(fuse), model_cpu, {}
        self.rec = None
        self.keys = ("energy", "forces")
        self.keys += ("node_energy",) * bool(node_energy) + ("stress",) * bool(stress)
        self.atoms_list = atoms_list
        self.edge_chunk, self.edge_chunk_mode = int(edge_chunk or 0), edge_chunk_mode
        self.chunk_chain = bool(chunk_chain)
        if self.edge_chunk and mode != "trnsci":
            raise ValueError("edge chunks (--edge-chunk) need mode='trnsci'")
        if batch is None:
            batch = batching.make_batch(atoms_list, model, **bucket)
        self.batch_host, self.info = batch
        self.batch = to_dev(self.batch_host, self.dev)
        self.g = None
        self._restore = None
        if mode == "trnsci":
            pad = self.info.edge_padding
            self.g = Graph(
                self.batch_host,
                self.batch,
                pad if self.info.e_pad > self.info.e_real else None,
                edge_chunk=self.edge_chunk,
                edge_chunk_mode=edge_chunk_mode,
                chunk_chain=self.chunk_chain,
                tiles_per_chunk=tiles_per_chunk,
            )

    def __enter__(self):
        if self.mode == "trnsci":
            undo = [install(self.model, self.g, self.rec, torch_path=self.torch_path)]
            if self.fuse:
                import trnsci_fused

                if self.model_cpu is None:
                    import copy

                    self.model_cpu = copy.deepcopy(self.model).to("cpu")
                ctx = self._fuse_ctx
                ctx.update(
                    dev=self.dev, model_cpu=self.model_cpu, batch_host=self.batch_host
                )
                blk = _recorder(self.rec) if self.rec is not None else None
                undo.append(
                    trnsci_fused.install_fused(self.model, self.g, self.fuse, ctx, blk)
                )

            def restore():
                for u in reversed(undo):
                    u()

            self._restore = restore
        return self

    @contextlib.contextmanager
    def recording(self, rec: list):
        """Patched as ``with step:``, recording every block and fused call into ``rec``."""
        self.rec = rec
        try:
            with self:
                yield self
        finally:
            self.rec = None

    def __exit__(self, *exc):
        if self._restore is not None:
            self._restore()
            self._restore = None

    def run(self) -> dict:
        """One step on the device; outputs on the host (patch with ``with``)."""
        return step_outputs(self.model, self.batch, self.stress, self.keys)

    def __call__(self) -> dict:
        with self:
            return self.run()

    def split(self, out: dict) -> list:
        """Per-structure ``{"energy", "forces", "node_energy", "stress"}``."""
        info, rows = self.info, []
        for i in range(info.num_structures):
            a0, n = info.atom_start[i], info.atoms[i]
            ne = out.get("node_energy")
            st = out.get("stress")
            rows.append(
                {
                    "energy": float(out["energy"][i]),
                    "forces": out["forces"][a0 : a0 + n],
                    "node_energy": None if ne is None else ne[a0 : a0 + n],
                    "stress": None if st is None else st[i],
                }
            )
        return rows

    def isolated(self, i: int) -> Step:
        """Structure ``i`` alone, at the same shapes and offsets (``isolate``),
        and in the same edge chunks: the batch's chunk layout, whatever the
        structure's own edge count (trnsci/trnsci#198, item 1)."""
        import batching

        ch = self.g.chunks if self.g is not None else None
        one = Step(
            self.model,
            [self.atoms_list[i]],
            self.dev,
            mode=self.mode,
            torch_path=self.torch_path,
            stress=self.stress,
            node_energy="node_energy" in self.keys,
            batch=batching.isolate(self.batch_host, self.info, i),
            fuse=self.fuse,
            model_cpu=self.model_cpu,
            edge_chunk=self.edge_chunk if ch is not None else 0,
            edge_chunk_mode=self.edge_chunk_mode,
            chunk_chain=self.chunk_chain,
            tiles_per_chunk=None if ch is None else ch.tiles_per_chunk,
        )
        # The fused ops' specs depend on the model only: share them, so the
        # isolated runs reuse the batch's compiled regions (trntensor keys a
        # region by its spec). The per-edge constants are per neighbour list.
        cache = self._fuse_ctx.get("_cache")
        if cache:
            one._fuse_ctx["_cache"] = {
                k: v for k, v in cache.items() if k not in ("agnesi_r0", "zbl")
            }
        return one


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(torch.equal(a, b))


def chunk_check(step: Step, bitwise: bool, warm: int = 2, on_step=None) -> dict:
    """The step with its edge chunks (``--edge-chunk``) against the same step,
    same process and shapes, with the ``[E, F]`` messages materialised. With
    ``bitwise`` any difference in the energies or forces raises.

    Warmed up as ``split_check``. Where the unchunked step does not fit in
    device memory, run the chunked step alone and compare its
    ``out_sha256`` across runs instead. The stress is compared to a
    tolerance only: it is not reproducible run to run (CPU, unchunked too)."""
    g = step.g
    if g is None or g.chunks is None:
        raise ValueError("chunk_check needs a trnsci Step with edge chunks")
    tick = on_step or (lambda i: None)
    outs = {}
    try:
        for chunked in (True, False):
            g.chunked = chunked
            with step:
                for i in range(warm):
                    step.run()
                    tick(i)
                outs[chunked] = step.run()
                tick(warm)
    finally:
        g.chunked = True
    a, b = outs[True], outs[False]
    # energy and forces; the stress (virial) of the trnsci step is not
    # reproducible run to run on the CPU even unchunked, so it is reported
    res = {k: _same(a.get(k), b.get(k)) for k in ("energy", "forces")}
    res["bitwise"] = res["energy"] and res["forces"]
    if a.get("stress") is not None:
        res["dS_max"] = float((a["stress"].double() - b["stress"].double()).abs().max())
    res["dE_max_eV"] = float((a["energy"].double() - b["energy"].double()).abs().max())
    res["dF_max_eV_A"] = float(
        (a["forces"].double() - b["forces"].double()).abs().max()
    )
    res["sha256_chunked"] = out_sha256(a)
    res["sha256_unchunked"] = out_sha256(b)
    if bitwise and not res["bitwise"]:
        raise AssertionError(
            f"edge-chunked step differs from the unchunked step: {res}"
        )
    return res


def out_sha256(out: dict, keys=("energy", "forces")) -> str:
    """sha256 of the step's energies and forces (host bytes): two runs are
    bitwise equal exactly when their hashes are."""
    import hashlib

    h = hashlib.sha256()
    for k in keys:
        v = out.get(k)
        if v is None:
            continue
        v = v.detach().to("cpu").contiguous()
        h.update(f"{k}:{v.dtype}:{tuple(v.shape)};".encode())
        h.update(v.view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def device_memory(dev) -> dict | None:
    """Peak / current device memory from the runtime, when it reports them
    (``torch.<device>.max_memory_allocated`` and friends); None otherwise."""
    mod = getattr(torch, dev.type, None)
    if dev.type == "cpu" or mod is None:
        return None
    out = {}
    for name in ("max_memory_allocated", "memory_allocated", "max_memory_reserved"):
        fn = getattr(mod, name, None)
        if fn is None:
            continue
        try:
            out[name] = int(fn())
        except Exception:  # noqa: BLE001 - optional runtime statistic
            continue
    return out or None


def split_check(step: Step, bitwise: bool, warm: int = 2, on_step=None) -> dict:
    """Each structure of the batch run alone at the batch's own shapes
    (``Step.isolated``) against its slice of the batched step. With
    ``bitwise`` any difference raises: nothing of the other structures, and
    nothing of the padding, may reach a structure's energy or forces.

    Every step is warmed up first (``warm`` calls): e3nn's TorchScript
    modules run a profiling pass before their optimised graph, and on the
    CPU the first call's forces differ from later calls' in the last bits."""
    tick = on_step or (lambda i: None)
    with step:
        for _ in range(warm):
            step.run()
        full = step.split(step.run())
    tick(0)
    rows = []
    for i in range(step.info.num_structures):
        one = step.isolated(i)
        with one:
            for _ in range(warm):
                one.run()
                tick(i)
            alone = one.split(one.run())[i]
        tick(i)
        e_eq = alone["energy"] == full[i]["energy"]
        f_eq = torch.equal(alone["forces"], full[i]["forces"])
        rows.append(
            {
                "structure": i,
                "chunked": one.g is not None and one.g.chunks is not None,
                "energy_bitwise": bool(e_eq),
                "forces_bitwise": bool(f_eq),
                "dE_eV": abs(alone["energy"] - full[i]["energy"]),
                "dF_max_eV_A": float(
                    (alone["forces"].double() - full[i]["forces"].double()).abs().max()
                ),
            }
        )
    res = {"bitwise": all(r["energy_bitwise"] and r["forces_bitwise"] for r in rows)}
    res["rows"] = rows
    if bitwise and not res["bitwise"]:
        bad = [r for r in rows if not (r["energy_bitwise"] and r["forces_bitwise"])]
        raise AssertionError(f"batched split differs from the isolated runs: {bad}")
    return res


def timed(fn, dev, warm: int, reps: int, budget_s: float, on_call=None):
    """(first call s, median s, all s). Every call ends with a host copy;
    ``on_call(i)`` after each (a guard's progress)."""
    tick = on_call or (lambda i: None)
    t0 = time.perf_counter()
    res = fn()
    sync(dev)
    first = time.perf_counter() - t0
    tick(0)
    for i in range(warm):
        fn()
        tick(1 + i)
    sync(dev)
    ts = []
    t_start = time.perf_counter()
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append(time.perf_counter() - t0)
        tick(1 + warm + len(ts))
        if time.perf_counter() - t_start > budget_s and len(ts) >= 3:
            break
    return first, statistics.median(ts), ts, res


def _count(fn) -> int:
    """Ops one call of ``fn`` dispatches (forward and backward; as ``count_ops``)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    n = [0]

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            n[0] += 1
            return func(*args, **(kwargs or {}))

    with torch.autograd.set_multithreading_enabled(False), Count():
        fn()
    return n[0]


def launch_estimate(rec: list) -> dict:
    """Per family (A1, A2, B: the trnsci blocks; F: the fused ops), the ops its
    calls dispatch on this run (each replayed alone, forward + the input
    gradients the step needed) and the launches they cost as kernels or
    compiled regions on the device: one per direction."""
    fam: dict = {}
    for e in rec:
        need, go = e["need"], e["grad_out"]

        def fb(e=e, need=need, go=go):
            ins = [
                t.detach().requires_grad_(True) if n else t
                for t, n in zip(e["inputs"], need)
            ]
            out = e["fn"](*ins)
            wrt = [t for t, n in zip(ins, need) if n]
            if wrt and go is not None:
                torch.autograd.grad(out, wrt, go)

        f = fam.setdefault(e["family"], {"calls": 0, "ops": 0, "launches": 0})
        f["calls"] += 1
        f["ops"] += _count(fb)
        f["launches"] += 1 + int(go is not None and any(need))
    return fam


def count_ops(fn) -> dict:
    """Operators dispatched by one call of ``fn`` (forward and backward), by name."""
    import collections

    from torch.utils._python_dispatch import TorchDispatchMode

    counts: collections.Counter = collections.Counter()

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            counts[str(func.overloadpacket)] += 1
            return func(*args, **(kwargs or {}))

    with torch.autograd.set_multithreading_enabled(False), Count():
        fn()
    kernels = {
        k: v for k, v in counts.items() if k.split(".")[0] in ("trnsparse", "trntensor")
    }
    return {
        "total": sum(counts.values()),
        "trnsci_kernels": sum(kernels.values()),
        "by_kernel": kernels,
        "top": counts.most_common(15),
    }


def measured_dispatches(fn) -> dict:
    """Dispatches of one call of ``fn`` as the host issues them, from the
    PyTorch profiler: top-level operators (aten, the trnsci custom ops) plus
    one per compiled-region call (``Torch-Compiled Region`` / compiled
    autograd functions), not counting anything nested inside those. Unlike
    ``count_ops`` this works with compiled regions on, since it needs no
    dispatch mode (TorchDynamo refuses to trace under one)."""
    import collections

    from torch.profiler import ProfilerActivity, profile

    def is_region(n):
        return n.startswith(("Torch-Compiled Region", "CompiledFunction"))

    def is_op(n):
        return "::" in n and n.split("::")[0] in (
            "aten",
            "trntensor",
            "trnsparse",
            "neuron",
        )

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    counts: collections.Counter = collections.Counter()
    for e in prof.events():
        n = e.name
        if not (is_op(n) or is_region(n)):
            continue
        p, nested = e.cpu_parent, False
        while p is not None:
            if is_op(p.name) or is_region(p.name):
                nested = True
                break
            p = p.cpu_parent
        if not nested:
            counts["compiled_region" if is_region(n) else n] += 1
    kernels = sum(
        v for k, v in counts.items() if k.split("::")[0] in ("trntensor", "trnsparse")
    )

    def launches(name):
        # views and composite ops that alias or return the input when nothing
        # changes issue no device work by themselves; everything else may
        if not name.startswith("aten::"):
            return True
        op = name.split("::", 1)[1]
        if op in _COMPOSITE_MAYBE_COPY:
            return False
        packet = getattr(torch.ops.aten, op, None)
        if packet is None:
            return True
        try:
            return not any(getattr(packet, o).is_view for o in packet.overloads())
        except Exception:  # noqa: BLE001 - unknown overload metadata: count it
            return True

    return {
        "total": sum(counts.values()),
        "non_view": sum(v for k, v in counts.items() if launches(k)),
        "compiled_region_calls": counts.get("compiled_region", 0),
        "trnsci_kernels": kernels,
        "top": counts.most_common(15),
        "top_non_view": [kv for kv in counts.most_common() if launches(kv[0])][:15],
    }


# Composite aten ops that are views or no-ops unless they must copy (reshape of
# a non-contiguous tensor, ``to`` a new dtype/device, ...): left out of
# ``measured_dispatches()["non_view"]``; any copy they do shows up as a nested
# ``aten::copy_`` / ``aten::_to_copy``, which is not counted either, so
# ``non_view`` is a lower bound and ``total`` an upper bound.
_COMPOSITE_MAYBE_COPY = frozenset(
    {"to", "reshape", "contiguous", "flatten", "type_as", "view_as", "expand_as"}
    | {"split", "chunk", "unbind", "narrow", "unflatten", "movedim", "swapaxes"}
)


def replay_shares(rec: list, dev, warm: int, reps: int) -> list:
    """Time each recorded block call in isolation: forward + the input gradients
    the step needed (the step's grad_out as cotangent)."""
    rows = []
    for e in rec:
        need = [n for n in e["need"]]
        go = e["grad_out"]

        def fb(e=e, need=need, go=go):
            ins = [
                t.detach().requires_grad_(True) if n else t
                for t, n in zip(e["inputs"], need)
            ]
            out = e["fn"](*ins)
            wrt = [t for t, n in zip(ins, need) if n]
            if wrt and go is not None:
                torch.autograd.grad(out, wrt, go)
            return out

        def fo(e=e):
            with torch.no_grad():
                return e["fn"](*e["inputs"])

        _, t_fb, _, _ = timed(fb, dev, warm, reps, 10.0)
        _, t_f, _, _ = timed(fo, dev, warm, reps, 10.0)
        rows.append(
            {
                "family": e["family"],
                "name": e["name"],
                "shapes": [list(t.shape) for t in e["inputs"]],
                "grads": need if go is not None else [False] * len(need),
                "fwd_ms": 1e3 * t_f,
                "fwd_bwd_ms": 1e3 * t_fb,
            }
        )
    return rows


def add_chunk_args(ap) -> None:
    """The edge-chunk flags (``edge_chunk.py``)."""
    ap.add_argument(
        "--edge-chunk",
        type=int,
        default=0,
        help="edges per chunk for conv_tp + the message sum (0: off; at least the "
        "largest 128-node receiver tile's edges; a power of two avoids padding)",
    )
    ap.add_argument(
        "--edge-chunk-mode",
        choices=["recompute", "keep"],
        default="recompute",
        help="recompute each chunk's conv_tp forward in the backward (less memory) "
        "or keep the chunk graphs from the forward (no recompute)",
    )
    ap.add_argument(
        "--edge-chunk-chain",
        choices=["on", "off"],
        default="on",
        help="with --edge-chunk: form each interaction's radial weights per chunk "
        "too, so no [E, 512 + 1280] tensor exists (off: the window-9 chunks, "
        "messages only). With --fuse edge the chain is split by layer (the "
        "unchunked comparison uses the same split)",
    )


def add_guard_args(ap) -> None:
    """The device-run guard flags (``run_guard.py``, trnsci/trnsci#198)."""
    ap.add_argument(
        "--guard",
        choices=["auto", "on", "off"],
        default="auto",
        help="record a device OOM or a stall in --json and exit non-zero (3: OOM, "
        "4: stall) instead of hanging (auto: on for a non-cpu --device)",
    )
    ap.add_argument(
        "--stall-s",
        type=float,
        default=900.0,
        help="guard: exit 4 after this long without progress (a step or a "
        "chunk; 0: off). Longer than any single compile",
    )
    ap.add_argument(
        "--oom-grace-s",
        type=float,
        default=60.0,
        help="guard: exit 3 this long after the runtime logs 'OOM recovery "
        "failed' without progress (0: off)",
    )
    ap.add_argument(
        "--retry-grace-s",
        type=float,
        default=600.0,
        help="guard: exit 3 this long after a 'Failed to allocate' or 'out of "
        "memory' log line without progress (0: off)",
    )
    ap.add_argument(
        "--guard-tee",
        choices=["on", "off"],
        default="on",
        help="guard: scan the process's own stdout / stderr (the runtime log) "
        "through a pipe",
    )


def plan(model_cpu, atoms_list, args) -> dict:
    """The batch, its bucket, the edge chunks and the memory estimate, built
    on the host only (``--plan-only``)."""
    st = Step(
        model_cpu,
        atoms_list,
        "cpu",
        mode="trnsci",
        edge_chunk=args.edge_chunk,
        edge_chunk_mode=args.edge_chunk_mode,
        chunk_chain=args.edge_chunk_chain == "on",
        **bucket_kwargs(args),
    )
    return _layout(st, args)


def _layout(st: Step, args) -> dict:
    import edge_chunk as ec

    info, g = st.info, st.g
    ch = g.chunks if g is not None else None
    d = None
    if ch is not None:
        d = ch.describe()
        d.pop("rows")
        d["chain"] = bool(g.chunk_chain)
    fuse = [f for f in args.fuse.split(",") if f]
    return {
        "atoms": info.n_real,
        "edges": info.e_real,
        "bucket": list(info.key),
        "chunks": d,
        "memory_estimate": ec.memory_estimate(
            info.e_pad,
            info.n_pad,
            args.edge_chunk if ch is not None else 0,
            chain=bool(g is not None and g.chunk_chain),
            mode=args.edge_chunk_mode,
            fused="all" in fuse or "edge" in fuse,
        ),
    }


def structure_list(names: str, seed: int, batch: int) -> list:
    """``batch`` structures: the comma list ``names`` cycled, seeds
    ``seed, seed + 1, ...`` (``batch=1``: the one structure at ``seed``)."""
    ns = [n for n in names.split(",") if n]
    return [ms.build_structure(ns[k % len(ns)], seed + k) for k in range(batch)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--structure", default="tic001_slab_216", help="comma list")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["mace", "trnsci"], default="trnsci")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="threads for the CPU reference (default: --threads)",
    )
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--budget", type=float, default=60.0, help="timing budget, s")
    ap.add_argument(
        "--backend",
        default="nki",
        help="trntensor / trnsparse backend for --mode trnsci (pytorch on a CPU host)",
    )
    ap.add_argument(
        "--torch-path",
        default="",
        help="comma list of A1,A2,B to run on the library's pytorch path (same device)",
    )
    add_batch_args(ap)
    ap.add_argument(
        "--fuse",
        default="",
        help="comma list of fused ops for the aten remainder: sh,edge,zbl,linear,skip or all",
    )
    ap.add_argument(
        "--region-backend",
        default=None,
        help="torch.compile backend for the fused ops' bodies (neuron on the device)",
    )
    ap.add_argument(
        "--split-check",
        choices=["auto", "bitwise", "report", "off"],
        default="auto",
        help="run each structure alone at the batch's shapes and compare with its "
        "slice of the batch (auto: bitwise for trnsci on the cpu, off elsewhere; "
        "report: record the differences; always off for --batch 1)",
    )
    add_chunk_args(ap)
    ap.add_argument(
        "--chunk-check",
        choices=["off", "bitwise", "report"],
        default="off",
        help="with --edge-chunk: also run the step with the [E, F] messages "
        "materialised (same process and shapes) and compare (bitwise: raise on "
        "any difference); needs the unchunked step to fit",
    )
    add_guard_args(ap)
    ap.add_argument(
        "--plan-only",
        action="store_true",
        help="build the batch, the bucket and the edge chunks on the host, print "
        "the layout and the device memory estimate, and exit (no device, no "
        "CPU reference)",
    )
    ap.add_argument("--shares", action="store_true")
    ap.add_argument(
        "--count-ops", action="store_true", help="count dispatched ops in one step"
    )
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    import cpu_ref

    model_cpu = ms.load_model(args.checkpoint)
    atoms_list = structure_list(args.structure, args.seed, args.batch)
    if args.plan_only:
        lay = {"structure": args.structure, "seed": args.seed, "batch": args.batch}
        lay |= plan(model_cpu, atoms_list, args)
        print(json.dumps(lay, indent=1))
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(lay, fh, indent=1)
        return
    refs = cpu_ref.cpu_reference(
        model_cpu, atoms_list, args.cpu_threads or args.threads
    )
    fuse = [f for f in args.fuse.split(",") if f]
    # the record, filled as the run goes: a guarded failure writes what it has
    res = {
        "structure": args.structure,
        "seed": args.seed,
        "batch": args.batch,
        "fuse": fuse,
        "region_backend": args.region_backend,
        "mode": args.mode,
        "device": args.device,
        "edge_chunk": args.edge_chunk,
        "edge_chunk_mode": args.edge_chunk_mode if args.edge_chunk else None,
        "edge_chunk_chain": (args.edge_chunk_chain == "on")
        if args.edge_chunk
        else None,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "backend": args.backend if args.mode == "trnsci" else None,
        "torch_path": args.torch_path if args.mode == "trnsci" else None,
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2 (default)"),
    }
    guard = None
    if args.guard == "on" or (args.guard == "auto" and dev.type != "cpu"):
        import edge_chunk as ec
        import run_guard

        guard = run_guard.Guard(
            res,
            args.json,
            stall_s=args.stall_s,
            oom_grace_s=args.oom_grace_s,
            retry_grace_s=args.retry_grace_s,
            tee=args.guard_tee == "on",
            memory=lambda: device_memory(dev),
        ).start()
        ec.PROGRESS = guard.progress
    try:
        _run(args, dev, model_cpu, atoms_list, refs, fuse, res, guard)
    except BaseException as e:
        if guard is not None and not isinstance(e, (KeyboardInterrupt, SystemExit)):
            guard.fail_exception(e)  # writes --json, exits 3 (OOM) or 1
        raise
    finally:
        if guard is not None:
            import edge_chunk as ec

            ec.PROGRESS = None
            guard.close()
    cc = res.get("chunk_check")
    if args.chunk_check == "bitwise" and cc is not None and not cc["bitwise"]:
        raise AssertionError(f"edge-chunked step differs from the unchunked step: {cc}")


def _run(args, dev, model_cpu, atoms_list, refs, fuse, res, guard) -> None:
    """The device part of ``main``: fills ``res``, writes ``--json``."""
    import cpu_ref

    def phase(name):
        if guard is not None:
            guard.phase(name)

    tick = (lambda i: guard.progress()) if guard is not None else None
    phase("model to device")
    model = ms.load_model(args.checkpoint).to(dev)
    torch_path = {t for t in args.torch_path.split(",") if t}
    if fuse and args.mode != "trnsci":
        raise SystemExit("--fuse needs --mode trnsci")
    if args.mode == "trnsci":
        import trnsparse
        import trntensor

        trnsparse.set_backend(args.backend)
        trntensor.set_backend(args.backend)
        if fuse or args.region_backend:
            trntensor.set_region_backend(args.region_backend)
    phase("step setup")
    st = Step(
        model,
        atoms_list,
        dev,
        mode=args.mode,
        torch_path=torch_path,
        fuse=fuse,
        model_cpu=model_cpu if fuse else None,
        edge_chunk=args.edge_chunk,
        edge_chunk_mode=args.edge_chunk_mode,
        chunk_chain=args.edge_chunk_chain == "on",
        **bucket_kwargs(args),
    )
    if args.edge_chunk and (st.g is None or st.g.chunks is None):
        print(f"--edge-chunk {args.edge_chunk}: all edges fit one chunk, not chunking")
    info = st.info
    res.update(_layout(st, args))
    res["layout"] = info.as_dict()
    res["plan_ms"] = 1e3 * st.g.plan_s if st.g else None
    res["chunk_plan_ms"] = 1e3 * st.g.chunk_s if st.g else None
    phase("first step")
    with st:
        first, med, ts, out = timed(
            st.run, dev, args.warm, args.reps, args.budget, on_call=tick
        )
        # the hash of a warm step (on the CPU, e3nn's TorchScript modules give
        # different last bits on their first, profiling, call)
        phase("hash step")
        sha = out_sha256(st.run())
    mem = device_memory(dev)
    parts = st.split(out)
    names = [n for n in args.structure.split(",") if n]
    per = [
        {"structure": names[k % len(names)], "seed": args.seed + k}
        | cpu_ref.compare(p["energy"], p["forces"], r, f"structure {k}")
        for k, (p, r) in enumerate(zip(parts, refs))
    ]
    res.update(
        {
            "threads": torch.get_num_threads(),
            "first_s": first,
            "step_ms": 1e3 * med,
            "step_ms_all": [1e3 * t for t in ts],
            "per_structure_ms": 1e3 * med / args.batch,
            "atoms_per_s": info.n_real / med,
            "out_sha256": sha,
            "device_memory": mem,
            **cpu_ref.worst(per),
            "per_structure": per,
        }
    )
    mode = args.split_check
    if mode == "auto":
        on_cpu = dev.type == "cpu"
        mode = "bitwise" if on_cpu and args.mode == "trnsci" else "off"
    if args.batch > 1 and mode != "off" and args.pad != "none":
        phase("split check")
        res["split_check"] = split_check(st, bitwise=mode == "bitwise", on_step=tick)
    if args.chunk_check != "off":
        if st.g is None or st.g.chunks is None:
            raise SystemExit(
                "--chunk-check needs --mode trnsci and --edge-chunk below E"
            )
        phase("chunk check")
        # compared here, raised after the JSON is written (the record survives)
        res["chunk_check"] = chunk_check(st, bitwise=False, on_step=tick)
    if args.count_ops:
        phase("count ops")
        import trntensor

        regions = args.mode == "trnsci" and hasattr(trntensor, "get_region_backend")
        measured = None
        if args.mode == "trnsci":
            # Measured with the regions on. The dispatch-mode counts below
            # (count_ops, launch_estimate) run with them off: TorchDynamo does
            # not trace under a dispatch mode.
            with st:
                measured = measured_dispatches(st.run)
        prev_region = trntensor.get_region_backend() if regions else None
        if regions:
            trntensor.set_region_backend(None)
        try:
            with st:
                res["ops"] = count_ops(st.run)
            if args.mode == "trnsci":
                res["ops"]["measured_dispatches"] = measured
                # Expected device dispatches: every recorded block / fused call as
                # one kernel or compiled graph per direction, the rest as counted.
                rec_c = []
                with st.recording(rec_c):
                    st.run()
                fam = launch_estimate(rec_c)
                res["ops"]["by_family"] = fam
                res["ops"]["device_estimate"] = (
                    res["ops"]["total"]
                    - sum(f["ops"] for f in fam.values())
                    + sum(f["launches"] for f in fam.values())
                )
        finally:
            if regions:
                trntensor.set_region_backend(prev_region)
    if args.shares and args.mode == "trnsci":
        phase("shares")
        rec = []
        with st.recording(rec):
            st.run()
        rows = replay_shares(rec, dev, args.warm, max(5, args.reps // 2))
        fam = {}
        for r in rows:
            fam[r["family"]] = fam.get(r["family"], 0.0) + r["fwd_bwd_ms"]
        res["calls"] = rows
        res["family_ms"] = fam
        res["family_share"] = {k: v / res["step_ms"] for k, v in fam.items()}
        res["rest_share"] = 1 - sum(res["family_share"].values())
    if guard is not None:
        res["guard"] = guard.summary()
    show = {k: v for k, v in res.items() if k not in ("calls", "per_structure")}
    print(json.dumps(show, indent=1))
    for r in per:
        print(
            f"  {r['structure']:12s} seed {r['seed']:3d}  dE {r['dE_per_atom_meV']:.4f}"
            f" meV/atom  forces rel {r['forces_rel']:.2e}  ref {r['cpu_ref_s']:.2f} s"
        )
    for r in res.get("calls", []):
        print(
            f"  {r['family']:3s} {r['name']:44s} fwd {r['fwd_ms']:8.3f} ms  "
            f"fwd+bwd {r['fwd_bwd_ms']:8.3f} ms  grads {r['grads']}"
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
