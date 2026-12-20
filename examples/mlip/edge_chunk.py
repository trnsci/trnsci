"""Edge-chunked ``conv_tp`` + receiver segment sum: per-edge messages never whole.

Each MACE interaction computes per-edge messages ``m = conv_tp(h[sender], y, w)``
and sums them onto the receivers. Materialised, ``m`` is ``[E, 5120]`` fp32 at
interaction 1 of MACE-MP-0b2 medium (20,480 bytes per edge) and ``[E, 2048]`` at
interaction 0. On one Trn2 logical core that single tensor capped a step at
about 300k edges (trnsci/trnsci#178, #171 window 8). ``ChunkedConvSum``
computes the same node sums one block of edges at a time, so the largest
per-edge message tensor has ``edge_chunk`` rows whatever the total E.

**Why the chunks are receiver tiles (bitwise equality).** ``trnsparse``'s
segment sum is deterministic because its order is a function of the plan
(``segment_plan``): the plan cuts the receivers into 128-row output tiles,
lays each tile's edges out in their stable sorted order (ascending edge id
within a receiver) as slots of 128 edges, and reduces each tile on its own,
slot by slot, with one writer per tile. A chunk here is a run of whole
receiver tiles together with all of their (non-padding) edges, in that same
sorted order. The chunk's own plan then gives every one of its tiles exactly
the slots the global plan gives it, so each node's sum is computed entirely
inside one chunk, in the same order, by the same instructions. Nothing is
accumulated across chunks: the chunk results are just stacked. A chunk's
plan may have fewer slots per tile than the global plan (its largest tile
is smaller); the extra slots of the global plan are padding slots, which add
exactly 0. Chunking edge ranges instead (contiguous edge ids) would need a
cross-chunk accumulation per node, in a different order, and would not be
bitwise.

``conv_tp`` and its backward are row-local (edge ``e``'s output depends only
on row ``e`` of ``x``, ``y``, ``w`` and of the cotangent). The trntensor
kernel holds 128 edges on the partitions and runs the same instructions on
every partition, so a row's result does not depend on where it sits or on
how many rows there are. The row moves (``trnsparse.gather``) are exact
copies.

**Backward.** The force backward needs, per edge, ``∂x``, ``∂y`` and ``∂w``
of the message, for the cotangent ``g[e] = grad_out[receiver[e]]``. Per chunk
that is the gather of ``grad_out`` over the chunk's plan (the segment sum's
own backward) and the conv_tp backward on ``edge_chunk`` rows. The per-chunk
gradients are written, in chunk order, into one ``[E, ·]`` buffer and put
back into edge order with one gather over the inverse permutation (exact,
on every backend). ``∂h`` is then the sender segment sum of ``∂x`` over the
step's own sender plan, which is the backward the unchunked graph runs for
``h[sender]``. Padding edges get zero gradients: every sum over them is
masked, and their radial weights are exactly zero past the cutoff.

``mode="recompute"`` (the default) saves only ``h``, ``y`` and ``w`` and
recomputes each chunk's gathers and conv_tp forward in the backward (one
extra conv_tp forward per step). ``mode="keep"`` keeps each chunk's inputs
and autograd graph from the forward instead: no recompute, but chunk copies
of ``y`` and ``w`` live until the backward (``(16 + 1280) × 4`` bytes per edge
at interaction 1). Both give the same bits.

**The radial weights per chunk too (``radial=``).** With the messages
chunked, the next per-edge tensors are the radial weights ``w`` of both
interactions, ``[E, 512]`` and ``[E, 1280]`` fp32 (7,168 bytes per edge), which
live from the edge chain until the backward, and their gradient buffers. At
16,000 atoms on one Trn2 logical core the step ran out of memory on exactly
that ``[E, 1280]`` allocation (Trn2 window 9, #198). With ``radial``, the
op's third input is the radial MLP's *input* ``z`` (MACE's ``edge_feats``
``[E, 8]``, or the edge lengths ``[E, 1]`` for ``trntensor.edge_chain``) and
each chunk computes its own rows of the weights, ``w_c = radial(z_c, k_c)``
(``k``: an optional per-edge constant such as the Agnesi ``r0``, gathered
like ``z``), inside the same loop and the same recompute. The backward then
returns ``∂z`` (``[E, 8]`` or ``[E, 1]``) instead of ``∂w``, so no
``[E, 512 + 1280]`` tensor exists in either direction. The radial MLP is
row-local like conv_tp (each edge's weights are a function of its own row
of ``z``), so the chunked step stays bitwise equal to the unchunked one that
computes the same radial function on all E rows, provided that function's
per-row arithmetic does not depend on the row count (no SIMD tails: the
chunks have ``edge_chunk`` rows, a power of two).

**Static shapes.** Every chunk is padded to exactly ``edge_chunk`` edges
(masked in its plans) and has the same number of tiles, except possibly the
last, so the kernels compile for at most a few chunk shapes per bucket
(``EdgeChunks.describe()["shapes"]``). A power of two (or a multiple of 8192)
avoids conv_tp's own row padding.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

TILE = 128  # trnsparse segment-plan output tile (rows), _SEG_P


@dataclass
class Chunk:
    """One run of whole receiver tiles, with all of their real edges."""

    k0: int  # first receiver tile
    k1: int  # one past the last tile
    n0: int  # first node row
    n1: int  # one past the last node row
    s0: int  # offset of this chunk's edges in the sorted (chunk) order
    e_real: int  # real edges in the chunk
    eids: torch.Tensor | None = None  # [Ec] global edge ids (padded with 0), device
    ridx: torch.Tensor | None = None  # [Ec] receiver - n0 (padded with 0), device
    sidx: torch.Tensor | None = None  # [Ec] sender (padded with 0), device
    rplan: object = None  # segment_plan(ridx, n1 - n0, padding)
    splan: object = None  # segment_plan(sidx, N, padding): gathers h rows
    eplan: object = None  # segment_plan(eids, E, padding): gathers edge rows

    def inputs(self, h, y, w, need=(False, False, False)):
        """The chunk's ``x = h[sender]``, ``y`` and ``w`` rows (exact gathers);
        leaves that require grad where ``need`` says so."""
        import trnsparse

        x = trnsparse.gather(h, self.sidx, plan=self.splan)
        yc = trnsparse.gather(y, self.eids, plan=self.eplan)
        wc = trnsparse.gather(w, self.eids, plan=self.eplan)
        out = []
        for t, n in zip((x, yc, wc), need, strict=True):
            t = t.detach()
            out.append(t.requires_grad_(True) if n else t)
        return out

    def rows(self, t):
        """The chunk's rows of a per-edge tensor (exact gather; None stays None)."""
        import trnsparse

        if t is None:
            return None
        return trnsparse.gather(t, self.eids, plan=self.eplan)

    def sums(self, tp, x, y, w, radial=None, const=None):
        """Receiver sums of this chunk's messages, ``[n1 - n0, F]``. With
        ``radial``, ``w`` is the chunk's radial input and the weights are
        ``radial(w, const)``."""
        import trnsparse

        if radial is not None:
            w = radial(w, const)
        m = tp(x, y, w)
        return trnsparse.segment_sum(m, self.ridx, self.n1 - self.n0, plan=self.rplan)


def _tiles_per_chunk(tcount: torch.Tensor, edge_chunk: int) -> int:
    """Largest number of tiles per chunk whose aligned windows all fit."""
    T = int(tcount.numel())

    def fits(t):
        k = -(-T // t) * t
        c = torch.zeros(k, dtype=torch.int64)
        c[:T] = tcount
        return int(c.view(-1, t).sum(1).max()) <= edge_chunk

    best = 1
    for t in range(T, 0, -1):
        if fits(t):
            best = t
            break
    # the same number of chunks with the tiles spread evenly (a smaller last chunk)
    n = -(-T // best)
    even = -(-T // n)
    return even if fits(even) else best


class EdgeChunks:
    """Receiver-tile chunks of one neighbour list, built once with it.

    ``receiver`` / ``sender``: host int64 ``[E]``; ``num_nodes``: N;
    ``edge_padding``: the bucket padding mask (``[E]`` bool or None), whose
    edges belong to no chunk. ``splan`` is the step's own sender plan (the
    backward of ``h[sender]``). ``tiles_per_chunk`` fixes the layout (by
    default the most tiles whose edges fit ``edge_chunk``): a structure of a
    batch run alone (``mace_trnsci_step.Step.isolated``) keeps the batch's
    chunk boundaries this way."""

    def __init__(
        self,
        receiver: torch.Tensor,
        sender: torch.Tensor,
        num_nodes: int,
        edge_padding: torch.Tensor | None,
        edge_chunk: int,
        device,
        *,
        sender_dev: torch.Tensor,
        splan,
        tiles_per_chunk: int | None = None,
    ) -> None:
        import trnsparse

        recv = receiver.detach().to("cpu", torch.int64)
        snd = sender.detach().to("cpu", torch.int64)
        E, N = int(recv.numel()), int(num_nodes)
        pad = (
            torch.zeros(E, dtype=torch.bool)
            if edge_padding is None
            else edge_padding.detach().to("cpu", torch.bool)
        )
        real = torch.nonzero(~pad).flatten()
        # the global plan's order: real edges stably sorted by receiver
        order = real[torch.argsort(recv[real], stable=True)]
        T = max(1, -(-N // TILE))
        tile = torch.div(recv[order], TILE, rounding_mode="floor")
        tcount = torch.bincount(tile, minlength=T)
        tstart = torch.cumsum(tcount, 0) - tcount
        big = int(tcount.max()) if tcount.numel() else 0
        if big > edge_chunk:
            raise ValueError(
                f"edge_chunk {edge_chunk} is below the {big} edges of the largest "
                f"{TILE}-node receiver tile; a chunk holds whole tiles (use at least {big})"
            )
        if tiles_per_chunk is None:
            tpc = _tiles_per_chunk(tcount, edge_chunk)
        else:
            tpc = max(1, min(T, int(tiles_per_chunk)))
            k = -(-T // tpc) * tpc
            c = torch.zeros(k, dtype=torch.int64)
            c[:T] = tcount
            most = int(c.view(-1, tpc).sum(1).max())
            if most > edge_chunk:
                raise ValueError(
                    f"tiles_per_chunk {tpc}: a chunk has {most} edges, above "
                    f"edge_chunk {edge_chunk}"
                )
        self.E, self.N, self.edge_chunk, self.tiles_per_chunk = E, N, edge_chunk, tpc
        self.device = torch.device(device)
        self.sender = sender_dev
        self.splan = splan
        self.chunks: list[Chunk] = []
        dev = self.device
        for k0 in range(0, T, tpc):
            k1 = min(T, k0 + tpc)
            s0 = int(tstart[k0])
            s1 = int(tstart[k1]) if k1 < T else int(order.numel())
            n0, n1 = k0 * TILE, min(N, k1 * TILE)
            ec = s1 - s0
            c = Chunk(k0=k0, k1=k1, n0=n0, n1=n1, s0=s0, e_real=ec)
            if ec:
                eids = order[s0:s1]
                fill = edge_chunk - ec
                z = torch.zeros(fill, dtype=torch.int64)
                mask = None
                if fill:
                    mask = torch.zeros(edge_chunk, dtype=torch.bool)
                    mask[ec:] = True
                ep = torch.cat([eids, z])
                rl = torch.cat([recv[eids] - n0, z])
                sl = torch.cat([snd[eids], z])
                c.rplan = trnsparse.segment_plan(rl, n1 - n0, padding=mask).to(dev)
                c.splan = trnsparse.segment_plan(sl, N, padding=mask).to(dev)
                c.eplan = trnsparse.segment_plan(ep, E, padding=mask).to(dev)
                c.eids, c.ridx, c.sidx = ep.to(dev), rl.to(dev), sl.to(dev)
            self.chunks.append(c)
        # chunk order -> edge order: real edges from their chunk rows, padding
        # edges from the zero rows after them (one segment per edge)
        inv = torch.empty(E, dtype=torch.int64)
        inv[order] = torch.arange(order.numel(), dtype=torch.int64)
        pids = torch.nonzero(pad).flatten()
        inv[pids] = order.numel() + torch.arange(pids.numel(), dtype=torch.int64)
        self.e_real = int(order.numel())
        self.inv_plan = trnsparse.segment_plan(inv, E).to(dev)
        self.inv = inv.to(dev)

    def describe(self) -> dict:
        """Layout and the distinct kernel shapes (edges, tiles, slots) per chunk."""
        rows = []
        for c in self.chunks:
            p = c.rplan
            rows.append(
                {
                    "nodes": [c.n0, c.n1],
                    "tiles": c.k1 - c.k0,
                    "edges_real": c.e_real,
                    "slots": None if p is None else p.slots,
                    "compact": None if p is None else p.compact,
                }
            )
        shapes = sorted(
            {(self.edge_chunk, r["tiles"], r["slots"], r["compact"]) for r in rows},
            key=str,
        )
        return {
            "edge_chunk": self.edge_chunk,
            "chunks": len(self.chunks),
            "tiles_per_chunk": self.tiles_per_chunk,
            "edges_real": self.e_real,
            "fill": self.e_real / float(self.edge_chunk * len(self.chunks)),
            "shapes": [list(s) for s in shapes],
            "rows": rows,
        }


@contextlib.contextmanager
def _backends(names):
    """The trnsparse / trntensor backends the forward ran with (the backward
    must take the same kernels as the unchunked graph would have)."""
    import trnsparse
    import trntensor

    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend(names[0])
    trntensor.set_backend(names[1])
    try:
        yield
    finally:
        trnsparse.set_backend(old[0])
        trntensor.set_backend(old[1])


def _sum_chunks(ch: EdgeChunks, tp, h, y, w, k, F, need, keep, radial):
    outs, graphs = [], []
    for c in ch.chunks:
        if c.e_real == 0:
            outs.append(h.new_zeros(c.n1 - c.n0, F))
            graphs.append(None)
            continue
        if keep and any(need):
            with torch.enable_grad():
                leaves = c.inputs(h, y, w, need)
                s = c.sums(tp, *leaves, radial, c.rows(k))
            graphs.append((leaves, s))
            outs.append(s.detach())
        else:
            with torch.no_grad():
                outs.append(c.sums(tp, *c.inputs(h, y, w), radial, c.rows(k)))
            graphs.append(None)
        _progress()
    return torch.cat(outs, 0) if len(outs) > 1 else outs[0], graphs


# Called after every chunk, forward and backward: a liveness signal for a
# device-run watchdog (run_guard.py). None: off.
PROGRESS = None


def _progress() -> None:
    if PROGRESS is not None:
        PROGRESS()


class ChunkedConvSum(torch.autograd.Function):
    """``segment_sum(tp(h[sender], y, w), receiver, N)`` one chunk of edges at a
    time; with ``radial``, ``w`` is the radial input ``z`` and each chunk's
    weights are ``radial(z_c, k_c)``."""

    @staticmethod
    def forward(ctx, h, y, w, k, tp, chunks, F, keep, radial):
        import trnsparse
        import trntensor

        need = tuple(bool(n) for n in ctx.needs_input_grad[:3])
        ctx.tp, ctx.chunks, ctx.keep, ctx.need = tp, chunks, keep, need
        ctx.radial = radial
        ctx.backends = (trnsparse.get_backend(), trntensor.get_backend())
        ctx.dims = (h.shape[1], y.shape[1], w.shape[1])
        out, graphs = _sum_chunks(chunks, tp, h, y, w, k, F, need, keep, radial)
        ctx.graphs = graphs if keep else None
        if not keep and any(need):
            if k is None:
                ctx.save_for_backward(h, y, w)
            else:
                ctx.save_for_backward(h, y, w, k)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, go):
        import trnsparse

        ch, need = ctx.chunks, ctx.need
        go = go.contiguous()
        with _backends(ctx.backends):
            if not ctx.keep:
                h, y, w, *k = ctx.saved_tensors
                k = k[0] if k else None
            bufs = [
                go.new_zeros(ch.E, d) if n else None
                for d, n in zip(ctx.dims, need, strict=True)
            ]
            for i, c in enumerate(ch.chunks):
                if c.e_real == 0:
                    continue
                if ctx.keep:
                    leaves, s = ctx.graphs[i]
                    ctx.graphs[i] = None  # free the chunk's graph as soon as it is used
                else:
                    with torch.enable_grad():
                        leaves = c.inputs(h, y, w, need)
                        s = c.sums(ctx.tp, *leaves, ctx.radial, c.rows(k))
                wrt = [t for t, n in zip(leaves, need, strict=True) if n]
                gs = iter(torch.autograd.grad(s, wrt, go[c.n0 : c.n1]))
                del s, leaves, wrt
                for b, n in zip(bufs, need, strict=True):
                    if n:
                        b.narrow(0, c.s0, c.e_real).copy_(next(gs)[: c.e_real])
                del gs
                _progress()
            # back to edge order one gradient at a time, each buffer freed
            # as soon as it is read (at most one [E, .] buffer and its result)
            grads = [None, None, None]
            for j in range(3):
                b, bufs[j] = bufs[j], None
                if b is None:
                    continue
                g = trnsparse.gather(b, ch.inv, plan=ch.inv_plan)
                del b
                if j == 0:  # d h = the sender sum of d x (the backward of h[sender])
                    g = trnsparse.segment_sum(g, ch.sender, ch.N, plan=ch.splan)
                grads[j] = g
        return grads[0], grads[1], grads[2], None, None, None, None, None, None


def chunked_conv_sum(
    h,
    y,
    w,
    tp,
    chunks: EdgeChunks,
    F: int,
    mode: str = "recompute",
    *,
    radial=None,
    const=None,
):
    """``segment_sum(tp(h[sender], y, w), receiver, N)`` over ``chunks``: ``[N, F]``.

    ``tp(x, y, w) -> [E', F]`` is row-local (``trntensor.conv_tp``); ``mode``
    is ``"recompute"`` or ``"keep"`` (see the module docstring). With
    ``radial(z, k) -> [E', W]`` (row-local too), ``w`` is the radial input
    ``z [E, dz]``, ``const`` an optional per-edge constant ``k [E, dk]`` that
    needs no gradient, and the weights are formed per chunk:
    ``segment_sum(tp(h[sender], y, radial(z, k)), receiver, N)``."""
    if mode not in ("recompute", "keep"):
        raise ValueError(f"edge chunk mode must be 'recompute' or 'keep', got {mode!r}")
    if const is not None and radial is None:
        raise ValueError(
            "const is the radial function's per-edge constant: pass radial"
        )
    if const is not None:
        const = const.detach()
    return ChunkedConvSum.apply(
        h, y, w, const, tp, chunks, int(F), mode == "keep", radial
    )


def min_edge_chunk(receiver: torch.Tensor, num_nodes: int, edge_padding=None) -> int:
    """The smallest valid ``edge_chunk``: the largest receiver tile's real edges."""
    recv = receiver.detach().to("cpu", torch.int64)
    if edge_padding is not None:
        recv = recv[~edge_padding.to("cpu", torch.bool)]
    T = max(1, math.ceil(int(num_nodes) / TILE))
    return int(torch.bincount(recv // TILE, minlength=T).max())


# ── device memory model (per logical core) ─────────────────────────────────
#
# peak ≈ a · E + c · edge_chunk + b, fp32, one step (forward + backward), for
# E padded edges. ``a`` is the per-edge state that lives through the backward
# (with its gradient buffers), ``c`` one chunk's transients, ``b`` the rest.
#
# Chain chunks off (the window-9 code), F (``--fuse all``): a = 28.0 KB,
# c = 78.6 KB, b = 0.15 GB, fitted to the Trn2 window-9 peaks (#197) at 216
# (1.10 GB), 4096 (11.72) and 8000 atoms (18.14). It is within 5% of 1728
# (5.72) and 216 x 32 (15.79), consistent with the 16,000-atom OOM (at least
# 28.4 GB needed, 31.0 modelled) and 23% above 1728 x 8 (22.26 GB, after 16
# allocation retries). K (kernels only): a = 41.9 KB, b = 0.38 GB from the
# window-9 216 and 1728 K peaks.
#
# Chain chunks on: on the CPU (``--backend pytorch``, two threads, one step
# traced by live storage, ``edge_chunk`` 32768) the F per-edge slope falls
# from 15.4 KB (1728, 4096 and 8000 atoms: 5.07, 7.10, 10.60 GB) to 3.07 KB
# (1728 to 16,000 atoms: 3.87, 4.28, 4.97, 6.38 GB), and the per-chunk part
# does not change. The device's per-edge slope was 1.82x the CPU's with the
# chain off. If that extra scales with what the CPU keeps, chain-on ``a`` is
# 1.82 x 3.07 = 5.6 KB (low); if it is a fixed 12.6 KB the chain does not
# touch, 28.0 - 12.3 = 15.7 KB (high). ``c`` gains at most one chunk's
# radial weights, their gradient and the MLP activations (17 KB per chunk
# edge, high). K: the CPU slope with chain on is 7.3 KB, and the chain
# removes 13.4 KB per edge at 1728 atoms, the same scaling gives 14.8 / 28.5.
#
# The CPU per-chunk transients (about 110 KB per chunk edge, PyTorch-path
# conv_tp intermediates) are not the device's (the kernel keeps them in
# SBUF), so ``c`` comes from the device fit only.

POOL_GB = 25.77  # one Trn2 logical core at LNC=2 (24 GiB): the runtime's pool total

KB = 1e3
MEMORY_MODEL = {
    # (config, chain): a (low, high) per padded edge, c (low, high) per chunk edge, b
    ("F", False): {
        "a": (28.0 * KB, 28.0 * KB),
        "c": (78.6 * KB, 78.6 * KB),
        "b": 0.15e9,
    },
    ("F", True): {"a": (5.6 * KB, 15.7 * KB), "c": (78.6 * KB, 95.6 * KB), "b": 0.15e9},
    ("K", False): {
        "a": (41.9 * KB, 41.9 * KB),
        "c": (78.6 * KB, 78.6 * KB),
        "b": 0.38e9,
    },
    ("K", True): {
        "a": (14.8 * KB, 28.5 * KB),
        "c": (78.6 * KB, 95.6 * KB),
        "b": 0.38e9,
    },
}


def memory_estimate(
    E: int,
    N: int,
    edge_chunk: int,
    *,
    chain: bool = True,
    mode: str = "recompute",
    fused: bool = True,
) -> dict:
    """Estimated peak device memory of one step on one Trn2 logical core
    (``MEMORY_MODEL``): a low and a high figure in GB and a verdict against
    ``POOL_GB``, ``fits`` (high below 90% of the pool), ``no`` (low above
    it) or ``marginal``. ``edge_chunk`` 0: unchunked, modelled as one chunk
    of E edges (the chain-off coefficients). ``mode="keep"`` adds the
    chunk copies of ``y`` and the radial input (or the weights) per edge."""
    chunked = bool(edge_chunk)
    key = ("F" if fused else "K", bool(chain and chunked))
    m = MEMORY_MODEL[key]
    chunk = int(edge_chunk) if chunked else int(E)
    extra = 0.0
    if mode == "keep" and chunked:  # the chunk graphs and their inputs live on
        extra = (16 + (8 if chain else 1280)) * 4 + (6 * 64 * 4 if chain else 0)
    lo = (m["a"][0] + extra) * E + m["c"][0] * chunk + m["b"]
    hi = (m["a"][1] + extra) * E + m["c"][1] * chunk + m["b"]
    pool = POOL_GB * 1e9
    verdict = "fits" if hi <= 0.9 * pool else ("no" if lo > pool else "marginal")
    return {
        "E": int(E),
        "N": int(N),
        "edge_chunk": int(edge_chunk or 0),
        "config": key[0],
        "chain": key[1],
        "mode": mode,
        "low_GB": round(lo / 1e9, 2),
        "high_GB": round(hi / 1e9, 2),
        "pool_GB": POOL_GB,
        "verdict": verdict,
    }
