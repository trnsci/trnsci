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

    def sums(self, tp, x, y, w):
        """Receiver sums of this chunk's messages, ``[n1 - n0, F]``."""
        import trnsparse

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
    backward of ``h[sender]``)."""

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
        tpc = _tiles_per_chunk(tcount, edge_chunk)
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


def _sum_chunks(ch: EdgeChunks, tp, h, y, w, F, need, keep):
    outs, graphs = [], []
    for c in ch.chunks:
        if c.e_real == 0:
            outs.append(h.new_zeros(c.n1 - c.n0, F))
            graphs.append(None)
            continue
        if keep and any(need):
            with torch.enable_grad():
                leaves = c.inputs(h, y, w, need)
                s = c.sums(tp, *leaves)
            graphs.append((leaves, s))
            outs.append(s.detach())
        else:
            with torch.no_grad():
                outs.append(c.sums(tp, *c.inputs(h, y, w)))
            graphs.append(None)
    return torch.cat(outs, 0) if len(outs) > 1 else outs[0], graphs


class ChunkedConvSum(torch.autograd.Function):
    """``segment_sum(tp(h[sender], y, w), receiver, N)`` one chunk of edges at a time."""

    @staticmethod
    def forward(ctx, h, y, w, tp, chunks, F, keep):
        import trnsparse
        import trntensor

        need = tuple(bool(n) for n in ctx.needs_input_grad[:3])
        ctx.tp, ctx.chunks, ctx.keep, ctx.need = tp, chunks, keep, need
        ctx.backends = (trnsparse.get_backend(), trntensor.get_backend())
        ctx.dims = (h.shape[1], y.shape[1], w.shape[1])
        out, graphs = _sum_chunks(chunks, tp, h, y, w, F, need, keep)
        ctx.graphs = graphs if keep else None
        if not keep and any(need):
            ctx.save_for_backward(h, y, w)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, go):
        import trnsparse

        ch, need = ctx.chunks, ctx.need
        go = go.contiguous()
        with _backends(ctx.backends):
            if not ctx.keep:
                h, y, w = ctx.saved_tensors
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
                        s = c.sums(ctx.tp, *leaves)
                wrt = [t for t, n in zip(leaves, need, strict=True) if n]
                gs = iter(torch.autograd.grad(s, wrt, go[c.n0 : c.n1]))
                del s, leaves, wrt
                for b, n in zip(bufs, need, strict=True):
                    if n:
                        b.narrow(0, c.s0, c.e_real).copy_(next(gs)[: c.e_real])
                del gs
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
        return grads[0], grads[1], grads[2], None, None, None, None


def chunked_conv_sum(h, y, w, tp, chunks: EdgeChunks, F: int, mode: str = "recompute"):
    """``segment_sum(tp(h[sender], y, w), receiver, N)`` over ``chunks``: ``[N, F]``.

    ``tp(x, y, w) -> [E', F]`` is row-local (``trntensor.conv_tp``); ``mode``
    is ``"recompute"`` or ``"keep"`` (see the module docstring)."""
    if mode not in ("recompute", "keep"):
        raise ValueError(f"edge chunk mode must be 'recompute' or 'keep', got {mode!r}")
    return ChunkedConvSum.apply(h, y, w, tp, chunks, int(F), mode == "keep")


def min_edge_chunk(receiver: torch.Tensor, num_nodes: int, edge_padding=None) -> int:
    """The smallest valid ``edge_chunk``: the largest receiver tile's real edges."""
    recv = receiver.detach().to("cpu", torch.int64)
    if edge_padding is not None:
        recv = recv[~edge_padding.to("cpu", torch.bool)]
    T = max(1, math.ceil(int(num_nodes) / TILE))
    return int(torch.bincount(recv // TILE, minlength=T).max())
