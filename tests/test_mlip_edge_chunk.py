"""CPU (and NKI simulator) tests for the edge-chunked conv_tp + segment sum.

``examples/mlip/edge_chunk.py`` computes each interaction's receiver sums of
``conv_tp(h[sender], y, w)`` one block of whole receiver tiles at a time, so
the ``[E, F]`` messages never exist (trnsci/trnsci#178). The contract is
bitwise equality with the unchunked composition, forward and backward:

- the synthetic tests use the committed fixture's conv_tp specs (both MACE
  layers at 8 channels) on a random sender-sorted graph with bucket padding,
  and need only torch, trntensor and trnsparse;
- the live tests run MACE-MP-0b2 with and without chunks and need mace-torch;
- with ``TRNSPARSE_USE_SIMULATOR=1 TRNTENSOR_USE_SIMULATOR=1`` on a host with
  ``nki`` the synthetic equality test also runs on the NKI kernels
  (simulated; the CI ``nki-simulator`` job, at LNC=1 and LNC=2), otherwise it
  is skipped.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
trnsparse = pytest.importorskip("trnsparse")
trntensor = pytest.importorskip("trntensor")

MLIP_DIR = Path(__file__).resolve().parent.parent / "examples" / "mlip"
FIXTURE = MLIP_DIR / "fixtures" / "mace_mp0b2_tiny.pt"
sys.path.insert(0, str(MLIP_DIR))

ec = importlib.import_module("edge_chunk")


def _sim() -> bool:
    on = ("1", "true", "yes")
    return (
        os.environ.get("TRNSPARSE_USE_SIMULATOR", "").lower() in on
        and os.environ.get("TRNTENSOR_USE_SIMULATOR", "").lower() in on
    )


@pytest.fixture(params=["pytorch", "nki-simulator"])
def backend(request):
    if request.param == "nki-simulator":
        # the CI simulator job sets MLIP_REQUIRE_SIMULATOR=1: no silent skip
        stop = (
            pytest.fail
            if os.environ.get("MLIP_REQUIRE_SIMULATOR") == "1"
            else pytest.skip
        )
        if not _sim():
            stop("TRNSPARSE_USE_SIMULATOR=1 TRNTENSOR_USE_SIMULATOR=1 required")
        from trnsparse.nki.dispatch import HAS_NKI

        if not HAS_NKI:
            stop("nki not importable on this host")
        name = "nki"
    else:
        name = "pytorch"
    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend(name)
    trntensor.set_backend(name)
    yield name
    trnsparse.set_backend(old[0])
    trntensor.set_backend(old[1])


def _specs():
    fx = torch.load(FIXTURE, map_location="cpu", weights_only=False)
    return [
        trntensor.equivariant._as_spec(a["spec"], trntensor.ConvTPSpec)
        for a in fx["A1"]
    ]


def _graph(n_real=600, n_pad_nodes=40, deg=12, pad_edges=500, seed=0):
    """A sender-sorted random graph (receivers unsorted), N not a multiple of
    128, plus bucket padding: self-edges on the padding nodes, masked."""
    g = torch.Generator().manual_seed(seed)
    snd = torch.arange(n_real).repeat_interleave(deg)
    rcv = (snd + torch.randint(1, 200, (snd.numel(),), generator=g)) % n_real
    N = n_real + n_pad_nodes
    pn = n_real + torch.arange(pad_edges) % n_pad_nodes
    snd = torch.cat([snd, pn])
    rcv = torch.cat([rcv, pn])
    pad = torch.zeros(snd.numel(), dtype=torch.bool)
    pad[-pad_edges:] = True
    return snd, rcv, N, pad


def _unchunked(h, y, w, spec, snd, rcv, N, splan, rplan):
    x = trnsparse.gather(h, snd, plan=splan)
    m = trntensor.conv_tp(x, y, w, spec)
    return trnsparse.segment_sum(m, rcv, N, plan=rplan)


def _inputs(spec, E, N, seed, need_h):
    g = torch.Generator().manual_seed(100 + seed)
    h = torch.randn(N, spec.dim_in1, generator=g).requires_grad_(need_h)
    y = torch.randn(E, spec.dim_in2, generator=g).requires_grad_(True)
    w = torch.randn(E, spec.weight_numel, generator=g).requires_grad_(True)
    return h, y, w


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("mode", ["recompute", "keep"])
def test_chunked_is_bitwise_unchunked(backend, layer, mode):
    """Node sums and every input gradient equal the unchunked composition
    bitwise (padding edges: zero gradients, the unchunked ones are unused)."""
    spec = _specs()[layer]
    if backend == "nki":  # the simulator is slow: three tiles
        snd, rcv, N, pad = _graph(
            n_real=300, n_pad_nodes=40, deg=6, pad_edges=200, seed=layer
        )
    else:
        snd, rcv, N, pad = _graph(seed=layer)
    E = snd.numel()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    rplan = trnsparse.segment_plan(rcv, N, padding=pad)
    big = ec.min_edge_chunk(rcv, N, pad)
    chunks = ec.EdgeChunks(
        rcv, snd, N, pad, big + 64, "cpu", sender_dev=snd, splan=splan
    )
    assert len(chunks.chunks) >= 3

    need_h = layer == 1  # MACE: layer 0's h comes from the species embedding
    a = _inputs(spec, E, N, layer, need_h)
    b = [t.detach().clone().requires_grad_(t.requires_grad) for t in a]
    out_a = _unchunked(*a, spec, snd, rcv, N, splan, rplan)
    out_b = ec.chunked_conv_sum(
        *b, lambda x, y, w: trntensor.conv_tp(x, y, w, spec), chunks, spec.dim_out, mode
    )
    assert torch.equal(out_a, out_b)

    go = torch.randn(out_a.shape, generator=torch.Generator().manual_seed(7))
    wrt_a = [t for t in a if t.requires_grad]
    wrt_b = [t for t in b if t.requires_grad]
    ga = torch.autograd.grad(out_a, wrt_a, go)
    gb = torch.autograd.grad(out_b, wrt_b, go)
    # the unchunked composition is itself reproducible (else the test means nothing)
    out_r = _unchunked(*a, spec, snd, rcv, N, splan, rplan)
    assert torch.equal(out_a, out_r)
    gr = torch.autograd.grad(out_r, wrt_a, go)
    real = ~pad
    names = [n for n, t in zip("hyw", a, strict=True) if t.requires_grad]
    # On the simulator, both sides must also match the pytorch gradients: a
    # mismatch of the unchunked kernel itself is a simulator / kernel finding,
    # not a chunking one, and is reported as such (xfail) instead of hidden.
    ref = (
        _torch_grads(a, spec, snd, rcv, N, splan, rplan, go)
        if backend == "nki"
        else None
    )
    upstream = []
    for name, t, u, v, r in zip(names, wrt_a, ga, gb, gr, strict=True):
        assert torch.equal(u, r), f"d{name}: the unchunked backward is not reproducible"
        rows = real if t.shape[0] == E else slice(None)
        if ref is not None:
            tol = 1e-4 * float(ref[name][rows].abs().max()) + 1e-5
            err_b = float((v[rows] - ref[name][rows]).abs().max())
            assert err_b <= tol, (
                f"d{name}: chunked kernels vs pytorch {err_b:.2e} > {tol:.2e}"
            )
            err_a = float((u[rows] - ref[name][rows]).abs().max())
            if err_a > tol:
                upstream.append(
                    f"d{name}: unchunked kernels vs pytorch {err_a:.2e} > {tol:.2e}"
                )
                continue
        if ref is not None and name == "y" and not torch.equal(u[real], v[real]):
            # The simulator's dy is the one free-axis reduction here (reduce_res,
            # summed by numpy): on AVX2 hosts its rounding is not a function of
            # the data alone (bitwise on AVX-512 hosts; the hardware runs a fixed
            # instruction order, checked on the device in Trn2 window 9, #197). Both sides
            # are within fp32 tolerance of pytorch (above).
            continue
        if t.shape[0] == E:  # per-edge gradient: real edges bitwise, padding zero
            assert torch.equal(u[real], v[real]), _diff(name, u, v, real, chunks)
            assert not v[pad].any()
        else:
            assert torch.equal(u, v), _diff(name, u, v, None, chunks)
    if upstream:
        pytest.xfail(
            "; ".join(upstream) + " (simulated trntensor kernel, not the chunking)"
        )


def _torch_grads(a, spec, snd, rcv, N, splan, rplan, go) -> dict:
    """The input gradients of the unchunked composition on the pytorch backends."""
    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend("pytorch")
    trntensor.set_backend("pytorch")
    try:
        c = [t.detach().clone().requires_grad_(t.requires_grad) for t in a]
        out = _unchunked(*c, spec, snd, rcv, N, splan, rplan)
        wrt = [t for t in c if t.requires_grad]
        gs = torch.autograd.grad(out, wrt, go)
    finally:
        trnsparse.set_backend(old[0])
        trntensor.set_backend(old[1])
    names = [n for n, t in zip("hyw", c, strict=True) if t.requires_grad]
    return dict(zip(names, gs, strict=True))


def _diff(name, u, v, real, chunks) -> str:
    """Where two gradients differ: rows, size, and each row's chunk position."""
    bad = (u != v).any(1)
    if real is not None:
        bad &= real
    rows = torch.nonzero(bad).flatten()
    where = []
    pos = torch.full((u.shape[0],), -1, dtype=torch.int64)
    for i, c in enumerate(chunks.chunks):
        if c.e_real:
            pos[c.eids[: c.e_real]] = i * 10**6 + torch.arange(c.e_real)
    for e in rows[:8].tolist():
        p = int(pos[e])
        where.append((e, p // 10**6, p % 10**6, (p % 10**6) % 128))
    d = float((u - v).abs().max())
    return f"d{name}: {rows.numel()} of {u.shape[0]} rows differ, max {d:.3e}; (edge, chunk, row, row%128): {where}"


# ── chain chunks: the radial weights formed per chunk too ─────────────────


@pytest.fixture
def two_threads():
    """The box's host setting. Apple Accelerate's many-thread GEMM is not
    row-local (a row's result depends on the row count), at 1 or 2 threads
    it is; the device kernels hold rows on partitions."""
    old = torch.get_num_threads()
    torch.set_num_threads(min(2, old))
    yield
    torch.set_num_threads(old)


def _radial(kind: str, spec, seed: int = 3):
    """``(radial(z, k), z, k)``: MACE's radial MLP shape (silu hidden layers,
    no bias) on an ``[E, 8]`` basis (``mlp``), or a one-head
    ``trntensor.edge_chain`` on the lengths with an Agnesi ``r0`` constant
    (``edge_chain``, the split chain of ``--fuse edge``; always its PyTorch
    body, as the device runs it as a compiled region)."""
    g = torch.Generator().manual_seed(seed)
    Wn = spec.weight_numel
    Ws = [
        torch.randn(8, 16, generator=g) / 8**0.5,
        torch.randn(16, 16, generator=g) / 4,
        torch.randn(16, Wn, generator=g) / 4,
    ]
    if kind == "mlp":

        def radial(z, _k):
            h = z
            for W in Ws[:-1]:
                h = torch.nn.functional.silu(h @ W)
            return h @ Ws[-1]

        return radial, (lambda E: torch.randn(E, 8, generator=g)), None
    cs = trntensor.edge_chain_spec(
        r_max=5.0,
        mlps=[[W.double() for W in Ws]],
        cutoff_p=5,
        agnesi=(1.0805, 0.9183, 4.5791),
    )

    def radial(z, k):
        old = trntensor.get_backend()
        trntensor.set_backend("pytorch")
        try:
            return trntensor.edge_chain(z, cs, k)[0]
        finally:
            trntensor.set_backend(old)

    def lengths(E):
        return 0.8 + 4.6 * torch.rand(E, 1, generator=g)

    return radial, lengths, (lambda E: 0.8 + 0.8 * torch.rand(E, 1, generator=g))


@pytest.mark.parametrize("kind", ["mlp", "edge_chain"])
@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("mode", ["recompute", "keep"])
def test_chunked_chain_is_bitwise_unchunked(backend, two_threads, kind, layer, mode):
    """With ``radial``, the chunked op forms each chunk's weights from its rows
    of ``z``: the node sums and the gradients (``∂h``, ``∂y`` and ``∂z``)
    equal the unchunked composition with ``w = radial(z, k)`` on all rows."""
    spec = _specs()[layer]
    if backend == "nki":
        snd, rcv, N, pad = _graph(
            n_real=300, n_pad_nodes=40, deg=6, pad_edges=200, seed=layer
        )
    else:
        snd, rcv, N, pad = _graph(seed=layer)
    E = snd.numel()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    rplan = trnsparse.segment_plan(rcv, N, padding=pad)
    big = ec.min_edge_chunk(rcv, N, pad)
    chunks = ec.EdgeChunks(
        rcv, snd, N, pad, big + 64, "cpu", sender_dev=snd, splan=splan
    )
    assert len(chunks.chunks) >= 3
    radial, make_z, make_k = _radial(kind, spec)
    need_h = layer == 1
    h, y, _ = _inputs(spec, E, N, layer, need_h)
    z = make_z(E).requires_grad_(True)
    k = make_k(E) if make_k else None
    a = [h, y, z]
    b = [t.detach().clone().requires_grad_(t.requires_grad) for t in a]
    out_a = _unchunked(a[0], a[1], radial(a[2], k), spec, snd, rcv, N, splan, rplan)
    tp = lambda x, y, w: trntensor.conv_tp(x, y, w, spec)  # noqa: E731
    out_b = ec.chunked_conv_sum(
        *b, tp, chunks, spec.dim_out, mode, radial=radial, const=k
    )
    assert torch.equal(out_a, out_b)
    go = torch.randn(out_a.shape, generator=torch.Generator().manual_seed(7))
    wrt_a = [t for t in a if t.requires_grad]
    wrt_b = [t for t in b if t.requires_grad]
    ga = torch.autograd.grad(out_a, wrt_a, go)
    gb = torch.autograd.grad(out_b, wrt_b, go)
    real = ~pad
    names = [n for n, t in zip("hyz", a, strict=True) if t.requires_grad]
    for name, t, u, v in zip(names, wrt_a, ga, gb, strict=True):
        if backend == "nki" and name == "y":
            # the simulator's free-axis dy reduction (test above): fp32 tolerance
            tol = 1e-4 * float(u[real].abs().max()) + 1e-5
            assert float((u[real] - v[real]).abs().max()) <= tol
            continue
        if t.shape[0] == E:
            assert torch.equal(u[real], v[real]), _diff(name, u, v, real, chunks)
            assert not v[pad].any()  # padding edges belong to no chunk
        else:
            assert torch.equal(u, v), _diff(name, u, v, None, chunks)


def test_chain_never_materialises_the_weights(two_threads):
    """With ``radial`` no tensor reaches ``E × W`` (the radial weights) or
    ``E × F`` (the messages) in the forward or the backward; without it the
    weights' gradient buffer is ``E × W``."""
    spec = _specs()[1]
    snd, rcv, N, pad = _graph(n_real=1200, deg=16)
    E = snd.numel()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    chunk = ec.min_edge_chunk(rcv, N, pad) + 16
    chunks = ec.EdgeChunks(rcv, snd, N, pad, chunk, "cpu", sender_dev=snd, splan=splan)
    assert len(chunks.chunks) >= 4
    radial, make_z, _ = _radial("mlp", spec)
    W = spec.weight_numel
    tp = lambda x, y, w: trntensor.conv_tp(x, y, w, spec)  # noqa: E731
    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend("pytorch")
    trntensor.set_backend("pytorch")
    try:
        for chain in (False, True):
            h, y, _ = _inputs(spec, E, N, 0, True)
            z = make_z(E).requires_grad_(True)
            m = _Largest()
            with m:
                if chain:
                    out = ec.chunked_conv_sum(
                        h, y, z, tp, chunks, spec.dim_out, radial=radial
                    )
                else:
                    out = ec.chunked_conv_sum(
                        h, y, radial(z, None), tp, chunks, spec.dim_out
                    )
                out.sum().backward()
            if chain:  # per edge, at most d x (the node width); else one chunk
                widest = E * 4 * max(spec.dim_in1, spec.dim_in2, 8)
                assert m.big <= max(widest, chunk * 4 * spec.dim_out * 8)
                assert m.big < E * W * 4
            else:
                assert m.big >= E * W * 4
    finally:
        trnsparse.set_backend(old[0])
        trntensor.set_backend(old[1])


def test_isolated_layout_and_progress():
    """``tiles_per_chunk`` fixes the layout (a batch structure run alone keeps
    the batch's chunk boundaries), and too many tiles per chunk raise.
    ``edge_chunk.PROGRESS`` is called once per chunk and direction."""
    snd, rcv, N, pad = _graph()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    big = ec.min_edge_chunk(rcv, N, pad)
    ch = ec.EdgeChunks(rcv, snd, N, pad, 2 * big, "cpu", sender_dev=snd, splan=splan)
    # the same graph with half the real edges turned into padding
    pad2 = pad.clone()
    pad2[: int((~pad).sum()) // 2] = True
    ch2 = ec.EdgeChunks(
        rcv,
        snd,
        N,
        pad2,
        2 * big,
        "cpu",
        sender_dev=snd,
        splan=splan,
        tiles_per_chunk=ch.tiles_per_chunk,
    )
    assert [(c.n0, c.n1) for c in ch2.chunks] == [(c.n0, c.n1) for c in ch.chunks]
    with pytest.raises(ValueError, match="tiles_per_chunk"):
        ec.EdgeChunks(
            rcv,
            snd,
            N,
            pad,
            big,
            "cpu",
            sender_dev=snd,
            splan=splan,
            tiles_per_chunk=10**6,
        )
    spec = _specs()[0]
    h, y, w = _inputs(spec, snd.numel(), N, 0, False)
    calls = []
    old = ec.PROGRESS
    ec.PROGRESS = lambda: calls.append(1)
    try:
        tp = lambda x, y, w: trntensor.conv_tp(x, y, w, spec)  # noqa: E731
        ec.chunked_conv_sum(h, y, w, tp, ch, spec.dim_out).sum().backward()
    finally:
        ec.PROGRESS = old
    busy = sum(1 for c in ch.chunks if c.e_real)
    assert len(calls) == 2 * busy


def test_chunk_layout():
    snd, rcv, N, pad = _graph()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    big = ec.min_edge_chunk(rcv, N, pad)
    with pytest.raises(ValueError, match="largest"):
        ec.EdgeChunks(rcv, snd, N, pad, big - 1, "cpu", sender_dev=snd, splan=splan)
    ch = ec.EdgeChunks(rcv, snd, N, pad, 2 * big, "cpu", sender_dev=snd, splan=splan)
    seen = torch.cat([c.eids[: c.e_real] for c in ch.chunks])
    assert torch.equal(seen.sort().values, torch.nonzero(~pad).flatten())
    assert ch.chunks[0].n0 == 0 and ch.chunks[-1].n1 == N
    for c, d in zip(ch.chunks, ch.chunks[1:]):
        assert c.n1 == d.n0 and c.n0 % ec.TILE == 0 and d.s0 == c.s0 + c.e_real
    tiles = {c.k1 - c.k0 for c in ch.chunks[:-1]}
    assert len(tiles) == 1  # equal chunks but the last
    for c in ch.chunks:
        r = rcv[c.eids[: c.e_real]]
        assert bool(((r >= c.n0) & (r < c.n1)).all()) and c.e_real <= ch.edge_chunk
        assert c.eids.numel() == ch.edge_chunk  # static shape, masked tail
    d = ch.describe()
    assert d["chunks"] == len(ch.chunks) and d["edges_real"] == int((~pad).sum())


class _Largest(torch.utils._python_dispatch.TorchDispatchMode):
    """The largest storage any op creates."""

    def __init__(self):
        super().__init__()
        self.big = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in torch.utils._pytree.tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                self.big = max(self.big, t.untyped_storage().nbytes())
        return out


def test_messages_never_materialise():
    """With chunks no tensor reaches E x F; the unchunked composition has one.
    The [E, F] buffers the backward writes are the input-gradient widths."""
    spec = _specs()[1]
    snd, rcv, N, pad = _graph(n_real=1200, deg=16)
    E = snd.numel()
    splan = trnsparse.segment_plan(snd, N, padding=pad)
    rplan = trnsparse.segment_plan(rcv, N, padding=pad)
    chunk = ec.min_edge_chunk(rcv, N, pad) + 16
    chunks = ec.EdgeChunks(rcv, snd, N, pad, chunk, "cpu", sender_dev=snd, splan=splan)
    msg = E * spec.dim_out * 4
    widest_in = E * max(spec.dim_in1, spec.dim_in2, spec.weight_numel) * 4
    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend("pytorch")
    trntensor.set_backend("pytorch")
    try:
        for chunked in (False, True):
            h, y, w = _inputs(spec, E, N, 0, True)
            m = _Largest()
            with m:
                if chunked:
                    tp = lambda x, y, w: trntensor.conv_tp(x, y, w, spec)  # noqa: E731
                    out = ec.chunked_conv_sum(h, y, w, tp, chunks, spec.dim_out)
                else:
                    out = _unchunked(h, y, w, spec, snd, rcv, N, splan, rplan)
                out.sum().backward()
            if chunked:
                assert m.big <= max(widest_in, chunk * spec.dim_out * 4 * 8)
                assert m.big < msg
            else:
                assert m.big >= msg
    finally:
        trnsparse.set_backend(old[0])
        trntensor.set_backend(old[1])


# ── live: MACE-MP-0b2 with and without chunks (mace-torch) ──────────────────


@pytest.fixture(scope="module")
def live():
    pytest.importorskip("mace")
    pytest.importorskip("ase")
    import mace_setup as ms

    old = (trnsparse.get_backend(), trntensor.get_backend())
    trnsparse.set_backend("pytorch")
    trntensor.set_backend("pytorch")
    yield ms.load_model()
    trnsparse.set_backend(old[0])
    trntensor.set_backend(old[1])


@pytest.mark.parametrize(
    "names,batch,mode,fuse,stress,chain",
    [
        ("tic001_slab_216", 2, "recompute", (), False, False),
        ("tic001_slab_216", 1, "keep", ("all",), True, False),
        ("molecule_box_16,cu111_slab_64", 6, "recompute", (), True, False),
        ("tic001_slab_216", 2, "recompute", (), False, True),
        ("tic001_slab_216", 1, "recompute", ("all",), False, True),
        ("tic001_slab_216", 1, "keep", ("all",), True, True),
        ("molecule_box_16,cu111_slab_64", 6, "recompute", ("all",), True, True),
    ],
)
def test_live_chunked_step_is_bitwise(
    live, two_threads, names, batch, mode, fuse, stress, chain
):
    import mace_trnsci_step as mts

    atoms = mts.structure_list(names, 0, batch)
    st = mts.Step(
        live, atoms, "cpu", mode="trnsci", stress=stress, fuse=fuse, model_cpu=live
    )
    chunk = ec.min_edge_chunk(
        st.batch_host["edge_index"][1], st.info.n_pad, st.info.edge_padding
    )
    plain = st() if chain and not fuse else None
    st = mts.Step(
        live,
        atoms,
        "cpu",
        mode="trnsci",
        stress=stress,
        fuse=fuse,
        model_cpu=live,
        edge_chunk=chunk + 128,
        edge_chunk_mode=mode,
        chunk_chain=chain,
    )
    assert st.g.chunks is not None and len(st.g.chunks.chunks) >= 2
    assert st.g.chunk_chain == chain
    res = mts.chunk_check(st, bitwise=True)
    assert res["bitwise"] and res["sha256_chunked"] == res["sha256_unchunked"]
    if stress:  # not reproducible run to run on the CPU, chunked or not
        assert res["dS_max"] < 1e-7
    if plain is not None:
        # kernels-only chain chunks: the unchunked comparison is the plain step
        # itself (MACE's radial MLP on all edges), so the hashes agree with it
        assert mts.out_sha256(plain) == res["sha256_chunked"]


@pytest.mark.parametrize("fuse", [(), ("all",)])
def test_live_split_check_runs_isolated_structures_chunked(live, two_threads, fuse):
    """trnsci/trnsci#198 item 1: each structure of a chunked batch is run
    alone in the batch's own chunks, even when its edges alone would fit one
    chunk (window 9, B = 32: the isolated runs went unchunked and OOMed)."""
    import mace_trnsci_step as mts

    atoms = mts.structure_list("tic001_slab_216", 0, 2)
    st = mts.Step(live, atoms, "cpu", mode="trnsci")
    one = st.info.edges[0]
    big = ec.min_edge_chunk(
        st.batch_host["edge_index"][1], st.info.n_pad, st.info.edge_padding
    )
    chunk = max(big, one + 256)
    assert chunk < st.info.e_real
    st = mts.Step(
        live, atoms, "cpu", mode="trnsci", edge_chunk=chunk, fuse=fuse, model_cpu=live
    )
    assert st.g.chunks is not None
    res = mts.split_check(st, bitwise=True)
    assert res["bitwise"] and all(r["chunked"] for r in res["rows"])
    iso = st.isolated(0)
    assert iso.g.chunks is not None, "the isolated structure ran unchunked"
    assert iso.g.chunks.tiles_per_chunk == st.g.chunks.tiles_per_chunk
    assert iso.g.chunk_chain == st.g.chunk_chain
    if fuse:  # the model-only specs are shared (the compiled regions with them)
        mine, theirs = iso._fuse_ctx["_cache"], st._fuse_ctx["_cache"]
        assert mine["edge_spec"] is theirs["edge_spec"]
        assert "agnesi_r0" not in mine and "zbl" not in mine


def test_plan_only(live, tmp_path, monkeypatch):
    """``--plan-only``: the bucket, the chunk layout and the memory estimate,
    on the host, without a device or a CPU reference."""
    import mace_trnsci_step as mts

    out = tmp_path / "plan.json"
    argv = ["--structure", "tic001_slab_216", "--batch", "2", "--edge-chunk", "8192"]
    argv += ["--plan-only", "--json", str(out)]
    monkeypatch.setattr(sys, "argv", ["mace_trnsci_step.py", *argv])
    monkeypatch.delenv("MLIP_REF_CACHE", raising=False)
    mts.main()
    res = json.loads(out.read_text())
    assert res["chunks"]["chain"] and res["chunks"]["chunks"] == 4
    est = res["memory_estimate"]
    assert est["E"] == res["bucket"][1] and 0 < est["low_GB"] < est["high_GB"]


def test_step_script_edge_chunk(live, two_threads, tmp_path, monkeypatch):
    import mace_trnsci_step as mts

    out = tmp_path / "step.json"
    argv = ["--structure", "tic001_slab_216", "--batch", "2", "--backend", "pytorch"]
    argv += ["--edge-chunk", "8192", "--chunk-check", "bitwise", "--split-check", "off"]
    argv += ["--reps", "1", "--warm", "0", "--json", str(out)]
    monkeypatch.setattr(sys, "argv", ["mace_trnsci_step.py", *argv])
    mts.main()
    res = json.loads(out.read_text())
    assert res["chunks"]["chunks"] == 4 and res["chunk_check"]["bitwise"]
    assert res["chunks"]["chain"] and res["edge_chunk_chain"]
    assert res["out_sha256"] == res["chunk_check"]["sha256_chunked"]
    assert res["memory_estimate"]["edge_chunk"] == 8192
    for r in res["per_structure"]:
        assert r["cpu_ref_s"] > 0 and 0 < r["forces_rel"] < 1e-5
