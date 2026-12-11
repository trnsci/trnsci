"""CPU tests for the staged-precision DF-SCF exemplar (trnsci#172).

Every fp64-class product runs through ``trnblas.ozaki.reference_gemm``
(``--ozaki emulate``), the host replica of the device kernel's arithmetic, so
these energies are the ones the device should reproduce.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "quantum_chemistry"
sys.path.insert(0, str(EXAMPLES_DIR))

torch = pytest.importorskip("torch")
pytest.importorskip("trnblas")
pytest.importorskip("trntensor")
trnsolver = pytest.importorskip("trnsolver")

# The SCF runs need trnsolver#154 (density_purification with transforms=, the
# fixed-iteration Newton-Schulz); the building-block tests do not.
HAS_154 = hasattr(trnsolver, "density_purification") and (
    "transforms" in inspect.signature(trnsolver.density_purification).parameters
)
needs_154 = pytest.mark.skipif(
    not HAS_154,
    reason="needs trnsolver density_purification(..., transforms=) (trnsolver#154)",
)

import scf_staged_precision as scf  # noqa: E402

E_TOL = 1e-9  # Ha: every fp64-class mode must land this close to the reference


def run(system: str, *modes: str, extra=()):
    return scf.main(
        ["--system", system, "--modes", *modes, "--ozaki", "emulate", *extra]
    )


def check_modes(rows, tol=E_TOL):
    by = {r.mode: r for r in rows}
    for m in ("a", "b", "c"):
        r = by[m]
        assert r.converged, (m, r.stop, r.iterations)
        assert abs(r.energy_error) < tol, (m, r.energy_error)
        if r.energy_recheck is not None:  # the final density re-evaluated in host fp64
            assert abs(r.energy_recheck - r.energy_ref) < tol, (m, r.energy_recheck)
    for m in ("b", "c"):
        assert abs(by[m].energy - by["a"].energy) < tol
    return by


def ozaki_calls(r, slices=None):
    return sum(
        c["calls"]
        for route, tags in r.gemm.items()
        if route.startswith("ozaki") and (slices is None or route == f"ozaki{slices}")
        for c in tags.values()
    )


def test_slice_model_is_monotone():
    eps = [scf.slice_eps(k) for k in range(1, 9)]
    assert all(a > b for a, b in zip(eps, eps[1:]))
    assert scf.slices_for(1.0) == scf.MIN_SLICES
    assert scf.slices_for(scf.slice_eps(6)) == 6
    assert scf.slices_for(1e-30) == 8


def test_occ_factor_reproduces_projector():
    g = torch.Generator().manual_seed(1)
    n, r = 40, 7
    A = torch.randn(n, n, generator=g, dtype=torch.float64)
    S = A @ A.T + n * torch.eye(n, dtype=torch.float64)
    C = torch.linalg.qr(torch.randn(n, r, generator=g, dtype=torch.float64))[0]
    C = torch.linalg.solve_triangular(
        torch.linalg.cholesky(S).T, C, upper=True
    )  # C^T S C = I
    P = C @ C.T
    L = scf.occ_factor(P, r)
    assert torch.allclose(L @ L.T, P, atol=1e-13, rtol=0)


def test_jk_gemm_matches_trntensor():
    """The chunked GEMM J/K (the fp64-class route) equals trntensor's in fp64."""
    import trntensor

    sysm = scf.h2_lattice(4)
    w, V = torch.linalg.eigh(sysm.S)
    X = (V / w.sqrt()) @ V.T  # S^{-1/2}
    _, U = torch.linalg.eigh(X.T @ sysm.H @ X)  # core-guess projector
    C = X @ U[:, : sysm.nocc]
    P = C @ C.T
    L = scf.occ_factor(P, sysm.nocc)
    jk = scf.DFJK(sysm, "cpu", chunk_bytes=8 * sysm.nao**2 * 5, cache_bytes=0)
    assert len(jk.chunks) > 1  # exercise the aux chunking
    J, K = jk.jk_gemm(P, L, torch.matmul)
    J0 = trntensor.df_coulomb(sysm.B, 2.0 * P)
    K0 = trntensor.df_exchange(sysm.B, L, alpha=2.0)
    assert torch.allclose(J, J0, atol=1e-12, rtol=0)
    assert torch.allclose(K, K0, atol=1e-12, rtol=0)


@needs_154
def test_synthetic_modes_agree():
    rows = run("h2-lattice:4", "a", "b", "c", "fp32")
    by = check_modes(rows)
    # Staging moves products out of the fp64-class arm.
    assert ozaki_calls(by["b"]) < ozaki_calls(by["a"])
    assert by["b"].levels.get("fp32", 0) > 0 and by["b"].switch_iter is not None
    # Mode c uses fewer than 8 slices for part of the run.
    assert any(k.startswith("ozaki") and k != "ozaki8" for k in by["c"].levels)
    # fp32 alone stops at its floor, far from the fp64-class answer.
    assert not by["fp32"].converged
    assert abs(by["fp32"].energy_error) > 100 * E_TOL


@needs_154
def test_dollars_follow_wall_time():
    (r,) = run("h2-lattice:2", "a", extra=["--rate-per-day", "86400"])
    assert r.dollars == pytest.approx(r.wall_s)


@needs_154
def test_budget_stops_cleanly(tmp_path):
    out = tmp_path / "scf.jsonl"
    (r,) = run("h2-lattice:4", "a", extra=["--budget-s", "1e-9", "--json", str(out)])
    assert r.stop == "budget" and not r.converged
    row = json.loads(out.read_text().splitlines()[0])
    assert row["stop"] == "budget" and row["mode"] == "a"


@needs_154
def test_ff_reductions():
    rows = run("h2-lattice:4", "a", "b", "c", extra=["--reduction", "ff"])
    check_modes(rows)


@needs_154
def test_pyscf_water_rhf():
    pytest.importorskip("pyscf")
    rows = run("pyscf:water", "a", "b", "c", extra=["--pyscf-check"])
    check_modes(rows)


@needs_154
def test_pyscf_water_rks():
    pytest.importorskip("pyscf")
    rows = run(
        "pyscf:water", "a", "b", "c", extra=["--xc", "b3lyp", "--grid-level", "1"]
    )
    check_modes(rows)


@needs_154
def test_lo_stage_with_fp64_class_jk():
    """--lo-jk fp64: fp32 purification and commutator, gemm_fp64 J/K, early."""
    rows = run("h2-lattice:4", "a", "b", "c", extra=["--lo-jk", "fp64"])
    by = check_modes(rows)
    assert "fp32p" in by["b"].levels


@needs_154
def test_step_budget_skips_modes():
    rows = run("h2-lattice:2", "a", "b", extra=["--step-budget-s", "1e-9"])
    assert rows == []


@needs_154
def test_summarize_and_ref_only(tmp_path, capsys):
    out = tmp_path / "scf.jsonl"
    run("h2-lattice:2", "a", "b", extra=["--json", str(out)])
    assert run("h2-lattice:2", "a", extra=["--ref-only"]) == []
    capsys.readouterr()
    assert scf.main(["--summarize", str(out)]) == []
    table = capsys.readouterr().out
    assert "| h2-lattice:2 |" in table and "| b |" in table


@needs_154
def test_warmup(tmp_path):
    out = tmp_path / "scf.jsonl"
    assert run("h2-lattice:2", "a", extra=["--warmup-only", "--json", str(out)]) == []
    row = json.loads(out.read_text().splitlines()[0])
    assert row["mode"] == "warmup" and set(row["warmup"]) >= {
        "fp32",
        "ozaki8",
        "ozaki4",
    }
    (r,) = run(
        "h2-lattice:2", "c", extra=["--warmup", "--warmup-levels", "fp32", "ozaki8"]
    )
    assert r.converged
