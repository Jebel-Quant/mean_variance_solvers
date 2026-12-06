"""Unit tests for nncg_note.multigrid: the AMG inner solve and the grid prolongation."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from nncg import ActiveSetConfig, ActiveSetSolver, Exact
from nncg_note.multigrid import AmgCG, prolong
from nncg_note.problems import PDE_QPS_3D, obstacle, obstacle_3d
from nncg_note.sparse_operator import SparseOperator


def _laplacian(nx):
    e = np.ones(nx)
    l1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1])
    return (sp.kron(l1, sp.identity(nx)) + sp.kron(sp.identity(nx), l1)).tocsr()


def test_amg_cg_solves_free_block():
    a = _laplacian(20)
    idx = np.arange(0, 400, 2)
    rhs = np.random.default_rng(0).standard_normal(idx.size)
    inner = AmgCG(a, 1e-12)
    y, its = inner.solve(None, idx, rhs, None)
    ref = spsolve(a[idx][:, idx].tocsc(), rhs)
    assert np.allclose(y, ref, rtol=1e-9, atol=1e-12)
    assert 0 < its < 50
    assert inner.setup_seconds > 0.0
    assert inner.maxit == 100 * 400


def test_amg_cg_empty_block():
    y, its = AmgCG(_laplacian(4), 1e-10, maxit=7).solve(None, np.array([], dtype=int),
                                                         np.zeros(0), None)
    assert y.size == 0 and its == 0


def test_amg_cg_inside_active_set_matches_direct():
    a, b, _ = obstacle(24, load=-50.0)
    cfg = ActiveSetConfig(tol=1e-12 * float(np.max(np.abs(b))), p_max=b.size)
    x_amg = ActiveSetSolver(AmgCG(a, 1e-14), cfg).solve(SparseOperator(a), b).x
    x_dir = ActiveSetSolver(Exact(check_conditioning=False), cfg).solve(SparseOperator(a), b).x
    assert np.max(np.abs(x_amg - x_dir)) <= 1e-10 * np.max(np.abs(x_dir))


def test_prolong_identity_and_shape():
    x = np.random.default_rng(1).standard_normal(9)
    assert np.allclose(prolong(x, 3), x)
    assert prolong(x, 8).shape == (64,)


def test_prolong_keeps_coinciding_nodes():
    # nf + 1 = 2 (nc + 1): every coarse node is also a fine node (odd fine index)
    nc, nf = 4, 9
    x = np.random.default_rng(2).standard_normal(nc * nc)
    fine = prolong(x, nf).reshape(nf, nf)
    assert np.allclose(fine[1::2, 1::2], x.reshape(nc, nc))


def test_prolong_rejects_non_square():
    with pytest.raises(ValueError, match="not a 2-th power"):
        prolong(np.ones(5), 4)
    with pytest.raises(ValueError, match="not a 3-th power"):
        prolong(np.ones(9), 4, dim=3)


def test_prolong_3d_keeps_coinciding_nodes():
    nc, nf = 3, 7
    x = np.random.default_rng(3).standard_normal(nc ** 3)
    fine = prolong(x, nf, dim=3).reshape(nf, nf, nf)
    assert np.allclose(fine[1::2, 1::2, 1::2], x.reshape(nc, nc, nc))


def test_obstacle_3d_is_spd_seven_point_and_registered():
    a, b, meta = obstacle_3d(5, load=-50.0)
    assert a.shape == (125, 125) and b.shape == (125,) and meta["nx"] == 5
    assert np.allclose(a.diagonal(), 6.0)
    assert (a - a.T).nnz == 0
    assert np.linalg.eigvalsh(a.toarray()).min() > 0.0
    assert set(PDE_QPS_3D) == {"obstacle 3-D (c=1)", "obstacle 3-D (c=-50)",
                               "obstacle 3-D (c=-200)"}
