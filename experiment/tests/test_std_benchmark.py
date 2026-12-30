"""Unit tests for the standard-problem benchmark: problems, baselines, operator, harness."""

from __future__ import annotations

import time

import numpy as np
import pytest
import scipy.sparse as sp

from nncg import CG, ActiveSetSolver, Exact
from nncg_note.baselines_bcqp import mprgp
from nncg_note.baselines_nnls import fista, fnnls, kim_park_bpp, lbfgsb
from nncg_note.benchmark import (
    run_child, natural_residual, performance_profile, relative_error, run_limited,
)
from nncg_note.problems import (
    PDE_QPS, REGTOOLS, baart, deriv2, foxgood, gravity, journal_bearing, make_problem,
    obstacle, regularised_nnls,
)
from nncg_note.sparse_operator import SparseOperator

# ---------------------------------------------------------------------------
# problems
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gen", [gravity, foxgood, baart, deriv2])
def test_regtools_triples_are_consistent_and_nonnegative(gen):
    m, x, d = gen(48)
    assert m.shape == (48, 48)
    assert x.min() >= 0.0
    assert np.allclose(d, m @ x)


def test_regtools_registry_covers_six_problems():
    assert set(REGTOOLS) == {"shaw", "phillips", "gravity", "foxgood", "baart", "deriv2"}


def test_regularised_nnls_fixes_the_condition_number():
    m, d, beta, x_true = regularised_nnls("gravity", 64, alpha=1e-3)
    a = m.T @ m + beta * np.eye(64)
    ev = np.linalg.eigvalsh(a)
    assert ev[-1] / ev[0] == pytest.approx(1.0 + 1e3, rel=1e-2)
    assert not np.allclose(d, m @ x_true)          # noise was added


@pytest.mark.parametrize("name", sorted(PDE_QPS))
def test_pde_qps_are_symmetric_m_matrices(name):
    gen, kwargs = PDE_QPS[name]
    a, b, meta = gen(12, **kwargs)
    assert a.shape == (144, 144) and b.shape == (144,)
    assert abs(a - a.T).max() < 1e-12
    off = a.copy()
    off.setdiag(0.0)
    assert off.max() <= 0.0                       # non-positive off-diagonal
    assert np.linalg.eigvalsh(a.toarray())[0] > 0.0
    assert meta["nx"] == 12


def test_obstacle_shift_matches_unshifted_problem():
    a, b, meta = obstacle(10, load=-50.0)
    # x = v - psi; the reduced gradient in v is A v - h^2 c, identical to A x - b
    x = np.random.default_rng(0).random(100)
    v = x + meta["psi"]
    assert np.allclose(a @ x - b, a @ v - meta["h"] ** 2 * (-50.0))


def test_journal_bearing_load_changes_sign():
    _, b, _ = journal_bearing(16, ecc=0.1)
    assert b.max() > 0.0 > b.min()               # positive on (0, pi), negative after


# ---------------------------------------------------------------------------
# sparse operator
# ---------------------------------------------------------------------------


def test_sparse_operator_block_products_and_solves():
    a, b, _ = obstacle(8, load=-50.0)
    op = SparseOperator(a)
    dense = a.toarray()
    v = np.arange(64, dtype=float)
    rows, cols = np.array([0, 3, 7]), np.array([1, 2, 3, 9])
    assert op.n == 64
    assert np.allclose(op.matvec(v), dense @ v)
    assert np.allclose(op.diag, np.diag(dense))
    assert np.allclose(op.block_matvec(rows, cols, v[:4]), dense[np.ix_(rows, cols)] @ v[:4])
    free = np.array([0, 5, 10, 20])
    assert np.allclose(op.restricted(free).matvec(v[:4]), dense[np.ix_(free, free)] @ v[:4])
    assert np.allclose(op.solve_free(free, b[free]),
                       np.linalg.solve(dense[np.ix_(free, free)], b[free]))
    assert op.solve_free(np.array([], dtype=int), np.zeros(0)).shape == (0,)
    assert sp.issparse(op.matrix)
    with pytest.raises(NotImplementedError):
        op.rcond_free(free)


def test_active_set_runs_on_sparse_operator():
    a, b, _ = journal_bearing(10, ecc=0.5)
    op = SparseOperator(a)
    x_cg = ActiveSetSolver(CG()).solve(op, b).x
    x_ex = ActiveSetSolver(Exact(check_conditioning=False)).solve(op, b).x
    assert np.max(np.abs(x_cg - x_ex)) < 1e-8


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------


@pytest.fixture
def planted():
    a, b, x_star, _ = make_problem(60, 1e3, seed=3)
    return a, b, x_star


def test_fnnls_recovers_planted_optimum(planted):
    a, b, x_star = planted
    res = fnnls(a, b)
    assert res.converged and np.max(np.abs(res.x - x_star)) < 1e-10


def test_fnnls_caps(planted):
    a, b, _ = planted
    assert not fnnls(a, b, maxit=1).converged
    assert not fnnls(a, b, time_limit=-1.0).converged


def test_fnnls_backtracking_drops_indices():
    # an NNLS problem whose unconstrained solution on the growing passive set
    # turns negative, so the inner (backtracking) loop runs
    m = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]])
    d = np.array([1.0, -1.0, 2.0])
    res = fnnls(m.T @ m, m.T @ d, tol=1e-12)
    from scipy.optimize import nnls

    assert np.allclose(res.x, nnls(m, d)[0], atol=1e-10)


@pytest.mark.parametrize("sparse", [False, True])
def test_kim_park_recovers_planted_optimum(planted, sparse):
    a, b, x_star = planted
    res = kim_park_bpp(sp.csr_matrix(a) if sparse else a, b)
    assert res.converged and np.max(np.abs(res.x - x_star)) < 1e-10


def test_kim_park_backup_rule_and_caps(planted):
    a, b, _ = planted
    assert not kim_park_bpp(a, b, maxit=1).converged
    assert not kim_park_bpp(a, b, time_limit=-1.0).converged
    # phillips with weak regularisation: the batch exchange stalls, the patience
    # budget runs out and the single-index backup rule is used (34 times here)
    m, d, beta, _ = regularised_nnls("phillips", 32, alpha=1e-7)
    a2 = m.T @ m + beta * np.eye(32)
    res = kim_park_bpp(a2, m.T @ d)
    ref = fnnls(a2, m.T @ d)
    assert res.converged and res.iters > 40
    assert np.max(np.abs(res.x - ref.x)) < 1e-6 * np.max(np.abs(ref.x))


def test_lbfgsb_and_fista_reach_planted_optimum(planted):
    a, b, x_star = planted
    mv = lambda v: a @ v  # noqa: E731
    r1 = lbfgsb(mv, b, len(b), gtol=1e-10)
    r2 = fista(mv, b, len(b), tol=1e-12)
    assert r1.converged and np.max(np.abs(r1.x - x_star)) < 1e-5
    assert r2.converged and np.max(np.abs(r2.x - x_star)) < 1e-6


def test_lbfgsb_fista_and_mprgp_time_limits(planted):
    a, b, _ = planted
    mv = lambda v: a @ v  # noqa: E731
    lam = float(np.linalg.eigvalsh(a)[-1])
    assert not lbfgsb(mv, b, len(b), gtol=1e-14, time_limit=-1.0).converged
    assert not fista(mv, b, len(b), lam_max=lam, tol=1e-14, time_limit=-1.0).converged
    assert not fista(mv, b, len(b), lam_max=lam, tol=1e-14, maxit=3).converged
    assert not mprgp(mv, b, len(b), lam_max=lam, tol=1e-14, time_limit=-1.0).converged


# ---------------------------------------------------------------------------
# harness
# ---------------------------------------------------------------------------


def test_run_limited_ok_timeout_and_error():
    ok = run_limited(lambda: (np.ones(3), {"outer": 2}), time_limit=30.0)
    assert ok.status == "ok" and np.allclose(ok.x, 1.0) and ok.info == {"outer": 2}
    assert ok.seconds >= 0.0

    def slow():
        time.sleep(5.0)
        return np.zeros(1), {}

    assert run_limited(slow, time_limit=0.2).status == "timeout"

    def boom():
        raise ValueError("solver exploded")

    err = run_limited(boom, time_limit=30.0)
    assert err.status == "error" and "solver exploded" in err.message


def test_child_reports_through_the_pipe():
    """The child body, run in-process (coverage does not follow the fork)."""
    import multiprocessing as mp

    recv, send = mp.Pipe(duplex=False)
    run_child(send, lambda: (np.arange(2), {"iters": 1}))
    status, seconds, x, info, _ = recv.recv()
    assert status == "ok" and seconds >= 0.0 and np.allclose(x, [0, 1]) and info == {"iters": 1}
    recv, send = mp.Pipe(duplex=False)
    run_child(send, lambda: 1 / 0)
    assert recv.recv()[0] == "error"


def test_relative_error_and_natural_residual():
    assert relative_error(np.array([1.0, 2.0]), np.array([1.0, 4.0])) == pytest.approx(0.5)
    assert relative_error(np.array([1e-3]), np.zeros(1)) == pytest.approx(1e-3)
    a = np.eye(2)
    b = np.array([1.0, -1.0])
    assert natural_residual(lambda v: a @ v, b, np.array([1.0, 0.0])) == 0.0


def test_performance_profile():
    times = np.array([[1.0, 2.0], [4.0, np.inf], [np.inf, np.inf]])
    prof = performance_profile(times, [1.0, 2.0, 10.0])
    # the unsolved third problem is dropped; solver 0 is fastest on both
    assert np.allclose(prof[:, 0], [1.0, 1.0, 1.0])
    assert np.allclose(prof[:, 1], [0.0, 0.5, 0.5])


# ---------------------------------------------------------------------------
# the all-experiments driver
# ---------------------------------------------------------------------------


def test_driver_lists_every_command(capsys):
    from nncg_note import experiment_nncg_all as drv

    assert drv.main(["--print-commands", "--jobs", "3"]) == 0
    out = capsys.readouterr().out
    for module, _ in drv.EXPERIMENTS.values():
        assert f"-m {module}\n" in out
    assert out.count("experiment_nncg_std_nnls --shard=") == 3
    assert "--shard=2/3" in out and "--render" in out


def test_driver_rejects_unknown_experiments():
    from nncg_note import experiment_nncg_all as drv

    with pytest.raises(SystemExit):
        drv.parse_args(["--only", "nonsense"])
    args = drv.parse_args(["--only", "bench,std_pde"])
    assert drv.selected(args) == (["bench"], ["std_pde"])


# ---------------------------------------------------------------------------
# fast Gram operator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ridge", [0.0, 0.3])
def test_fast_gram_operator_matches_gram_operator(ridge):
    from cvx.linalg import GramOperator

    from nncg_note.operators import FastGramOperator

    rng = np.random.default_rng(1)
    m = rng.standard_normal((20, 12))
    slow, fast = GramOperator(m, ridge), FastGramOperator(m, ridge)
    free = np.array([0, 3, 4, 9])
    mask = np.zeros(12, dtype=bool)
    mask[free] = True
    v = rng.standard_normal(4)
    for idx in (free, list(free), mask):
        r = fast.restricted(idx)
        assert isinstance(r, FastGramOperator) and r.restricted([0, 1]).n == 2
        assert np.allclose(r.matvec(v), slow.restricted(free).matvec(v))
    rows, cols = np.array([1, 3, 5]), np.array([3, 4, 5, 9])
    w = rng.standard_normal(4)
    assert np.allclose(fast.block_matvec(rows, cols, w), slow.block_matvec(rows, cols, w))


def test_fast_gram_operator_gives_the_same_active_set_run():
    from cvx.linalg import GramOperator

    from nncg_note.operators import FastGramOperator

    m, d, beta, _ = regularised_nnls("gravity", 48, alpha=1e-5)
    b = m.T @ d
    r1 = ActiveSetSolver(CG()).solve(GramOperator(m, beta), b)
    r2 = ActiveSetSolver(CG()).solve(FastGramOperator(m, beta), b)
    assert r1.outer == r2.outer and np.allclose(r1.x, r2.x, atol=1e-12)


def test_winning_cosine_picks_largest_abundance():
    """The cosine is taken against the library column with the largest abundance."""
    from nncg_note.experiment_nncg_hyperspectral_library import latex_power, winning_cosine

    M = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    Y = np.array([[2.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    X = np.array([[0.9, 0.0], [0.1, 1.0]])  # pixel 0 -> column 0, pixel 1 -> column 1
    assert np.allclose(winning_cosine(Y, M, X), [1.0, 1.0 / np.sqrt(2.0)])
    assert latex_power(1e-6) == "10^{-6}"
