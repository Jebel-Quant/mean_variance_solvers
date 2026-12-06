"""Further NNLS / bound-constrained-QP baselines for the standard benchmarks.

The comparison covers the standard NNLS solvers and the standard active-set
solvers for bound-constrained optimisation. All solve

    min_{x >= 0}  1/2 x^T A x - b^T x,   A SPD,

which for an NNLS problem ``min ||M x - d||`` is ``A = M^T M``, ``b = M^T d``.

* :func:`fnnls` -- Bro and De Jong's fast NNLS (1997): the Lawson--Hanson active
  set run on the cross-products ``A`` and ``b`` directly, one index at a time.
* :func:`kim_park_bpp` -- the block principal pivoting method of Kim and Park
  (2011), i.e. Júdice and Pires' guarded block pivoting with the free set started
  empty and the backup rule exchanging the *largest* violating index. It is the
  closest relative of the paper's Algorithm 1 with a direct inner solve.
* :func:`lbfgsb` -- L-BFGS-B (Byrd, Lu, Nocedal and Zhu 1995; Zhu et al. 1997),
  the SciPy wrapper of the Fortran code, matrix-free.
* :func:`fista` -- accelerated projected gradient (Beck and Teboulle 2009) with
  the adaptive gradient restart of O'Donoghue and Candès (2015), matrix-free.

MPRGP lives in :mod:`nncg_note.baselines_bcqp`, Lawson--Hanson is
``scipy.optimize.nnls``, and Clarabel and OSQP are called by the scripts.
Every solver takes an optional wall-clock ``time_limit`` (seconds) and reports
``converged=False`` when it is hit.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.optimize import Bounds, minimize
from scipy.sparse.linalg import splu

from nncg_note.baselines_bcqp import BcqpResult, power_iteration_lambda_max


def _block_solver(A):
    """Return ``(idx, rhs) -> A[idx, idx]^{-1} rhs`` for a dense or sparse SPD ``A``."""
    if sp.issparse(A):
        A = sp.csr_matrix(A)

        def solve(idx, rhs):
            return splu(A[idx][:, idx].tocsc()).solve(rhs)
    else:
        def solve(idx, rhs):
            return sla.solve(A[np.ix_(idx, idx)], rhs, assume_a="pos")
    return solve


def _deadline(time_limit):
    """Absolute perf_counter deadline for a time limit (``inf`` when None)."""
    return np.inf if time_limit is None else time.perf_counter() + time_limit


def fnnls(A, b, tol=None, maxit=None, time_limit=None):
    """Bro and De Jong's fast NNLS on the cross-products ``A = M^T M``, ``b = M^T d``.

    Args:
        A: Dense SPD matrix (``n x n``).
        b: Right-hand side.
        tol: Dual tolerance; default ``10 eps ||A||_1 n`` as in the original code.
        maxit: Cap on inner (backtracking) plus outer iterations (default ``30 n``).
        time_limit: Optional wall-clock limit in seconds.

    Returns:
        A :class:`BcqpResult`; ``iters`` counts outer (index-adding) iterations.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    if tol is None:
        tol = 10.0 * np.finfo(float).eps * np.linalg.norm(A, 1) * n
    maxit = 30 * n if maxit is None else maxit
    deadline = _deadline(time_limit)
    solve = _block_solver(A)

    passive = np.zeros(n, dtype=bool)
    x = np.zeros(n)
    w = b - A @ x
    it = total = 0
    while np.any(~passive) and np.max(w[~passive]) > tol:
        if total >= maxit or time.perf_counter() > deadline:
            return BcqpResult(x=x, iters=it, converged=False)
        it += 1
        total += 1
        j = np.flatnonzero(~passive)[np.argmax(w[~passive])]
        passive[j] = True
        s = np.zeros(n)
        idx = np.flatnonzero(passive)
        s[idx] = solve(idx, b[idx])
        while np.any(s[passive] <= tol):
            total += 1
            neg = passive & (s <= tol) & (x > s)
            alpha = np.min(x[neg] / (x[neg] - s[neg])) if np.any(neg) else 0.0
            x = x + alpha * (s - x)
            passive &= x > tol
            s = np.zeros(n)
            idx = np.flatnonzero(passive)
            s[idx] = solve(idx, b[idx])
        x = s
        w = b - A @ x
    return BcqpResult(x=x, iters=it, converged=True)


def kim_park_bpp(A, b, tol=0.0, maxit=None, time_limit=None):
    """Kim and Park's block principal pivoting for ``min_{x>=0} 1/2 x^T A x - b^T x``.

    The free set starts empty. A step exchanges all infeasible indices while
    their number decreases, or while a patience budget of three non-decreasing
    steps remains; otherwise it exchanges only the largest infeasible index
    (Júdice and Pires' backup rule).

    Args:
        A: SPD matrix, dense array or scipy sparse matrix (sparse LU on the block).
        b: Right-hand side.
        tol: Infeasibility threshold for ``x_F < -tol`` and ``y_G < -tol``.
        maxit: Cap on outer iterations (default ``10 n``).
        time_limit: Optional wall-clock limit in seconds.

    Returns:
        A :class:`BcqpResult`; ``iters`` counts outer iterations (block solves).
    """
    b = np.asarray(b, dtype=float)
    n = len(b)
    maxit = 10 * n if maxit is None else maxit
    deadline = _deadline(time_limit)
    solve = _block_solver(A)

    free = np.zeros(n, dtype=bool)
    x = np.zeros(n)
    patience, best = 3, n + 1
    it = 0
    while it < maxit:
        it += 1
        x = np.zeros(n)
        idx = np.flatnonzero(free)
        if idx.size:
            x[idx] = solve(idx, b[idx])
        y = A @ x - b
        y[free] = 0.0
        infeasible = (free & (x < -tol)) | (~free & (y < -tol))
        count = int(np.sum(infeasible))
        if count == 0:
            return BcqpResult(x=np.maximum(x, 0.0), iters=it, converged=True)
        if time.perf_counter() > deadline:
            break
        if count < best:
            best, patience = count, 3
            free ^= infeasible
        elif patience > 0:
            patience -= 1
            free ^= infeasible
        else:
            j = np.flatnonzero(infeasible)[-1]
            free[j] = not free[j]
    return BcqpResult(x=np.maximum(x, 0.0), iters=it, converged=False)


def lbfgsb(matvec, b, n, gtol, maxiter=100000, maxcor=10, time_limit=None):
    """L-BFGS-B (SciPy) for ``min_{x>=0} 1/2 x^T A x - b^T x`` with ``A`` given by ``matvec``.

    Stops when the projected-gradient infinity norm falls below ``gtol``
    (``ftol`` is switched off so the gradient test decides).

    Returns:
        A :class:`BcqpResult`; ``iters`` counts function/gradient evaluations
        (each one product with ``A``).
    """
    b = np.asarray(b, dtype=float)
    deadline = _deadline(time_limit)
    state = {"timeout": False}

    def fun(x):
        ax = matvec(x)
        return 0.5 * float(x @ ax) - float(b @ x), ax - b

    def callback(intermediate_result):  # noqa: ARG001
        if time.perf_counter() > deadline:
            state["timeout"] = True
            raise StopIteration

    res = minimize(
        fun, np.zeros(n), jac=True, method="L-BFGS-B", bounds=Bounds(0.0, np.inf),
        callback=callback,
        options={"maxiter": maxiter, "maxfun": 10 * maxiter, "maxcor": maxcor,
                 "ftol": 0.0, "gtol": gtol},
    )
    converged = bool(res.success) and not state["timeout"]
    return BcqpResult(x=np.maximum(res.x, 0.0), iters=int(res.nfev), converged=converged)


def fista(matvec, b, n, lam_max=None, tol=1e-10, maxit=1000000, time_limit=None):
    """Projected FISTA with adaptive gradient restart, matrix-free.

    Step ``1/L`` with ``L = lam_max`` (estimated by power iteration if omitted).
    Stops when the gradient mapping ``L ||y - P(y - grad f(y)/L)||`` falls below
    ``tol * max(||b||, 1)``.

    Returns:
        A :class:`BcqpResult`; ``iters`` counts iterations (one product each).
    """
    b = np.asarray(b, dtype=float)
    if lam_max is None:
        lam_max = power_iteration_lambda_max(matvec, n)
    L = float(lam_max)
    deadline = _deadline(time_limit)
    stop = tol * max(float(np.linalg.norm(b)), 1.0)

    x = np.zeros(n)
    y = x.copy()
    t = 1.0
    for it in range(1, maxit + 1):
        g = matvec(y) - b
        x_new = np.maximum(y - g / L, 0.0)
        step = y - x_new
        if L * float(np.linalg.norm(step)) <= stop:
            return BcqpResult(x=x_new, iters=it, converged=True)
        if time.perf_counter() > deadline:
            return BcqpResult(x=x_new, iters=it, converged=False)
        if float(step @ (x_new - x)) > 0.0:          # gradient restart
            t = 1.0
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_new + ((t - 1.0) / t_new) * (x_new - x)
        x, t = x_new, t_new
    return BcqpResult(x=x, iters=maxit, converged=False)
