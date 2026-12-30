"""Benchmark harness for the standard-problem comparison (NNLS and PDE families).

Three pieces, shared by ``experiment_nncg_std_nnls.py`` and
``experiment_nncg_std_pde.py``:

* :func:`run_limited` runs one solve in a forked child process with a hard
  wall-clock limit, so a solver without its own time limit (SciPy's NNLS) cannot
  stall the sweep, and a crash is reported rather than propagated. The child
  inherits the problem data by ``fork``; only the solution vector and the
  solver's counters travel back.
* :func:`relative_error` is the accuracy measure: all solvers are judged by the
  same criterion against a certified reference solution rather than by their own,
  incomparable stopping tests.
* :func:`performance_profile` computes Dolan--Moré performance profiles.
"""

from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Outcome:
    """Result of one limited solve.

    Attributes:
        status: ``"ok"`` (the solver returned), ``"timeout"`` (killed at the
            limit) or ``"error"`` (it raised; ``message`` holds the traceback tail).
        seconds: Wall-clock time of the solve measured inside the child
            (``nan`` unless ``status == "ok"``).
        x: The returned solution (``None`` unless ``status == "ok"``).
        info: Solver counters returned by the solve (outer steps, iterations, ...).
        message: Error text for ``status == "error"``.
    """

    status: str
    seconds: float = float("nan")
    x: np.ndarray | None = None
    info: dict = field(default_factory=dict)
    message: str = ""


def run_child(conn, fn):
    """Run ``fn`` in the child and send ``(status, seconds, x, info, message)`` back."""
    try:
        t0 = time.perf_counter()
        x, info = fn()
        seconds = time.perf_counter() - t0
        conn.send(("ok", seconds, np.asarray(x, dtype=float), dict(info), ""))
    except Exception:  # noqa: BLE001 -- any solver failure is reported, not raised
        conn.send(("error", float("nan"), None, {}, traceback.format_exc()[-2000:]))
    finally:
        conn.close()


def run_limited(fn, time_limit):
    """Run ``fn() -> (x, info)`` in a forked child, killed after ``time_limit`` seconds.

    Args:
        fn: Zero-argument callable returning the solution and a dict of counters.
            It is not pickled: the child inherits it by ``fork``.
        time_limit: Hard wall-clock limit in seconds.

    Returns:
        An :class:`Outcome`.
    """
    ctx = mp.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=run_child, args=(send, fn))
    proc.start()
    send.close()
    if recv.poll(time_limit):
        status, seconds, x, info, message = recv.recv()
        proc.join()
        return Outcome(status=status, seconds=seconds, x=x, info=info, message=message)
    proc.kill()
    proc.join()
    return Outcome(status="timeout")


def relative_error(x, x_ref):
    """Relative infinity-norm error ``||x - x_ref||_inf / ||x_ref||_inf``."""
    scale = float(np.max(np.abs(x_ref)))
    return float(np.max(np.abs(np.asarray(x) - x_ref))) / (scale if scale > 0.0 else 1.0)


def natural_residual(matvec, b, x):
    """Infinity norm of the natural residual ``min(x, A x - b)`` (Proposition 5)."""
    return float(np.max(np.abs(np.minimum(x, matvec(x) - b))))


def performance_profile(times, taus):
    """Dolan--Moré performance profile.

    Args:
        times: Array ``(n_problems, n_solvers)`` of solve times, ``inf`` (or ``nan``)
            where a solver failed. Problems no solver solved are dropped.
        taus: Ratios ``tau >= 1`` at which to evaluate the profile.

    Returns:
        Array ``(len(taus), n_solvers)``: the fraction of problems each solver
        solves within ``tau`` times the time of the fastest solver.
    """
    t = np.where(np.isfinite(times), times, np.inf)
    best = np.min(t, axis=1)
    t = t[np.isfinite(best)]
    best = best[np.isfinite(best)]
    ratios = t / best[:, None]
    taus = np.asarray(taus, dtype=float)
    return np.mean(ratios[None, :, :] <= taus[:, None, None], axis=1)
