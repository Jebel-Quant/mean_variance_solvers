"""Shared driver of the standard-problem benchmarks (NNLS and PDE families).

Not a runnable experiment itself: ``experiment_nncg_std_nnls.py`` (Regularization
Tools NNLS problems) and ``experiment_nncg_std_pde.py`` (obstacle and journal
bearing QPs) build their instances and call :func:`run_family` and the
rendering helpers below.

Protocol.
  * Every solve runs single-threaded (the scripts pin the BLAS thread count
    before importing NumPy) in a forked child with a hard wall-clock limit.
  * Solvers are run at tight tolerances of their own stopping tests and judged
    by one common criterion: ``||x - x_ref||_inf <= TAU * ||x_ref||_inf`` against
    a reference solution. The reference is Kim and Park's block principal
    pivoting with exact block solves -- an implementation independent of the
    method under study. An instance on which it does not finish is dropped and
    reported; none is judged against the output of the method under study. Its
    natural residual (Proposition 5) is recorded.
  * Sizes are swept in increasing order; once a solver times out or crashes on
    a problem it is not run on the larger sizes of that problem (recorded as a
    failure). A solver that returns but misses the accuracy criterion is still
    run on the larger sizes, and its error is recorded.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field

import numpy as np

import clarabel
import osqp
import scipy.sparse as sp
from nncg import CG, ActiveSetConfig, ActiveSetSolver, Exact, KrylovConfig
from scipy.optimize import nnls

from nncg_note.baselines_bcqp import mprgp, power_iteration_lambda_max
from nncg_note.baselines_nnls import fista, fnnls, kim_park_bpp, lbfgsb
from nncg_note.benchmark import natural_residual, performance_profile, relative_error, run_limited

#: Accuracy required for a solve to count as a success.
TAU = 1e-6

#: Solver whose output is the reference solution. Only Kim--Park BPP, which is
#: independent of Algorithm 1, so no instance is judged against the method under test.
REFERENCE_ORDER = ("Kim--Park BPP",)


@dataclass
class Instance:
    """One benchmark problem ``min_{x>=0} 1/2 x^T A x - b^T x``.

    ``matvec`` applies ``A``; ``data`` carries whatever representations the
    solvers need (dense ``A``, sparse ``A``, the NNLS factor ``M`` and data ``d``).
    """

    problem: str
    param: str
    n: int
    b: np.ndarray
    matvec: object
    data: dict = field(default_factory=dict)


def run_family(make_instances, solvers, time_limit, csv_path, log=print):
    """Run every solver on every instance; write one CSV row per (instance, solver).

    Args:
        make_instances: Iterable of ``(group, sizes, build)``: ``build(n)``
            returns an :class:`Instance`; sizes are run in increasing order.
        solvers: List of ``(name, applies, run)``: ``applies(inst) -> bool``,
            ``run(inst, time_limit) -> (x, info)``.
        time_limit: Wall-clock limit per solve, in seconds.
        csv_path: Output CSV path.
        log: Printer for progress lines.

    Returns:
        The list of row dicts written to the CSV.
    """
    rows = []
    for group, sizes, build in make_instances:
        failed = set()
        for n in sizes:
            t0 = time.perf_counter()
            inst = build(n)
            outcomes = {}
            for name, applies, run in solvers:
                if not applies(inst):
                    continue
                if name in failed:
                    outcomes[name] = None
                    continue
                outcomes[name] = run_limited(lambda run=run: run(inst, time_limit), time_limit)
            ref_name = next((r for r in REFERENCE_ORDER
                             if outcomes.get(r) is not None and outcomes[r].status == "ok"), None)
            if ref_name is None:
                log(f"  {group} n={n}: reference solver {REFERENCE_ORDER[0]} did not finish, "
                    "instance dropped")
                continue
            x_ref = outcomes[ref_name].x
            ref_res = natural_residual(inst.matvec, inst.b, x_ref)
            supp = float(np.mean(x_ref > 0.0))
            for name, applies, _ in solvers:
                if not applies(inst):
                    continue
                out = outcomes[name]
                row = {"problem": inst.problem, "param": inst.param, "n": inst.n, "solver": name,
                       "support": supp, "ref": ref_name, "ref_resid": ref_res}
                if out is None:
                    row.update(status="skipped", seconds=np.nan, relerr=np.nan, success=False)
                else:
                    err = relative_error(out.x, x_ref) if out.status == "ok" else np.nan
                    ok = out.status == "ok" and err <= TAU
                    row.update(status=out.status, seconds=out.seconds, relerr=err, success=ok,
                               **{k: out.info.get(k, "") for k in ("outer", "inner", "iters", "fallback")})
                    if out.status != "ok":
                        failed.add(name)
                rows.append(row)
            summary = ", ".join(
                f"{r['solver']}: " + (f"{r['seconds']:.2f}s" if r["success"] else r["status"]
                                      if r["status"] != "ok" else f"err {r['relerr']:.0e}")
                for r in rows if r["problem"] == inst.problem and r["param"] == inst.param
                and r["n"] == inst.n)
            log(f"  {group} n={n} supp={supp:.2f} ref={ref_name} "
                f"({time.perf_counter() - t0:.0f}s): {summary}")
    write_csv(rows, csv_path)
    return rows


FIELDS = ["problem", "param", "n", "solver", "status", "seconds", "relerr", "success",
          "outer", "inner", "iters", "fallback", "support", "ref", "ref_resid"]


def write_csv(rows, path):
    """Write the result rows to ``path``."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    """Read result rows back (numbers parsed, ``success`` as bool)."""
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            r["n"] = int(r["n"])
            for k in ("seconds", "relerr", "support", "ref_resid"):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
            r["success"] = r["success"] == "True"
            rows.append(r)
    return rows


def time_matrix(rows, solver_names):
    """``(instances, times)``: times ``(n_instances, n_solvers)``, ``inf`` on failure."""
    keys = sorted({(r["problem"], r["param"], r["n"]) for r in rows})
    index = {k: i for i, k in enumerate(keys)}
    times = np.full((len(keys), len(solver_names)), np.inf)
    for r in rows:
        if r["solver"] in solver_names and r["success"]:
            times[index[(r["problem"], r["param"], r["n"])], solver_names.index(r["solver"])] = r["seconds"]
    return keys, times


def plot_profile(ax, rows, solver_names, styles, title, tau_max=1e3):
    """Draw the Dolan--Moré profile of ``rows`` on ``ax`` (log2 ratio axis)."""
    _, times = time_matrix(rows, solver_names)
    taus = np.logspace(0, np.log10(tau_max), 400)
    prof = performance_profile(times, taus)
    for j, name in enumerate(solver_names):
        color, ls = styles[name]
        ax.step(taus, prof[:, j], where="post", color=color, linestyle=ls, label=name, lw=1.2)
    ax.set_xscale("log")
    ax.set_xlim(1, tau_max)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"time ratio $\tau$ to the fastest solver")
    ax.set_ylabel("fraction of problems solved")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)


def fmt_time(row):
    """Table cell: time in seconds; the achieved error in brackets if it misses TAU; else a dash."""
    if row is None or row["status"] != "ok":
        return "--"
    if not row["success"]:
        mant, expo = f"{row['relerr']:.0e}".split("e")
        return f"({mant}e{int(expo)})"
    t = row["seconds"]
    if t >= 100:
        return f"{t:.0f}"
    if t >= 10:
        return f"{t:.1f}"
    if t >= 0.1:
        return f"{t:.2f}"
    return f"{t:.3f}"


# ---------------------------------------------------------------------------
# The solvers. Each ``run(inst, time_limit) -> (x, info)``; ``applies(inst)``
# says whether the problem is within the solver's scope.
# ---------------------------------------------------------------------------

#: Relative tolerance of every iterative solver's own stopping test. At
#: kappa = 1e7 a relative residual of 1e-12 only guarantees about 1e-5 in x, so
#: the tests are set two orders tighter than the accuracy criterion needs.
SOLVER_TOL = 1e-14


def _lam_max(inst):
    """lambda_max(A) by 50 power iterations, inflated by 5 % (paid inside the timing)."""
    return 1.05 * power_iteration_lambda_max(inst.matvec, inst.n, iters=50)


def _active_set(inner_kind, patience=None):
    """Algorithm 1 with a CG or direct inner solve and patience ``q_max``.

    ``patience=None`` is the package default ``q_max = 3``; ``"n"`` sets
    ``q_max = n``, still finite, so Theorem 2 applies, but large enough that the
    batch exchange is never interrupted by the least-index fallback in practice.
    """
    def run(inst, time_limit):  # noqa: ARG001 -- killed externally at the limit
        inner = (CG(KrylovConfig(tol=SOLVER_TOL, maxit=100 * inst.n)) if inner_kind == "cg"
                 else Exact(check_conditioning=False))
        # multiplier/violation tolerance of the exchange. At kappa = 1e7 a
        # misclassified index with multiplier ~eps moves x by ~eps/lambda_min, so
        # 1e-10 max|b| left one wrong index on phillips/deriv2 (error 3e-4);
        # 1e-12 max|b| recovers the reference support at no extra cost.
        eps = 1e-12 * float(np.max(np.abs(inst.b)))
        cfg = (ActiveSetConfig(tol=eps) if patience is None
               else ActiveSetConfig(tol=eps, p_max=inst.n))
        # the direct inner solve gets the same assembled A as the other direct
        # methods (BPP, FNNLS), when the instance provides one
        op = inst.data.get("op_direct", inst.data["op"]) if inner_kind == "direct" else inst.data["op"]
        res = ActiveSetSolver(inner, cfg).solve(op, inst.b)
        return res.x, {"outer": res.outer, "inner": res.inner, "fallback": res.fallback}
    return run


def _lawson_hanson(inst, time_limit):  # noqa: ARG001
    M, d, beta = inst.data["M"], inst.data["d"], inst.data["beta"]
    n = inst.n
    stacked = np.vstack([M, np.sqrt(beta) * np.eye(n)])
    x, _ = nnls(stacked, np.concatenate([d, np.zeros(n)]), maxiter=20 * n)
    return x, {}


def _fnnls(inst, time_limit):
    r = fnnls(inst.data["A"], inst.b, time_limit=time_limit)
    return r.x, {"iters": r.iters}


def _bpp(inst, time_limit):
    r = kim_park_bpp(inst.data["A"], inst.b, time_limit=time_limit)
    if not r.converged:
        raise RuntimeError("Kim--Park BPP did not converge")
    return r.x, {"outer": r.iters}


def _mprgp(inst, time_limit):
    r = mprgp(inst.matvec, inst.b, inst.n, lam_max=_lam_max(inst), tol=SOLVER_TOL,
              maxit=10 ** 8, time_limit=time_limit)
    return r.x, {"iters": r.iters}


def _lbfgsb(inst, time_limit):
    gtol = SOLVER_TOL * float(np.max(np.abs(inst.b)))
    r = lbfgsb(inst.matvec, inst.b, inst.n, gtol=gtol, maxiter=10 ** 7, time_limit=time_limit)
    return r.x, {"iters": r.iters}


def _fista(inst, time_limit):
    r = fista(inst.matvec, inst.b, inst.n, lam_max=_lam_max(inst), tol=SOLVER_TOL,
              maxit=10 ** 8, time_limit=time_limit)
    return r.x, {"iters": r.iters}


def _qp_matrices(inst):
    A = inst.data["A"]
    P = sp.triu(sp.csc_matrix(A), format="csc")
    return P, sp.identity(inst.n, format="csc")


def _clarabel(inst, time_limit):
    P, eye = _qp_matrices(inst)
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = st.tol_feas = 1e-10
    st.max_iter = 500
    st.time_limit = float(time_limit)
    solver = clarabel.DefaultSolver(P, -inst.b, -eye, np.zeros(inst.n),
                                    [clarabel.NonnegativeConeT(inst.n)], st)
    sol = solver.solve()
    return np.maximum(np.asarray(sol.x), 0.0), {"iters": sol.iterations}


def _osqp(inst, time_limit):
    P, eye = _qp_matrices(inst)
    prob = osqp.OSQP()
    prob.setup(P, -inst.b, eye, np.zeros(inst.n), np.full(inst.n, np.inf), verbose=False,
               eps_abs=1e-10, eps_rel=1e-10, polishing=True, max_iter=10 ** 7,
               time_limit=float(time_limit))
    r = prob.solve()
    return np.maximum(np.asarray(r.x), 0.0), {"iters": r.info.iter}


def _always(inst):  # noqa: ARG001
    return True


def _dense_only(inst):
    return "M" in inst.data


#: (name, applies, run) for every solver of the comparison, in table order.
SOLVERS = [
    ("Active set + CG", _always, _active_set("cg")),
    ("Active set + direct", _always, _active_set("direct")),
    ("Active set + CG, q=n", _always, _active_set("cg", "n")),
    ("Active set + direct, q=n", _always, _active_set("direct", "n")),
    ("Kim--Park BPP", _always, _bpp),
    ("Lawson--Hanson", _dense_only, _lawson_hanson),
    ("FNNLS", _dense_only, _fnnls),
    ("MPRGP", _always, _mprgp),
    ("L-BFGS-B", _always, _lbfgsb),
    ("FISTA", _always, _fista),
    ("Clarabel", _always, _clarabel),
    ("OSQP", _always, _osqp),
]

#: Line colour and style of each solver in the profile plots.
STYLES = {
    "Active set + CG": ("#ff7f0e", "-"),
    "Active set + direct": ("#d62728", "-"),
    "Active set + CG, q=n": ("#ff7f0e", (0, (6, 2))),
    "Active set + direct, q=n": ("#d62728", (0, (6, 2))),
    "Kim--Park BPP": ("#8c564b", "--"),
    "Lawson--Hanson": ("#1f77b4", "--"),
    "FNNLS": ("#17becf", "--"),
    "MPRGP": ("#9467bd", "-."),
    "L-BFGS-B": ("#7f7f7f", "-."),
    "FISTA": ("#bcbd22", ":"),
    "Clarabel": ("#2ca02c", ":"),
    "OSQP": ("#e377c2", ":"),
}


# ---------------------------------------------------------------------------
# LaTeX macros for numbers quoted in the text
# ---------------------------------------------------------------------------


def sci(v):
    """LaTeX scientific notation with one digit, e.g. ``5\\cdot 10^{-11}``; ``--`` if missing."""
    if v is None or not np.isfinite(v):
        return "--"
    if v == 0.0:
        return "0"
    mant, expo = f"{v:.0e}".split("e")
    return f"{mant}\\cdot 10^{{{int(expo)}}}"


def pow10(v, up=True):
    """The power of ten above (or below) ``v`` in LaTeX, e.g. ``10^{-6}``."""
    if v is None or not np.isfinite(v) or v <= 0:
        return "--"
    e = int(np.ceil(np.log10(v)) if up else np.floor(np.log10(v)))
    return "1" if e == 0 else f"10^{{{e}}}"


def num(v, fmt):
    """Format a number, ``--`` if it is missing or not finite."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    return format(v, fmt)


def write_macros(fh, prefix, values):
    """Write ``\\newcommand{\\<prefix><key>}{<value>}`` for every item."""
    for key, value in values.items():
        fh.write(f"\\newcommand{{\\{prefix}{key}}}{{{value}}}\n")


def ratio_summary(rows, mine, other):
    """Compare the time of solver ``other`` with the best of the solvers ``mine``.

    Returns ``(ratios, mine_only)``: the ratios ``t_other / t_mine`` on the
    instances both solve, and the number of instances only ``mine`` solves.
    """
    by = {(r["problem"], r["param"], r["n"], r["solver"]): r for r in rows}
    ratios, mine_only = [], 0
    for key in sorted({k[:3] for k in by}):
        ok = [by[key + (s,)]["seconds"] for s in mine
              if key + (s,) in by and by[key + (s,)]["success"]]
        o = by.get(key + (other,))
        if ok and o is not None and o["success"]:
            ratios.append(o["seconds"] / min(ok))
        elif ok:
            mine_only += 1
    return np.array(ratios), mine_only
