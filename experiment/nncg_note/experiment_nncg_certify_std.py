"""Sign certification (Proposition 4) on the Regularization Tools NNLS problems.

Is the computable certification rule of Proposition 4
informative in practice? For every problem of nncg_note.problems.REGTOOLS at
two regularisation levels, Algorithm 1 runs with the CG inner solve at relative
CG tolerances from 1e-4 to 1e-14, and every outer step is checked after the fact:

* rho = ||A_FF x_F - b_F||_2 is the residual of the inner solve;
* a primal test on i in F is certified if |x_i| > rho / lambda_low;
* a dual test on i not in F is certified if |s_i| > (a_ii / lambda_low)^(1/2) rho,
  with s = A x - b.

lambda_low = beta is exact here, since A = M^T M + beta I. A certified test
provably has the outcome of the exact test, so a run whose steps are all
certified reproduces the exact trajectory. The run is also compared with
Algorithm 1 with an exact (direct) inner solve. Both use patience q_max = n,
so the comparison is not affected by the fallback. The check costs one
product with A per outer step; it needs no change to nncg, only a wrapper
that records the inner solves.

Below about 1e-10 the inexact loop can leave the exact trajectory: it may not
terminate (outer steps are capped at MAX_OUTER) or stop with a wrong result,
since its stopping test checks only the signs of x_F and s_B. The experiment
records whether the rule flags every such run.

The counts are iteration counts, independent of the machine.

Usage (from the experiment/ directory):
    uv run python -m nncg_note.experiment_nncg_certify_std

Outputs:
    tables/nncg_certify_std.csv       per problem, regularisation and CG tolerance
    tables/nncg_certify_std.tex       per CG tolerance: certified, exact trajectory, stopped, error
    tables/nncg_certify_std_defs.tex  headline numbers as \\newcommand macros
"""

from __future__ import annotations

import csv
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"  # single-threaded BLAS (set before NumPy)

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from common.util.runner import SMOKE, output_dirs  # noqa: E402
from nncg import CG, ActiveSetConfig, ActiveSetSolver, Exact, KrylovConfig  # noqa: E402
from nncg_note.experiment_nncg_std_common import num, sci, write_macros  # noqa: E402
from nncg_note.operators import FastGramOperator  # noqa: E402
from nncg_note.problems import REGTOOLS, regularised_nnls  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
GRAPHS, TABLES = output_dirs(HERE)

PROBLEMS = ["shaw", "phillips"] if SMOKE else list(REGTOOLS)
ALPHAS = [1e-5, 1e-7]
N = 128 if SMOKE else 1024
CG_TOLS = [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14]
LOOSE, TIGHT = 1e-10, 1e-14       # the package default and the benchmark tolerance
MAX_OUTER = 50 if SMOKE else 200  # cap: inexact runs below ~1e-10 may not terminate
WRONG = 1e-6                      # relative error above which a result counts as wrong
EXCHANGE_TOL = 1e-12              # times max|b|, as in the standard benchmarks


class RecordingCG(CG):
    """The CG inner solve, keeping the free set and solution of every outer step."""

    def __init__(self, *args, **kwargs):
        """As :class:`nncg.CG`; starts with an empty record."""
        super().__init__(*args, **kwargs)
        self.steps = []

    def solve(self, op, idx, rhs, x0):
        """Solve as CG does and record ``(idx, x_F, iterations)``."""
        xf, k = super().solve(op, idx, rhs, x0)
        self.steps.append((np.array(idx), np.array(xf), k))
        return xf, k


def certify(op, b, lam_low, steps):
    """Count the uncertified primal and dual tests over all recorded steps."""
    n = len(b)
    diag = np.asarray(op.diag)
    out = {"primal": 0, "primal_total": 0, "dual": 0, "dual_total": 0, "steps_certified": 0}
    for idx, xf, _ in steps:
        rho = float(np.linalg.norm(op.block_matvec(idx, idx, xf) - b[idx]))
        x = np.zeros(n)
        x[idx] = xf
        s = op.matvec(x) - b
        bound = np.setdiff1d(np.arange(n), idx)
        p = int(np.sum(np.abs(xf) <= rho / lam_low))
        d = int(np.sum(np.abs(s[bound]) <= np.sqrt(diag[bound] / lam_low) * rho))
        out["primal"] += p
        out["primal_total"] += len(idx)
        out["dual"] += d
        out["dual_total"] += len(bound)
        out["steps_certified"] += int(p + d == 0)
    return out


def stopped_at_sign_tests(op, b, res, tol):
    """Whether the final iterate passes the primal and dual sign tests of Algorithm 1.

    This is the loop's own stopping test: the run stopped before the outer cap.
    It is not ``res.converged``. Since nncg 0.6.0, ``converged`` also requires a
    small natural residual, so a loose inner solve that stops on the signs is
    reported as unconverged. That verdict is recorded separately in the CSV.
    """
    s = op.matvec(res.x) - b
    return not (np.any(res.free & (res.x < -tol)) or np.any(~res.free & (s < -tol)))


def run_case(name, alpha):
    """One problem and regularisation level: exact run plus one run per CG tolerance."""
    M, d, beta, _ = regularised_nnls(name, N, alpha=alpha)
    b = M.T @ d
    op = FastGramOperator(M, beta)
    cfg = ActiveSetConfig(tol=EXCHANGE_TOL * float(np.max(np.abs(b))), p_max=N, track=True,
                          max_outer=MAX_OUTER)
    exact = ActiveSetSolver(Exact(check_conditioning=False), cfg).solve(op, b)
    scale = float(np.max(np.abs(exact.x)))
    rows = []
    for tol in CG_TOLS:
        inner = RecordingCG(KrylovConfig(tol=tol, maxit=100 * N))
        res = ActiveSetSolver(inner, cfg).solve(op, b)
        cert = certify(op, b, beta, inner.steps)
        rows.append({"problem": name, "alpha": alpha, "tol": tol, "outer": res.outer,
                     "cg_iters": sum(k for *_, k in inner.steps),
                     "same": [tuple(f) for f in res.traj] == [tuple(f) for f in exact.traj],
                     "stopped": stopped_at_sign_tests(op, b, res, cfg.tol),
                     "converged": bool(res.converged),
                     "residual": float(res.residual),
                     "err": float(np.max(np.abs(res.x - exact.x))) / scale,
                     **cert})
    return rows


def exponent(v):
    """``10^{-7}`` for 1e-7."""
    return f"10^{{{int(round(np.log10(v)))}}}"


def write_outputs(rows):
    """The per-tolerance table, the CSV and the macros quoted in the text."""
    loose, tight = LOOSE, TIGHT
    with open(TABLES / "nncg_certify_std.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def is_flagged(r):
        return r["steps_certified"] < r["outer"]

    with open(TABLES / "nncg_certify_std.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_certify_std.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n")
        fh.write("$\\varepsilon_{\\mathrm{cg}}$ & all steps certified & exact trajectory "
                 "& stopped & stopped wrongly & largest error & CG it. \\\\\n\\midrule\n")
        for tol in CG_TOLS:
            rs = [r for r in rows if r["tol"] == tol]
            stopped = [r for r in rs if r["stopped"]]
            wrong = [r for r in stopped if r["err"] > WRONG]
            err = f"${sci(max(r['err'] for r in stopped))}$" if stopped else "--"
            fh.write(f"${exponent(tol)}$ & {sum(r['steps_certified'] == r['outer'] for r in rs)} & "
                     f"{sum(r['same'] for r in rs)} & {len(stopped)} & {len(wrong)} & "
                     f"{err} & {sum(r['cg_iters'] for r in rs)} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    def at(tol):
        return [r for r in rows if r["tol"] == tol]

    tests = sum(r["primal_total"] + r["dual_total"] for r in at(tight))
    deviating = [r for r in at(loose) if not r["same"]]
    flagged = [r for r in deviating if r["steps_certified"] < r["outer"]]
    cost = [t["cg_iters"] / lo["cg_iters"] for lo, t in zip(at(loose), at(tight))
            if lo["cg_iters"] > 0]
    dual_frac = [r["dual"] / r["dual_total"] for r in at(loose)
                 if r["alpha"] == min(ALPHAS) and r["dual_total"] > 0]
    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    k, m = len(flagged), len(deviating)
    if m == 0:
        deviate_text = "no run leaves it"
    elif m == 1:
        deviate_text = ("the one run that leaves it is flagged" if k == 1
                        else "the one run that leaves it is not flagged")
    else:
        deviate_text = (f"all {words.get(m, m)} runs that leave it are flagged" if k == m
                        else f"{k} of the {m} runs that leave it are flagged")
    with open(TABLES / "nncg_certify_std_defs.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_certify_std.py -- do not edit by hand.\n")
        write_macros(fh, "nncgCertStd", {
            "N": N, "Cases": len(at(tight)),
            "LooseTol": exponent(loose), "TightTol": exponent(tight),
            "TightAllCert": sum(r["steps_certified"] == r["outer"] for r in at(tight)),
            "TightUncert": sum(r["primal"] + r["dual"] for r in at(tight)),
            "TightTests": tests,
            "TightSame": sum(r["same"] for r in at(tight)),
            "LooseSame": sum(r["same"] for r in at(loose)),
            "LooseDeviate": len(deviating),
            "LooseDeviateFlagged": len(flagged),
            "LooseDeviateText": deviate_text,
            "LooseAllCert": sum(r["steps_certified"] == r["outer"] for r in at(loose)),
            "LooseDualUncertMax": num(100 * max(dual_frac), ".0f") if dual_frac else "--",
            "CostMed": num(float(np.median(cost)), ".1f") if cost else "--",
            "CostMax": num(float(np.max(cost)), ".1f") if cost else "--",
        })
        looser = [r for r in rows if r["tol"] > loose]
        wrong = [r for r in rows if r["stopped"] and r["err"] > WRONG]
        same_wrong = [r for r in wrong if r["same"]]
        write_macros(fh, "nncgCertStd", {
            "Runs": len(rows), "Tols": len(CG_TOLS), "TolLoosest": exponent(max(CG_TOLS)),
            "Cap": MAX_OUTER, "Wrong": exponent(WRONG),
            "CapHits": sum(not r["stopped"] for r in rows),
            "WrongStops": len(wrong),
            "WrongErrMax": sci(max((r["err"] for r in wrong), default=float("nan"))),
            "WrongStopsSame": len(same_wrong),
            "LooserDeviate": sum(not r["same"] for r in looser),
            "LooserRuns": len(looser),
            "DeviateUnflagged": sum((not r["same"]) and not is_flagged(r) for r in rows),
            "CertNotSame": sum((r["steps_certified"] == r["outer"]) and not r["same"]
                               for r in rows),
        })


def main():
    """Run every case, print a summary, write the outputs."""
    rows = []
    for name in PROBLEMS:
        for alpha in ALPHAS:
            for r in run_case(name, alpha):
                rows.append(r)
                print(f"{name:9} alpha={alpha:.0e} cg_tol={r['tol']:.0e}: t={r['outer']:3d} "
                      f"stopped={r['stopped']} err={r['err']:.1e} "
                      f"uncertified {r['primal']}+{r['dual']} of "
                      f"{r['primal_total'] + r['dual_total']}, all-certified steps "
                      f"{r['steps_certified']}/{r['outer']}, CG its {r['cg_iters']}, "
                      f"same as exact: {r['same']}", flush=True)
    write_outputs(rows)
    print(f"Saved {TABLES / 'nncg_certify_std.tex'}, {TABLES / 'nncg_certify_std_defs.tex'}")


if __name__ == "__main__":
    main()
