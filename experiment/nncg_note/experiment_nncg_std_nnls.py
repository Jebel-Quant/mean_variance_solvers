"""Standard NNLS benchmark: Hansen's Regularization Tools problems.

Six first-kind Fredholm problems from Regularization Tools (shaw, phillips,
gravity, foxgood, baart, deriv2), each with relative data noise 1e-3 and a
Tikhonov term, at n = 256, 1024, 4096 and two regularisation levels:

    min_{x >= 0} 1/2 ||M x - d||^2 + beta/2 ||x||^2,  beta = alpha ||M||_2^2,

so kappa(A) = 1 + 1/alpha for A = M^T M + beta I. Noise makes the
unconstrained solution oscillate, so the bound is active on a problem-dependent
fraction of the components; the optimal supports are not planted.

Ten solvers (see experiment_nncg_std_common.SOLVERS). The matrix-free methods
(active set + CG, MPRGP, L-BFGS-B, FISTA) apply A as v -> M^T (M v) + beta v.
Lawson--Hanson works on the stacked factor [M; sqrt(beta) I]. FNNLS, Kim--Park
and the direct active set use the cross-product matrix A, and Clarabel and OSQP
the QP with P = A; forming A is not included in their times.

Usage (from the experiment/ directory):
    uv run python -m nncg_note.experiment_nncg_std_nnls            # run + render
    uv run python -m nncg_note.experiment_nncg_std_nnls --render   # render from CSV

Outputs:
    tables/nncg_std_nnls.csv        one row per (instance, solver)
    tables/nncg_std_nnls.tex        times at the largest n (booktabs)
    tables/nncg_std_nnls_defs.tex   headline numbers as \\newcommand macros
    graphs/nncg_std_nnls_profile.pdf  Dolan--Moré performance profile
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"  # single-threaded BLAS for every solver (set before NumPy)

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from cvx.linalg import DenseOperator  # noqa: E402

from common.util.runner import SMOKE, output_dirs  # noqa: E402
from nncg_note.experiment_nncg_std_common import (  # noqa: E402
    REFERENCE_ORDER, SOLVERS, STYLES, TAU, Instance, fmt_time, num, plot_profile, pow10,
    ratio_summary, read_csv, run_family, sci, write_csv, write_macros,
)
from nncg import ActiveSetConfig, ActiveSetSolver, Exact  # noqa: E402
from nncg_note.baselines_nnls import kim_park_bpp  # noqa: E402
from nncg_note.benchmark import natural_residual, relative_error  # noqa: E402
from nncg_note.operators import FastGramOperator  # noqa: E402
from nncg_note.problems import REGTOOLS, regularised_nnls  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
GRAPHS, TABLES = output_dirs(HERE)
CSV = TABLES / "nncg_std_nnls.csv"


def _shard():
    """``--shard k/K`` -> (k, K); (0, 1) without the flag."""
    for arg in sys.argv[1:]:
        if arg.startswith("--shard="):
            k, total = arg.split("=", 1)[1].split("/")
            return int(k), int(total)
    return 0, 1


def _only():
    """``--only=word``: rerun only the solvers whose name contains ``word``."""
    return next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--only=")), None)


def _rows():
    """Rows of the full CSV, or of all shard CSVs merged when the run was sharded.

    Rows in ``nncg_std_nnls_override*.csv`` (written by ``--only``) replace the
    rows of the same instance and solver.
    """
    parts = sorted(TABLES.glob("nncg_std_nnls_part*.csv"))
    rows = [r for p in parts for r in read_csv(p)] if parts else read_csv(CSV)
    over = {(r["problem"], r["param"], r["n"], r["solver"]): r
            for p in sorted(TABLES.glob("nncg_std_nnls_override*.csv")) for r in read_csv(p)}
    return [over.get((r["problem"], r["param"], r["n"], r["solver"]), r) for r in rows]

mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9,
                     "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "figure.dpi": 150})

PROBLEMS = ["shaw", "gravity"] if SMOKE else list(REGTOOLS)
ALPHAS = [1e-5] if SMOKE else [1e-5, 1e-7]
SIZES = [64, 128] if SMOKE else [256, 1024, 4096]
TIME_LIMIT = 20.0 if SMOKE else 300.0


def alpha_label(alpha):
    """LaTeX label of a regularisation level, e.g. 10^{-5}."""
    return f"10^{{{int(round(np.log10(alpha)))}}}"


def build(name, alpha):
    """Return ``n -> Instance`` for one problem and regularisation level."""
    def make(n):
        if name == "phillips":
            n = 4 * (n // 4)
        M, d, beta, _ = regularised_nnls(name, n, alpha=alpha)
        A = M.T @ M + beta * np.eye(n)
        return Instance(problem=name, param=alpha_label(alpha), n=n, b=M.T @ d,
                        matvec=lambda v: M.T @ (M @ v) + beta * v,
                        data={"M": M, "d": d, "beta": beta, "A": A,
                              "op": FastGramOperator(M, beta), "op_direct": DenseOperator(A)})
    return make


def run():
    """Run the sweep and write the CSV."""
    k, total = _shard()
    groups = [(f"{p} alpha={a:.0e}", SIZES, build(p, a)) for p in PROBLEMS[k::total] for a in ALPHAS]
    only = _only()
    csv_path = CSV if total == 1 else TABLES / f"nncg_std_nnls_part{k}.csv"
    solvers = SOLVERS
    if only is not None:   # selected solvers plus the reference, rows of the selected only
        solvers = [s for s in SOLVERS if only in s[0] or s[0] == REFERENCE_ORDER[0]]
        csv_path = TABLES / f"nncg_std_nnls_override{k}.csv"
    print("=" * 78)
    print(f"Standard NNLS benchmark: {len(groups)} problem groups x sizes {SIZES}, "
          f"time limit {TIME_LIMIT:.0f}s, success: rel. error <= {TAU:.0e}")
    print("=" * 78)
    rows = run_family(groups, solvers, TIME_LIMIT, csv_path, log=lambda s: print(s, flush=True))
    if only is not None:
        write_csv([r for r in rows if only in r["solver"]], csv_path)


SHORT = {"Active set + CG": "AS+CG", "Active set + direct": "AS+dir",
         "Active set + CG, q=n": "AS+CG$^n$", "Active set + direct, q=n": "AS+dir$^n$",
         "Kim--Park BPP": "BPP", "Lawson--Hanson": "LH", "FNNLS": "FNNLS",
         "MPRGP": "MPRGP", "L-BFGS-B": "L-BFGS-B", "FISTA": "FISTA",
         "Clarabel": "Clarabel", "OSQP": "OSQP"}


# ---------------------------------------------------------------------------
# numbers quoted in the text of Section 6.6 (written as macros, never by hand)
# ---------------------------------------------------------------------------

FULL_SUPPORT = ("shaw", "foxgood", "baart")      # nearly full optimal supports
BOUND_HEAVY = ("phillips", "deriv2")             # many bound indices at alpha = 1e-7
AS_CG = ("Active set + CG", "Active set + CG, q=n")
AS_ALL = AS_CG + ("Active set + direct", "Active set + direct, q=n")
PATIENCE_CASE = ("phillips", 1e-7, 1024)         # where the default patience stalls


def _secs(row):
    """Seconds of a successful run, inf otherwise."""
    return row["seconds"] if row is not None and row["success"] else np.inf


def _fallbacks(row):
    """Least-index fallback steps of a run (0 when not recorded)."""
    return int(row["fallback"]) if row is not None and str(row["fallback"]) not in ("", "nan") else 0


def tolerance_example(name="deriv2", n=1024, alpha=1e-7, factor=1e-10):
    """A point with a tiny natural residual that is still far from the solution.

    Algorithm 1 with the exchange tolerance ``factor * max|b|`` misclassifies a
    single index at kappa = 1e7; returns the macros quoted in the protocol.
    """
    M, d, beta, _ = regularised_nnls(name, n, alpha=alpha)
    A = M.T @ M + beta * np.eye(n)
    b = M.T @ d
    bmax = float(np.max(np.abs(b)))
    ref = kim_park_bpp(A, b).x
    cfg = ActiveSetConfig(tol=factor * bmax, p_max=n)
    x = ActiveSetSolver(Exact(check_conditioning=False), cfg).solve(DenseOperator(A), b).x
    return {"ExProblem": name, "ExN": n, "ExAlpha": alpha_label(alpha),
            "ExTol": pow10(factor),
            "ExResid": sci(natural_residual(lambda v: A @ v, b, x) / bmax),
            "ExErr": sci(relative_error(x, ref))}


def text_numbers(rows, nmax):
    """Every number the text quotes about this benchmark, as macro values."""
    by = {(r["problem"], r["param"], r["n"], r["solver"]): r for r in rows}
    inst = sorted({(r["problem"], r["param"], r["n"]) for r in rows})
    top = [(p, a) for p, a, n in inst if n == nmax]
    out = {}

    wins = {"AS": 0, "BPP": 0}
    for k in inst:
        cand = [r for r in rows if (r["problem"], r["param"], r["n"]) == k and r["success"]]
        if cand:
            w = min(cand, key=lambda r: r["seconds"])["solver"]
            key = "AS" if w in AS_ALL else "BPP" if w == "Kim--Park BPP" else "other"
            wins[key] = wins.get(key, 0) + 1
    out["FastestAS"] = wins["AS"]

    short = [r["relerr"] for r in rows
             if r["solver"] in ("Clarabel", "L-BFGS-B") and r["status"] == "ok"
             and not r["success"]]
    out["ShortErrMin"] = pow10(min(short), up=False) if short else "--"
    out["ShortErrMax"] = pow10(max(short)) if short else "--"

    full = [_secs(by.get((p, a, nmax, "Kim--Park BPP")))
            / min(_secs(by.get((p, a, nmax, s))) for s in AS_CG)
            for p, a in top if p in FULL_SUPPORT]
    full = [x for x in full if np.isfinite(x) and x > 0]
    out["FullSpeedMin"] = num(min(full), ".1f") if full else "--"
    out["FullSpeedMax"] = num(max(full), ".1f") if full else "--"

    slow = [min(_secs(by.get((p, a, nmax, s))) for s in AS_ALL)
            / _secs(by.get((p, a, nmax, "Kim--Park BPP"))) for p, a in top]
    slow = [x for x in slow if np.isfinite(x) and x > 0]
    out["BppSpeedMax"] = num(max(slow), ".1f") if slow else "--"

    per = [int(r["inner"]) / int(r["outer"]) for p in BOUND_HEAVY
           if (r := by.get((p, alpha_label(1e-7), nmax, "Active set + CG, q=n"))) is not None
           and r["success"]]
    out["CgPerStepMin"] = num(min(per), ".0f") if per else "--"
    out["CgPerStepMax"] = num(max(per), ".0f") if per else "--"

    cand = [r for s in SOLVERS if (r := by.get(("phillips", alpha_label(1e-7), nmax, s[0])))
            is not None and r["success"]]
    out["PhilFastest"] = SHORT[min(cand, key=lambda r: r["seconds"])["solver"]] if cand else "--"

    p, a, n = PATIENCE_CASE
    d = by.get((p, alpha_label(a), n, "Active set + CG"))
    q = by.get((p, alpha_label(a), n, "Active set + CG, q=n"))
    out.update(PatProblem=p, PatAlpha=alpha_label(a), PatN=n,
               PatOuter=d["outer"] if d is not None and d["success"] else "--",
               PatFallback=_fallbacks(d), PatTime=num(_secs(d), ".0f"),
               PatOuterN=q["outer"] if q is not None and q["success"] else "--",
               PatTimeN=num(_secs(q), ".0f"))
    out["FallbackInst"] = sum(1 for r in rows
                              if r["solver"] == "Active set + CG" and _fallbacks(r) > 0)
    for other, key in (("FISTA", "Fista"), ("MPRGP", "Mprgp")):
        ratios, cg_only = ratio_summary(rows, AS_CG, other)
        out[f"{key}OverCgMed"] = num(float(np.median(ratios)), ".0f" if key == "Fista" else ".1f") \
            if ratios.size else "--"
        out[f"{key}OverCgMin"] = num(float(ratios.min()), ".0f") if ratios.size else "--"
        out[f"{key}OverCgMax"] = num(float(ratios.max()), ".0f") if ratios.size else "--"
        out[f"{key}CgOnly"] = cg_only
    out.update(tolerance_example())
    return out


def render():
    """Write the table, the macros and the profile from the CSV."""
    rows = _rows()
    names = [s[0] for s in SOLVERS]

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    plot_profile(ax, rows, names, STYLES, "Regularization Tools NNLS")
    ax.legend(loc="lower right", framealpha=0.9, ncol=2)
    fig.tight_layout(pad=1.0)
    fig.savefig(GRAPHS / "nncg_std_nnls_profile.pdf", bbox_inches="tight")
    fig.savefig(GRAPHS / "nncg_std_nnls_profile.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    nmax = max(r["n"] for r in rows)
    by = {(r["problem"], r["param"], r["n"], r["solver"]): r for r in rows}
    keys = sorted({(r["problem"], r["param"]) for r in rows if r["n"] == nmax},
                  key=lambda k: (PROBLEMS.index(k[0]) if k[0] in PROBLEMS else 99, k[1]))
    with open(TABLES / "nncg_std_nnls.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_std_nnls.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{@{}ll" + "r" * (2 + len(names)) + "@{}}\n\\toprule\n")
        fh.write("problem & $\\alpha$ & supp. & $t$ & "
                 + " & ".join(SHORT[s] for s in names) + " \\\\\n\\midrule\n")
        for prob, par in keys:
            first = by.get((prob, par, nmax, "Active set + direct, q=n"))
            ref = next(r for s in names if (r := by.get((prob, par, nmax, s))) is not None)
            outer = first["outer"] if first is not None and first["success"] else "--"
            cells = [fmt_time(by.get((prob, par, nmax, s))) for s in names]
            fh.write(f"\\texttt{{{prob}}} & ${par}$ & {100 * ref['support']:.0f}\\% & {outer} & "
                     + " & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    inst = sorted({(r["problem"], r["param"], r["n"]) for r in rows})
    solved = {s: sum(1 for r in rows if r["solver"] == s and r["success"]) for s in names}
    ascg = [r for r in rows if r["solver"] == "Active set + CG"]
    outers = [int(r["outer"]) for r in ascg if r["success"]]
    fastest = {s: 0 for s in names}
    for k in inst:
        cand = [r for r in rows if (r["problem"], r["param"], r["n"]) == k and r["success"]]
        if cand:
            fastest[min(cand, key=lambda r: r["seconds"])["solver"]] += 1
    supports = [r["support"] for r in ascg]
    with open(TABLES / "nncg_std_nnls_defs.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_std_nnls.py -- do not edit by hand.\n")
        fh.write(f"\\newcommand{{\\nncgStdNnlsInst}}{{{len(inst)}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdNnlsNmax}}{{{nmax}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdNnlsLimit}}{{{TIME_LIMIT:.0f}}}\n")
        ref_res = max(float(r["ref_resid"]) for r in rows)
        fh.write(f"\\newcommand{{\\nncgStdNnlsRefRes}}{{10^{{{int(np.ceil(np.log10(ref_res)))}}}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdNnlsSuppMin}}{{{100 * min(supports):.0f}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdNnlsSuppMax}}{{{100 * max(supports):.0f}}}\n")
        if outers:
            fh.write(f"\\newcommand{{\\nncgStdNnlsOuterMax}}{{{max(outers)}}}\n")
            fh.write(f"\\newcommand{{\\nncgStdNnlsOuterMed}}{{{int(np.median(outers))}}}\n")
        for s in names:
            key = "".join(ch for ch in SHORT[s].replace("$^n$", "N") if ch.isalpha())
            fh.write(f"\\newcommand{{\\nncgStdNnlsSolved{key}}}{{{solved[s]}}}\n")
            fh.write(f"\\newcommand{{\\nncgStdNnlsFastest{key}}}{{{fastest[s]}}}\n")
    with open(TABLES / "nncg_std_nnls_defs.tex", "a") as fh:
        write_macros(fh, "nncgStdNnls", text_numbers(rows, nmax))
    print(f"Saved {TABLES / 'nncg_std_nnls.tex'}, {TABLES / 'nncg_std_nnls_defs.tex'}, "
          f"{GRAPHS / 'nncg_std_nnls_profile.pdf'}")
    print("solved: " + ", ".join(f"{SHORT[s]} {solved[s]}/{len(inst)}" for s in names))
    print("fastest: " + ", ".join(f"{SHORT[s]} {fastest[s]}" for s in names))


if __name__ == "__main__":
    if "--render" not in sys.argv:
        run()
    if not any(a.startswith("--shard=") for a in sys.argv):
        render()
