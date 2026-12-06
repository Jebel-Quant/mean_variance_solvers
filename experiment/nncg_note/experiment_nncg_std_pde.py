"""Bound-constrained QP benchmark: obstacle and journal bearing problems.

Elliptic variational inequalities of the More--Toraldo / MINPACK-2 collection,
discretised by five-point finite differences (nncg_note.problems.PDE_QPS):

* the obstacle problem with the MINPACK-2 lower obstacle at three loads,
  c = 1, -50, -200, whose optimal free sets cover about 96 %, 60 % and 9 % of
  the nodes (dense to sparse supports);
* the journal bearing problem at eccentricities 0.1 and 0.5 (natively x >= 0).

Grids of 32^2 ... 512^2 interior nodes (n up to 262144). A is a sparse
symmetric M-matrix, the setting of Remark 1. The figure records how the number
of outer steps grows with the mesh, with the default patience q_max = 3 and
with q_max = n.

Eight solvers: the two active-set variants (CG inner solve on the sparse
operator; sparse-LU inner solve), Kim--Park BPP (sparse LU), MPRGP, L-BFGS-B,
FISTA, Clarabel and OSQP. Lawson--Hanson and FNNLS are dense methods and are
not run here.

Usage (from the experiment/ directory):
    uv run python -m nncg_note.experiment_nncg_std_pde            # run + render
    uv run python -m nncg_note.experiment_nncg_std_pde --render   # render from CSV

Outputs:
    tables/nncg_std_pde.csv          one row per (instance, solver)
    tables/nncg_std_pde.tex          times at the largest grid (booktabs)
    tables/nncg_std_pde_defs.tex     headline numbers as \\newcommand macros
    graphs/nncg_std_pde_profile.pdf  performance profile, time vs n, outer steps vs n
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

from common.util.runner import SMOKE, output_dirs  # noqa: E402
from nncg import ActiveSetConfig, ActiveSetSolver, Exact  # noqa: E402
from nncg_note.experiment_nncg_std_common import (  # noqa: E402
    SOLVERS, STYLES, TAU, Instance, fmt_time, num, plot_profile, ratio_summary, read_csv,
    run_family, write_macros,
)
from nncg_note.problems import PDE_QPS, journal_bearing  # noqa: E402
from nncg_note.sparse_operator import SparseOperator  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
GRAPHS, TABLES = output_dirs(HERE)
CSV = TABLES / "nncg_std_pde.csv"


def _shard():
    """``--shard k/K`` -> (k, K); (0, 1) without the flag."""
    for arg in sys.argv[1:]:
        if arg.startswith("--shard="):
            k, total = arg.split("=", 1)[1].split("/")
            return int(k), int(total)
    return 0, 1


def _rows():
    """Rows of the full CSV, or of all shard CSVs merged when the run was sharded."""
    parts = sorted(TABLES.glob("nncg_std_pde_part*.csv"))
    return [r for p in parts for r in read_csv(p)] if parts else read_csv(CSV)

mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9,
                     "axes.titlesize": 9, "legend.fontsize": 7, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "figure.dpi": 150})

PROBLEMS = ["obstacle (c=-50)", "bearing (e=0.1)"] if SMOKE else list(PDE_QPS)
GRIDS = [16, 32] if SMOKE else [32, 64, 128, 256, 512]
TIME_LIMIT = 20.0 if SMOKE else 300.0
SCALING_PROBLEM = "obstacle (c=-50)"
PDE_SOLVERS = [s for s in SOLVERS if s[0] not in ("Lawson--Hanson", "FNNLS")]


OUTER_SOLVER = "Active set + direct, q=n"   # outer counts are reported for this variant


def _outer(row):
    """Outer steps of a successful run, NaN otherwise."""
    return int(row["outer"]) if row is not None and row["success"] else np.nan


def split(name):
    """``"obstacle (c=-50)" -> ("obstacle", "c=-50")``."""
    prob, par = name.split(" (")
    return prob, par.rstrip(")")


def build(name):
    """Return ``nx -> Instance`` for one PDE problem (n = nx^2)."""
    gen, kwargs = PDE_QPS[name]

    def make(nx):
        A, b, _ = gen(nx, **kwargs)
        prob, par = split(name)
        return Instance(problem=prob, param=par, n=nx * nx, b=b, matvec=lambda v: A @ v,
                        data={"A": A, "op": SparseOperator(A)})
    return make


def run():
    """Run the sweep and write the CSV."""
    k, total = _shard()
    groups = [(name, GRIDS, build(name)) for name in PROBLEMS[k::total]]
    csv_path = CSV if total == 1 else TABLES / f"nncg_std_pde_part{k}.csv"
    print("=" * 78)
    print(f"PDE bound-constrained QP benchmark: {len(groups)} problems x grids {GRIDS}, "
          f"time limit {TIME_LIMIT:.0f}s, success: rel. error <= {TAU:.0e}")
    print("=" * 78)
    run_family(groups, PDE_SOLVERS, TIME_LIMIT, csv_path, log=lambda s: print(s, flush=True))


SHORT = {"Active set + CG": "AS+CG", "Active set + direct": "AS+dir",
         "Active set + CG, q=n": "AS+CG$^n$", "Active set + direct, q=n": "AS+dir$^n$",
         "Kim--Park BPP": "BPP", "MPRGP": "MPRGP", "L-BFGS-B": "L-BFGS-B",
         "FISTA": "FISTA", "Clarabel": "Clarabel", "OSQP": "OSQP"}


# ---------------------------------------------------------------------------
# numbers quoted in the text of Section 6.6 and Remark 1 (macros, never by hand)
# ---------------------------------------------------------------------------

LOAD_KEY = {"c=1": "One", "c=-50": "Fifty", "c=-200": "TwoHundred"}
SPARSE_CASE = ("obstacle", "c=-200")             # the sparse-support obstacle problem
PATIENCE_BEARING = ("bearing", "e=0.1", 128)     # bearing problem, grid n_x = 128


def _secs(row):
    """Seconds of a successful run, inf otherwise."""
    return row["seconds"] if row is not None and row["success"] else np.inf


def _field(row, key):
    """A recorded integer field of a successful run, ``--`` otherwise."""
    return row[key] if row is not None and row["success"] and str(row[key]) != "" else "--"


def grid_line_trace(nx=128, ecc=0.1, keep=0.8):
    """Follow the batch path (q_max = n) on the bearing problem and count stalls.

    Returns the number of outer steps after the first on which the number of
    violators is still at least ``keep * nx``: the free set grows by about one
    grid line per step, so the count the guard watches barely moves.
    """
    A, b, _ = journal_bearing(nx, ecc=ecc)
    n = nx * nx
    tol = 1e-12 * float(np.max(np.abs(b)))
    op = SparseOperator(A)
    res = ActiveSetSolver(Exact(check_conditioning=False),
                          ActiveSetConfig(tol=tol, p_max=n, track=True)).solve(op, b)
    counts = []
    for free_set in res.traj:
        idx = np.asarray(free_set, dtype=int)
        x = np.zeros(n)
        if idx.size:
            x[idx] = op.solve_free(idx, b[idx])
        free = np.zeros(n, dtype=bool)
        free[idx] = True
        g = A @ x - b
        counts.append(int(np.sum(x[idx] < -tol) + np.sum(~free & (g < -tol))))
    return {"LineNx": nx, "LineOuter": res.outer,
            "LineSteps": sum(1 for c in counts[1:] if c >= keep * nx)}


def text_numbers(rows, sizes):
    """Every number the text quotes about this benchmark, as macro values."""
    by = {(r["problem"], r["param"], r["n"], r["solver"]): r for r in rows}
    out = {}

    def top(prob, par):
        """Largest n of a problem with a reference solution."""
        ns = [n for n in sizes if any((prob, par, n, s[0]) in by for s in PDE_SOLVERS)]
        return max(ns) if ns else None

    for par, key in LOAD_KEY.items():
        n = top("obstacle", par)
        ref = next((r for s in PDE_SOLVERS if (r := by.get(("obstacle", par, n, s[0])))), None)
        out[f"Free{key}"] = num(100 * ref["support"], ".0f") if ref is not None else "--"

    prob, par = SPARSE_CASE
    n = top(prob, par)
    mine = by.get((prob, par, n, OUTER_SOLVER))
    others = [r for s in PDE_SOLVERS if not s[0].startswith("Active")
              and (r := by.get((prob, par, n, s[0]))) is not None and r["success"]]
    best = min(others, key=lambda r: r["seconds"]) if others else None
    out.update(SparseNx=num(n ** 0.5 if n else None, ".0f"),
               SparseTime=num(_secs(mine), ".0f"),
               SparseNext=SHORT[best["solver"]] if best else "--",
               SparseNextTime=num(_secs(best), ".0f"))

    prob, par, nx = PATIENCE_BEARING
    d = by.get((prob, par, nx * nx, "Active set + direct"))
    q = by.get((prob, par, nx * nx, OUTER_SOLVER))
    out.update(PatBearNx=nx, PatBearOuter=_field(d, "outer"),
               PatBearFallback=_field(d, "fallback"), PatBearOuterN=_field(q, "outer"))

    prob, par = SPARSE_CASE
    n = top(prob, par)
    d = by.get((prob, par, n, "Active set + direct"))
    q = by.get((prob, par, n, OUTER_SOLVER))
    out.update(PatObsOuter=_field(d, "outer"), PatObsFallback=_field(d, "fallback"),
               PatObsTime=num(_secs(d), ".0f"), PatObsOuterN=_field(q, "outer"),
               PatObsTimeN=num(_secs(q), ".0f"))

    ratios = [_secs(by.get((p, a, n, "Active set + CG, q=n"))) / _secs(r)
              for (p, a, n, s), r in by.items()
              if s == OUTER_SOLVER and n >= 256 * 256 and r["success"]]
    ratios = [x for x in ratios if np.isfinite(x)]
    out["CgSlowMax"] = num(max(ratios), ".0f") if ratios else "--"
    for other, key in (("FISTA", "Fista"), ("MPRGP", "Mprgp")):
        ratios, _ = ratio_summary(rows, ("Active set + CG, q=n",), other)
        out[f"CgOver{key}Med"] = num(float(np.median(1.0 / ratios)), ".1f") if ratios.size else "--"
    out.update(grid_line_trace())
    return out


def render():
    """Write the table, the macros and the three-panel figure from the CSV."""
    rows = _rows()
    names = [s[0] for s in PDE_SOLVERS]
    by = {(r["problem"], r["param"], r["n"], r["solver"]): r for r in rows}
    groups = sorted({(r["problem"], r["param"]) for r in rows},
                    key=lambda k: PROBLEMS.index(f"{k[0]} ({k[1]})")
                    if f"{k[0]} ({k[1]})" in PROBLEMS else 99)
    sizes = sorted({r["n"] for r in rows})

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.3))
    plot_profile(axes[0], rows, names, STYLES, "Obstacle and journal bearing QPs")
    axes[0].legend(loc="lower right", framealpha=0.9, ncol=2)
    sp_prob, sp_par = split(SCALING_PROBLEM)
    for s in names:
        ts = [by[(sp_prob, sp_par, n, s)]["seconds"]
              if (sp_prob, sp_par, n, s) in by and by[(sp_prob, sp_par, n, s)]["success"]
              else np.nan for n in sizes]
        color, ls = STYLES[s]
        axes[1].plot(sizes, ts, marker="o", markersize=3, color=color, linestyle=ls, label=s)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("problem size $n$")
    axes[1].set_ylabel("wall-clock time (s)")
    axes[1].set_title(f"{sp_prob}, ${sp_par.replace('c=', 'c = ')}$")
    axes[1].grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)
    for i, (prob, par) in enumerate(groups):
        color = f"C{i}"
        for solver, ls, mk, tag in ((OUTER_SOLVER, "-", "s", "$q_{\\max}=n$"),
                                    ("Active set + direct", ":", "x", "$q_{\\max}=3$")):
            ts = [_outer(by.get((prob, par, n, solver))) for n in sizes]
            axes[2].plot(sizes, ts, marker=mk, markersize=3, color=color, linestyle=ls,
                         label=f"{prob}, {par}" if ls == "-" else None)
    axes[2].plot([], [], color="k", linestyle="-", label="$q_{\\max}=n$")
    axes[2].plot([], [], color="k", linestyle=":", marker="x", label="$q_{\\max}=3$")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("problem size $n$")
    axes[2].set_ylabel("outer steps $t$")
    axes[2].set_title("Outer steps against mesh size")
    axes[2].legend(framealpha=0.9)
    axes[2].grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.7)
    fig.tight_layout(pad=1.0)
    fig.savefig(GRAPHS / "nncg_std_pde_profile.pdf", bbox_inches="tight")
    fig.savefig(GRAPHS / "nncg_std_pde_profile.png", bbox_inches="tight", dpi=150)
    plt.close(fig)

    nmax = max(sizes)
    with open(TABLES / "nncg_std_pde.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_std_pde.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{@{}llr" + "r" * (2 + len(names)) + "@{}}\n\\toprule\n")
        fh.write("problem & param. & $n_x$ & free & $t$ & "
                 + " & ".join(SHORT[s] for s in names) + " \\\\\n\\midrule\n")
        for prob, par in groups:
            n_top = max(n for n in sizes if any((prob, par, n, s) in by for s in names))
            ref = next(r for s in names if (r := by.get((prob, par, n_top, s))) is not None)
            outer = _outer(by.get((prob, par, n_top, OUTER_SOLVER)))
            cells = [fmt_time(by.get((prob, par, n_top, s))) for s in names]
            par_tex = par.replace("e=", "\\varepsilon=")
            fh.write(f"{prob} & ${par_tex}$ & {int(round(n_top ** 0.5))} & "
                     f"{100 * ref['support']:.0f}\\% & "
                     f"{'--' if np.isnan(outer) else int(outer)} & "
                     + " & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    inst = sorted({(r["problem"], r["param"], r["n"]) for r in rows})
    solved = {s: sum(1 for r in rows if r["solver"] == s and r["success"]) for s in names}
    outers = [int(r["outer"]) for r in rows if r["solver"] == OUTER_SOLVER and r["success"]]
    fallbacks = [int(r["fallback"]) for r in rows
                 if r["solver"] == "Active set + direct" and r["outer"]]
    fastest = {s: 0 for s in names}
    for k in inst:
        cand = [r for r in rows if (r["problem"], r["param"], r["n"]) == k and r["success"]]
        if cand:
            fastest[min(cand, key=lambda r: r["seconds"])["solver"]] += 1
    with open(TABLES / "nncg_std_pde_defs.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_std_pde.py -- do not edit by hand.\n")
        fh.write(f"\\newcommand{{\\nncgStdPdeInst}}{{{len(inst)}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdPdeNmax}}{{{nmax}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdPdeNxMax}}{{{int(round(nmax ** 0.5))}}}\n")
        fh.write(f"\\newcommand{{\\nncgStdPdeLimit}}{{{TIME_LIMIT:.0f}}}\n")
        ref_res = max(float(r["ref_resid"]) for r in rows)
        fh.write(f"\\newcommand{{\\nncgStdPdeRefRes}}{{10^{{{int(np.ceil(np.log10(ref_res)))}}}}}\n")
        if outers:
            fh.write(f"\\newcommand{{\\nncgStdPdeOuterMax}}{{{max(outers)}}}\n")
            fh.write(f"\\newcommand{{\\nncgStdPdeOuterMin}}{{{min(outers)}}}\n")
        if fallbacks:
            fh.write(f"\\newcommand{{\\nncgStdPdeFallbackMax}}{{{max(fallbacks)}}}\n")
        sp_rows = [_outer(by.get((sp_prob, sp_par, n, OUTER_SOLVER))) for n in sizes]
        fh.write("\\newcommand{\\nncgStdPdeOuterScaling}{"
                 + ", ".join("--" if np.isnan(t) else str(int(t)) for t in sp_rows) + "}\n")
        for s in names:
            key = "".join(ch for ch in SHORT[s].replace("$^n$", "N") if ch.isalpha())
            fh.write(f"\\newcommand{{\\nncgStdPdeSolved{key}}}{{{solved[s]}}}\n")
            fh.write(f"\\newcommand{{\\nncgStdPdeFastest{key}}}{{{fastest[s]}}}\n")
    with open(TABLES / "nncg_std_pde_defs.tex", "a") as fh:
        write_macros(fh, "nncgStdPde", text_numbers(rows, sizes))
    print(f"Saved {TABLES / 'nncg_std_pde.tex'}, {TABLES / 'nncg_std_pde_defs.tex'}, "
          f"{GRAPHS / 'nncg_std_pde_profile.pdf'}")
    print("solved: " + ", ".join(f"{SHORT[s]} {solved[s]}/{len(inst)}" for s in names))
    print("fastest: " + ", ".join(f"{SHORT[s]} {fastest[s]}" for s in names))


if __name__ == "__main__":
    if "--render" not in sys.argv:
        run()
    if not any(a.startswith("--shard=") for a in sys.argv):
        render()
