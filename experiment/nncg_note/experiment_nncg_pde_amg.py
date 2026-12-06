"""Mesh dependence on the PDE obstacle problems: AMG inner solves and coarse-to-fine starts.

On the obstacle and journal-bearing QPs of the standard benchmark two counts
grow with the mesh: the CG iterations per outer step (the free block is a
discrete Laplacian, sqrt(kappa) ~ 1/h) and the number of outer steps (the
active set is corrected layer by layer). This script separates the two. On the
same five problems and grids it runs Algorithm 1 (patience q_max = n) with

* ``CG``         plain CG inner solve, cold start (as in the benchmark);
* ``AMG``        CG preconditioned by a smoothed-aggregation V-cycle (pyamg),
                 rebuilt on every free block, cold start;
* ``AMG nested`` the AMG variant started from the solution of the next coarser
                 grid, interpolated bilinearly (nested iteration);
* ``direct`` and ``direct nested``  the sparse-LU inner solve, cold and nested,
                 to show that the coarse-to-fine start helps any active-set
                 method, not only the CG one.

A three-dimensional obstacle family (seven-point Laplacian on the unit cube,
three loads, n up to 128^3) runs the AMG and direct variants only: there the
sparse factorisation of the free blocks suffers from fill-in, which is the case
for a Krylov inner solve.

A nested time at grid n_x is the total over all grids from the coarsest one
(solved cold) up to n_x, interpolation included. Every solve runs
single-threaded in a forked child with the benchmark's time limit; a variant
that times out on a grid is recorded as such and not run on the finer grids of
that problem (recorded as skipped).

Usage (from the experiment/ directory):
    uv run python -m nncg_note.experiment_nncg_pde_amg              # 2-D and 3-D
    uv run python -m nncg_note.experiment_nncg_pde_amg --dims 3     # 3-D only

Outputs:
    tables/nncg_pde_amg.csv, nncg_pde_amg3d.csv   one row per (problem, grid, variant)
    tables/nncg_pde_amg.tex, nncg_pde_amg3d.tex   per problem on the finest grid
    tables/nncg_pde_amg_defs.tex                  numbers quoted in the text (macros)
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"  # single-threaded BLAS (set before NumPy)

import argparse  # noqa: E402
import csv  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from common.util.runner import SMOKE, output_dirs  # noqa: E402
from nncg import CG, ActiveSetConfig, ActiveSetSolver, Exact, KrylovConfig  # noqa: E402
from nncg_note.benchmark import relative_error, run_limited  # noqa: E402
from nncg_note.experiment_nncg_std_common import SOLVER_TOL, num, write_macros  # noqa: E402
from nncg_note.experiment_nncg_std_pde import GRIDS, PROBLEMS, TIME_LIMIT, split  # noqa: E402
from nncg_note.multigrid import AmgCG, prolong  # noqa: E402
from nncg_note.problems import PDE_QPS, PDE_QPS_3D  # noqa: E402
from nncg_note.sparse_operator import SparseOperator  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
GRAPHS, TABLES = output_dirs(HERE)
CSV = {2: TABLES / "nncg_pde_amg.csv", 3: TABLES / "nncg_pde_amg3d.csv"}

VARIANTS = ["CG", "AMG", "AMG nested", "direct", "direct nested"]
#: 3-D: no plain CG; its iteration count grows like 1/h as in 2-D.
VARIANTS_3D = ["AMG", "AMG nested", "direct", "direct nested"]
PROBLEMS_3D = ["obstacle 3-D (c=-50)"] if SMOKE else list(PDE_QPS_3D)
GRIDS_3D = [8, 16] if SMOKE else [16, 32, 64, 128]
FIELDS = ["problem", "param", "nx", "n", "variant", "status", "seconds", "outer", "inner",
          "setup_seconds", "relerr", "free"]


def _inner(kind, a, n):
    """A fresh inner solver: ``"CG"``, ``"AMG"`` or ``"direct"``."""
    if kind == "CG":
        return CG(KrylovConfig(tol=SOLVER_TOL, maxit=100 * n))
    if kind == "AMG":
        return AmgCG(a, SOLVER_TOL)
    return Exact(check_conditioning=False)


def _solve(kind, a, b, x_coarse=None, dim=2):
    """Algorithm 1 with q_max = n; with ``x_coarse`` started from its interpolation."""
    n = len(b)
    inner = _inner(kind, a, n)
    cfg = ActiveSetConfig(tol=1e-12 * float(np.max(np.abs(b))), p_max=n)
    warm = None
    if x_coarse is not None:
        x0 = np.maximum(prolong(x_coarse, int(round(n ** (1.0 / dim))), dim=dim), 0.0)
        warm = (x0 > 0.0, x0)
    res = ActiveSetSolver(inner, cfg).solve(SparseOperator(a), b, warm=warm)
    return res.x, {"outer": res.outer, "inner": res.inner,
                   "setup_seconds": getattr(inner, "setup_seconds", 0.0)}


def run_problem(name, gen, kwargs, grids, variants, dim=2, log=print):
    """All variants on all grids of one problem; returns the CSV rows."""
    prob, par = split(name)
    rows, failed = [], set()
    coarse = {}            # nested variant -> (solution, cumulative seconds) on the previous grid

    def row(nx, variant, status, seconds=float("nan"), info=None, err=float("nan"),
            free=float("nan")):
        info = info or {}
        return {"problem": prob, "param": par, "nx": nx, "n": nx ** dim, "variant": variant,
                "status": status, "seconds": seconds, "outer": info.get("outer", ""),
                "inner": info.get("inner", ""), "setup_seconds": info.get("setup_seconds", ""),
                "relerr": err, "free": free}

    for nx in grids:
        a, b, _ = gen(nx, **kwargs)
        a = a.tocsr()
        outcomes = {}
        for variant in variants:
            if variant in failed:
                rows.append(row(nx, variant, "skipped"))
                continue
            kind = variant.split()[0]
            nested = variant.endswith("nested")
            prev = coarse.get(variant) if nested else None
            out = run_limited(lambda kind=kind, prev=prev: _solve(
                kind, a, b, None if prev is None else prev[0], dim), TIME_LIMIT)
            if out.status != "ok":
                failed.add(variant)
                rows.append(row(nx, variant, out.status))
                log(f"  {name} nx={nx} {variant}: {out.status}")
                continue
            seconds = out.seconds + (prev[1] if prev is not None else 0.0)
            if nested:
                coarse[variant] = (out.x, seconds)
            outcomes[variant] = (out, seconds)
        ref = outcomes.get("direct") or outcomes.get("AMG") or outcomes.get("AMG nested")
        for variant, (out, seconds) in outcomes.items():
            err = relative_error(out.x, ref[0].x) if ref is not None else float("nan")
            rows.append(row(nx, variant, "ok", seconds, out.info, err, float(np.mean(out.x > 0.0))))
            log(f"  {name:21} nx={nx:4d} {variant:13} t={out.info['outer']:4d} "
                f"it/step={out.info['inner'] / max(out.info['outer'], 1):7.1f} "
                f"{seconds:8.2f}s err={err:.0e}")
    return rows


def _get(rows, prob, par, nx, variant, status="ok"):
    """The row of one (problem, grid, variant) with this status, or None."""
    for r in rows:
        if ((r["problem"], r["param"], int(r["nx"]), r["variant"]) == (prob, par, nx, variant)
                and r["status"] == status):
            return r
    return None


def _per_step(r):
    """Inner iterations per outer step of a row, or None."""
    return None if r is None else float(r["inner"]) / max(float(r["outer"]), 1.0)


def _span(values, fmt):
    """``lo--hi`` (or a single value) of the values present; ``--`` if none."""
    vals = [v for v in values if v is not None]
    if not vals:
        return "--"
    lo, hi = format(min(vals), fmt), format(max(vals), fmt)
    return lo if lo == hi else f"{lo}--{hi}"


def write_outputs(rows):
    """The 2-D table on the finest grid and the 2-D macros quoted in the text."""
    names = [split(p) for p in PROBLEMS]
    nx_max, nx_min = max(GRIDS), min(GRIDS)
    # the finest grid on which plain CG finished for every problem
    cg_grids = [nx for nx in GRIDS if all(_get(rows, p, q, nx, "CG") for p, q in names)]
    nx_cg = max(cg_grids) if cg_grids else None

    def col(variant, nx, key=None):
        return [(_per_step(_get(rows, p, q, nx, variant)) if key is None
                 else (None if _get(rows, p, q, nx, variant) is None
                       else float(_get(rows, p, q, nx, variant)[key]))) for p, q in names]

    with open(TABLES / "nncg_pde_amg.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_pde_amg.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\n")
        fh.write(" & & \\multicolumn{2}{c}{CG it./step} & \\multicolumn{2}{c}{outer steps $t$} "
                 "& \\multicolumn{4}{c}{seconds} \\\\\n")
        fh.write("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-10}\n")
        fh.write("problem & & plain & AMG & cold & nested & direct & direct nested & AMG "
                 "& AMG nested \\\\\n\\midrule\n")
        for p, q in names:
            g = lambda v, nx=nx_max: _get(rows, p, q, nx, v)  # noqa: E731
            plain = _per_step(_get(rows, p, q, nx_cg, "CG")) if nx_cg else None
            cells = [num(plain, ".0f"), num(_per_step(g("AMG")), ".0f"),
                     g("AMG")["outer"] if g("AMG") else "--",
                     g("AMG nested")["outer"] if g("AMG nested") else "--"]
            cells += [num(float(g(v)["seconds"]), ".1f") if g(v) else "--"
                      for v in ("direct", "direct nested", "AMG", "AMG nested")]
            label = "$" + q.replace("e=", "\\varepsilon = ").replace("c=", "c = ") + "$"
            fh.write(f"{p} & {label} & " + " & ".join(str(c) for c in cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    def ratios(num_variant, den_variant):
        out = []
        for p, q in names:
            a, b = _get(rows, p, q, nx_max, num_variant), _get(rows, p, q, nx_max, den_variant)
            if a and b and float(b["seconds"]) > 0:
                out.append(float(a["seconds"]) / float(b["seconds"]))
        return out

    setup = [float(r["setup_seconds"]) / float(r["seconds"]) for r in rows
             if r["variant"] == "AMG" and int(r["nx"]) == nx_max and float(r["seconds"]) > 0]
    errs = [float(r["relerr"]) for r in rows if np.isfinite(float(r["relerr"]))]
    with open(TABLES / "nncg_pde_amg_defs.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_pde_amg.py -- do not edit by hand.\n")
        write_macros(fh, "nncgAmgLimit", {"": num(TIME_LIMIT, ".0f")})
        write_macros(fh, "nncgAmg", {
            "NxMin": nx_min, "NxMax": nx_max, "NMax": nx_max * nx_max,
            "NxCg": nx_cg if nx_cg else "--",
            "PlainItSmall": _span(col("CG", nx_min), ".0f"),
            "PlainItCg": _span(col("CG", nx_cg), ".0f") if nx_cg else "--",
            "AmgItSmall": _span(col("AMG", nx_min), ".0f"),
            "AmgItMax": _span(col("AMG", nx_max), ".0f"),
            "OuterCold": _span(col("AMG", nx_max, "outer"), ".0f"),
            "OuterNested": _span(col("AMG nested", nx_max, "outer"), ".0f"),
            "DirectNestedOuter": _span(col("direct nested", nx_max, "outer"), ".0f"),
            "SpeedupVsDirect": _span(ratios("direct", "AMG nested"), ".1f"),
            "SpeedupVsDirectNested": _span(ratios("direct nested", "AMG nested"), ".1f"),
            "NestedGainAmg": _span(ratios("AMG", "AMG nested"), ".1f"),
            "SetupFracMax": num(100 * max(setup), ".0f") if setup else "--",
            "ErrMax": f"10^{{{int(np.ceil(np.log10(max(errs))))}}}" if errs and max(errs) > 0
                      else "0",
        })


def _cell_seconds(rows, p, q, nx, variant):
    """Seconds of a run, or ``>limit`` if it timed out here or on a coarser grid."""
    r = _get(rows, p, q, nx, variant)
    if r is not None:
        return num(float(r["seconds"]), ".1f")
    if _get(rows, p, q, nx, variant, "timeout") or _get(rows, p, q, nx, variant, "skipped"):
        return f"$>{TIME_LIMIT:.0f}$"
    return "--"


def write_outputs_3d(rows):
    """The 3-D table on the finest grid and the 3-D macros, appended to the macro file."""
    names = [split(p) for p in PROBLEMS_3D]
    grids = sorted({int(r["nx"]) for r in rows})
    nx_max = max(grids)

    with open(TABLES / "nncg_pde_amg3d.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_pde_amg.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n")
        fh.write(" & & \\multicolumn{2}{c}{outer steps $t$} & & \\multicolumn{4}{c}{seconds} \\\\\n")
        fh.write("\\cmidrule(lr){3-4}\\cmidrule(lr){6-9}\n")
        fh.write("load & free & cold & nested & AMG it./step & direct & direct nested & AMG "
                 "& AMG nested \\\\\n\\midrule\n")
        for p, q in names:
            amg, nest = _get(rows, p, q, nx_max, "AMG"), _get(rows, p, q, nx_max, "AMG nested")
            ref = amg or nest
            cells = [f"{100 * float(ref['free']):.0f}\\,\\%" if ref else "--",
                     amg["outer"] if amg else "--", nest["outer"] if nest else "--",
                     num(_per_step(amg), ".0f")]
            cells += [_cell_seconds(rows, p, q, nx_max, v)
                      for v in ("direct", "direct nested", "AMG", "AMG nested")]
            label = "$" + q.replace("c=", "c = ") + "$"
            fh.write(f"{label} & " + " & ".join(str(c) for c in cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    def col(variant, nx, key=None):
        out = []
        for p, q in names:
            r = _get(rows, p, q, nx, variant)
            out.append(None if r is None else (_per_step(r) if key is None else float(r[key])))
        return out

    direct_ok = [nx for nx in grids if all(_get(rows, p, q, nx, "direct") for p, q in names)]
    nested_ok = sum(_get(rows, p, q, nx_max, "direct nested") is not None for p, q in names)
    words = {0: "none", 1: "one", 2: "two", 3: "three"}
    with open(TABLES / "nncg_pde_amg_defs.tex", "a") as fh:
        write_macros(fh, "nncgAmgThree", {
            "NxMin": min(grids), "NxMax": nx_max, "NMax": f"{nx_max ** 3:,}".replace(",", "\\,"),
            "Loads": len(names),
            "AmgItSmall": _span(col("AMG", min(grids)), ".0f"),
            "AmgIt": _span(col("AMG", nx_max), ".0f"),
            "OuterCold": _span(col("AMG", nx_max, "outer"), ".0f"),
            "OuterNested": _span(col("AMG nested", nx_max, "outer"), ".0f"),
            "AmgSec": _span(col("AMG", nx_max, "seconds"), ".0f"),
            "AmgNestedSec": _span(col("AMG nested", nx_max, "seconds"), ".0f"),
            "DirectMaxNx": max(direct_ok) if direct_ok else "--",
            "DirectMaxN": (f"{max(direct_ok) ** 3:,}".replace(",", "\\,") if direct_ok else "--"),
            "DirectNestedSolved": words.get(nested_ok, nested_ok),
        })


def _read_csv(path):
    """The rows of a run (for re-rendering without solving)."""
    with open(path) as fh:
        return list(csv.DictReader(fh))


def _write_csv(path, rows):
    """Write the rows of a run."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Run the selected dimensions, write the CSVs, the tables and the macros."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dims", default="2,3", help="comma-separated: 2, 3 or both")
    dims = {int(d) for d in ap.parse_args(argv).dims.split(",") if d}
    log = lambda s: print(s, flush=True)  # noqa: E731
    if 2 in dims:
        rows = []
        for name in PROBLEMS:
            gen, kwargs = PDE_QPS[name]
            rows += run_problem(name, gen, kwargs, GRIDS, VARIANTS, 2, log)
        _write_csv(CSV[2], rows)
    if 3 in dims:
        rows = []
        for name in PROBLEMS_3D:
            gen, kwargs = PDE_QPS_3D[name]
            rows += run_problem(name, gen, kwargs, GRIDS_3D, VARIANTS_3D, 3, log)
        _write_csv(CSV[3], rows)
    # render from the CSVs on disk, so a --dims 3 run keeps the earlier 2-D results
    if CSV[2].exists():
        write_outputs(_read_csv(CSV[2]))
    if CSV[3].exists():
        write_outputs_3d(_read_csv(CSV[3]))
    print(f"Saved {TABLES / 'nncg_pde_amg.tex'}, {TABLES / 'nncg_pde_amg3d.tex'}, "
          f"{TABLES / 'nncg_pde_amg_defs.tex'}")


if __name__ == "__main__":
    main()
