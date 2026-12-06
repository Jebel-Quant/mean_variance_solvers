"""End-to-end smoke tests for the figure/table scripts.

Each script is a top-level program (no ``main``), so it is exercised by running
it in a subprocess and asserting it exits 0 and writes its declared outputs.

The runs go through in smoke mode (``EXPERIMENT_SMOKE=1``): every sweep and the
scaling ``n`` list are shrunk and timing repeats capped to one, so the suite
exercises each code path in seconds rather than reproducing the paper-scale
runs. Outputs are redirected to a scratch directory (``EXPERIMENT_OUT``) so a
smoke run never overwrites the committed full-resolution figures and tables.

The scripts read the committed ``data/*.parquet`` inputs, so no network or
``fast_minimum_variance`` is required — the study now runs on ``nncg`` and the
local ``baselines`` alone.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parent.parent

# module (run as `python -m <module>` from experiment/) -> output files it must
# (re)write on a successful run
SCRIPTS = {
    "cg.experiment": ["tables/sp500_defs.tex", "tables/ftse_defs.tex"],
    "cg.experiment_synthetic": [
        "graphs/cg_scaling.pdf",
        "graphs/cg_iters.pdf",
        "tables/frontier_def.tex",
    ],
    "cg.experiment_oos": ["tables/oos_defs.tex", "graphs/cg_oos.pdf"],
    "rmt.experiment_rmt": [
        "tables/rmt_solver_comparison.tex",
        "tables/rmt_oos.tex",
        "graphs/rmt_frontier.pdf",
    ],
    # companion "Non-Negative Conjugate Gradients" note (nncg package + nncg_note.problems)
    "nncg_note.experiment_nncg": ["graphs/nncg_kappa.pdf", "tables/nncg_synthetic.tex"],
    "nncg_note.experiment_nncg_frontier": [
        "graphs/nncg_frontier.pdf",
        "tables/nncg_frontier.tex",
        "tables/nncg_frontier_defs.tex",
    ],
    "nncg_note.experiment_nncg_certificate": [
        "graphs/nncg_certificate.pdf",
        "tables/nncg_certificate_defs.tex",
    ],
    "nncg_note.experiment_nncg_bench": ["graphs/nncg_bench.pdf", "tables/nncg_bench_defs.tex"],
    "nncg_note.experiment_nncg_regu": ["tables/nncg_regu.tex", "tables/nncg_regu_defs.tex"],
    "nncg_note.experiment_nncg_deblur": [
        "graphs/nncg_deblur.pdf",
        "graphs/nncg_deblur_bench.pdf",
        "tables/nncg_deblur.tex",
        "tables/nncg_deblur_defs.tex",
    ],
    "nncg_note.experiment_nncg_deblur": ["graphs/nncg_deblur.pdf", "tables/nncg_deblur_defs.tex"],
    "nncg_note.experiment_nncg_precond": ["graphs/nncg_precond.pdf", "tables/nncg_precond_defs.tex"],
    "nncg_note.experiment_nncg_hyperspectral": [
        "graphs/nncg_hyperspectral.pdf",
        "tables/nncg_hyperspectral_defs.tex",
    ],
    "nncg_note.experiment_nncg_hyperspectral_library": [
        "graphs/nncg_hyperspectral_library.pdf",
        "tables/nncg_hyperspectral_library_defs.tex",
    ],
    "nncg_note.experiment_nncg_hyperspectral_urban": [
        "graphs/nncg_hyperspectral_urban.pdf",
        "tables/nncg_hyperspectral_urban_defs.tex",
    ],
    "nncg_note.experiment_nncg_certify_std": [
        "tables/nncg_certify_std.csv",
        "tables/nncg_certify_std.tex",
        "tables/nncg_certify_std_defs.tex",
    ],
    "nncg_note.experiment_nncg_pde_amg": [
        "tables/nncg_pde_amg.csv",
        "tables/nncg_pde_amg.tex",
        "tables/nncg_pde_amg3d.csv",
        "tables/nncg_pde_amg3d.tex",
        "tables/nncg_pde_amg_defs.tex",
    ],
    "nncg_note.experiment_nncg_std_nnls": [
        "graphs/nncg_std_nnls_profile.pdf",
        "tables/nncg_std_nnls.tex",
        "tables/nncg_std_nnls_defs.tex",
    ],
    "nncg_note.experiment_nncg_std_pde": [
        "graphs/nncg_std_pde_profile.pdf",
        "tables/nncg_std_pde.tex",
        "tables/nncg_std_pde_defs.tex",
    ],
    # companion "Goldfarb/Idnani Revisited" paper
    # (quadprog_note package over cvx-quadprog)
    "quadprog_note.experiment_qp_identities": [
        "tables/quadprog_identities.tex",
        "tables/quadprog_identities_defs.tex",
    ],
    "quadprog_note.experiment_qp_pdas": [
        "graphs/quadprog_pdas.pdf",
        "tables/quadprog_pdas_defs.tex",
    ],
    "quadprog_note.experiment_qp_sweep": [
        "graphs/quadprog_sweep.pdf",
        "tables/quadprog_sweep_defs.tex",
    ],
    "quadprog_note.experiment_qp_portfolio": [
        "graphs/quadprog_portfolio.pdf",
        "tables/quadprog_portfolio.tex",
        "tables/quadprog_portfolio_defs.tex",
    ],
    "quadprog_note.experiment_qp_compare": [
        "graphs/quadprog_compare.pdf",
        "tables/quadprog_compare.tex",
        "tables/quadprog_compare_defs.tex",
    ],
}


@pytest.mark.slow
@pytest.mark.parametrize("module", sorted(SCRIPTS), ids=lambda s: s)
def test_experiment_runs_and_writes_outputs(module, tmp_path):
    env = {**os.environ, "EXPERIMENT_SMOKE": "1", "EXPERIMENT_OUT": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", module],
        cwd=EXPERIMENT_DIR,
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"{module} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}"
    for rel in SCRIPTS[module]:
        out = tmp_path / rel
        assert out.exists() and out.stat().st_size > 0, f"{module} did not write {out}"
