# experiment/

The numerical experiments behind the papers in this repository. Each paper has
its own package (`cg/`, `rmt/`, `nncg_note/`, `quadprog_note/`), and they share
`common/`. The scripts write figures to `graphs/` and tables and LaTeX macros
to `tables/`. Run `make help` to list the targets.

## Non-Negative Conjugate Gradients (`nncg_note/`)

One command regenerates every figure, table and macro that the paper
includes:

```bash
cd experiment
make nncg-all-smoke                 # dry run at reduced size: minutes
make nncg-all                       # full run: hours
make nncg-all JOBS=6 COPY_TO=../paper   # 6 parallel shards; copy outputs into ../paper/{tables,graphs}
```

`make nncg-all` wraps the driver `nncg_note/experiment_nncg_all.py`. You can
also call the driver directly:

```bash
uv run python -m nncg_note.experiment_nncg_all --smoke
uv run python -m nncg_note.experiment_nncg_all --jobs 6 --copy-to ../paper
uv run python -m nncg_note.experiment_nncg_all --only bench,std_pde
uv run python -m nncg_note.experiment_nncg_all --print-commands   # e.g. for a cluster
```

How the driver runs the experiments:

- **Single-threaded BLAS.** Every solver runs with OpenBLAS, MKL, OpenMP and
  Apple Accelerate pinned to one thread, so the timings compare algorithms
  rather than thread pools.
- **Three phases.**
  1. The single-process experiments run one after another (synthetic,
     certificate, certify_std, pde_amg, precond, frontier, bench, regu,
     deblur and the three hyperspectral studies).
  2. The two long standard-problem benchmarks (`std_nnls`, `std_pde`) run as
     parallel shards (`--jobs`, default 4). On Apple Silicon, keep this at most
     the number of performance cores.
  3. The shards are merged and the outer-step summary is built.
- **Machine record.** The machine, the BLAS library and the package versions
  are written to `tables/nncg_machine.txt` and `tables/nncg_machine_defs.tex`.
- **Logs.** Each experiment logs to `logs/nncg_all/<experiment>.log`. The exit
  status is non-zero if any experiment fails.

**Data.** The hyperspectral experiments need real data in `data/`, and the
driver stops if a file is missing:
- `--fetch` downloads the three mirrored files (the USGS library and the Urban
  scene with its library).
- The Cuprite cube (`data/cuprite.mat`, 512 × 614 pixels, 188 bands) has to be
  supplied by hand.

**Versions.** `pyproject.toml` pins the release of
[`nncg`](https://github.com/Jebel-Quant/nncg) that generated the published
tables, and `uv.lock` pins everything else.

## Tests

```bash
make test        # full suite with coverage; fails under 100%
make test-fast   # unit tests only, skips the slow experiment runs
```
