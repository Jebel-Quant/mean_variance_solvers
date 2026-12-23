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
make nncg-data                      # download the hyperspectral data (~160 MB), verify SHA-256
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

**Data.** The hyperspectral experiments need four files in `data/`. They are
not committed (size, third-party terms), and without them the scripts would
silently fall back to synthetic data, so the driver stops if one is missing.
`make nncg-data` (or `uv run python -m common.fetch_nncg_data`) downloads them
and checks each against the SHA-256 recorded in `common/fetch_nncg_data.py`;
`--check` only verifies, `--force` downloads again. The driver's `--fetch`
does the same for the missing files.

| File | Source |
|---|---|
| `cuprite.mat` | AVIRIS flight `f970619t01p02_r02` over Cuprite, Nevada (19 June 1997), scene 3: `f970619t01p02_r02_sc03.a.rfl` from NASA/JPL's free AVIRIS data (<https://aviris.jpl.nasa.gov/data/free_data.html>), mirrored on two JPL servers |
| `USGS_1995_Library.mat` | USGS library resampled to the AVIRIS bands (Iordache, Bioucas-Dias and Plaza), mirrored by R. Borsoi (`ricardoborsoi/MUA_SparseUnmixing`) |
| `Urban_R162.mat`, `spectral_library_urban.mat` | HYDICE Urban scene and its library, same mirror |

**The Cuprite cube.**
- *What the script writes.* The whole scene, 512 lines × 614 samples
  (314,368 pixels) × 224 bands, as the int16 array `cube` (reflectance × 10⁴),
  exactly as JPL distributes it. The recorded SHA-256 is that of the raw JPL
  file; `--check` recomputes it from the array.
- *Checked against the published tables.* With this cube,
  `nncg_note.experiment_nncg_hyperspectral_library` reproduces every
  machine-independent macro of `tables/nncg_hyperspectral_library_defs.tex`
  (outer steps 5802 cold and 510 warm, cosines 0.976 and 0.962, the ridge
  sweep); only the wall-clock speedups differ.
- *Bands.* The scripts drop the water-absorption and low-SNR bands themselves
  (1–2, 104–113, 148–167 and 221–224, `BAD_BANDS_1INDEXED` in
  `nncg_note/experiment_nncg_hyperspectral.py`), which leaves the 188 bands
  the tables report. A cube supplied by hand must therefore have all 224
  bands: one already reduced to 188 is cut a second time, down to 156, and the
  library experiment stops with a band-count mismatch.

**Versions.** `pyproject.toml` pins `nncg==0.6.1` and `uv.lock` pins
everything else. The published tables come from one full run with these
versions on 7 December 2026 (commit `12ef34f`); `tables/nncg_machine.txt`
records the machine and the package versions.

## Tests

```bash
make test        # full suite with coverage; fails under 100%
make test-fast   # unit tests only, skips the slow experiment runs
```
