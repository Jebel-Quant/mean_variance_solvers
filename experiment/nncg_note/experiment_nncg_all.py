"""Run every experiment of "Non-Negative Conjugate Gradients" in one go.

One command regenerates all figures, tables and LaTeX macros that the
paper includes, on one machine, with one
protocol:

* every solver runs with single-threaded BLAS/LAPACK (OpenBLAS, MKL, OpenMP
  and Apple Accelerate are all pinned), so the timings compare algorithms,
  not thread pools;
* the single-process experiments run one after another on an otherwise
  quiet machine (phase 1); the two long standard-problem benchmarks then run
  as parallel shards (phase 2) and are merged afterwards (phase 3);
* the machine, the BLAS library and the package versions are recorded in
  tables/nncg_machine.txt and as macros in tables/nncg_machine_defs.tex.

The hyperspectral experiments silently fall back to synthetic data when a
data file is missing, so this driver checks for the real files first and
stops if one is absent. Three of them are mirrored online (--fetch downloads
them into data/); the Cuprite cube (data/cuprite.mat, 512 x 614 pixels,
188 bands) has to be supplied.

Usage (from the experiment/ directory):
    uv run python -m nncg_note.experiment_nncg_all --smoke          # dry run, minutes
    uv run python -m nncg_note.experiment_nncg_all                  # full run, hours
    uv run python -m nncg_note.experiment_nncg_all --jobs 6 --copy-to ../../paper
    uv run python -m nncg_note.experiment_nncg_all --only bench,std_pde
    uv run python -m nncg_note.experiment_nncg_all --print-commands  # e.g. for a cluster

Options:
    --jobs J          parallel shards in phase 2 (default 4). On Apple Silicon
                      keep J at most the number of performance cores, so no
                      shard is scheduled on an efficiency core.
    --smoke           shrunken sweeps, outputs in logs/nncg_all/smoke
    --only a,b        run only these experiments (names as in EXPERIMENTS)
    --fetch           download the mirrored hyperspectral files if missing
    --copy-to DIR     copy the paper's outputs into DIR/tables and DIR/graphs
    --print-commands  print the independent commands and exit

Logs go to logs/nncg_all/<experiment>.log; the exit status is non-zero if any
experiment failed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from nncg_note.texfmt import blas_version

HERE = Path(__file__).resolve().parents[1]          # experiment/
DATA = HERE / "data"

#: Environment for every child process: one thread for every BLAS/LAPACK backend.
SINGLE_THREAD = {var: "1" for var in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")}

#: name -> (module, outputs the paper includes). Phase-1 experiments, in run order.
EXPERIMENTS = {
    "synthetic": ("nncg_note.experiment_nncg", [
        "graphs/nncg_cg_vs_pg.pdf", "graphs/nncg_kappa.pdf", "graphs/nncg_reg.pdf",
        "tables/nncg_defs.tex", "tables/nncg_rankdef.tex", "tables/nncg_synthetic.tex"]),
    "certificate": ("nncg_note.experiment_nncg_certificate", [
        "graphs/nncg_certificate.pdf", "tables/nncg_certificate_defs.tex"]),
    "certify_std": ("nncg_note.experiment_nncg_certify_std", [
        "tables/nncg_certify_std.tex", "tables/nncg_certify_std_defs.tex"]),
    "pde_amg": ("nncg_note.experiment_nncg_pde_amg", [
        "tables/nncg_pde_amg.tex", "tables/nncg_pde_amg3d.tex", "tables/nncg_pde_amg_defs.tex"]),
    "precond": ("nncg_note.experiment_nncg_precond", [
        "graphs/nncg_precond.pdf", "tables/nncg_precond_defs.tex"]),
    "frontier": ("nncg_note.experiment_nncg_frontier", [
        "graphs/nncg_frontier.pdf", "tables/nncg_frontier.tex", "tables/nncg_frontier_defs.tex"]),
    "bench": ("nncg_note.experiment_nncg_bench", [
        "graphs/nncg_bench.pdf", "tables/nncg_bench.tex", "tables/nncg_bench_defs.tex"]),
    "regu": ("nncg_note.experiment_nncg_regu", [
        "tables/nncg_regu.tex", "tables/nncg_regu_defs.tex"]),
    "deblur": ("nncg_note.experiment_nncg_deblur", [
        "graphs/nncg_deblur.pdf", "graphs/nncg_deblur_bench.pdf",
        "tables/nncg_deblur.tex", "tables/nncg_deblur_defs.tex"]),
    "hyperspectral": ("nncg_note.experiment_nncg_hyperspectral", [
        "graphs/nncg_hyperspectral.pdf", "tables/nncg_hyperspectral_defs.tex"]),
    "hyperspectral_library": ("nncg_note.experiment_nncg_hyperspectral_library", [
        "graphs/nncg_hyperspectral_library.pdf", "tables/nncg_hyperspectral_library_defs.tex"]),
    "hyperspectral_urban": ("nncg_note.experiment_nncg_hyperspectral_urban", [
        "graphs/nncg_hyperspectral_urban.pdf", "tables/nncg_hyperspectral_urban_defs.tex"]),
}

#: Phase-2 benchmarks: name -> (module, number of problem groups, outputs).
SHARDED = {
    "std_nnls": ("nncg_note.experiment_nncg_std_nnls", 6, [
        "graphs/nncg_std_nnls_profile.pdf", "tables/nncg_std_nnls.tex",
        "tables/nncg_std_nnls_defs.tex"]),
    "std_pde": ("nncg_note.experiment_nncg_std_pde", 5, [
        "graphs/nncg_std_pde_profile.pdf", "tables/nncg_std_pde.tex",
        "tables/nncg_std_pde_defs.tex"]),
}

MACHINE_OUTPUTS = ["tables/nncg_machine.txt", "tables/nncg_machine_defs.tex"]

#: Run last: collects the outer-step counts of all experiments into one table.
SUMMARY = ("nncg_note.experiment_nncg_outer_summary", ["tables/nncg_outer_summary.tex"])

#: Data files of the real-data experiments: name -> (file, mirror URL or None).
DATA_FILES = {
    "hyperspectral": [("cuprite.mat", None)],
    "hyperspectral_library": [
        ("cuprite.mat", None),
        ("USGS_1995_Library.mat", "https://raw.githubusercontent.com/ricardoborsoi/"
                                  "MUA_SparseUnmixing/master/USGS_1995_Library.mat")],
    "hyperspectral_urban": [
        ("Urban_R162.mat", "https://raw.githubusercontent.com/ricardoborsoi/"
                           "MUA_SparseUnmixing/master/real_data/Urban_R162.mat"),
        ("spectral_library_urban.mat", "https://raw.githubusercontent.com/ricardoborsoi/"
                                       "MUA_SparseUnmixing/master/real_data/"
                                       "spectral_library_urban.mat")],
}


def parse_args(argv):
    """Command-line options (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--copy-to", type=Path)
    ap.add_argument("--print-commands", action="store_true")
    args = ap.parse_args(argv)
    known = set(EXPERIMENTS) | set(SHARDED)
    args.only = [s for s in args.only.split(",") if s]
    unknown = set(args.only) - known
    if unknown:
        ap.error(f"unknown experiment(s) {sorted(unknown)}; choose from {sorted(known)}")
    return args


def selected(args):
    """Phase-1 and phase-2 experiment names, after --only."""
    keep = (lambda n: n in args.only) if args.only else (lambda n: True)
    return [n for n in EXPERIMENTS if keep(n)], [n for n in SHARDED if keep(n)]


def check_data(names, fetch):
    """Make sure the real data files exist; download mirrored ones on --fetch."""
    missing = []
    for name in names:
        for fname, url in DATA_FILES.get(name, []):
            path = DATA / fname
            if path.exists():
                continue
            if fetch and url:
                print(f"downloading {fname} ...", flush=True)
                DATA.mkdir(exist_ok=True)
                urllib.request.urlretrieve(url, path)
            else:
                missing.append((name, fname, url))
    if missing:
        lines = [f"  {fname} (needed by {name})"
                 + (f"\n    mirror: {url}  (or rerun with --fetch)" if url else
                    "\n    not mirrored: place the 512 x 614 x 188 Cuprite cube here")
                 for name, fname, url in missing]
        sys.exit("Missing data in data/ -- the hyperspectral scripts would silently fall "
                 "back to synthetic data:\n" + "\n".join(lines))


def shard_commands(name, jobs):
    """The shard commands of one phase-2 benchmark."""
    module, groups, _ = SHARDED[name]
    total = max(1, min(jobs, groups))
    return [[sys.executable, "-m", module, f"--shard={k}/{total}"] for k in range(total)]


def run(cmd, log, env):
    """Run one command with its output in ``log``; return (ok, seconds)."""
    t0 = time.perf_counter()
    with open(log, "w") as fh:
        proc = subprocess.run(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode == 0, time.perf_counter() - t0


def clear_shards(name, tables):
    """Delete stale shard CSVs so the render merges only this run's rows."""
    stem = SHARDED[name][0].rsplit("_", 1)[-1]          # "nnls" / "pde"
    for pattern in (f"nncg_std_{stem}_part*.csv", f"nncg_std_{stem}_override*.csv",
                    f"nncg_std_{stem}.csv"):
        for f in tables.glob(pattern):
            f.unlink()


def machine_description(cpu):
    """One phrase for the paper, e.g. "a KVM virtual machine with 20 virtual AMD EPYC
    cores (AVX2) and 191\\,GB of memory" or "one machine (<CPU>, AVX2, 12 cores, ...)"."""
    name = cpu.replace(" (with IBPB)", "").replace(" Processor", "").strip()
    cores = os.cpu_count()
    mem_gb = None
    try:
        if Path("/proc/meminfo").exists():
            kb = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemTotal:"))
            mem_gb = round(kb / 1024 ** 2)
        elif sys.platform == "darwin":
            mem_gb = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                              text=True).stdout) / 1024 ** 3)
    except (OSError, ValueError, StopIteration):
        pass
    simd = ""
    try:
        flags = Path("/proc/cpuinfo").read_text()
        simd = "AVX-512" if " avx512f" in flags else "AVX2" if " avx2" in flags else ""
    except OSError:
        pass
    virt = "none"
    try:
        virt = subprocess.run(["systemd-detect-virt"], capture_output=True, text=True).stdout.strip() or "none"
    except OSError:
        pass
    mem = f" and {mem_gb}\\,GB of memory" if mem_gb else ""
    simd_txt = f" ({simd})" if simd else ""
    if virt != "none":
        return f"a {virt.upper()} virtual machine with {cores} virtual {name} cores{simd_txt}{mem}"
    details = ", ".join(x for x in (name, simd, f"{cores} cores",
                                     f"{mem_gb}\\,GB of memory" if mem_gb else "") if x)
    return f"one machine ({details})"


def machine_report(tables):
    """Write the machine, BLAS and package versions (text + LaTeX macros)."""
    cpu = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True).stdout.strip() or cpu
        elif Path("/proc/cpuinfo").exists():
            cpu = next(line.split(":", 1)[1].strip()
                       for line in Path("/proc/cpuinfo").read_text().splitlines()
                       if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    probe = ("import json, numpy, threadpoolctl;"
             "info = [{k: i.get(k) for k in ('internal_api','version','num_threads')}"
             " for i in threadpoolctl.threadpool_info() if i.get('user_api') == 'blas'];"
             "cfg = numpy.show_config(mode='dicts')['Build Dependencies']['blas'];"
             "info = info or [{'internal_api': cfg.get('name'), 'version': cfg.get('version'),"
             " 'num_threads': None}];"
             "print(json.dumps(info))")
    blas = subprocess.run([sys.executable, "-c", probe], cwd=HERE, capture_output=True,
                          text=True, env={**os.environ, **SINGLE_THREAD}).stdout.strip()
    versions = {}
    for pkg in ("numpy", "scipy", "nncg", "cvx-linalg", "clarabel", "osqp", "pyamg"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "n/a"
    info = {"date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "cpu": cpu,
            "cores": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "blas": blas, **versions}
    (tables / "nncg_machine.txt").write_text(json.dumps(info, indent=2) + "\n")
    try:
        lib = json.loads(blas)[0]
        pretty = {"openblas": "OpenBLAS", "scipy-openblas": "OpenBLAS", "mkl": "Intel MKL",
                  "accelerate": "Apple Accelerate", "blis": "BLIS"}
        name = pretty.get(str(lib["internal_api"]).lower(), lib["internal_api"])
        version = "" if name == "Apple Accelerate" else blas_version(name, lib["version"])
        blas_tex = f"{name} {version}".strip()
    except (ValueError, IndexError, KeyError, TypeError):
        blas_tex = "unknown"
    tex = (lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&"))
    with open(tables / "nncg_machine_defs.tex", "w") as fh:
        fh.write("% Generated by experiment_nncg_all.py -- do not edit by hand.\n")
        fh.write(f"\\newcommand{{\\nncgMachineCPU}}{{{tex(cpu)}}}\n")
        fh.write(f"\\newcommand{{\\nncgMachineBLAS}}{{{tex(blas_tex)}}}\n")
        fh.write(f"\\newcommand{{\\nncgMachinePython}}{{{tex(info['python'])}}}\n")
        fh.write(f"\\newcommand{{\\nncgMachineDate}}{{{info['date']}}}\n")
        fh.write(f"\\newcommand{{\\nncgMachineDescription}}{{{tex(machine_description(cpu))}}}\n")
    return info


def main(argv=None):
    """Run the selected experiments; return the process exit status."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    phase1, phase2 = selected(args)
    if args.print_commands:
        for name in phase1:
            print(f"python -m {EXPERIMENTS[name][0]}")
        for name in phase2:
            for cmd in shard_commands(name, args.jobs):
                print("python " + " ".join(cmd[1:]))
            print(f"# after all shards: python -m {SHARDED[name][0]} --render")
        return 0

    env = {**os.environ, **SINGLE_THREAD}
    if args.smoke:
        out = HERE / "logs" / "nncg_all" / "smoke"
        shutil.rmtree(out, ignore_errors=True)
        env.update(EXPERIMENT_SMOKE="1", EXPERIMENT_OUT=str(out))
    else:
        out = HERE
        env.pop("EXPERIMENT_SMOKE", None)
        env.pop("EXPERIMENT_OUT", None)
        check_data(phase1, args.fetch)
    tables, graphs = out / "tables", out / "graphs"
    tables.mkdir(parents=True, exist_ok=True)
    graphs.mkdir(parents=True, exist_ok=True)
    logs = HERE / "logs" / "nncg_all"
    logs.mkdir(parents=True, exist_ok=True)

    info = machine_report(tables)
    print(f"Machine: {info['cpu']}, {info['cores']} cores, {info['os']}")
    print(f"Outputs: {out}   logs: {logs}   single-threaded BLAS: yes\n")
    status = {}

    # phase 1: one experiment at a time, so nothing competes for the CPU
    for name in phase1:
        module = EXPERIMENTS[name][0]
        print(f"[phase 1] {name:<22} ...", end=" ", flush=True)
        ok, sec = run([sys.executable, "-m", module], logs / f"{name}.log", env)
        status[name] = ok
        print(f"{'ok' if ok else 'FAILED'} ({sec / 60:.1f} min)", flush=True)

    # phase 2: the shards of both benchmarks, at most --jobs at a time
    tasks = []
    for name in phase2:
        clear_shards(name, tables)
        tasks += [(name, k, cmd) for k, cmd in enumerate(shard_commands(name, args.jobs))]
    if tasks:
        print(f"[phase 2] {len(tasks)} shards, {args.jobs} at a time ...", flush=True)
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(run, cmd, logs / f"{name}_shard{k}.log", env): (name, k)
                    for name, k, cmd in tasks}
            for fut in cf.as_completed(futs):
                name, k = futs[fut]
                ok, sec = fut.result()
                status[name] = status.get(name, True) and ok
                print(f"          {name} shard {k}: {'ok' if ok else 'FAILED'} "
                      f"({sec / 60:.1f} min)", flush=True)

    # phase 3: merge the shards into tables, macros and figures
    for name in phase2:
        if not status[name]:
            continue
        print(f"[phase 3] render {name:<15} ...", end=" ", flush=True)
        ok, _ = run([sys.executable, "-m", SHARDED[name][0], "--render"],
                    logs / f"{name}_render.log", env)
        status[name] = ok
        print("ok" if ok else "FAILED", flush=True)

    # phase 4: the outer-step summary, from the results now in tables/
    print("[phase 4] outer-step summary ...", end=" ", flush=True)
    ok, _ = run([sys.executable, "-m", SUMMARY[0]], logs / "outer_summary.log", env)
    status["outer_summary"] = ok
    print("ok" if ok else "FAILED", flush=True)

    if args.copy_to is not None:
        outputs = [p for n in phase1 if status[n] for p in EXPERIMENTS[n][1]]
        outputs += [p for n in phase2 if status[n] for p in SHARDED[n][2]]
        outputs += [p for p in MACHINE_OUTPUTS if p.endswith(".tex")]
        outputs += SUMMARY[1] if status["outer_summary"] else []
        for rel in outputs:
            dest = args.copy_to / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out / rel, dest)
        print(f"\nCopied {len(outputs)} files into {args.copy_to}")

    failed = [n for n, ok in status.items() if not ok]
    print("\nDone." if not failed else f"\nFAILED: {', '.join(failed)} (see {logs})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
