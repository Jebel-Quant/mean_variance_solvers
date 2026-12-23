"""Download the real data of the NNCG hyperspectral experiments into data/.

Four files, none of them committed here (size and third-party terms):

    cuprite.mat                 AVIRIS Cuprite, flight f970619t01p02_r02, scene 3:
                                512 lines x 614 samples x 224 bands, reflectance x 10000
    USGS_1995_Library.mat       USGS library resampled to the AVIRIS bands (498 spectra)
    Urban_R162.mat              HYDICE Urban scene, 162 bands
    spectral_library_urban.mat  its spectral library

Every download is checked against the SHA-256 recorded below, so a run from
these files uses exactly the inputs of the published tables. The Cuprite scene
is fetched in NASA/JPL's raw format (16-bit big-endian integers, band
interleaved by pixel) and written to cuprite.mat unchanged, as an int16 array
of shape (512, 614, 224) under the key "cube". Its SHA-256 is that of the raw
file, and --check recomputes it from the array, so the check does not depend on
how scipy writes the .mat file.

Run from the experiment/ directory:
    uv run python -m common.fetch_nncg_data            # download what is missing
    uv run python -m common.fetch_nncg_data --check    # verify the files in data/
    uv run python -m common.fetch_nncg_data --force    # download everything again

Exit status: 0 if every file is present and matches its checksum, 1 otherwise.
"""

import argparse
import hashlib
import shutil
import ssl
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

HERE = Path(__file__).resolve().parents[1]  # experiment/
DATA = HERE / "data"

_BORSOI = "https://raw.githubusercontent.com/ricardoborsoi/MUA_SparseUnmixing/master/"
_JPL = "f970619t01p02_r02c/f970619t01p02_r02_sc03.a.rfl"

#: Cuprite scene 3 as distributed by NASA/JPL: lines, samples, bands (BIP, >i2).
CUPRITE_SHAPE = (512, 614, 224)

#: file in data/ -> (mirror URLs, tried in order; SHA-256 of the downloaded file).
FILES = {
    "cuprite.mat": (
        ["https://popo.jpl.nasa.gov/pub/Nandini/" + _JPL,
         "https://avng.jpl.nasa.gov/pub/ABoselli/" + _JPL],
        "7070d75c7e7c0622bfba31cd0976fcf4b016a7859e9b5334b474b1121d3d1d05"),
    "USGS_1995_Library.mat": (
        [_BORSOI + "USGS_1995_Library.mat"],
        "fe2be84e4da2abf6ab00091b36f30a1a8dd247d18a78146f61235c8b5229da63"),
    "Urban_R162.mat": (
        [_BORSOI + "real_data/Urban_R162.mat"],
        "aa8fb6d46ad229dee1a77ebaffea8f1d6a88cec80ebb101cd1975fb54cda9862"),
    "spectral_library_urban.mat": (
        [_BORSOI + "real_data/spectral_library_urban.mat"],
        "19047fa928b762ed1ca9405e56b0085845c56db1c18d7c176f3a51a467af8d83"),
}


def sha256_file(path):
    """SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_cuprite(path):
    """SHA-256 of the cube in cuprite.mat, re-encoded as the raw JPL file."""
    mat = loadmat(path)
    cube = max((v for v in mat.values() if isinstance(v, np.ndarray) and v.ndim == 3),
               key=np.size, default=None)
    if cube is None or cube.shape != CUPRITE_SHAPE or cube.dtype.kind not in "iu":
        return None
    return hashlib.sha256(np.ascontiguousarray(cube, dtype=">i2").tobytes()).hexdigest()


def digest(name, path):
    """The checksum of a file in data/, comparable with FILES[name][1]."""
    return sha256_cuprite(path) if name == "cuprite.mat" else sha256_file(path)


def _tls_context():
    """certifi's CA bundle if installed (it comes with requests), else the default.

    The JPL servers chain to Sectigo's 2021 root, which some Python builds'
    default CA files lack although the operating system trusts it.
    """
    try:
        import certifi
    except ImportError:  # pragma: no cover - certifi ships with requests
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download(urls, target):
    """Download the first URL that works to target; raise if none does."""
    errors, ctx = [], _tls_context()
    for url in urls:
        print(f"  from {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60, context=ctx) as resp, \
                    open(target, "wb") as out:
                shutil.copyfileobj(resp, out, 1 << 20)
            return
        except OSError as exc:  # URLError and socket timeouts are OSErrors
            errors.append(f"{url}: {exc}")
    raise OSError("every mirror failed:\n    " + "\n    ".join(errors))


def fetch(name, force=False):
    """Download one file into data/ and verify it. Returns True if it matches."""
    path = DATA / name
    urls, expected = FILES[name]
    if path.exists() and not force:
        return check(name)
    print(f"downloading {name} ...", flush=True)
    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        raw = Path(tmp) / "download"
        download(urls, raw)
        got = sha256_file(raw)
        if got != expected:
            print(f"  FAILED: SHA-256 {got}, expected {expected}; data/ unchanged")
            return False
        if name == "cuprite.mat":
            cube = np.fromfile(raw, dtype=">i2").reshape(CUPRITE_SHAPE)
            savemat(Path(tmp) / name, {"cube": cube.astype(np.int16)})
            raw = Path(tmp) / name
        raw.replace(path)
    print(f"  ok: {path}")
    return True


def check(name):
    """Verify one file in data/ against its recorded checksum."""
    path = DATA / name
    if not path.exists():
        print(f"{name}: missing")
        return False
    if digest(name, path) != FILES[name][1]:
        print(f"{name}: does not match the recorded SHA-256 (--force downloads it again)")
        return False
    print(f"{name}: ok")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only verify the files in data/")
    ap.add_argument("--force", action="store_true", help="download every file again")
    ap.add_argument("files", nargs="*", metavar="FILE",
                    help=f"only these files (default: all of {', '.join(FILES)})")
    args = ap.parse_args(argv)
    unknown = sorted(set(args.files) - set(FILES))
    if unknown:
        ap.error(f"unknown file(s): {', '.join(unknown)}")
    names = args.files or list(FILES)
    ok = [check(n) if args.check else fetch(n, args.force) for n in names]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
