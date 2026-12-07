"""Number formatting for the LaTeX macros the NNCG experiment scripts write.

The macros are used in math mode in the paper, so a number such as 9e-09 must
be written ``9\\cdot 10^{-9}``; Python's ``:.0e`` would render as ``9e - 09``.
"""

import math


def tex_sci(v, digits=0):
    """``9\\cdot 10^{-9}`` for 9e-9, with ``digits`` decimals in the mantissa (math mode).

    Zero is ``0``, and a non-finite value is ``\\infty`` (with its sign) or ``\\mathrm{NaN}``.
    """
    v = float(v)
    if v == 0.0:
        return "0"
    if math.isnan(v):
        return r"\mathrm{NaN}"
    if math.isinf(v):
        return r"\infty" if v > 0 else r"-\infty"
    mant, expo = f"{v:.{digits}e}".split("e")
    return f"{mant}\\cdot 10^{{{int(expo)}}}"


def blas_version(name, version):
    """The BLAS version as quoted in the paper: OpenBLAS ``major.minor.patch`` only.

    The ``scipy-openblas`` wheels report their own build number after the
    OpenBLAS release, e.g. ``0.3.31.188.0`` for OpenBLAS 0.3.31; the full string
    stays in ``nncg_machine.txt``.
    """
    version = str(version or "")
    if name == "OpenBLAS":
        return ".".join(version.split(".")[:3])
    return version
