"""Tests of the LaTeX number formatting of the NNCG macros."""

import math

import pytest
from nncg_note.texfmt import blas_version, tex_sci


@pytest.mark.parametrize(
    ("v", "digits", "expected"),
    [
        (9e-9, 0, r"9\cdot 10^{-9}"),
        (1e-6, 0, r"1\cdot 10^{-6}"),
        (9e4, 0, r"9\cdot 10^{4}"),
        (1.23e-3, 1, r"1.2\cdot 10^{-3}"),
        (-2e-5, 0, r"-2\cdot 10^{-5}"),
        (0.0, 0, "0"),
        (math.inf, 0, r"\infty"),
        (-math.inf, 0, r"-\infty"),
        (math.nan, 0, r"\mathrm{NaN}"),
    ],
)
def test_tex_sci(v, digits, expected):
    assert tex_sci(v, digits) == expected


@pytest.mark.parametrize(
    ("name", "version", "expected"),
    [
        ("OpenBLAS", "0.3.31.188.0", "0.3.31"),
        ("OpenBLAS", "0.3.28", "0.3.28"),
        ("Intel MKL", "2024.2.1.1", "2024.2.1.1"),
        ("OpenBLAS", None, ""),
    ],
)
def test_blas_version(name, version, expected):
    assert blas_version(name, version) == expected
