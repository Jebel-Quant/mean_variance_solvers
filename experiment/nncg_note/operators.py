"""A faster column slice for :class:`cvx.linalg.GramOperator`.

``GramOperator.restricted`` and ``GramOperator.block_matvec`` slice the factor
with ``M[:, idx]``. For a C-contiguous ``M`` that returns an array which is not
C-contiguous, and ``restricted`` then copies it a second time with
``np.ascontiguousarray``. ``np.take(M, idx, axis=1)`` gathers the columns
straight into a C-contiguous array: identical values, about 13 times faster
for a 4096 x 4096 factor (cvx-linalg 0.9.6; reported upstream as
Jebel-Quant/linalg#218). The CG inner solve of ``nncg`` calls ``restricted``
once per outer step, so on large Gram operators the copy is a visible part of
the run time.

:class:`FastGramOperator` overrides only these two methods; everything else,
including the results, is that of ``GramOperator``.
"""

from __future__ import annotations

import numpy as np
from cvx.linalg import GramOperator


def _index(free):
    """Integer indices from an index array, a list or a boolean mask."""
    arr = np.asarray(free)
    if arr.dtype == bool:
        return np.flatnonzero(arr)
    return arr.astype(np.intp, copy=False).ravel()


class FastGramOperator(GramOperator):
    """``GramOperator`` whose column slices are taken with ``np.take``."""

    def restricted(self, free):
        """Return the free block ``M[:, free]`` as a (fast) Gram operator."""
        return FastGramOperator(np.take(self._m, _index(free), axis=1), ridge=self._ridge)

    def block_matvec(self, rows, cols, v):
        """Return ``A[rows, cols] @ v = M[:, rows].T @ (M[:, cols] @ v)`` plus the ridge overlap."""
        rows, cols = _index(rows), _index(cols)
        product = np.take(self._m, rows, axis=1).T @ (np.take(self._m, cols, axis=1) @ v)
        if not self._ridge:
            return product
        # the ridge couples only positions where a row index equals a column index
        _common, r_idx, c_idx = np.intersect1d(rows, cols, return_indices=True)
        diag = np.zeros_like(product)
        diag[r_idx] = (self._ridge * np.asarray(v)[c_idx].T).T
        return product + diag
