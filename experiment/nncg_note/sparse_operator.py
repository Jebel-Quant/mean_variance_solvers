"""A :class:`cvx.linalg.SymmetricOperator` over a scipy sparse matrix.

The PDE bound-constrained QPs of the benchmark (obstacle and journal bearing
problems, :mod:`nncg_note.problems`) have a sparse five-point matrix. The
active-set loop only needs block products, so it runs on this operator exactly
as on a matrix-free one: every product costs ``O(nnz)``. The direct free-block
solve uses a sparse LU factorisation of ``A[F, F]`` (SuperLU, COLAMD ordering),
which is what the "active set + direct" variant and the Kim--Park baseline use
on these problems.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from cvx.linalg import SymmetricOperator
from scipy.sparse.linalg import splu


class SparseOperator(SymmetricOperator):
    """Symmetric positive definite operator stored as a scipy sparse matrix."""

    def __init__(self, a):
        """Store ``a`` in CSR format (it is assumed symmetric positive definite)."""
        self._a = sp.csr_matrix(a, dtype=np.float64)

    @property
    def n(self) -> int:
        """Dimension of the operator."""
        return self._a.shape[0]

    @property
    def matrix(self):
        """The underlying CSR matrix."""
        return self._a

    @property
    def diag(self):
        """The diagonal of ``A``."""
        return self._a.diagonal()

    def matvec(self, x):
        """Return ``A @ x``."""
        return self._a @ x

    def block_matvec(self, rows, cols, v):
        """Return ``A[rows, cols] @ v``."""
        return self._a[np.asarray(rows)][:, np.asarray(cols)] @ v

    def restricted(self, free):
        """Return the operator of ``A[free, free]`` with pre-sliced storage."""
        idx = np.asarray(free)
        return SparseOperator(self._a[idx][:, idx])

    def solve_free(self, free, rhs):
        """Return ``A[free, free]^{-1} rhs`` by a sparse LU factorisation."""
        idx = np.asarray(free)
        if idx.size == 0:
            return np.zeros_like(rhs)
        return splu(self._a[idx][:, idx].tocsc()).solve(rhs)

    def rcond_free(self, free):
        """Not estimated for sparse blocks: the direct solve reports singularity itself.

        Use :class:`nncg.Exact` with ``check_conditioning=False`` on this operator.
        """
        raise NotImplementedError("rcond_free is not available for SparseOperator")
