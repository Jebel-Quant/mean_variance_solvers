"""Multigrid pieces for the PDE obstacle problems: an AMG inner solve and grid prolongation.

On the obstacle and journal-bearing QPs (five-point stencil in 2-D, seven-point
in 3-D) the free block ``A[F, F]`` is again a discrete Laplacian, with Dirichlet
conditions on the active set. Plain CG on it needs ``O(h^-1)`` iterations per
outer step. :class:`AmgCG` instead preconditions CG with one smoothed-aggregation
V-cycle (pyamg), built afresh on every free block, which keeps the count nearly
independent of the mesh.

:func:`prolong` interpolates a solution from a coarse interior grid to a finer
one, both uniform on the same square or cube with zero boundary values. Its
positive part gives the warm start of a coarse-to-fine (nested) solve; it is
only a starting guess, so the zero boundary values need not match the problem.
"""

from __future__ import annotations

import time

import numpy as np
import pyamg
import scipy.sparse as sp
from nncg.krylov import KrylovConfig, pcg
from scipy.interpolate import RegularGridInterpolator


class AmgCG:
    """Inner solver for :class:`nncg.ActiveSetSolver`: CG on ``A[F, F]`` with an AMG preconditioner.

    Args:
        a: The assembled sparse matrix ``A`` (the free blocks are sliced from it).
        tol: Relative residual tolerance of each CG solve.
        maxit: Iteration cap of each CG solve (default ``100 n``).

    Attributes:
        setup_seconds: Total time spent building the AMG hierarchies.
    """

    def __init__(self, a, tol, maxit=None):
        """Store ``A`` in CSR form and the CG settings."""
        self.a = sp.csr_matrix(a)
        self.tol = tol
        self.maxit = maxit if maxit is not None else 100 * self.a.shape[0]
        self.setup_seconds = 0.0

    def solve(self, op, idx, rhs, x0):  # noqa: ARG002 -- op is the operator of A; the matrix is self.a
        """Solve ``A[F, F] y = rhs`` by AMG-preconditioned CG, warm-started at ``x0``."""
        idx = np.asarray(idx)
        if idx.size == 0:
            return np.zeros(0), 0
        block = self.a[idx][:, idx].tocsr()
        t0 = time.perf_counter()
        ml = pyamg.smoothed_aggregation_solver(block, max_coarse=50)
        self.setup_seconds += time.perf_counter() - t0
        vcycle = ml.aspreconditioner(cycle="V")
        config = KrylovConfig(precond=lambda r: vcycle @ r, tol=self.tol, maxit=self.maxit, x0=x0)
        return pcg(lambda v: block @ v, rhs, config)


def prolong(x_coarse, nf, dim=2):
    """Multilinear interpolation from an ``nc^dim`` to an ``nf^dim`` interior grid.

    Both grids are uniform on the unit square or cube (any box maps onto it) with
    their nodes at ``(i + 1) / (n + 1)``; the boundary values are zero.

    Args:
        x_coarse: Values on the coarse interior nodes, length ``nc^dim`` (row-major).
        nf: Number of interior nodes per direction of the fine grid.
        dim: Space dimension (2 or 3).

    Returns:
        The interpolated values on the fine interior nodes, length ``nf^dim``.
    """
    nc = int(round(len(x_coarse) ** (1.0 / dim)))
    if nc ** dim != len(x_coarse):
        msg = f"prolong: length {len(x_coarse)} is not a {dim}-th power"
        raise ValueError(msg)
    padded = np.zeros((nc + 2,) * dim)
    padded[(slice(1, -1),) * dim] = np.reshape(x_coarse, (nc,) * dim)
    t_coarse = np.linspace(0.0, 1.0, nc + 2)
    t_fine = np.arange(1, nf + 1) / (nf + 1)
    interp = RegularGridInterpolator((t_coarse,) * dim, padded)
    mesh = np.meshgrid(*((t_fine,) * dim), indexing="ij")
    return interp(np.column_stack([m.ravel() for m in mesh]))
