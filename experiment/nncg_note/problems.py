"""Test-problem generators for the "Non-Negative Conjugate Gradients" study.

The planted-optimum synthetic SPD family and Hansen's ill-posed NNLS test
problems (``shaw``, ``phillips``) that the experiment_nncg* scripts solve. These
live here because they are inputs to the study, not part of the :mod:`nncg`
solver package the scripts now call — the solvers themselves come from
``nncg`` (and ``nncg.krylov``), with dense operands wrapped in
``cvx.linalg.DenseOperator``.
"""

from __future__ import annotations

import numpy as np


def make_problem(n, kappa, support_frac=0.5, seed=0):
    """A = Q diag(lambda) Q^T with condition number kappa and a planted optimum.

    Returns (A, b, x_star, s_star). The spectrum is geometric on [1, kappa], so
    lambda_min = 1 and lambda_max = kappa. A support of size round(support_frac*n)
    is chosen; x* is positive there and zero elsewhere, s* is zero there and
    positive elsewhere, and b = A x* - s*. Then s* = A x* - b is the reduced
    gradient, complementary slackness holds coordinate-wise, and x* is the unique
    minimiser of min_{x>=0} 1/2 x^T A x - b^T x.
    """
    rng = np.random.default_rng(seed)
    eig = np.geomspace(1.0, kappa, n)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * eig) @ Q.T
    A = 0.5 * (A + A.T)

    k = max(1, int(round(support_frac * n)))
    perm = rng.permutation(n)
    supp = perm[:k]

    x_star = np.zeros(n)
    x_star[supp] = rng.uniform(0.5, 1.5, size=k)
    s_star = np.zeros(n)
    off = perm[k:]
    s_star[off] = rng.uniform(0.5, 1.5, size=n - k)
    b = A @ x_star - s_star
    return A, b, x_star, s_star


def shaw(n):
    """The `shaw` test problem from Hansen's Regularization Tools.

    A one-dimensional image-restoration model: a first-kind Fredholm integral
    equation discretised by the midpoint rule on (-pi/2, pi/2). Returns the
    symmetric kernel matrix M (n x n), the exact solution x (two Gaussian
    humps, strictly positive, hence a genuine non-negative target), and the
    right-hand side d = M x. M is numerically rank-deficient, so the Gram
    operator A = M^T M is numerically singular; see experiment_nncg_regu.py.
    """
    h = np.pi / n
    i = np.arange(1, n + 1)
    s = (i - 0.5) * h - np.pi / 2                    # midpoints in (-pi/2, pi/2)
    S, T = np.meshgrid(s, s, indexing="ij")
    co = np.cos(S) + np.cos(T)
    u = np.pi * (np.sin(S) + np.sin(T))
    with np.errstate(divide="ignore", invalid="ignore"):
        sinc = np.where(u == 0.0, 1.0, np.sin(u) / u)
    M = (co ** 2) * (sinc ** 2) * h
    a1, c1, t1 = 2.0, 6.0, 0.8                        # Hansen's canonical params
    a2, c2, t2 = 1.0, 2.0, -0.5
    x = a1 * np.exp(-c1 * (s - t1) ** 2) + a2 * np.exp(-c2 * (s - t2) ** 2)
    return M, x, M @ x


def phillips(n):
    """The `phillips` test problem from Hansen's Regularization Tools.

    A deconvolution with a symmetric banded Toeplitz kernel M. The exact
    solution phi(t) = 1 + cos(pi t/3) on |t| <= 3 (zero outside) is
    non-negative with a known support, so about half the components sit at the
    bound: a genuinely large, structured active set, and (with light noise) a
    signal the solver should recover. Returns (M, x, d = M x); n must be a
    multiple of 4.
    """
    if n % 4 != 0:
        raise ValueError("phillips: n must be a multiple of 4")
    h = 12.0 / n
    n4 = n // 4
    c = np.cos(np.arange(-1, n4 + 1) * 4.0 * np.pi / n)
    r = np.zeros(n)
    r[:n4] = h + 9.0 / (h * np.pi ** 2) * (2 * c[1:n4 + 1] - c[:n4] - c[2:n4 + 2])
    r[n4] = h / 2.0 + 9.0 / (h * np.pi ** 2) * (np.cos(4.0 * np.pi / n) - 1.0)
    diff = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    M = r[diff]                                       # symmetric Toeplitz kernel
    t = (np.arange(1, n + 1) - 0.5) * h - 6.0         # grid on (-6, 6)
    x = np.where(np.abs(t) < 3.0, 1.0 + np.cos(np.pi * t / 3.0), 0.0)
    return M, x, M @ x


# ---------------------------------------------------------------------------
# Further Regularization Tools problems (standard NNLS benchmarks).
# All four are first-kind Fredholm equations with a non-negative
# exact solution, discretised by the midpoint rule on n points. gravity and
# foxgood follow Hansen's own discretisation; for baart and deriv2 Hansen uses a
# Galerkin method, and the midpoint versions here keep his kernels, intervals
# and solutions. Each returns (M, x, d = M x) like shaw/phillips.
# ---------------------------------------------------------------------------

def _midpoints(a, b, n):
    """The n midpoints of a uniform partition of [a, b] and the cell width."""
    h = (b - a) / n
    return a + h * (np.arange(n) + 0.5), h


def gravity(n, depth=0.25):
    """`gravity` (example 1): 1-D gravity surveying, kernel d (d^2 + (s-t)^2)^(-3/2).

    Mass distribution x(t) = sin(pi t) + 0.5 sin(2 pi t) = sin(pi t)(1 + cos(pi t)),
    non-negative on [0, 1]; source and measurement intervals are both [0, 1].
    """
    t, h = _midpoints(0.0, 1.0, n)
    S, T = np.meshgrid(t, t, indexing="ij")
    M = h * depth / (depth ** 2 + (S - T) ** 2) ** 1.5
    x = np.sin(np.pi * t) + 0.5 * np.sin(2.0 * np.pi * t)
    return M, x, M @ x


def foxgood(n):
    """`foxgood`: kernel sqrt(s^2 + t^2) on [0, 1]^2 with solution x(t) = t."""
    t, h = _midpoints(0.0, 1.0, n)
    S, T = np.meshgrid(t, t, indexing="ij")
    M = h * np.sqrt(S ** 2 + T ** 2)
    x = t.copy()
    return M, x, M @ x


def baart(n):
    """`baart`: kernel exp(s cos t), s in [0, pi/2], t in [0, pi], solution sin t."""
    s, _ = _midpoints(0.0, np.pi / 2.0, n)
    t, h = _midpoints(0.0, np.pi, n)
    S, T = np.meshgrid(s, t, indexing="ij")
    M = h * np.exp(S * np.cos(T))
    x = np.sin(t)
    return M, x, M @ x


def deriv2(n):
    """`deriv2` (example 1): Green's function of -d^2/ds^2 on [0, 1], solution x(t) = t.

    K(s, t) = s (t - 1) for s < t and t (s - 1) for s >= t.
    """
    t, h = _midpoints(0.0, 1.0, n)
    S, T = np.meshgrid(t, t, indexing="ij")
    M = h * np.where(S < T, S * (T - 1.0), T * (S - 1.0))
    x = t.copy()
    return M, x, M @ x


#: The Regularization Tools problems of the standard-NNLS benchmark, by name.
REGTOOLS = {
    "shaw": shaw,
    "phillips": phillips,
    "gravity": gravity,
    "foxgood": foxgood,
    "baart": baart,
    "deriv2": deriv2,
}


def regularised_nnls(name, n, alpha=1e-4, noise=1e-3, seed=0):
    """A Tikhonov-regularised NNLS instance built from a Regularization Tools problem.

    Takes the problem's kernel M and exact data d, adds Gaussian noise of relative
    size ``noise`` (so the unconstrained least-squares solution oscillates into
    negative territory and the bound becomes active), and returns the QP

        min_{x >= 0} 1/2 ||M x - d||^2 + beta/2 ||x||^2,
        A = M^T M + beta I,  b = M^T d,   beta = alpha * ||M||_2^2.

    Scaling the ridge by lambda_max(M^T M) fixes the condition number,
    kappa(A) = 1 + 1/alpha up to the tiny lambda_min(M^T M), independently of the
    problem and of n. Returns ``(M, d_noisy, beta, x_true)``; A is never formed.
    """
    M, x_true, d = REGTOOLS[name](n)
    g = np.random.default_rng(seed).standard_normal(len(d))
    d_noisy = d + noise * np.linalg.norm(d) * g / np.linalg.norm(g)
    from scipy.sparse.linalg import svds

    sigma_max = float(svds(M, k=1, return_singular_vectors=False, random_state=0)[0])
    beta = alpha * sigma_max ** 2
    return M, d_noisy, beta, x_true


# ---------------------------------------------------------------------------
# Bound-constrained QPs from elliptic variational inequalities (the
# More-Toraldo / MINPACK-2 problems). Both are discretised by
# five-point finite differences on the interior nodes of a uniform grid, so A is
# a sparse symmetric M-matrix (positive diagonal, non-positive off-diagonal,
# irreducibly diagonally dominant). Each returns (A, b, meta) with A a scipy
# CSR matrix and the problem in the form min_{x >= 0} 1/2 x^T A x - b^T x.
# ---------------------------------------------------------------------------

def _laplacian_1d(m, h):
    """Dirichlet second-difference matrix (1/h^2) tridiag(-1, 2, -1) of size m."""
    import scipy.sparse as sp

    e = np.ones(m)
    return sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1]) / h ** 2


def obstacle(nx, load=1.0):
    """Single-obstacle problem on the unit square, shifted to a non-negativity constraint.

    Minimise 1/2 int |grad v|^2 - load * v over v = 0 on the boundary and
    v >= psi, with the obstacle psi = (sin(9.2 s) sin(9.3 t))^3 (the lower obstacle
    of the MINPACK-2 obstacle problem; its upper obstacle is dropped, since the
    method treats one-sided bounds only). With L the five-point Laplacian scaled by
    h^2 and x = v - psi >= 0 the problem reads min_{x>=0} 1/2 x^T L x - b^T x with
    b = h^2 load - L psi. Returns ``(A, b, meta)``, meta holding the grid and psi.
    """
    import scipy.sparse as sp

    h = 1.0 / (nx + 1)
    s = h * np.arange(1, nx + 1)
    S, T = np.meshgrid(s, s, indexing="ij")
    psi = (np.sin(9.2 * S) * np.sin(9.3 * T)) ** 3
    L1 = _laplacian_1d(nx, 1.0)                       # h^2-scaled stencil
    eye = sp.identity(nx)
    A = (sp.kron(L1, eye) + sp.kron(eye, L1)).tocsr()
    psi = psi.ravel()
    b = h ** 2 * load * np.ones(nx * nx) - A @ psi
    return A, b, {"nx": nx, "ny": nx, "psi": psi, "h": h}


def journal_bearing(nx, ecc=0.1, half_width=10.0):
    """MINPACK-2 journal bearing problem (pressure in a lubricated bearing).

    Minimise int 1/2 w_q |grad v|^2 - w_l v over v >= 0, v = 0 on the boundary of
    (0, 2 pi) x (0, 2 half_width), with w_q(s) = (1 + ecc cos s)^3 and
    w_l(s) = ecc sin s. Discretised on an nx x nx interior grid by the
    conservative five-point scheme with w_q evaluated at the cell faces, scaled by
    the cell area, so A is a symmetric M-matrix. The bound is natively x >= 0; no
    shift is needed. Returns ``(A, b, meta)``.
    """
    import scipy.sparse as sp

    hx = 2.0 * np.pi / (nx + 1)
    hy = 2.0 * half_width / (nx + 1)
    s = hx * np.arange(1, nx + 1)
    wq = lambda u: (1.0 + ecc * np.cos(u)) ** 3     # noqa: E731
    w_minus, w_plus = wq(s - hx / 2.0), wq(s + hx / 2.0)
    # x-direction: variable coefficient on faces, scaled by hy/hx (area / hx^2)
    Dx = sp.diags([-w_minus[1:], w_minus + w_plus, -w_plus[:-1]], [-1, 0, 1]) * (hy / hx)
    # y-direction: coefficient w_q(s_i) constant along each line, scaled by hx/hy
    Ly = _laplacian_1d(nx, 1.0) * (hx / hy)
    A = (sp.kron(Dx, sp.identity(nx)) + sp.kron(sp.diags(wq(s)), Ly)).tocsr()
    S = np.repeat(s, nx)                              # first index runs over s
    b = hx * hy * ecc * np.sin(S)
    return A, b, {"nx": nx, "ny": nx, "hx": hx, "hy": hy}


def obstacle_3d(nx, load=1.0):
    """Three-dimensional analogue of :func:`obstacle` on the unit cube.

    Minimise 1/2 int |grad v|^2 - load * v over v = 0 on the boundary and
    v >= psi, psi = (sin(9.2 s) sin(9.3 t) sin(9.4 u))^3, discretised by the
    seven-point Laplacian (scaled by h^2) on an nx^3 interior grid and shifted to
    x = v - psi >= 0 as in two dimensions. Returns ``(A, b, meta)``.
    """
    import scipy.sparse as sp

    h = 1.0 / (nx + 1)
    s = h * np.arange(1, nx + 1)
    S, T, U = np.meshgrid(s, s, s, indexing="ij")
    psi = ((np.sin(9.2 * S) * np.sin(9.3 * T) * np.sin(9.4 * U)) ** 3).ravel()
    L1 = _laplacian_1d(nx, 1.0)                       # h^2-scaled stencil
    eye = sp.identity(nx)
    A = (sp.kron(sp.kron(L1, eye), eye) + sp.kron(sp.kron(eye, L1), eye)
         + sp.kron(sp.kron(eye, eye), L1)).tocsr()
    b = h ** 2 * load * np.ones(nx ** 3) - A @ psi
    return A, b, {"nx": nx, "psi": psi, "h": h}


#: The PDE bound-constrained QPs of the benchmark, by name: (generator, kwargs).
#: The three obstacle loads give about 96 %, 60 % and 9 % free nodes, so the
#: family spans dense to sparse optimal supports.
PDE_QPS = {
    "obstacle (c=1)": (obstacle, {"load": 1.0}),
    "obstacle (c=-50)": (obstacle, {"load": -50.0}),
    "obstacle (c=-200)": (obstacle, {"load": -200.0}),
    "bearing (e=0.1)": (journal_bearing, {"ecc": 0.1}),
    "bearing (e=0.5)": (journal_bearing, {"ecc": 0.5}),
}


#: Three-dimensional obstacle problems of the multigrid experiment
#: (experiment_nncg_pde_amg.py), by name: (generator, kwargs).
PDE_QPS_3D = {
    "obstacle 3-D (c=1)": (obstacle_3d, {"load": 1.0}),
    "obstacle 3-D (c=-50)": (obstacle_3d, {"load": -50.0}),
    "obstacle 3-D (c=-200)": (obstacle_3d, {"load": -200.0}),
}
