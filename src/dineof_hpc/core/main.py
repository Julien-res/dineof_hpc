# -*- coding: utf-8 -*-
"""Numerical core of the Data Interpolating Empirical Orthogonal Functions method.

NumPy-only core, without file-format logic. Missing values are ``NaN`` on input.
Main entry point: :func:`dineof`. Arrays are ``(space, time)`` internally and
``(time, y, x)`` for gridded input. Features: cross-validation on withheld points,
optional temporal diffusion, chunked updates, several eigensolvers and the
analytical OI error of the retained EOF modes.

Mathematical & Methodological References:
    - Beckers, J. M., & Rixen, M. (2003). EOF calculations and data filling from
      incomplete oceanographic datasets. J. Atmos. Oceanic Technol., 20(12), 1839-1856.
    - Beckers, J.-M., Barth, A., & Alvera-Azcarate, A. (2006). DINEOF reconstruction of
      clouded images including error maps - application to the Sea-Surface Temperature
      around Corsican Island. Ocean Science, 2(2), 183-199.
    - Alvera-Azcarate, A., Barth, A., Sirjacobs, D., & Beckers, J.-M. (2009). Enhancing
      temporal correlations in EOF expansions for the reconstruction of missing data
      using DINEOF. Ocean Science, 5(4), 475-485.
    - Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness:
      probabilistic algorithms for constructing approximate matrix decompositions.
      SIAM Review, 53(2), 217-288.
"""

from __future__ import annotations

import functools
import os
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.linalg import eigh
from joblib import cpu_count
from scipy.sparse.linalg import eigsh

try:
    import numba
    from numba import jit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

# Number of workers for the row-split covariance product; set by dineof().
_GRAM_WORKERS = 1
_GRAM_POOL: ThreadPoolExecutor | None = None


# =============================================================================
#                   TEMPORAL DIFFUSION AND SPECTRAL OPERATORS
# =============================================================================

def _diff_implicit_1d_python(
    x: NDArray[np.float32],
    B: NDArray[np.float32],
    alpha: float,
    numit: int
) -> NDArray[np.float32]:
    """Apply an unconditionally stable 1D implicit Laplacian diffusion filter.

    Solves the backward Euler system (I - alpha * L) B^{n+1} = B^n on non-uniform
    temporal grids using finite volumes with half-cell boundary control volumes
    and zero-flux (Neumann) boundary conditions. The resulting strictly diagonally
    dominant tridiagonal system is solved directly via the Thomas algorithm in O(N).

    Parameters
    ----------
    x : NDArray[np.float32]
        1D temporal coordinates in decimal days (length N).
    B : NDArray[np.float32]
        1D array or matrix row representing the temporal covariance slice.
    alpha : float
        Laplacian temporal diffusion coefficient (dimension: time^2).
    numit : int
        Number of filtering iterations.

    Notes
    -----
    The boundary control volumes are half-sized. This is the finite-volume
    equivalent of a zero normal derivative at both ends of the time axis.

    Returns
    -------
    NDArray[np.float32]
        Smoothed array of length N.
    """
    N = len(B)
    if N < 2 or alpha <= 0.0 or numit <= 0:
        return B.copy()

    dx = np.diff(x).astype(np.float32)
    dx = np.maximum(dx, 1e-7)

    # Control volume cell widths: boundary cells are defined with half-width
    dxe = np.empty(N, dtype=np.float32)
    dxe[0] = 0.5 * dx[0]
    dxe[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    dxe[-1] = 0.5 * dx[-1]

    # Tridiagonal coefficients: a_i * y_{i-1} + b_i * y_i + c_i * y_{i+1} = d_i
    a = np.zeros(N, dtype=np.float32)
    b = np.ones(N, dtype=np.float32)
    c = np.zeros(N, dtype=np.float32)

    c[0] = -alpha / (dx[0] * dxe[0])
    b[0] = 1.0 - c[0]

    for i in range(1, N - 1):
        a[i] = -alpha / (dx[i - 1] * dxe[i])
        c[i] = -alpha / (dx[i] * dxe[i])
        b[i] = 1.0 - a[i] - c[i]

    a[-1] = -alpha / (dx[-1] * dxe[-1])
    b[-1] = 1.0 - a[-1]

    res = B.copy()
    cp = np.empty(N, dtype=np.float32)
    dp = np.empty(N, dtype=np.float32)

    for _ in range(numit):
        cp[0] = c[0] / b[0]
        dp[0] = res[0] / b[0]
        for i in range(1, N):
            denom = b[i] - a[i] * cp[i - 1]
            cp[i] = c[i] / denom
            dp[i] = (res[i] - a[i] * dp[i - 1]) / denom

        res[-1] = dp[-1]
        for i in range(N - 2, -1, -1):
            res[i] = dp[i] - cp[i] * res[i + 1]

    return res

if HAS_NUMBA:
    _dindiff = jit(nopython=True)(_diff_implicit_1d_python)
else:
    _dindiff = _diff_implicit_1d_python


def _get_diff(
    B: NDArray[np.float32],
    arr_time: NDArray[np.float32],
    alpha: float,
    numit: int
) -> NDArray[np.float32]:
    """Apply the 1D diffusion filter to each covariance row.

    Parameters
    ----------
    B : NDArray[np.float32]
        Square temporal covariance matrix with shape ``(N, N)``.
    arr_time : NDArray[np.float32]
        Temporal coordinates in decimal days.
    alpha : float
        Diffusion coefficient passed to :func:`_diff_implicit_1d_python`.
    numit : int
        Number of implicit filter passes per row.

    Returns
    -------
    NDArray[np.float32]
        Filtered covariance matrix, transposed to preserve the operator's
        historical orientation.
    """
    Bp = np.zeros_like(B)
    for i in range(B.shape[1]):
        Bp[i] = _dindiff(arr_time, B[i], alpha, numit)
    return np.transpose(Bp)


def _resolve_solver(solver: str, N: int, nev: int) -> str:
    """Resolve spectral solver selection based on temporal dimension and mode rank.

    Parameters
    ----------
    solver : str
        Specified solver mode ('auto', 'dense', 'lanczos', 'randomized').
    N : int
        Temporal dimension (number of dates).
    nev : int
        Truncation rank (number of EOF modes).

    Returns
    -------
    str
        Resolved solver name ('dense', 'lanczos', or 'randomized').
    """
    if solver != 'auto':
        return solver

    # Security check: ARPACK needs N > nev with a minimal Krylov subspace
    if N <= nev + 5 or N < 50:
        return 'dense'

    # Benchmark: N*(k) ≈ max(70, 10 * k)
    n_crossover = max(70, 10 * nev)

    return 'dense' if N <= n_crossover else 'lanczos'


def _row_split_gram(A: NDArray[np.float32], n_workers: int) -> NDArray[np.float32]:
    """Compute ``A.T @ A`` as a sum of row-block products evaluated in parallel.

    BLAS parallelizes this product over the short time dimension and barely
    scales with threads. Splitting the rows instead, with single-threaded BLAS
    per block, scales almost linearly up to the number of physical cores.
    """
    global _GRAM_POOL
    if _GRAM_POOL is None or _GRAM_POOL._max_workers != n_workers:
        _GRAM_POOL = ThreadPoolExecutor(max_workers=n_workers)
    edges = np.linspace(0, A.shape[0], n_workers + 1).astype(np.int64)

    def block(k: int) -> NDArray[np.float32]:
        A_k = A[edges[k]:edges[k + 1]]
        return A_k.T @ A_k

    parts = list(_GRAM_POOL.map(block, range(n_workers)))
    B = parts[0]
    for part in parts[1:]:
        B += part
    return B


def _parallel_AtA(
    A: NDArray[np.float32],
    idx_sub: NDArray[np.int64] | None = None,
    scale: float = 1.0,
    subsample_ratio: float = 1.0,
    subsample_min: int = 5_000_000,
    seed: int | None = 42
) -> NDArray[np.float32]:
    """Compute the temporal covariance matrix ``B = A.T @ A``.

    A precomputed ``idx_sub`` takes precedence over random subsampling. When
    rows are sampled, ``scale`` rescales the estimate to the full spatial
    population so that its expected covariance remains unchanged.
    """
    M, N = A.shape
    if idx_sub is not None:
        A_work = A[idx_sub]
    elif (subsample_ratio < 1.0) and (M > subsample_min):
        target = min(max(int(M * subsample_ratio), subsample_min), M)
        rng = np.random.default_rng(seed)
        idx_calc = np.sort(rng.choice(M, size=target, replace=False))
        A_work = A[idx_calc]
        scale = float(M / target)
    else:
        A_work = A
        scale = 1.0

    if _GRAM_WORKERS > 1 and A_work.shape[0] >= 4 * _GRAM_WORKERS:
        return _row_split_gram(A_work, _GRAM_WORKERS) * scale
    return (A_work.T @ A_work) * scale


def _randomized_eigh(
    B: NDArray[np.float32],
    nev: int,
    n_oversamples: int = 10,
    n_iter: int = 2,
    seed: int | None = 42
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute truncated eigendecomposition of a symmetric matrix via randomized SVD.

    Parameters
    ----------
    B : NDArray[np.float32]
        Symmetric covariance matrix of shape (N, N).
    nev : int
        Target number of leading eigenvectors to extract.
    n_oversamples : int, default=10
        Additional random test vectors to improve spectral subspace capture.
    n_iter : int, default=2
        Number of power iterations to accelerate singular value decay.
    seed : int or None, default=42
        Seed for Gaussian matrix generator ensuring iteration stability.

    Returns
    -------
    eigenvalues : NDArray[np.float32]
        Truncated eigenvalues of length nev (sorted descending).
    eigenvectors : NDArray[np.float32]
        Truncated eigenvectors of shape (N, nev).
    """
    N = B.shape[0]
    l = min(nev + n_oversamples, N)

    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((N, l), dtype=np.float32)

    Y = B @ Omega
    for _ in range(n_iter):
        Q, _ = np.linalg.qr(Y, mode='reduced')
        Y = B @ Q

    Q, _ = np.linalg.qr(Y, mode='reduced')

    B_small = Q.T @ (B @ Q)
    eigenvalues_small, V_small = eigh(B_small)

    idx = np.argsort(eigenvalues_small)[::-1][:nev]
    eigenvalues = eigenvalues_small[idx]
    eigenvectors = Q @ V_small[:, idx]

    return eigenvalues.astype(np.float32), eigenvectors.astype(np.float32)


def _ssvd_spectral(
    A: NDArray[np.float32],
    nev: int,
    arr_time: NDArray[np.float32],
    alpha: float,
    numit: int,
    u: NDArray[np.float32] | None,
    s: NDArray[np.float32],
    v: NDArray[np.float32],
    compute_u: bool = True,
    idx_sub: NDArray[np.int64] | None = None,
    scale: float = 1.0,
    solver: str = 'auto',
    seed: int | None = 42,
    shrink: NDArray[np.float32] | None = None
) -> tuple[NDArray[np.float32] | None, NDArray[np.float32], NDArray[np.float32]]:
    """Compute leading EOF modes from the temporal covariance matrix.

    The decomposition is performed on ``A.T @ A`` rather than on the usually
    much larger spatial covariance matrix. Temporal diffusion is applied before
    the eigensolve when ``alpha > 0``.

    Parameters
    ----------
    A : NDArray[np.float32]
        Data matrix of shape (M, N).
    nev : int
        Number of EOF modes to retain.
    arr_time : NDArray[np.float32]
        1D temporal coordinates.
    alpha : float
        Temporal diffusion filter parameter.
    numit : int
        Number of diffusion filter passes.
    u : NDArray[np.float32] or None
        Pre-allocated spatial modes array of shape (M, nev).
    s : NDArray[np.float32]
        Pre-allocated singular values array of shape (nev,).
    v : NDArray[np.float32]
        Pre-allocated temporal modes array of shape (N, nev).
    compute_u : bool
        Whether to compute and normalize spatial modes U.
    idx_sub : NDArray[np.int64] or None
        Optional spatial row indices used for a precomputed covariance sample.
    scale : float
        Covariance scaling factor associated with ``idx_sub``.
    seed : int or None
        Random seed for subsampling reproducibility.
    shrink : NDArray[np.float32] or None
        Optional output array of length ``>= nev``. With ``alpha > 0`` it receives, for each mode,
        ``sqrt(lambda_filtered / v'Bv)`` (``B`` unfiltered): the factor by which the reference
        DINEOF scales each mode, because its singular value is ``sqrt(lambda_filtered)``. It is set
        to 1 when ``alpha == 0``.
    solver : str, default='auto'
        Eigensolver algorithm (any value other than the two below runs 'dense'):
        - 'dense' : LAPACK syevr with subset_by_index (exact MRRR solver).
        - 'lanczos' : ARPACK restarted Lanczos with warm-start (eigsh).
        - 'randomized' : Randomized SVD on covariance (Halko, Martinsson & Tropp, 2011).

    Notes
    -----
    ``v`` contains normalized temporal EOFs. When ``compute_u`` is true,
    ``u`` receives normalized spatial EOFs and ``s`` their corresponding
    singular values. Otherwise only ``s`` and ``v`` are updated.

    Returns
    -------
    tuple[NDArray[np.float32] | None, NDArray[np.float32], NDArray[np.float32]]
        Updated tuple containing (u, s, v).
    """
    N = A.shape[1]
    B = _parallel_AtA(A, idx_sub=idx_sub, scale=scale)

    B_unfiltered = B if (alpha > 0.0 and shrink is not None) else None
    if alpha > 0.0:
        B = _get_diff(B, arr_time, alpha, numit)
        B = _get_diff(B, arr_time, alpha, numit)
        B = 0.5 * (B + B.T)

    if solver == 'randomized' and nev < (N - 15):
        eigenvalues_active, eigenvectors = _randomized_eigh(
            B, nev=nev, n_oversamples=10, n_iter=2, seed=seed
        )
        v[:, :nev] = eigenvectors
    elif solver == 'lanczos' and nev < (N - 1):
        ncv = min(max(2 * nev + 1, 20), N - 1)
        v0 = v[:, 0].copy() if np.any(v[:, 0]) else None
        try:
            eigenvalues, eigenvectors = eigsh(
                B, k=nev, which='LA', ncv=ncv, v0=v0, tol=1e-6, maxiter=N * 3
            )
            v[:, :nev] = np.flip(eigenvectors, axis=1)
            eigenvalues_active = np.flip(eigenvalues)
        except Exception:
            eigenvalues_active, eigenvectors = eigh(
                B, subset_by_index=[N - nev, N - 1], driver='evr'
            )
            v[:, :nev] = np.flip(eigenvectors, axis=1)
    else:
        eigenvalues, eigenvectors = eigh(
            B, subset_by_index=[N - nev, N - 1], driver='evr'
        )
        v[:, :nev] = np.flip(eigenvectors, axis=1)
        eigenvalues_active = np.flip(eigenvalues)

    if shrink is not None:
        shrink[:nev] = 1.0
        if B_unfiltered is not None:
            vk = v[:, :nev].astype(np.float64)
            var_raw = np.einsum('ij,ij->j', vk, B_unfiltered.astype(np.float64) @ vk)
            lam = np.maximum(np.asarray(eigenvalues_active[:nev], dtype=np.float64), 0.0)
            shrink[:nev] = np.sqrt(lam / np.maximum(var_raw, 1e-30))

    if compute_u and (u is not None):
        U_unscaled = A @ v[:, :nev]
        u[:, :nev] = 0.0
        for idx in range(nev):
            norm_u = float(np.linalg.norm(U_unscaled[:, idx]))
            if norm_u > 1e-9:
                u[:, idx] = U_unscaled[:, idx] / norm_u
                s[idx] = norm_u * (float(shrink[idx]) if shrink is not None else 1.0)
            else:
                s[idx] = 0.0
    else:
        s[:nev] = np.sqrt(np.maximum(eigenvalues_active[:nev], 0.0))

    return u, s, v


def _estimate_nev(
    Xa: NDArray[np.float32],
    N: int,
    target_var: float = 0.95,
    max_nev: int = 30,
    min_nev: int = 6,
    subsample_ratio: float = 1.0,
    subsample_min: int = 5_000_000,
    seed: int | None = 42
) -> int:
    """Estimate an EOF rank from the cumulative explained variance.

    The estimate is intentionally conservative: three extra modes are added so
    that cross-validation can inspect a small neighborhood around the variance
    target. The returned rank is always strictly smaller than ``N``.
    """
    if N <= min_nev + 1:
        return max(1, N - 1)

    k_search = min(max_nev + 5, N - 1)

    Xa_clean = np.nan_to_num(Xa, nan=0.0, copy=True)
    B0 = _parallel_AtA(Xa_clean, subsample_ratio=subsample_ratio, subsample_min=subsample_min, seed=seed)

    # Numerical safety check
    B0 = np.nan_to_num(B0, nan=0.0)
    total_var = float(np.trace(B0))

    if total_var <= 1e-12:
        return min(min_nev, N - 1)

    w_all = eigh(
        B0,
        subset_by_index=[N - k_search, N - 1],
        eigvals_only=True,
        check_finite=False
    )
    w = np.flip(np.maximum(w_all, 0.0))

    cum_var = np.cumsum(w) / total_var
    idx_target = np.where(cum_var >= target_var)[0]
    k_target = int(idx_target[0] + 1) if len(idx_target) > 0 else k_search

    # Safety margin (+3 modes) for cv_patience exploration
    k_est = k_target + 3

    return int(min(max(k_est, min_nev), max_nev, N - 1))


@jit(nopython=True, parallel=True, fastmath=True, nogil=True)
def _jit_reconstruct_and_update(
    chunk: NDArray[np.float32],
    b_proj: NDArray[np.float32],
    v_T: NDArray[np.float32],
    mask: NDArray[np.bool_]
) -> float:
    """Reconstruct and replace only masked values in one spatial chunk.

    The squared change is accumulated for the convergence criterion. Observed
    values are read but never modified.
    """
    M_c, N_c = chunk.shape
    nev = b_proj.shape[1]
    diff_sq = 0.0

    for i in prange(M_c):
        for t in range(N_c):
            if mask[i, t]:
                val = 0.0
                for l in range(nev):
                    val += b_proj[i, l] * v_T[l, t]
                diff = val - chunk[i, t]
                diff_sq += diff * diff
                chunk[i, t] = val

    return diff_sq


@jit(nopython=True, fastmath=True, nogil=True)
def _block_project_update(
    Xa: NDArray[np.float32],
    v: NDArray[np.float32],
    mask: NDArray[np.bool_],
    i0: int,
    i1: int,
    proj: NDArray[np.float32]
) -> float:
    """Project rows ``i0:i1`` on the temporal modes and replace their masked values.

    Serial worker of :func:`_jit_fused_update`; ``proj`` is a scratch buffer of
    length ``nev`` reused across the rows of the block.
    """
    N = Xa.shape[1]
    nev = v.shape[1]
    acc = 0.0
    for i in range(i0, i1):
        has_miss = False
        for t in range(N):
            if mask[i, t]:
                has_miss = True
                break
        if not has_miss:
            continue
        for l in range(nev):
            proj[l] = 0.0
        for t in range(N):
            x = Xa[i, t]
            for l in range(nev):
                proj[l] += x * v[t, l]
        for t in range(N):
            if mask[i, t]:
                val = np.float32(0.0)
                for l in range(nev):
                    val += proj[l] * v[t, l]
                diff = val - Xa[i, t]
                acc += diff * diff
                Xa[i, t] = val
    return acc


@jit(nopython=True, parallel=True, fastmath=True, nogil=True)
def _jit_fused_update(
    Xa: NDArray[np.float32],
    v: NDArray[np.float32],
    mask: NDArray[np.bool_],
    block: int
) -> float:
    """Project and reconstruct missing values in one parallel pass.

    Equivalent to ``Xa @ v`` followed by :func:`_jit_reconstruct_and_update`,
    but the projection runs inside the Numba thread pool, so BLAS and Numba
    threads never compete for the cores.
    """
    M = Xa.shape[0]
    nev = v.shape[1]
    n_blocks = (M + block - 1) // block
    partial = np.zeros(n_blocks)
    for b in prange(n_blocks):
        proj = np.empty(nev, dtype=np.float32)
        partial[b] = _block_project_update(Xa, v, mask, b * block, min(b * block + block, M), proj)
    return partial.sum()


def _parallel_update_orchestrator(
    Xa: NDArray[np.float32],
    v: NDArray[np.float32],
    nev: int,
    mask_miss: NDArray[np.bool_],
    buf_proj: NDArray[np.float32],
    buf_rec: NDArray[np.float32],
    shrink: NDArray[np.float32] | None = None,
) -> float:
    """Project and reconstruct missing values chunk by chunk.

    Chunking bounds the temporary projection buffer by the configured chunk
    size instead of allocating a full ``(M, nev)`` work array.
    """
    M, N = Xa.shape
    v_active = v[:, :nev]
    if shrink is not None:
        # Projection and reconstruction reuse the same basis, so scaling it by sqrt(shrink)
        # scales each mode's contribution by shrink (reference DINEOF convention).
        v_active = (v_active * np.sqrt(shrink[:nev])[None, :]).astype(np.float32)

    # In-memory matrices use the fused kernel; memmaps keep the chunked path
    # so that only one chunk is paged in at a time.
    if not isinstance(Xa, np.memmap):
        return float(_jit_fused_update(Xa, np.ascontiguousarray(v_active), mask_miss, 256))

    v_active_T = np.ascontiguousarray(v_active.T)
    chunk_size = buf_proj.shape[0]
    diff_sq_total = 0.0

    for i in range(0, M, chunk_size):
        sl = slice(i, min(i + chunk_size, M))
        m = mask_miss[sl]

        if not np.any(m):
            continue

        chunk = Xa[sl]
        cur_size = chunk.shape[0]
        b_proj = buf_proj[:cur_size, :nev]

        np.matmul(chunk, v_active, out=b_proj)

        diff_sq_total += _jit_reconstruct_and_update(chunk, b_proj, v_active_T, m)

    return diff_sq_total


def compute_dineof_oi_error_step(
    U_k: NDArray[np.float32],
    s_k: NDArray[np.float32],
    N_time: int,
    sigma_o: float,
    obs_mask_t: NDArray[np.bool_],
    buf_Uk_invA: NDArray[np.float32] | None = None,
    b_diag: NDArray[np.float32] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute the optimal-interpolation analysis error for one time step.

    The calculation uses the dual formulation in the reduced EOF subspace
    described by Beckers et al. (2006). The returned error is computed for all
    spatial points, including points that were not observed at this time step.

    Parameters
    ----------
    U_k : NDArray[np.float32]
        Spatial EOF modes of shape (M, k).
    s_k : NDArray[np.float32]
        Singular values of length k.
    N_time : int
        Total number of temporal steps in the dataset.
    sigma_o : float
        Observation noise standard deviation: the optimal CV RMSE, inflated by ``sqrt(L^2 / (dx dy))`` for
        spatially correlated errors (see ``io_utils.effective_obs_sigma``).
    obs_mask_t : NDArray[np.bool_]
        Boolean observation mask at time step t (True for valid physical observations).
    buf_Uk_invA : NDArray[np.float32] or None
        Optional pre-allocated memory buffer of shape (M, k).
    b_diag : NDArray[np.float32] or None
        Optional precomputed background covariance diagonal (length M).

    Notes
    -----
    ``obs_mask_t`` refers to physical observations, not to the cross-validation
    points temporarily hidden during the DINEOF search. If no observations are
    available, the analysis error equals the background error.

    Returns
    -------
    err_var : NDArray[np.float32]
        Absolute analysis error variance array of length M ([P_t]_{mm}), in the units of the reconstruction space.
    rel_err : NDArray[np.float32]
        Relative error ratio array of length M (r_t(m) = [P_t]_{mm} / [B]_{mm} in [0, 1]).
    """
    M = U_k.shape[0]
    lambda_k = (s_k ** 2) / float(N_time)
    inv_lambda = 1.0 / np.maximum(lambda_k, 1e-12)
    inv_sigma2 = 1.0 / max(sigma_o ** 2, 1e-12)

    if b_diag is None:
        b_diag = np.sum((U_k * lambda_k) * U_k, axis=1)
    valid_b = b_diag > 1e-9

    if not np.any(obs_mask_t):
        err_var = b_diag.astype(np.float32)
        err_var[~valid_b] = np.nan
        rel_err = np.ones(M, dtype=np.float32)
        return err_var, rel_err

    U_obs = U_k[obs_mask_t, :]
    G = U_obs.T @ U_obs
    A = np.diag(inv_lambda) + inv_sigma2 * G
    inv_A = np.linalg.inv(A)

    if buf_Uk_invA is not None:
        np.matmul(U_k, inv_A, out=buf_Uk_invA)
        err_var = np.sum(buf_Uk_invA * U_k, axis=1)
    else:
        err_var = np.sum((U_k @ inv_A) * U_k, axis=1)

    err_var = np.maximum(err_var, 0.0)

    rel_err = np.ones(M, dtype=np.float32)
    rel_err[valid_b] = np.clip(err_var[valid_b] / b_diag[valid_b], 0.0, 1.0)
    err_var[~valid_b] = np.nan

    return err_var.astype(np.float32), rel_err.astype(np.float32)


# =============================================================================
#                   CROSS-VALIDATION PATCH SELECTION
# =============================================================================

def select_cv_points(
    X: NDArray[np.float32],
    n_cv_total: int,
    mask_2d: NDArray[np.bool_] | None = None,
    seed: int | None = None,
    n_sets: int = 3,
    cloud_masks: bool = False,
    n_clean: int | None = None,
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Draw observed points (pixel, date) to withhold for cross-validation.

    By default the points are isolated and drawn uniformly over the observed
    pixels and dates, without replacement, as in DINEOF GHER. They are returned
    in ``n_sets`` disjoint groups (the groups only fix the random stream;
    scoring pools all points).

    With ``cloud_masks=True``, as ``dineof_cvp.m`` of DINEOF (Alvera-Azcarate
    et al., 2005): the ``n_clean`` cleanest dates each get the cloud of a random
    other date, and the observed pixels thus masked are withheld (one group).

    Parameters
    ----------
    X : NDArray[np.float32]
        Data matrix of shape (M, N) with NaN where not observed.
    n_cv_total : int
        Target total number of withheld points.
    mask_2d : NDArray[np.bool_] or None
        2D boolean sea/water domain mask; ``X`` rows are its water pixels.
    seed : int or None
        Random seed.
    n_sets : int
        Number of disjoint groups the points are split into.
    cloud_masks : bool
        Take the points in real cloud masks (``dineof_cvp.m``) instead of isolated points.
    n_clean : int or None
        Number of cleanest dates covered with a cloud (``nbclean``); ``None``: derived from ``n_cv_total``.

    Returns
    -------
    list[tuple[NDArray[np.intp], NDArray[np.intp]]]
        List of ``(rows, cols)`` tuples (spatial and temporal indices of the
        withheld observations); the groups are disjoint.
    """
    M, N = X.shape
    rng = np.random.default_rng(seed)
    n_per_set = max(1, n_cv_total // n_sets)
    n_water = int(mask_2d.sum()) if mask_2d is not None else None

    taken_mask = np.zeros((M, N), dtype=bool)
    groups = []

    if cloud_masks:
        observed = ~np.isnan(X)
        n_obs = observed.sum(axis=0)
        order = np.argsort(M - n_obs, kind='stable')           # cleanest dates first
        if n_clean is None:
            f_miss = float(np.mean(1.0 - n_obs[order[N // 2:]] / M)) if N > 1 else 0.0
            expected = np.cumsum(n_obs[order[: max(N // 2, 1)]]) * f_miss
            k = int(np.searchsorted(expected, n_cv_total)) + 1
            n_clean = min(k, max(N // 2, 1))
        n_clean = int(n_clean)
        if not 1 <= n_clean < N:
            raise ValueError(f"cv_cloud_nclean ({n_clean}) must be between 1 and N-1 ({N - 1}).")
        clean = order[:n_clean]
        donors_pool = order[n_clean:]
        donors = rng.choice(donors_pool, size=n_clean, replace=True)
        rows_list, cols_list = [], []
        for c, d in zip(clean, donors):
            cand = np.flatnonzero(observed[:, c] & ~observed[:, d])
            rows_list.append(cand.astype(np.intp))
            cols_list.append(np.full(cand.size, c, dtype=np.intp))
        rows, cols = np.concatenate(rows_list), np.concatenate(cols_list)
        if rows.size == 0:
            raise ValueError("cloud-mask cross-validation withheld no point: the donor clouds do not overlap the clean dates.")
        return [(rows, cols)]
        for _ in range(n_sets):
            rows_list, cols_list = [], []
            count = 0
            for _attempt in range(max(200, 20 * N)):
                if count >= n_per_set:
                    break
                t = int(rng.choice(N, p=p_target))
                w = n_miss.copy()
                w[t] = 0.0
                if w.sum() <= 0:
                    continue
                d = int(rng.choice(N, p=w / w.sum()))
                cand = np.flatnonzero(observed[:, t] & ~observed[:, d] & ~taken_mask[:, t])
                if cand.size == 0:
                    continue
                if cand.size > n_per_set - count or cand.size + taken_mask[:, t].sum() > 0.5 * n_obs[t]:
                    continue                                 # keep the cloud intact: skip it
                taken_mask[cand, t] = True
                rows_list.append(cand.astype(np.intp))
                cols_list.append(np.full(cand.size, t, dtype=np.intp))
                count += cand.size
            if not rows_list:                                # nothing fits (tiny problem): thin one cloud
                for _attempt in range(max(200, 20 * N)):
                    t = int(rng.choice(N, p=p_target))
                    d = int(rng.integers(0, N - 1)); d += d >= t
                    cand = np.flatnonzero(observed[:, t] & ~observed[:, d] & ~taken_mask[:, t])
                    if cand.size:
                        cand = np.sort(rng.choice(cand, size=min(cand.size, n_per_set), replace=False))
                        taken_mask[cand, t] = True
                        rows_list.append(cand.astype(np.intp)); cols_list.append(np.full(cand.size, t, dtype=np.intp))
                        break
            if rows_list:
                groups.append((np.concatenate(rows_list), np.concatenate(cols_list)))
        return groups

    for _ in range(n_sets):
        rows_list, cols_list = [], []
        count = 0
        attempts = 0

        while count < n_per_set and attempts < n_per_set * 20:
            attempts += 1
            if mask_2d is not None:
                r = int(rng.integers(0, n_water))
                t = int(rng.integers(0, N))
                if r >= M or np.isnan(X[r, t]) or taken_mask[r, t]:
                    continue
                sel_r = np.array([r], dtype=np.intp)
                sel_c = np.array([t], dtype=np.intp)
            else:
                batch = (n_per_set - count) * 2
                r_pts = rng.integers(0, M, size=batch)
                c_pts = rng.integers(0, N, size=batch)
                ok = (~np.isnan(X[r_pts, c_pts])) & (~taken_mask[r_pts, c_pts])
                if not ok.any():
                    continue
                take = min(int(ok.sum()), n_per_set - count)
                sel_r = r_pts[ok][:take]
                sel_c = c_pts[ok][:take]

            taken_mask[sel_r, sel_c] = True
            rows_list.append(sel_r)
            cols_list.append(sel_c)
            count += len(sel_r)

        if len(rows_list) > 0:
            groups.append((np.concatenate(rows_list).astype(np.intp), np.concatenate(cols_list).astype(np.intp)))

    return groups


# =============================================================================
#                                CORE DINEOF PIPELINE
# =============================================================================

def _auto_threads(args, kwargs) -> int:
    """Thread count for a problem of M sea pixels by N dates.

    One thread per ``DINEOF_ELEMS_PER_THREAD`` matrix elements (default 500_000),
    capped by the larger of the physical cores and three quarters of the CPUs available to the process. Small or long-series problems lose time in thread
    synchronization and in row blocks too short for the covariance product, so they
    get fewer threads.
    """
    data = kwargs.get('data', args[0] if args else None)
    mask = kwargs.get('mask', args[2] if len(args) > 2 else None)
    shape = np.shape(data)
    if len(shape) == 3:
        n_rows = int(np.count_nonzero(mask)) if mask is not None else int(shape[1] * shape[2])
        n_elems = n_rows * int(shape[0])
    else:
        n_elems = int(np.prod(shape))
    per_thread = int(os.environ.get('DINEOF_ELEMS_PER_THREAD') or 500_000)
    try:
        n_avail = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on Windows or macOS
        n_avail = cpu_count()
    cap = max(cpu_count(only_physical_cores=True), n_avail * 3 // 4)
    return int(max(1, min(n_elems // per_thread, cap)))


def _thread_controlled(func):
    """Run :func:`dineof` with one compute pool sized to the problem.

    Numba runs the updates and the row-split covariance uses as many workers,
    while BLAS is kept single-threaded inside the call: idle BLAS threads
    otherwise compete with Numba and collapse performance on hyper-threaded or
    hybrid CPUs.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        global _GRAM_WORKERS
        n_threads = kwargs.get('n_threads')
        if n_threads is None and os.environ.get('NUMBA_NUM_THREADS'):
            n_threads = int(os.environ['NUMBA_NUM_THREADS'])
        if n_threads is None:
            n_threads = _auto_threads(args, kwargs)
        n_prev = numba.get_num_threads() if HAS_NUMBA else 1
        n_max = numba.config.NUMBA_NUM_THREADS if HAS_NUMBA else int(n_threads)
        n_threads = max(1, min(int(n_threads), n_max))
        gram_prev = _GRAM_WORKERS
        _GRAM_WORKERS = n_threads
        if HAS_NUMBA:
            numba.set_num_threads(n_threads)
        try:
            if threadpool_limits is not None:
                with threadpool_limits(limits=1, user_api='blas'):
                    return func(*args, **kwargs)
            return func(*args, **kwargs)
        finally:
            _GRAM_WORKERS = gram_prev
            if HAS_NUMBA:
                numba.set_num_threads(n_prev)
    return wrapper


@_thread_controlled
def dineof(
    data: NDArray[np.float32],
    time_coords: NDArray | None = None,
    mask: NDArray[np.bool_] | None = None,
    apply_log: bool = False,
    use_climatology: bool = False,
    keep_observations: bool = True,
    exclude_cv_in_final: bool = True,
    threshold: float | None = None,
    nev: int | None = None,
    toliter: float = 1e-3,
    nitemax: int = 300,
    alpha: float = 0.01,
    numit: int = 3,
    cv_ratio: float = 0.02,
    cv_patch_size: int | None = None,
    cv_max_points: int | None = 500_000,
    cv_patience: int = 3,
    n_cv_runs: int | None = None,
    cv_cloud_masks: bool = False,
    cv_cloud_nclean: int | None = None,
    min_improvement: float = 0.0,
    subsample_ratio: float = 1.0,
    subsample_min: int = 5_000_000,
    seed: int | None = 42,
    verbose: bool = True,
    use_disk: bool = False,
    solver: str = 'dense',
    n_threads: int | None = None,
    debug: bool = False
) -> tuple[NDArray[np.float32], dict]:
    """Reconstruct missing values with iterative DINEOF and cross-validation.

    Input values are centered internally, optionally transformed to logarithmic
    space, and reconstructed by progressively increasing the EOF rank. Original
    observations remain unchanged when ``keep_observations=True``. The optimal
    rank is selected from the pooled RMSE on withheld isolated points.

    Parameters
    ----------
    data : NDArray[np.float32]
        2D matrix with shape ``(M, N)`` or 3D cube with shape ``(N, Y, X)``.
        Missing values must be represented by ``NaN``.
    time_coords : NDArray or None
        One-dimensional dates or timestamps of length ``N``. Numeric values are
        interpreted as relative time coordinates; datetime values are converted
        to decimal days.
    mask : NDArray[np.bool_] or None
        Boolean spatial domain mask with shape ``(Y, X)`` for 3D input. ``True``
        identifies pixels included in the reconstruction. If omitted, pixels
        containing at least one non-NaN value are used.
    apply_log : bool
        Apply ``ln(X)`` before reconstruction and ``exp`` after reconstruction.
        Non-positive values are treated as missing.
    use_climatology : bool
        Remove each spatial point's temporal mean before reconstruction and add
        it back to the result. If false, remove and restore one global mean.
    keep_observations : bool
        If True, preserves original physical observations intact in the output.
    exclude_cv_in_final : bool
        If True (default), the cross-validation points stay out of the final convergence pass, as in DINEOF GHER: the model
        that was validated is the one that is fitted, and the held-out points are put back in the output afterwards
        (when ``keep_observations`` is true). If False, they are restored as data before the final pass.
    threshold : float or None
        Physical lower bound. Values less than or equal to it are treated as
        missing before the optional logarithmic transform.
    nev : int or None
        Maximum number of EOF modes to explore (must satisfy nev < N). If None, estimated automatically
        from the thresholded, transformed and centred matrix.
    toliter : float
        Relative convergence tolerance, measured as ``RMS(delta) / stdvini``.
    nitemax : int
        Maximum iterations allowed per mode.
    alpha : float
        Laplacian temporal diffusion filter parameter.
    numit : int
        Number of temporal diffusion passes applied to the covariance matrix.
    cv_ratio : float
        Approximate fraction of valid observations withheld for cross-validation.
    cv_patch_size : int or None
        Deprecated and ignored: cross-validation uses isolated points (as DINEOF GHER); the 2D patch hold-out was removed.
    cv_max_points : int or None
        Upper bound on withheld points, limiting validation memory and runtime.
    cv_patience : int
        Number of consecutive modes with no new CV minimum before stopping.
    n_cv_runs : int or None
        Deprecated and ignored (the withheld points are pooled).
    cv_cloud_masks : bool
        If True, CV points are observed pixels masked by the real cloud of another date on the cleanest dates, as
        ``dineof_cvp.m`` of DINEOF (Alvera-Azcarate et al., 2005). Default False: isolated points.
    cv_cloud_nclean : int or None
        Number of cleanest dates covered (``nbclean``); None: derived from ``cv_ratio`` and ``cv_max_points``.
    min_improvement : float
        Minimum relative CV improvement required to test another mode. ``0``
        disables this plateau criterion.
    subsample_ratio : float
        Fraction of spatial rows used for covariance estimation; ``1.0`` is exact.
    subsample_min : int
        Minimum spatial size before covariance subsampling is activated.
    seed : int or None
        Random seed for reproducible cross-validation point selection.
    verbose : bool
        Whether to display execution logs and iteration diagnostics.
    use_disk : bool
        Store the working matrix in a temporary ``numpy.memmap`` file to reduce
        RAM usage. The returned output may also be a memmap.
    solver : str, default='dense'
        Choice of solver ('auto', 'dense', 'lanczos', 'randomized').
    n_threads : int or None, default=None
        Compute threads for the updates and the covariance product. ``None``
        uses ``NUMBA_NUM_THREADS`` if set, otherwise one thread per
        ``DINEOF_ELEMS_PER_THREAD`` elements of the sea-pixel x time matrix
        (default 500_000), capped by the larger of the physical cores and three quarters of the CPUs available to the process. BLAS stays
        single-threaded during the call.
    debug : bool, default=False
        Collect fine-grained timings in ``meta['timings']``.

    Returns
    -------
    X_out : NDArray[np.float32]
        Reconstructed field in the input shape and physical units. Observed
        values are preserved when ``keep_observations`` is true.
    meta : dict
        Metadata containing ``n_opt``, ``valc``, ``valcopt``, ``var_ratio``,
        ``u``, ``s``, ``v``, ``obs_mask``, ``cv_rows``, ``cv_cols``,
        ``cv_truth``, ``cv_pred``, ``final_iters`` and ``disk_file``. When
        ``debug=True``, detailed timings are available in ``meta['timings']``.

    Raises
    ------
    ValueError
        If fewer than 100 valid observations are available or if ``nev`` is not
        strictly smaller than the number of time steps.

    Notes
    -----
    The input array is copied before preprocessing, but the returned memmap can
    point to a temporary file when ``use_disk=True``. Temporary files are
    removed when they are no longer needed; a retained ``disk_file`` path in
    the metadata identifies the returned on-disk result.

    Example
    -------
    A minimal call is ``reconstructed, meta = dineof(data, nev=5)`` where
    ``data`` is a 2D or 3D floating-point array containing ``NaN`` gaps.
    """
    t_start_total = time.perf_counter()
    t_profiling: dict = {
        'prep': 0.0,
        'cv_setup': 0.0,
        'init_pass': 0.0,
        'search_total': 0.0,
        'svd_search': 0.0,
        'update_search': 0.0,
        'cv_eval': 0.0,
        'final_pass': 0.0,
        'ortho_u': 0.0,
        'energy': 0.0,
        'restore': 0.0,
        'modes_detail': []
    }

    t0_step = time.perf_counter()
    is_3d = (data.ndim == 3)
    if is_3d:
        n_t, n_y, n_x = data.shape
        if mask is None:
            mask = ~np.isnan(data).all(axis=0)
        X_work = np.empty((int(np.sum(mask)), n_t), dtype=np.float32)
        for t in range(n_t):
            X_work[:, t] = data[t][mask]
    else:
        X_work = data.copy()

    if verbose:
        print("   [1/5] Ingesting domain data and filtering inactive spatial points...")
    nan_rows = np.isnan(X_work).all(axis=1)
    X_active = X_work[~nan_rows] if np.any(nan_rows) else X_work

    M, N = X_active.shape

    # Reuse one spatial sample for every spectral step to keep the estimate
    # deterministic and avoid drawing a new sample at each iteration.
    if (subsample_ratio < 1.0) and (M > subsample_min):
        target = min(max(int(M * subsample_ratio), subsample_min), M)
        rng = np.random.default_rng(seed)
        idx_sub_global = np.sort(rng.choice(M, size=target, replace=False))
        subsample_scale = float(M / target)
    else:
        idx_sub_global = None
        subsample_scale = 1.0

    if threshold is not None:
        X_active[X_active <= threshold] = np.nan

    obs_mask_original = (~np.isnan(X_active)).copy()
    n_miss = int(np.isnan(X_active).sum())
    n_valid = M * N - n_miss

    if n_valid < 100:
        raise ValueError("Insufficient valid observations to compute DINEOF.")

    if verbose:
        print("   [2/5] Applying data transformations and spatial climatology centering...")
    if apply_log:
        X_active[X_active <= 0.0] = np.nan
        np.log(X_active, out=X_active)

    if use_climatology:
        clim = np.nanmean(X_active, axis=1, keepdims=True)
        global_mean = float(np.nanmean(X_active))
        clim = np.where(np.isnan(clim), global_mean, clim)
        X_active -= clim
    else:
        global_mean = float(np.nanmean(X_active))
        X_active -= global_mean
        clim = global_mean

    if time_coords is None:
        arr_time = np.arange(N, dtype=np.float32)
    else:
        if isinstance(time_coords, list):
            time_coords = np.array(time_coords)
        if np.issubdtype(time_coords.dtype, np.integer) or np.issubdtype(time_coords.dtype, np.floating):
            ts = (time_coords - time_coords[0]).astype(np.float32)
        else:
            ts = (pd.to_datetime(time_coords).values.astype('datetime64[ns]') - np.datetime64('1970-01-01')) / np.timedelta64(1, 's')
            ts = ((ts - ts[0]) / 86400.0).astype(np.float32)
        arr_time = ts

    # The rank ceiling is estimated on the matrix DINEOF decomposes (thresholded,
    # transformed and centred), not on the raw input.
    if nev is None:
        if verbose:
            print("   [3/5] Estimating optimal rank ceiling from initial covariance spectrum...")
        nev = _estimate_nev(
            Xa=X_active,
            N=N,
            target_var=0.95,
            max_nev=30,
            min_nev=6,
            subsample_ratio=subsample_ratio,
            subsample_min=subsample_min,
            seed=seed
        )
        if verbose:
            print(f"Estimated optimal number of EOF modes: {nev} (temporal dimension: {N}).")

    if nev >= N:
        raise ValueError(f"nev ({nev}) must be strictly less than temporal dimension ({N}).")

    active_solver = _resolve_solver(solver, N, nev)
    if verbose:
        print(f"Spectral solver selected: {active_solver} (configured: {solver})")

    t_profiling['prep'] = time.perf_counter() - t0_step

    t0_step = time.perf_counter()
    n_cv = int(cv_ratio * n_valid)
    if cv_max_points is not None:
        n_cv = min(n_cv, cv_max_points)
    n_cv = max(min(n_cv, int(0.05 * n_valid)), min(30, n_valid))

    active_mask_2d = None
    if mask is not None:
        active_mask_2d = mask.copy()
        if np.any(nan_rows):
            water_coords = np.where(mask)
            active_mask_2d[water_coords[0][nan_rows], water_coords[1][nan_rows]] = False

    if cv_patch_size is not None or n_cv_runs is not None:
        warnings.warn("cv_patch_size and n_cv_runs are deprecated and ignored: cross-validation uses isolated points.",
                      DeprecationWarning, stacklevel=3)
    patches = select_cv_points(X_active, n_cv, mask_2d=active_mask_2d, seed=seed, cloud_masks=cv_cloud_masks,
                               n_clean=cv_cloud_nclean)

    mask_miss = np.isnan(X_active)
    Xo_cv_list = []
    for f_rows, f_cols in patches:
        mask_miss[f_rows, f_cols] = True
        Xo_cv_list.append(X_active[f_rows, f_cols].copy())

    n_total_miss = int(mask_miss.sum())
    np.nan_to_num(X_active, copy=False)

    n_jobs = int(os.environ.get('OMP_NUM_THREADS') or min(cpu_count(), 64))
    chunk_size = int(np.ceil(M / max(8, n_jobs // 2)))

    # Compute the initial variance in float64 to avoid accumulation overflow.
    varini = float(sum(np.sum(X_active[i:min(i + chunk_size, M)] ** 2, dtype=np.float64) for i in range(0, M, chunk_size)) / n_valid)
    stdvini = float(np.sqrt(varini))

    u = np.empty((M, nev), dtype=np.float32)
    s = np.empty((nev,), dtype=np.float32)
    v = np.empty((N, nev), dtype=np.float32)

    buf_proj = np.empty((chunk_size, nev), dtype=np.float32)
    buf_rec = np.empty((chunk_size, N), dtype=np.float32)
    shrink = np.ones((nev,), dtype=np.float32)

    scratch_dir = os.environ.get('JOBLIB_TEMP_FOLDER') or tempfile.gettempdir()

    if use_disk:
        xa_path = os.path.join(scratch_dir, f"Xa_{os.getpid()}_{int(time.time()*1000)}.dat")
        Xa = np.memmap(xa_path, dtype=np.float32, mode='w+', shape=(M, N))
        chunk_init = int(np.ceil(M / max(32, n_jobs * 2)))
        for i in range(0, M, chunk_init):
            sl = slice(i, min(i + chunk_init, M))
            Xa[sl] = X_active[sl]
        Xa.flush()
        del X_active
        if verbose:
            print(f"Out-of-Core activated: matrix mapped on disk ({xa_path}).")
    else:
        Xa = X_active.copy()

    for f_rows, f_cols in patches:
        Xa[f_rows, f_cols] = 0.0
    if use_disk and hasattr(Xa, 'flush'):
        Xa.flush()

    best_path = os.path.join(scratch_dir, f"Xmiss_{os.getpid()}_{int(time.time()*1000)}.dat")
    Xmiss_best = np.memmap(best_path, dtype=np.float32, mode='w+', shape=(n_total_miss,))

    total_cv_points = sum(len(f_r) for f_r, _ in patches)
    t_profiling['cv_setup'] = time.perf_counter() - t0_step

    if verbose:
        print(f"DINEOF initialized: {M} spatial points x {N} dates.")
        print(f"Cross-validation: {len(patches)} point groups ({total_cv_points} masked evaluation points).")

    if verbose:
        print("   [5/5] Performing progressive initialization (Mode 1 warm-up pass)...")
    t0_step = time.perf_counter()
    _ssvd_spectral(Xa, 1, arr_time, alpha, numit, u, s, v, compute_u=False,
               idx_sub=idx_sub_global, scale=subsample_scale, solver=active_solver, seed=seed, shrink=shrink)
    _parallel_update_orchestrator(Xa, v, 1, mask_miss, buf_proj, buf_rec, shrink)
    if verbose:
        print(f"\nDINEOF engine ready: {M} spatial points x {N} dates.")
        print(f"Cross-validation: {len(patches)} point groups ({total_cv_points} masked evaluation points).")
        print("Starting iterative mode exploration:\n")

    t_profiling['init_pass'] = time.perf_counter() - t0_step

    valc = []
    valcopt = 1e10
    popt = 0
    nitedone = np.zeros(nev, dtype=np.uint16)
    cv_pred_out_of_sample = None
    t0_search = time.perf_counter()

    for p in range(nev):
        t0_mode = time.perf_counter()
        t_mode_svd = 0.0
        t_mode_update = 0.0

        for nite in range(nitemax):
            if debug:
                t0_op = time.perf_counter()
            _ssvd_spectral(Xa, p + 1, arr_time, alpha, numit, u, s, v, compute_u=False,
               idx_sub=idx_sub_global, scale=subsample_scale, solver=active_solver, seed=seed, shrink=shrink)
            if debug:
                t_mode_svd += time.perf_counter() - t0_op

            if debug:
                t0_op = time.perf_counter()
            diff_sq = _parallel_update_orchestrator(Xa, v, p + 1, mask_miss, buf_proj, buf_rec, shrink)
            if debug:
                t_mode_update += time.perf_counter() - t0_op

            nitedone[p] = nite + 1
            if float(np.sqrt(diff_sq / n_total_miss) / stdvini) < toliter:
                break

            # Score all withheld points together so each withheld point has equal weight.
        if debug:
            t0_op = time.perf_counter()
        sq_err_total = sum(
            float(((Xa[f_r, f_c] - f_true) ** 2).sum())
            for (f_r, f_c), f_true in zip(patches, Xo_cv_list)
        )
        pooled_cv_rmse = float(np.sqrt(sq_err_total / max(total_cv_points, 1)))
        valc.append(pooled_cv_rmse)

        if pooled_cv_rmse < valcopt:
            valcopt = pooled_cv_rmse
            popt = p
            np.copyto(Xmiss_best, Xa[mask_miss])
            cv_pred_out_of_sample = np.concatenate([Xa[f_r, f_c].copy() for f_r, f_c in patches])

        t_mode_cv = (time.perf_counter() - t0_op) if debug else 0.0
        t_mode_elapsed = time.perf_counter() - t0_mode

        if debug:
            t_profiling['svd_search'] += t_mode_svd
            t_profiling['update_search'] += t_mode_update
            t_profiling['cv_eval'] += t_mode_cv
            t_profiling['modes_detail'].append({
                'mode': p + 1,
                'iters': int(nitedone[p]),
                'time_total': float(t_mode_elapsed),
                'time_svd': float(t_mode_svd),
                'time_update': float(t_mode_update),
                'time_cv': float(t_mode_cv)
            })

        if verbose:
            if debug:
                pct_svd = (t_mode_svd / max(t_mode_elapsed, 1e-6)) * 100.0
                pct_upd = (t_mode_update / max(t_mode_elapsed, 1e-6)) * 100.0
                print(
                    f"  Mode {p+1:2d}/{nev:2d} | CV RMSE: {pooled_cv_rmse:.6f} | Iters: {nitedone[p]:3d} | "
                    f"Time: {t_mode_elapsed:6.2f}s [SVD: {t_mode_svd:5.2f}s ({pct_svd:4.1f}%) | "
                    f"Update: {t_mode_update:5.2f}s ({pct_upd:4.1f}%)]"
                )
            else:
                print(f"  Mode {p+1:2d}/{nev:2d} | Pooled CV RMSE: {pooled_cv_rmse:.6f} | Iterations: {nitedone[p]:3d}")

        if p > 0:
            if (p - popt) >= cv_patience:
                if verbose:
                    print(f"  Early stopping: CV minimum reached at mode k = {popt + 1}")
                break
            improvement = (valc[p - 1] - valc[p]) / valc[p - 1]
            if min_improvement > 0 and improvement < min_improvement:
                if verbose:
                    print(f"  Early stopping: CV plateau reached ({improvement:.2%} < {min_improvement:.2%})")
                break

    t_profiling['search_total'] = time.perf_counter() - t0_search

    t0_step = time.perf_counter()
    n_opt = popt + 1
    Xa[mask_miss] = Xmiss_best
    if not exclude_cv_in_final:
        for (f_r, f_c), f_true in zip(patches, Xo_cv_list):
            Xa[f_r, f_c] = f_true
            mask_miss[f_r, f_c] = False
    n_final_miss = int(mask_miss.sum())

    if verbose:
        state = "left out" if exclude_cv_in_final else "restored"
        print(f"Final convergence pass with CV points {state} ({n_opt} modes)...")

    final_iters = 0
    for nite in range(nitemax):
        _ssvd_spectral(Xa, n_opt, arr_time, alpha, numit, u, s, v, compute_u=False,
                    idx_sub=idx_sub_global, scale=subsample_scale, solver=active_solver, seed=seed, shrink=shrink)
        diff_sq = _parallel_update_orchestrator(Xa, v, n_opt, mask_miss, buf_proj, buf_rec, shrink)
        final_iters = nite + 1
        if float(np.sqrt(diff_sq / n_final_miss) / stdvini) < toliter:
            break
    t_profiling['final_pass'] = time.perf_counter() - t0_step

    t0_step = time.perf_counter()
    u, s, v = _ssvd_spectral(Xa, n_opt, arr_time, alpha, numit, u, s, v, compute_u=True,
                         idx_sub=idx_sub_global, scale=subsample_scale, solver=active_solver, seed=seed, shrink=shrink)

    if exclude_cv_in_final and keep_observations:
        # the CV points were left out of the final fit: put the genuine observations back in the output
        for (f_r, f_c), f_true in zip(patches, Xo_cv_list):
            Xa[f_r, f_c] = f_true
    if not keep_observations:
        u_scaled = u[:, :n_opt] * s[:n_opt]
        v_T = np.ascontiguousarray(v[:, :n_opt].T)
        for i in range(0, M, chunk_size):
            sl = slice(i, min(i + chunk_size, M))
            np.matmul(u_scaled[sl], v_T, out=Xa[sl])
    t_profiling['ortho_u'] = time.perf_counter() - t0_step

    t0_step = time.perf_counter()
    total_field_energy = float(sum(np.sum(Xa[i:min(i + chunk_size, M)] ** 2, dtype=np.float64) for i in range(0, M, chunk_size)))
    recon_energy = float(np.sum(s[:n_opt] ** 2))
    var_ratio = float(recon_energy / total_field_energy) if total_field_energy > 0.0 else 0.0
    varend = float(recon_energy / float(M * N))
    t_profiling['energy'] = time.perf_counter() - t0_step

    if hasattr(Xmiss_best, '_mmap'):
        Xmiss_best._mmap.close()
    del Xmiss_best
    if os.path.exists(best_path):
        try:
            os.remove(best_path)
        except OSError:
            pass

    # Undo centering and optional logarithmic scaling before rebuilding the
    # original 2D or 3D domain.
    t0_step = time.perf_counter()
    Xa += clim
    if apply_log:
        np.exp(Xa, out=Xa)

    cv_r_sub = np.concatenate([f[0] for f in patches])
    cv_c_all = np.concatenate([f[1] for f in patches])
    cv_truth_all = np.concatenate(Xo_cv_list)

    c_cv = clim[cv_r_sub, 0] if use_climatology else clim
    cv_truth_phys = cv_truth_all + c_cv
    cv_pred_phys = cv_pred_out_of_sample + c_cv

    if apply_log:
        cv_truth_phys = np.exp(cv_truth_phys)
        cv_pred_phys = np.exp(cv_pred_phys)

    out_disk_path = None

    if np.any(nan_rows):
        total_rows = len(nan_rows)
        valid_indices = np.where(~nan_rows)[0]
        cv_r_all = valid_indices[cv_r_sub]

        if use_disk:
            out_disk_path = os.path.join(scratch_dir, f"Xrec_{os.getpid()}_{int(time.time()*1000)}.dat")
            X_rec_full = np.memmap(out_disk_path, dtype=np.float32, mode='w+', shape=(total_rows, N))
            X_rec_full[:] = np.nan
            chunk_copy = int(np.ceil(M / max(32, n_jobs * 2)))
            for i in range(0, M, chunk_copy):
                sl_src = slice(i, min(i + chunk_copy, M))
                X_rec_full[valid_indices[sl_src], :] = Xa[sl_src, :]
            X_rec_full.flush()

            if hasattr(Xa, '_mmap'):
                Xa._mmap.close()
            del Xa
            if os.path.exists(xa_path):
                try:
                    os.remove(xa_path)
                except OSError:
                    pass
        else:
            X_rec_full = np.full((total_rows, N), np.nan, dtype=np.float32)
            X_rec_full[~nan_rows] = Xa

        U_full = np.zeros((total_rows, n_opt), dtype=np.float32)
        U_full[~nan_rows] = u[:, :n_opt]

        obs_mask_full = np.zeros((total_rows, N), dtype=bool)
        obs_mask_full[~nan_rows] = obs_mask_original

        if use_climatology and isinstance(clim, np.ndarray):
            clim_full = np.full((total_rows, 1), np.nan, dtype=np.float32)
            clim_full[~nan_rows] = clim
        else:
            clim_full = clim
    else:
        if use_disk:
            X_rec_full = Xa
            out_disk_path = xa_path
        else:
            X_rec_full = Xa

        U_full = u[:, :n_opt]
        obs_mask_full = obs_mask_original
        cv_r_all = cv_r_sub
        clim_full = clim

    if is_3d:
        if use_disk:
            out_3d_path = os.path.join(scratch_dir, f"Xout3d_{os.getpid()}_{int(time.time()*1000)}.dat")
            X_out = np.memmap(out_3d_path, dtype=np.float32, mode='w+', shape=(n_t, n_y, n_x))
            X_out[:] = np.nan
            for t in range(n_t):
                X_out[t, mask] = X_rec_full[:, t]
            X_out.flush()
            out_disk_path = out_3d_path
        else:
            X_out = np.full((n_t, n_y, n_x), np.nan, dtype=np.float32)
            for t in range(n_t):
                X_out[t, mask] = X_rec_full[:, t]
    else:
        X_out = X_rec_full

    t_profiling['restore'] = time.perf_counter() - t0_step
    t_total_elapsed = time.perf_counter() - t_start_total
    t_profiling['total'] = t_total_elapsed

    if debug and verbose:
        print("\n" + "=" * 66)
        print("               DINEOF EXECUTION PROFILE (TIMINGS)")
        print("=" * 66)
        print(f"  {'Operation / Stage':<35} {'Duration (s)':>12} {'Ratio':>10}")
        print("-" * 66)
        print(f"  {'Data Preprocessing & Centering':<35} {t_profiling['prep']:12.2f}s {t_profiling['prep']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Spatial CV Patch Generation':<35} {t_profiling['cv_setup']:12.2f}s {t_profiling['cv_setup']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Mode 1 Progressive Initialization':<35} {t_profiling['init_pass']:12.2f}s {t_profiling['init_pass']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Iterative Mode Exploration (Search)':<35} {t_profiling['search_total']:12.2f}s {t_profiling['search_total']/t_total_elapsed*100:9.1f}%")
        print(f"  {'  - Eigensolvers (_ssvd_spectral)':<35} {t_profiling['svd_search']:12.2f}s {t_profiling['svd_search']/t_total_elapsed*100:9.1f}%")
        print(f"  {'  - Chunked Updates (Orchestrator)':<35} {t_profiling['update_search']:12.2f}s {t_profiling['update_search']/t_total_elapsed*100:9.1f}%")
        print(f"  {'  - Cross-Validation Error Eval':<35} {t_profiling['cv_eval']:12.2f}s {t_profiling['cv_eval']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Final Convergence Pass (Restored CV)':<35} {t_profiling['final_pass']:12.2f}s {t_profiling['final_pass']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Final Spatial Modes U & Ortho':<35} {t_profiling['ortho_u']:12.2f}s {t_profiling['ortho_u']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Variance Energy Diagnostics':<35} {t_profiling['energy']:12.2f}s {t_profiling['energy']/t_total_elapsed*100:9.1f}%")
        print(f"  {'Domain Rescaling & Restoration':<35} {t_profiling['restore']:12.2f}s {t_profiling['restore']/t_total_elapsed*100:9.1f}%")
        print("-" * 66)
        print(f"  {'Total DINEOF Runtime':<35} {t_total_elapsed:12.2f}s {'100.0%':>10}")
        print("=" * 66 + "\n")

    meta = {
        'n_opt': n_opt,
        'valc': np.array(valc, dtype=np.float32),
        'valcopt': float(valcopt),
        'sigma_o': float(valcopt),
        'varini': varini,
        'varend': varend,
        'var_ratio': var_ratio,
        'u': U_full,
        's': s[:n_opt].copy(),
        'v': v[:, :n_opt].copy(),
        'obs_mask': obs_mask_full,
        'cv_rows': cv_r_all,
        'cv_cols': cv_c_all,
        'cv_truth': cv_truth_phys,
        'cv_pred': cv_pred_phys,
        'final_iters': final_iters,
        'apply_log': apply_log,
        'use_climatology': use_climatology,
        'keep_observations': keep_observations,
        'exclude_cv_in_final': exclude_cv_in_final,
        'clim': clim_full,
        'disk_file': out_disk_path,
        'nev_used': nev,
        'timings': t_profiling if debug else None
    }

    if verbose:
        print(f"DINEOF completed: {n_opt} modes retained | Explained variance: {meta['var_ratio']:.2%}")

    return X_out, meta