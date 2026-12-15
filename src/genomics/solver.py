from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True, slots=True)
class MMESolution:
    fixed_effects: NDArray[np.float64]
    metafounder_effects: NDArray[np.float64]
    gebv: NDArray[np.float64]
    iterations: int
    converged: bool
    info_code: int
    relative_residual: float


def build_fixed_incidence_matrix(
    contemporary_group: NDArray[np.int32],
    sex: NDArray[np.int8],
    observed_mask: NDArray[np.bool_],
) -> sp.csr_matrix:
    obs_cg = contemporary_group[observed_mask].astype(np.int64)
    obs_sex = sex[observed_mask].astype(np.int64)
    n_obs = obs_cg.size
    if n_obs == 0:
        raise ValueError("observed_mask must select at least one phenotyped animal.")

    composite_keys = obs_cg * 4 + obs_sex
    _, inverse_cols = np.unique(composite_keys, return_inverse=True)
    n_levels = int(np.max(inverse_cols)) + 1

    rows = np.arange(n_obs, dtype=np.int32)
    cols = inverse_cols.astype(np.int32)
    vals = np.ones(n_obs, dtype=np.float64)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_obs, n_levels)).tocsr()


def build_random_incidence_matrix(
    observed_mask: NDArray[np.bool_],
    n_metafounders: int,
    n_animals: int,
) -> sp.csr_matrix:
    obs_animals = np.flatnonzero(observed_mask).astype(np.int32)
    n_obs = obs_animals.size
    n_total_random = n_metafounders + n_animals

    rows = np.arange(n_obs, dtype=np.int32)
    cols = obs_animals + np.int32(n_metafounders)
    vals = np.ones(n_obs, dtype=np.float64)
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_obs, n_total_random)).tocsr()


def build_mme_system(
    x_design: sp.csr_matrix,
    z_design: sp.csr_matrix,
    h_inv: sp.csr_matrix,
    y_observed: NDArray[np.float64],
    variance_ratio_lambda: float,
) -> tuple[sp.csr_matrix, NDArray[np.float64]]:
    if variance_ratio_lambda <= 0.0:
        raise ValueError("variance_ratio_lambda must be strictly positive.")
    if x_design.shape[0] != y_observed.size or z_design.shape[0] != y_observed.size:
        raise ValueError("Design matrices row count must match y_observed length.")

    xtx = (x_design.T @ x_design).tocsr()
    xtz = (x_design.T @ z_design).tocsr()
    ztx = xtz.T.tocsr()
    ztz_plus_h = (z_design.T @ z_design + variance_ratio_lambda * h_inv).tocsr()

    lhs = sp.bmat(
        [[xtx, xtz], [ztx, ztz_plus_h]],
        format="csr",
    )
    rhs = np.concatenate(
        [
            np.asarray(x_design.T @ y_observed, dtype=np.float64).ravel(),
            np.asarray(z_design.T @ y_observed, dtype=np.float64).ravel(),
        ]
    )
    return lhs, rhs


def solve_mme_pcg(
    lhs: sp.csr_matrix,
    rhs: NDArray[np.float64],
    n_fixed: int,
    n_metafounders: int,
    rtol: float = 1e-8,
    maxiter: int = 1500,
) -> MMESolution:
    n_dim = lhs.shape[0]
    diag_entries = np.asarray(lhs.diagonal(), dtype=np.float64)
    inv_diag = 1.0 / np.where(np.abs(diag_entries) > 1e-12, diag_entries, 1.0)

    def apply_preconditioner(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        return inv_diag * vec

    preconditioner = spla.LinearOperator(
        shape=(n_dim, n_dim),
        matvec=apply_preconditioner,
        dtype=np.float64,
    )

    iter_counter = [0]

    def _on_iter(_xk: NDArray[np.float64]) -> None:
        iter_counter[0] += 1

    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm < 1e-15:
        zero_sol = np.zeros(n_dim, dtype=np.float64)
        return MMESolution(
            fixed_effects=zero_sol[:n_fixed],
            metafounder_effects=zero_sol[n_fixed : n_fixed + n_metafounders],
            gebv=zero_sol[n_fixed + n_metafounders :],
            iterations=0,
            converged=True,
            info_code=0,
            relative_residual=0.0,
        )

    x0 = inv_diag * rhs
    solution, info = spla.cg(
        lhs,
        rhs,
        x0=x0,
        rtol=rtol,
        atol=0.0,
        maxiter=maxiter,
        M=preconditioner,
        callback=_on_iter,
    )

    residual_vec = lhs @ solution - rhs
    rel_res = float(np.linalg.norm(residual_vec)) / rhs_norm
    converged = (info == 0) and (rel_res <= max(rtol * 10.0, 1e-6))

    fixed_effects = np.asarray(solution[:n_fixed], dtype=np.float64)
    metafounder_effects = np.asarray(
        solution[n_fixed : n_fixed + n_metafounders],
        dtype=np.float64,
    )
    gebv = np.asarray(solution[n_fixed + n_metafounders :], dtype=np.float64)

    return MMESolution(
        fixed_effects=fixed_effects,
        metafounder_effects=metafounder_effects,
        gebv=gebv,
        iterations=iter_counter[0],
        converged=converged,
        info_code=int(info),
        relative_residual=rel_res,
    )


def solve_trait_ssgblup(
    phenotype: NDArray[np.float64],
    observed_mask: NDArray[np.bool_],
    contemporary_group: NDArray[np.int32],
    sex: NDArray[np.int8],
    h_inv: sp.csr_matrix,
    n_metafounders: int,
    heritability: float = 0.40,
    rtol: float = 1e-8,
    maxiter: int = 1500,
) -> MMESolution:
    if not (0.01 <= heritability <= 0.99):
        raise ValueError("heritability must lie in [0.01, 0.99].")

    n_animals = phenotype.size
    variance_ratio_lambda = (1.0 - heritability) / heritability

    x_design = build_fixed_incidence_matrix(
        contemporary_group=contemporary_group,
        sex=sex,
        observed_mask=observed_mask,
    )
    z_design = build_random_incidence_matrix(
        observed_mask=observed_mask,
        n_metafounders=n_metafounders,
        n_animals=n_animals,
    )
    y_obs = phenotype[observed_mask].astype(np.float64, copy=True)
    y_mean = float(np.mean(y_obs))
    y_centered = y_obs - y_mean

    lhs, rhs = build_mme_system(
        x_design=x_design,
        z_design=z_design,
        h_inv=h_inv,
        y_observed=y_centered,
        variance_ratio_lambda=variance_ratio_lambda,
    )

    centered_sol = solve_mme_pcg(
        lhs=lhs,
        rhs=rhs,
        n_fixed=x_design.shape[1],
        n_metafounders=n_metafounders,
        rtol=rtol,
        maxiter=maxiter,
    )

    return MMESolution(
        fixed_effects=centered_sol.fixed_effects + y_mean,
        metafounder_effects=centered_sol.metafounder_effects,
        gebv=centered_sol.gebv,
        iterations=centered_sol.iterations,
        converged=centered_sol.converged,
        info_code=centered_sol.info_code,
        relative_residual=centered_sol.relative_residual,
    )
