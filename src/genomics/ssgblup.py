from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import scipy.linalg as la
import scipy.sparse as sp


@dataclass(frozen=True, slots=True)
class SingleStepMatrices:
    gamma: NDArray[np.float64]
    a_gamma_inv: sp.csr_matrix
    g_matrix: NDArray[np.float64]
    a22_matrix: NDArray[np.float64]
    h_inv: sp.csr_matrix
    genotyped_pedigree_indices: NDArray[np.int32]
    n_metafounders: int
    n_animals: int


def _spd_cholesky_inverse(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    sym = 0.5 * (matrix + matrix.T)
    n_dim = sym.shape[0]
    identity = np.eye(n_dim, dtype=np.float64)
    chol, lower = la.cho_factor(sym, lower=True, check_finite=False)
    inv_mat = la.cho_solve((chol, lower), identity, check_finite=False)
    return 0.5 * (inv_mat + inv_mat.T)


def compute_metafounder_gamma(
    base_allele_frequencies: NDArray[np.float64],
    min_eigenvalue: float = 1e-4,
) -> NDArray[np.float64]:
    if base_allele_frequencies.ndim != 2:
        raise ValueError("base_allele_frequencies must have shape (n_metafounders, n_snps).")
    n_mf, n_snps = base_allele_frequencies.shape
    if n_mf < 1 or n_snps < 1:
        raise ValueError("base_allele_frequencies cannot be empty.")

    centered = base_allele_frequencies.astype(np.float64, copy=False) - 0.5
    gamma = (8.0 / float(n_snps)) * (centered @ centered.T)
    gamma = 0.5 * (gamma + gamma.T)

    eigvals, eigvecs = la.eigh(gamma)
    if float(np.min(eigvals)) < min_eigenvalue:
        clipped = np.maximum(eigvals, min_eigenvalue)
        gamma = (eigvecs * clipped) @ eigvecs.T
        gamma = 0.5 * (gamma + gamma.T)

    return gamma


def _compute_diagonal_a_gamma(
    sire_pedigree_idx: NDArray[np.int32],
    dam_pedigree_idx: NDArray[np.int32],
    gamma: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_mf = gamma.shape[0]
    n_animals = sire_pedigree_idx.size
    n_total = n_mf + n_animals

    diag_a = np.empty(n_total, dtype=np.float64)
    diag_a[:n_mf] = np.diag(gamma)
    mendelian_d = np.empty(n_animals, dtype=np.float64)

    pair_cache: dict[tuple[int, int], float] = {}
    for row_i in range(n_mf):
        for col_j in range(row_i, n_mf):
            pair_cache[(row_i, col_j)] = float(gamma[row_i, col_j])

    sire_arr = sire_pedigree_idx
    dam_arr = dam_pedigree_idx

    def relationship(node_u: int, node_v: int) -> float:
        if node_u == node_v:
            return float(diag_a[node_u])
        low, high = (node_u, node_v) if node_u < node_v else (node_v, node_u)
        cached = pair_cache.get((low, high))
        if cached is not None:
            return cached
        animal_pos = high - n_mf
        parent_s = int(sire_arr[animal_pos])
        parent_d = int(dam_arr[animal_pos])
        val = 0.5 * (relationship(low, parent_s) + relationship(low, parent_d))
        pair_cache[(low, high)] = val
        return val

    for animal_idx in range(n_animals):
        node_idx = n_mf + animal_idx
        s_node = int(sire_arr[animal_idx])
        d_node = int(dam_arr[animal_idx])
        if s_node >= node_idx or d_node >= node_idx or s_node < 0 or d_node < 0:
            raise ValueError("Pedigree must be chronologically ordered with valid parent indices.")
        rel_sd = relationship(s_node, d_node)
        diag_a[node_idx] = 1.0 + 0.5 * rel_sd
        d_val = 1.0 - 0.25 * (diag_a[s_node] + diag_a[d_node])
        if d_val <= 1e-8:
            d_val = 1e-8
        mendelian_d[animal_idx] = d_val

    return diag_a, mendelian_d


def build_a_gamma_inverse(
    sire_pedigree_idx: NDArray[np.int32],
    dam_pedigree_idx: NDArray[np.int32],
    gamma: NDArray[np.float64],
) -> sp.csr_matrix:
    n_mf = gamma.shape[0]
    n_animals = sire_pedigree_idx.size
    n_total = n_mf + n_animals

    _, mendelian_d = _compute_diagonal_a_gamma(
        sire_pedigree_idx=sire_pedigree_idx,
        dam_pedigree_idx=dam_pedigree_idx,
        gamma=gamma,
    )
    inv_d = 1.0 / mendelian_d
    gamma_inv = _spd_cholesky_inverse(gamma)

    mf_grid_r, mf_grid_c = np.meshgrid(
        np.arange(n_mf, dtype=np.int32),
        np.arange(n_mf, dtype=np.int32),
        indexing="ij",
    )
    mf_rows = mf_grid_r.ravel()
    mf_cols = mf_grid_c.ravel()
    mf_vals = gamma_inv.ravel()

    nodes = np.arange(n_mf, n_total, dtype=np.int32)
    s_nodes = sire_pedigree_idx.astype(np.int32, copy=False)
    d_nodes = dam_pedigree_idx.astype(np.int32, copy=False)

    rows = np.concatenate(
        [
            mf_rows,
            nodes,
            nodes,
            s_nodes,
            nodes,
            d_nodes,
            s_nodes,
            d_nodes,
            s_nodes,
            d_nodes,
        ]
    )
    cols = np.concatenate(
        [
            mf_cols,
            nodes,
            s_nodes,
            nodes,
            d_nodes,
            nodes,
            s_nodes,
            d_nodes,
            d_nodes,
            s_nodes,
        ]
    )
    vals = np.concatenate(
        [
            mf_vals,
            inv_d,
            -0.5 * inv_d,
            -0.5 * inv_d,
            -0.5 * inv_d,
            -0.5 * inv_d,
            0.25 * inv_d,
            0.25 * inv_d,
            0.25 * inv_d,
            0.25 * inv_d,
        ]
    )

    a_inv = sp.coo_matrix((vals, (rows, cols)), shape=(n_total, n_total)).tocsr()
    a_inv = 0.5 * (a_inv + a_inv.T)
    return a_inv.tocsr()


def _extract_a22_submatrix_and_inverse(
    sire_pedigree_idx: NDArray[np.int32],
    dam_pedigree_idx: NDArray[np.int32],
    gamma: NDArray[np.float64],
    genotyped_animal_indices: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_mf = gamma.shape[0]
    n_animals = sire_pedigree_idx.size

    in_closure = np.zeros(n_animals, dtype=bool)
    in_closure[genotyped_animal_indices] = True
    for idx in range(n_animals - 1, -1, -1):
        if in_closure[idx]:
            s_parent = int(sire_pedigree_idx[idx]) - n_mf
            d_parent = int(dam_pedigree_idx[idx]) - n_mf
            if s_parent >= 0:
                in_closure[s_parent] = True
            if d_parent >= 0:
                in_closure[d_parent] = True

    closure_animals = np.flatnonzero(in_closure).astype(np.int32)
    n_closure_animals = closure_animals.size
    n_closure_total = n_mf + n_closure_animals

    global_to_sub = np.full(n_mf + n_animals, -1, dtype=np.int32)
    global_to_sub[:n_mf] = np.arange(n_mf, dtype=np.int32)
    global_to_sub[n_mf + closure_animals] = np.arange(n_mf, n_closure_total, dtype=np.int32)

    sub_sires = global_to_sub[sire_pedigree_idx[closure_animals]]
    sub_dams = global_to_sub[dam_pedigree_idx[closure_animals]]

    a_sub = np.zeros((n_closure_total, n_closure_total), dtype=np.float64)
    a_sub[:n_mf, :n_mf] = gamma

    for sub_pos in range(n_closure_animals):
        node = n_mf + sub_pos
        s_node = int(sub_sires[sub_pos])
        d_node = int(sub_dams[sub_pos])
        rel_vec = 0.5 * (a_sub[s_node, :node] + a_sub[d_node, :node])
        a_sub[node, :node] = rel_vec
        a_sub[:node, node] = rel_vec
        a_sub[node, node] = 1.0 + 0.5 * a_sub[s_node, d_node]

    genotyped_sub_nodes = global_to_sub[n_mf + genotyped_animal_indices]
    a22 = a_sub[np.ix_(genotyped_sub_nodes, genotyped_sub_nodes)]
    a22 = 0.5 * (a22 + a22.T)
    a22_inv = _spd_cholesky_inverse(a22)
    return a22, a22_inv


def build_vanraden_g(
    genotypes: NDArray[np.uint8],
    a22_matrix: NDArray[np.float64] | None = None,
    blending_weight: float = 0.05,
    use_metafounder_scaling: bool = True,
    snp_block_size: int = 4096,
) -> NDArray[np.float64]:
    if genotypes.ndim != 2:
        raise ValueError("genotypes must be a 2D array of shape (n_genotyped, n_snps).")
    if not (0.0 <= blending_weight < 1.0):
        raise ValueError("blending_weight must be in [0.0, 1.0).")

    n_genotyped, n_snps = genotypes.shape
    if n_genotyped == 0 or n_snps == 0:
        raise ValueError("genotypes cannot be empty.")

    g_raw = np.zeros((n_genotyped, n_genotyped), dtype=np.float64)
    scale_denom = 0.0

    for start in range(0, n_snps, snp_block_size):
        end = min(n_snps, start + snp_block_size)
        block = genotypes[:, start:end].astype(np.float64)
        if use_metafounder_scaling:
            z_block = block - 1.0
            scale_denom += 0.5 * float(end - start)
        else:
            p_block = np.clip(0.5 * np.mean(block, axis=0), 1e-4, 1.0 - 1e-4)
            z_block = block - 2.0 * p_block[None, :]
            scale_denom += float(2.0 * np.sum(p_block * (1.0 - p_block)))
        g_raw += z_block @ z_block.T

    g_raw /= max(scale_denom, 1e-8)
    g_raw = 0.5 * (g_raw + g_raw.T)

    if blending_weight > 0.0:
        target = a22_matrix if a22_matrix is not None else np.eye(n_genotyped, dtype=np.float64)
        g_blended = (1.0 - blending_weight) * g_raw + blending_weight * target
    else:
        g_blended = g_raw

    return 0.5 * (g_blended + g_blended.T)


def build_h_inverse(
    sire_pedigree_idx: NDArray[np.int32],
    dam_pedigree_idx: NDArray[np.int32],
    genotyped_animal_indices: NDArray[np.int32],
    genotypes: NDArray[np.uint8],
    base_allele_frequencies: NDArray[np.float64],
    blending_weight: float = 0.05,
) -> SingleStepMatrices:
    n_animals = sire_pedigree_idx.size
    if dam_pedigree_idx.size != n_animals:
        raise ValueError("sire_pedigree_idx and dam_pedigree_idx must have identical length.")
    if genotyped_animal_indices.size != genotypes.shape[0]:
        raise ValueError("genotyped_animal_indices length must match genotypes row count.")

    gamma = compute_metafounder_gamma(base_allele_frequencies=base_allele_frequencies)
    n_mf = gamma.shape[0]
    n_total = n_mf + n_animals

    a_gamma_inv = build_a_gamma_inverse(
        sire_pedigree_idx=sire_pedigree_idx,
        dam_pedigree_idx=dam_pedigree_idx,
        gamma=gamma,
    )

    a22, a22_inv = _extract_a22_submatrix_and_inverse(
        sire_pedigree_idx=sire_pedigree_idx,
        dam_pedigree_idx=dam_pedigree_idx,
        gamma=gamma,
        genotyped_animal_indices=genotyped_animal_indices,
    )

    g_matrix = build_vanraden_g(
        genotypes=genotypes,
        a22_matrix=a22,
        blending_weight=blending_weight,
        use_metafounder_scaling=True,
    )
    g_inv = _spd_cholesky_inverse(g_matrix)

    delta_22 = 0.5 * ((g_inv - a22_inv) + (g_inv - a22_inv).T)
    genotyped_ped_nodes = (n_mf + genotyped_animal_indices).astype(np.int32)
    n_gen = genotyped_ped_nodes.size

    if n_gen > 1 and not bool(np.all(genotyped_ped_nodes[:-1] < genotyped_ped_nodes[1:])):
        order = np.argsort(genotyped_ped_nodes)
        genotyped_ped_nodes = genotyped_ped_nodes[order]
        delta_22 = delta_22[np.ix_(order, order)]

    indices = np.tile(genotyped_ped_nodes, n_gen)
    row_counts = np.zeros(n_total, dtype=np.int64)
    row_counts[genotyped_ped_nodes] = n_gen
    indptr = np.zeros(n_total + 1, dtype=np.int64)
    np.cumsum(row_counts, out=indptr[1:])
    delta_sparse = sp.csr_matrix(
        (np.ascontiguousarray(delta_22).ravel(), indices, indptr),
        shape=(n_total, n_total),
    )

    h_inv = (a_gamma_inv + delta_sparse).tocsr()

    return SingleStepMatrices(
        gamma=gamma,
        a_gamma_inv=a_gamma_inv,
        g_matrix=g_matrix,
        a22_matrix=a22,
        h_inv=h_inv,
        genotyped_pedigree_indices=genotyped_ped_nodes,
        n_metafounders=n_mf,
        n_animals=n_animals,
    )
