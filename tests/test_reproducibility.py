from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from data.synthetic_generator import generate_synthetic_population
from src.bioeconomics.simulator import run_bioeconomic_simulation
from src.genomics.solver import (
    build_fixed_incidence_matrix,
    build_mme_system,
    build_random_incidence_matrix,
    solve_mme_pcg,
    solve_trait_ssgblup,
)
from src.genomics.ssgblup import (
    build_a_gamma_inverse,
    build_h_inverse,
    compute_metafounder_gamma,
)
from src.ml.carcass_predictor import (
    build_tabular_feature_matrix,
    train_and_validate_carcass_models,
)
from src.ml.validation import split_cohorts_temporal
from src.pipeline import execute_smartbeef_pipeline, main as pipeline_main


def _build_dense_tabular_a_gamma(
    sire_pedigree_idx: NDArray[np.int32],
    dam_pedigree_idx: NDArray[np.int32],
    gamma: NDArray[np.float64],
) -> NDArray[np.float64]:
    n_mf = gamma.shape[0]
    n_animals = sire_pedigree_idx.size
    n_total = n_mf + n_animals
    a_mat = np.zeros((n_total, n_total), dtype=np.float64)
    a_mat[:n_mf, :n_mf] = gamma

    for animal_pos in range(n_animals):
        node = n_mf + animal_pos
        s_node = int(sire_pedigree_idx[animal_pos])
        d_node = int(dam_pedigree_idx[animal_pos])
        rel_row = 0.5 * (a_mat[s_node, :node] + a_mat[d_node, :node])
        a_mat[node, :node] = rel_row
        a_mat[:node, node] = rel_row
        a_mat[node, node] = 1.0 + 0.5 * a_mat[s_node, d_node]

    return a_mat


def test_metafounder_gamma_and_henderson_a_inverse_exactness() -> None:
    pop = generate_synthetic_population(n_animals=90, n_snps=512, seed=101)
    base_freqs = np.vstack([pop.base_allele_freq_nelore, pop.base_allele_freq_angus])
    gamma = compute_metafounder_gamma(base_freqs)

    assert gamma.shape == (2, 2)
    assert np.allclose(gamma, gamma.T, atol=1e-15)
    eigvals = la.eigvalsh(gamma)
    assert float(np.min(eigvals)) > 0.0

    a_gamma_inv = build_a_gamma_inverse(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        gamma=gamma,
    )
    assert sp.issparse(a_gamma_inv)

    a_dense = _build_dense_tabular_a_gamma(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        gamma=gamma,
    )
    product = a_gamma_inv.toarray() @ a_dense
    identity = np.eye(a_dense.shape[0], dtype=np.float64)
    assert np.allclose(product, identity, atol=1e-11)


def test_h_inverse_symmetry_positive_definiteness_and_legarra_identity() -> None:
    pop = generate_synthetic_population(
        n_animals=80,
        n_snps=512,
        seed=202,
        genotyped_fraction=0.35,
    )
    base_freqs = np.vstack([pop.base_allele_freq_nelore, pop.base_allele_freq_angus])
    ss = build_h_inverse(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        genotyped_animal_indices=pop.genotyped_indices,
        genotypes=pop.genotypes,
        base_allele_frequencies=base_freqs,
    )

    assert sp.issparse(ss.h_inv)
    diff = ss.h_inv - ss.h_inv.T
    max_asym = float(np.max(np.abs(diff.data))) if diff.nnz > 0 else 0.0
    assert max_asym <= 1e-13

    h_inv_dense = ss.h_inv.toarray()
    eigvals = la.eigvalsh(h_inv_dense)
    assert float(np.min(eigvals)) > 0.0

    a_full = _build_dense_tabular_a_gamma(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        gamma=ss.gamma,
    )
    n_total = a_full.shape[0]
    idx_2 = ss.genotyped_pedigree_indices
    mask_2 = np.zeros(n_total, dtype=bool)
    mask_2[idx_2] = True
    idx_1 = np.flatnonzero(~mask_2)

    a11 = a_full[np.ix_(idx_1, idx_1)]
    a12 = a_full[np.ix_(idx_1, idx_2)]
    a21 = a_full[np.ix_(idx_2, idx_1)]
    a22 = a_full[np.ix_(idx_2, idx_2)]

    chol_a22 = la.cho_factor(a22, lower=True)
    proj_21 = la.cho_solve(chol_a22, a21)
    proj_12 = proj_21.T

    h_full = np.zeros((n_total, n_total), dtype=np.float64)
    g_mat = ss.g_matrix
    h11 = a11 + proj_12 @ (g_mat - a22) @ proj_21
    h12 = proj_12 @ g_mat
    h21 = g_mat @ proj_21

    h_full[np.ix_(idx_1, idx_1)] = h11
    h_full[np.ix_(idx_1, idx_2)] = h12
    h_full[np.ix_(idx_2, idx_1)] = h21
    h_full[np.ix_(idx_2, idx_2)] = g_mat

    identity = np.eye(n_total, dtype=np.float64)
    assert np.allclose(h_inv_dense @ h_full, identity, atol=1e-10)


def test_pcg_mme_solver_convergence_and_direct_agreement() -> None:
    pop = generate_synthetic_population(n_animals=600, n_snps=1024, seed=303)
    split = split_cohorts_temporal(pop.generation)
    base_freqs = np.vstack([pop.base_allele_freq_nelore, pop.base_allele_freq_angus])
    ss = build_h_inverse(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        genotyped_animal_indices=pop.genotyped_indices,
        genotypes=pop.genotypes,
        base_allele_frequencies=base_freqs,
    )

    x_mat = build_fixed_incidence_matrix(
        contemporary_group=pop.contemporary_group,
        sex=pop.sex,
        observed_mask=split.train_mask,
    )
    z_mat = build_random_incidence_matrix(
        observed_mask=split.train_mask,
        n_metafounders=ss.n_metafounders,
        n_animals=pop.n_animals,
    )
    y_obs = pop.marbling_score[split.train_mask] - float(
        np.mean(pop.marbling_score[split.train_mask])
    )
    lhs, rhs = build_mme_system(
        x_design=x_mat,
        z_design=z_mat,
        h_inv=ss.h_inv,
        y_observed=y_obs,
        variance_ratio_lambda=(1.0 - 0.45) / 0.45,
    )

    pcg_sol = solve_mme_pcg(
        lhs=lhs,
        rhs=rhs,
        n_fixed=x_mat.shape[1],
        n_metafounders=ss.n_metafounders,
        rtol=1e-10,
    )
    assert pcg_sol.converged
    assert pcg_sol.info_code == 0
    assert pcg_sol.relative_residual < 1e-8
    assert pcg_sol.iterations > 0

    direct_vec = spla.spsolve(lhs.tocsc(), rhs)
    reconstructed_pcg = np.concatenate(
        [
            pcg_sol.fixed_effects,
            pcg_sol.metafounder_effects,
            pcg_sol.gebv,
        ]
    )
    assert np.allclose(reconstructed_pcg, direct_vec, atol=1e-5)

    sol_trait = solve_trait_ssgblup(
        phenotype=pop.marbling_score,
        observed_mask=split.train_mask,
        contemporary_group=pop.contemporary_group,
        sex=pop.sex,
        h_inv=ss.h_inv,
        n_metafounders=ss.n_metafounders,
        heritability=0.45,
    )
    corr_young = float(
        np.corrcoef(
            sol_trait.gebv[split.test_mask],
            pop.true_bv_marbling[split.test_mask],
        )[0, 1]
    )
    assert corr_young > 0.40


def test_zero_data_leakage_across_cohorts() -> None:
    pop_clean = generate_synthetic_population(n_animals=450, n_snps=1024, seed=404)
    split = split_cohorts_temporal(pop_clean.generation)

    assert split.train_cohorts == (1, 2)
    assert split.test_cohort == 3
    assert not bool(np.any(split.train_mask & split.test_mask))
    assert int(np.max(pop_clean.generation[split.train_indices])) < int(
        np.min(pop_clean.generation[split.test_indices])
    )

    corrupted_hcw = pop_clean.hot_carcass_weight_kg.copy()
    corrupted_marb = pop_clean.marbling_score.copy()
    corrupted_wbsf = pop_clean.tenderness_shear_force_kg.copy()
    corrupted_hcw[split.test_mask] = 999999.0
    corrupted_marb[split.test_mask] = -888888.0
    corrupted_wbsf[split.test_mask] = 777777.0

    pop_corrupted = replace(
        pop_clean,
        hot_carcass_weight_kg=corrupted_hcw,
        marbling_score=corrupted_marb,
        tenderness_shear_force_kg=corrupted_wbsf,
    )

    def _run_blind_inference(
        pop_obj: object,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        from data.synthetic_generator import SyntheticPopulation

        assert isinstance(pop_obj, SyntheticPopulation)
        freqs = np.vstack(
            [pop_obj.base_allele_freq_nelore, pop_obj.base_allele_freq_angus]
        )
        ss_mat = build_h_inverse(
            sire_pedigree_idx=pop_obj.sire_pedigree_idx,
            dam_pedigree_idx=pop_obj.dam_pedigree_idx,
            genotyped_animal_indices=pop_obj.genotyped_indices,
            genotypes=pop_obj.genotypes,
            base_allele_frequencies=freqs,
        )
        g_hcw = solve_trait_ssgblup(
            pop_obj.hot_carcass_weight_kg,
            split.train_mask,
            pop_obj.contemporary_group,
            pop_obj.sex,
            ss_mat.h_inv,
            ss_mat.n_metafounders,
            0.42,
        ).gebv
        g_marb = solve_trait_ssgblup(
            pop_obj.marbling_score,
            split.train_mask,
            pop_obj.contemporary_group,
            pop_obj.sex,
            ss_mat.h_inv,
            ss_mat.n_metafounders,
            0.45,
        ).gebv
        g_wbsf = solve_trait_ssgblup(
            pop_obj.tenderness_shear_force_kg,
            split.train_mask,
            pop_obj.contemporary_group,
            pop_obj.sex,
            ss_mat.h_inv,
            ss_mat.n_metafounders,
            0.38,
        ).gebv
        feats = build_tabular_feature_matrix(pop_obj, g_hcw, g_marb, g_wbsf)
        ml_res = train_and_validate_carcass_models(
            feature_matrix=feats,
            hot_carcass_weight_kg=pop_obj.hot_carcass_weight_kg,
            marbling_score=pop_obj.marbling_score,
            tenderness_shear_force_kg=pop_obj.tenderness_shear_force_kg,
            cohort_split=split,
            seed=404,
            backend="hist_gbdt",
        )
        eval_hcw = np.where(
            split.train_mask,
            pop_obj.hot_carcass_weight_kg,
            ml_res.predicted_carcass_weight_kg,
        )
        eval_marb = np.where(
            split.train_mask,
            pop_obj.marbling_score,
            ml_res.predicted_marbling_score,
        )
        eval_wbsf = np.where(
            split.train_mask,
            pop_obj.tenderness_shear_force_kg,
            ml_res.predicted_tenderness_wbsf_kg,
        )
        bio = run_bioeconomic_simulation(
            population=pop_obj,
            evaluated_carcass_weight_kg=eval_hcw,
            evaluated_marbling_score=eval_marb,
            evaluated_tenderness_wbsf_kg=eval_wbsf,
            gebv_carcass_weight=g_hcw,
            gebv_marbling=g_marb,
            gebv_tenderness=g_wbsf,
            reference_mask=split.train_mask,
        )
        return (
            g_marb,
            ml_res.predicted_carcass_weight_kg[split.test_mask],
            ml_res.predicted_marbling_score[split.test_mask],
            bio.bioeconomic_index_brl[split.test_mask],
        )

    gebv_a, pred_hcw_a, pred_marb_a, idx_a = _run_blind_inference(pop_clean)
    gebv_b, pred_hcw_b, pred_marb_b, idx_b = _run_blind_inference(pop_corrupted)

    assert np.array_equal(gebv_a, gebv_b)
    assert np.array_equal(pred_hcw_a, pred_hcw_b)
    assert np.array_equal(pred_marb_a, pred_marb_b)
    assert np.array_equal(idx_a, idx_b)


def test_deterministic_pipeline_reproducibility_and_cli_schema(
    tmp_path: Path,
) -> None:
    run_one = execute_smartbeef_pipeline(
        n_animals=320,
        n_snps=512,
        seed=555,
        genotyped_fraction=0.20,
        top_k_candidates=10,
    )
    run_two = execute_smartbeef_pipeline(
        n_animals=320,
        n_snps=512,
        seed=555,
        genotyped_fraction=0.20,
        top_k_candidates=10,
    )
    run_diff = execute_smartbeef_pipeline(
        n_animals=320,
        n_snps=512,
        seed=556,
        genotyped_fraction=0.20,
        top_k_candidates=10,
    )

    for section in (
        "contract",
        "population_summary",
        "genomic_evaluation",
        "machine_learning_validation",
        "bioeconomic_simulation",
    ):
        assert run_one[section] == run_two[section]

    assert (
        run_one["bioeconomic_simulation"]["top_selection_candidates"]
        != run_diff["bioeconomic_simulation"]["top_selection_candidates"]
    )

    out_json = tmp_path / "tt4_contract.json"
    exit_code = pipeline_main(
        [
            "--animals",
            "300",
            "--snps",
            "512",
            "--seed",
            "77",
            "--output",
            str(out_json),
            "--quiet",
        ]
    )
    assert exit_code == 0
    assert out_json.exists()

    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["contract"]["schema_version"] == "tt4a.smartbeef.v1"
    assert parsed["population_summary"]["n_animals"] == 300
    assert len(parsed["bioeconomic_simulation"]["top_selection_candidates"]) == 25


def test_ml_validation_calibration_and_bioeconomic_orthogonality() -> None:
    pop = generate_synthetic_population(n_animals=800, n_snps=1024, seed=808)
    split = split_cohorts_temporal(pop.generation)
    freqs = np.vstack([pop.base_allele_freq_nelore, pop.base_allele_freq_angus])
    ss = build_h_inverse(
        sire_pedigree_idx=pop.sire_pedigree_idx,
        dam_pedigree_idx=pop.dam_pedigree_idx,
        genotyped_animal_indices=pop.genotyped_indices,
        genotypes=pop.genotypes,
        base_allele_frequencies=freqs,
    )
    g_hcw = solve_trait_ssgblup(
        pop.hot_carcass_weight_kg,
        split.train_mask,
        pop.contemporary_group,
        pop.sex,
        ss.h_inv,
        ss.n_metafounders,
        0.42,
    ).gebv
    g_marb = solve_trait_ssgblup(
        pop.marbling_score,
        split.train_mask,
        pop.contemporary_group,
        pop.sex,
        ss.h_inv,
        ss.n_metafounders,
        0.45,
    ).gebv
    g_wbsf = solve_trait_ssgblup(
        pop.tenderness_shear_force_kg,
        split.train_mask,
        pop.contemporary_group,
        pop.sex,
        ss.h_inv,
        ss.n_metafounders,
        0.38,
    ).gebv

    feats = build_tabular_feature_matrix(pop, g_hcw, g_marb, g_wbsf)
    res_auto = train_and_validate_carcass_models(
        feature_matrix=feats,
        hot_carcass_weight_kg=pop.hot_carcass_weight_kg,
        marbling_score=pop.marbling_score,
        tenderness_shear_force_kg=pop.tenderness_shear_force_kg,
        cohort_split=split,
        seed=808,
        backend="auto",
    )

    for trait_name, metrics in res_auto.validation_metrics.items():
        assert metrics.trait_name == trait_name
        assert metrics.rmse > 0.0
        assert metrics.r2 > 0.20
        assert 0.50 < metrics.regression_slope_b1 < 1.50
        total_binned = sum(b.count for b in metrics.calibration_bins)
        assert total_binned == int(split.test_indices.size)

    bio = run_bioeconomic_simulation(
        population=pop,
        evaluated_carcass_weight_kg=res_auto.predicted_carcass_weight_kg,
        evaluated_marbling_score=res_auto.predicted_marbling_score,
        evaluated_tenderness_wbsf_kg=res_auto.predicted_tenderness_wbsf_kg,
        gebv_carcass_weight=g_hcw,
        gebv_marbling=g_marb,
        gebv_tenderness=g_wbsf,
        reference_mask=split.train_mask,
    )
    assert abs(float(np.mean(bio.residual_feed_intake_kg_day[split.train_mask]))) < 1e-10
    assert np.all(bio.carbon_intensity_kg_co2e_per_kg_hcw > 0.0)
    assert abs(float(np.mean(bio.relative_ghg_intensity[split.train_mask])) - 1.0) < 1e-10

