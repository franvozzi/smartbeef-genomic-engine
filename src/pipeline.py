from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Literal
import numpy as np

from data.synthetic_generator import generate_synthetic_population
from src.bioeconomics.simulator import run_bioeconomic_simulation
from src.genomics.solver import MMESolution, solve_trait_ssgblup
from src.genomics.ssgblup import build_h_inverse
from src.ml.carcass_predictor import (
    build_tabular_feature_matrix,
    train_and_validate_carcass_models,
)
from src.ml.validation import CohortValidationMetrics, split_cohorts_temporal


def _round_float(val: float, digits: int = 6) -> float:
    return round(float(val), digits)


def _serialize_mme_solution(
    sol: MMESolution,
    heritability: float,
    metafounder_names: tuple[str, ...],
    young_mask: np.ndarray,
) -> dict[str, Any]:
    young_gebv = sol.gebv[young_mask]
    return {
        "heritability": _round_float(heritability, 4),
        "pcg_iterations": int(sol.iterations),
        "converged": bool(sol.converged),
        "info_code": int(sol.info_code),
        "relative_residual": float(sol.relative_residual),
        "metafounder_effects": {
            name: _round_float(float(eff), 6)
            for name, eff in zip(metafounder_names, sol.metafounder_effects, strict=True)
        },
        "young_cohort_gebv_mean": _round_float(float(np.mean(young_gebv)), 6),
        "young_cohort_gebv_std": _round_float(float(np.std(young_gebv)), 6),
    }


def _serialize_validation_metrics(
    metrics: CohortValidationMetrics,
    importances: dict[str, float],
) -> dict[str, Any]:
    return {
        "n_train": int(metrics.n_train),
        "n_test": int(metrics.n_test),
        "rmse": _round_float(metrics.rmse, 6),
        "mae": _round_float(metrics.mae, 6),
        "r2": _round_float(metrics.r2, 6),
        "pearson_r": _round_float(metrics.pearson_r, 6),
        "regression_slope_b1": _round_float(metrics.regression_slope_b1, 6),
        "regression_intercept_b0": _round_float(metrics.regression_intercept_b0, 6),
        "mean_calibration_bias": _round_float(metrics.mean_calibration_bias, 6),
        "calibration_error": _round_float(metrics.calibration_error, 6),
        "calibration_bins": [
            {
                "bin_index": int(b.bin_index),
                "count": int(b.count),
                "mean_predicted": _round_float(b.mean_predicted, 6),
                "mean_observed": _round_float(b.mean_observed, 6),
            }
            for b in metrics.calibration_bins
        ],
        "feature_importances": {
            feat: _round_float(score, 6) for feat, score in importances.items()
        },
    }


def execute_smartbeef_pipeline(
    n_animals: int = 5000,
    n_snps: int = 50000,
    seed: int = 42,
    genotyped_fraction: float = 0.05,
    ml_backend: Literal["auto", "lightgbm", "hist_gbdt"] = "auto",
    top_k_candidates: int = 25,
) -> dict[str, Any]:
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    population = generate_synthetic_population(
        n_animals=n_animals,
        n_snps=n_snps,
        seed=seed,
        genotyped_fraction=genotyped_fraction,
    )
    t_data = time.perf_counter() - t0

    cohort_split = split_cohorts_temporal(population.generation)

    t1 = time.perf_counter()
    base_freqs = np.vstack(
        [
            population.base_allele_freq_nelore,
            population.base_allele_freq_angus,
        ]
    )
    ss_matrices = build_h_inverse(
        sire_pedigree_idx=population.sire_pedigree_idx,
        dam_pedigree_idx=population.dam_pedigree_idx,
        genotyped_animal_indices=population.genotyped_indices,
        genotypes=population.genotypes,
        base_allele_frequencies=base_freqs,
    )
    t_hinv = time.perf_counter() - t1

    t2 = time.perf_counter()
    sol_hcw = solve_trait_ssgblup(
        phenotype=population.hot_carcass_weight_kg,
        observed_mask=cohort_split.train_mask,
        contemporary_group=population.contemporary_group,
        sex=population.sex,
        h_inv=ss_matrices.h_inv,
        n_metafounders=ss_matrices.n_metafounders,
        heritability=0.42,
    )
    sol_marb = solve_trait_ssgblup(
        phenotype=population.marbling_score,
        observed_mask=cohort_split.train_mask,
        contemporary_group=population.contemporary_group,
        sex=population.sex,
        h_inv=ss_matrices.h_inv,
        n_metafounders=ss_matrices.n_metafounders,
        heritability=0.45,
    )
    sol_wbsf = solve_trait_ssgblup(
        phenotype=population.tenderness_shear_force_kg,
        observed_mask=cohort_split.train_mask,
        contemporary_group=population.contemporary_group,
        sex=population.sex,
        h_inv=ss_matrices.h_inv,
        n_metafounders=ss_matrices.n_metafounders,
        heritability=0.38,
    )
    t_solver = time.perf_counter() - t2

    t3 = time.perf_counter()
    feature_matrix = build_tabular_feature_matrix(
        population=population,
        gebv_carcass_weight=sol_hcw.gebv,
        gebv_marbling=sol_marb.gebv,
        gebv_tenderness=sol_wbsf.gebv,
    )
    ml_results = train_and_validate_carcass_models(
        feature_matrix=feature_matrix,
        hot_carcass_weight_kg=population.hot_carcass_weight_kg,
        marbling_score=population.marbling_score,
        tenderness_shear_force_kg=population.tenderness_shear_force_kg,
        cohort_split=cohort_split,
        seed=seed,
        backend=ml_backend,
    )
    t_ml = time.perf_counter() - t3

    t4 = time.perf_counter()
    eval_hcw = np.where(
        cohort_split.train_mask,
        population.hot_carcass_weight_kg,
        ml_results.predicted_carcass_weight_kg,
    )
    eval_marb = np.where(
        cohort_split.train_mask,
        population.marbling_score,
        ml_results.predicted_marbling_score,
    )
    eval_wbsf = np.where(
        cohort_split.train_mask,
        population.tenderness_shear_force_kg,
        ml_results.predicted_tenderness_wbsf_kg,
    )

    bioecon = run_bioeconomic_simulation(
        population=population,
        evaluated_carcass_weight_kg=eval_hcw,
        evaluated_marbling_score=eval_marb,
        evaluated_tenderness_wbsf_kg=eval_wbsf,
        gebv_carcass_weight=sol_hcw.gebv,
        gebv_marbling=sol_marb.gebv,
        gebv_tenderness=sol_wbsf.gebv,
        reference_mask=cohort_split.train_mask,
    )
    t_bioecon = time.perf_counter() - t4
    t_total = time.perf_counter() - t_start

    asym_diff = ss_matrices.h_inv - ss_matrices.h_inv.T
    h_asym_err = float(np.max(np.abs(asym_diff.data))) if asym_diff.nnz > 0 else 0.0
    n_total_nodes = ss_matrices.h_inv.shape[0]
    h_density = float(ss_matrices.h_inv.nnz) / float(n_total_nodes * n_total_nodes)

    young_indices = cohort_split.test_indices
    ranked_order = young_indices[
        np.argsort(bioecon.bioeconomic_index_brl[young_indices])[::-1]
    ]
    top_selected = ranked_order[: max(1, min(top_k_candidates, ranked_order.size))]

    top_candidates_payload: list[dict[str, Any]] = []
    for rank_pos, idx_val in enumerate(top_selected, start=1):
        i = int(idx_val)
        top_candidates_payload.append(
            {
                "rank": rank_pos,
                "animal_id": int(population.animal_id[i]),
                "generation": int(population.generation[i]),
                "sex": "M" if int(population.sex[i]) == 1 else "F",
                "finishing_system": "feedlot"
                if int(population.finishing_system[i]) == 1
                else "pasture",
                "nelore_fraction": _round_float(float(population.nelore_fraction[i]), 4),
                "angus_fraction": _round_float(float(population.angus_fraction[i]), 4),
                "gebv_carcass_weight_kg": _round_float(float(sol_hcw.gebv[i]), 4),
                "gebv_marbling_score": _round_float(float(sol_marb.gebv[i]), 4),
                "gebv_tenderness_wbsf_kg": _round_float(float(sol_wbsf.gebv[i]), 4),
                "predicted_carcass_weight_kg": _round_float(
                    float(ml_results.predicted_carcass_weight_kg[i]), 4
                ),
                "predicted_marbling_score": _round_float(
                    float(ml_results.predicted_marbling_score[i]), 4
                ),
                "predicted_tenderness_wbsf_kg": _round_float(
                    float(ml_results.predicted_tenderness_wbsf_kg[i]), 4
                ),
                "rfi_kg_per_day": _round_float(
                    float(bioecon.residual_feed_intake_kg_day[i]), 4
                ),
                "quality_bonus_tier": int(bioecon.quality_bonus_tier[i]),
                "net_margin_brl": _round_float(float(bioecon.net_margin_brl[i]), 2),
                "bioeconomic_index_brl": _round_float(
                    float(bioecon.bioeconomic_index_brl[i]), 2
                ),
                "carbon_intensity_kg_co2e_per_kg_hcw": _round_float(
                    float(bioecon.carbon_intensity_kg_co2e_per_kg_hcw[i]), 4
                ),
                "relative_ghg_intensity": _round_float(
                    float(bioecon.relative_ghg_intensity[i]), 4
                ),
            }
        )

    tier_counts = {
        "tier_0_standard": int(np.count_nonzero(bioecon.quality_bonus_tier == 0)),
        "tier_1_certified": int(np.count_nonzero(bioecon.quality_bonus_tier == 1)),
        "tier_2_prime": int(np.count_nonzero(bioecon.quality_bonus_tier == 2)),
    }

    cohort_counts = {
        f"generation_{gen_num}": int(np.count_nonzero(population.generation == gen_num))
        for gen_num in (1, 2, 3)
    }

    return {
        "contract": {
            "schema_version": "tt4a.smartbeef.v1",
            "project": "FAPESP-TT4A-SmartBeef-FZEA-USP",
            "interoperability_target": "smartbeef-tt4-backend-api",
            "deterministic_seed": int(seed),
        },
        "population_summary": {
            "n_animals": int(population.n_animals),
            "n_snps": int(population.n_snps),
            "n_genotyped": int(population.genotyped_indices.size),
            "n_metafounders": int(population.n_metafounders),
            "cohorts": cohort_counts,
            "mean_nelore_fraction": _round_float(float(np.mean(population.nelore_fraction)), 4),
            "mean_angus_fraction": _round_float(float(np.mean(population.angus_fraction)), 4),
            "mean_heterosis": _round_float(float(np.mean(population.heterosis)), 4),
            "feedlot_animals": int(np.count_nonzero(population.finishing_system == 1)),
            "pasture_animals": int(np.count_nonzero(population.finishing_system == 0)),
        },
        "genomic_evaluation": {
            "method": "ssGBLUP_metafounders_PCG",
            "metafounder_names": list(population.metafounder_names),
            "gamma_matrix": [
                [_round_float(float(val), 6) for val in row]
                for row in ss_matrices.gamma
            ],
            "h_inverse": {
                "dimension": int(n_total_nodes),
                "nnz": int(ss_matrices.h_inv.nnz),
                "density": _round_float(h_density, 6),
                "symmetry_max_abs_error": float(h_asym_err),
            },
            "traits": {
                "hot_carcass_weight_kg": _serialize_mme_solution(
                    sol_hcw, 0.42, population.metafounder_names, cohort_split.test_mask
                ),
                "marbling_score": _serialize_mme_solution(
                    sol_marb, 0.45, population.metafounder_names, cohort_split.test_mask
                ),
                "tenderness_shear_force_kg": _serialize_mme_solution(
                    sol_wbsf, 0.38, population.metafounder_names, cohort_split.test_mask
                ),
            },
        },
        "machine_learning_validation": {
            "backend": ml_results.backend_used,
            "train_cohorts": list(cohort_split.train_cohorts),
            "validation_cohort": int(cohort_split.test_cohort),
            "n_train": int(cohort_split.train_indices.size),
            "n_test": int(cohort_split.test_indices.size),
            "feature_names": list(ml_results.feature_names),
            "traits": {
                trait_key: _serialize_validation_metrics(
                    ml_results.validation_metrics[trait_key],
                    ml_results.feature_importances[trait_key],
                )
                for trait_key in (
                    "hot_carcass_weight_kg",
                    "marbling_score",
                    "tenderness_shear_force_kg",
                )
            },
        },
        "bioeconomic_simulation": {
            "currency": "BRL",
            "overall_mean_net_margin_brl": _round_float(
                bioecon.overall_mean_net_margin_brl, 2
            ),
            "feedlot_mean_net_margin_brl": _round_float(
                bioecon.feedlot_mean_net_margin_brl, 2
            ),
            "pasture_mean_net_margin_brl": _round_float(
                bioecon.pasture_mean_net_margin_brl, 2
            ),
            "rfi_std_kg_per_day": _round_float(
                float(np.std(bioecon.residual_feed_intake_kg_day)), 4
            ),
            "mean_carbon_intensity_kg_co2e_per_kg_hcw": _round_float(
                bioecon.mean_carbon_intensity, 4
            ),
            "quality_tier_distribution": tier_counts,
            "young_cohort_top_decile_selection_differential": {
                "net_margin_gain_brl_per_animal": _round_float(
                    bioecon.top_decile_margin_gain_brl, 2
                ),
                "relative_ghg_intensity_reduction_pct": _round_float(
                    bioecon.top_decile_ghg_reduction_pct, 3
                ),
            },
            "top_selection_candidates": top_candidates_payload,
        },
        "telemetry": {
            "data_generation_seconds": _round_float(t_data, 4),
            "h_inverse_construction_seconds": _round_float(t_hinv, 4),
            "mme_pcg_solver_seconds": _round_float(t_solver, 4),
            "ml_training_validation_seconds": _round_float(t_ml, 4),
            "bioeconomic_simulation_seconds": _round_float(t_bioecon, 4),
            "total_runtime_seconds": _round_float(t_total, 4),
        },
    }


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="smartbeef-pipeline",
        description="FAPESP TT-4A SmartBeef Multiracial Genomic, ML, and Bioeconomic Engine",
    )
    parser.add_argument(
        "--animals",
        type=int,
        default=5000,
        help="Total simulated cattle population size across three generations.",
    )
    parser.add_argument(
        "--snps",
        type=int,
        default=50000,
        help="SNP marker panel density.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic pseudo-random generator seed.",
    )
    parser.add_argument(
        "--genotyped-fraction",
        type=float,
        default=0.05,
        help="Proportion of pedigree animals genotyped with the high-density SNP chip.",
    )
    parser.add_argument(
        "--ml-backend",
        choices=("auto", "lightgbm", "hist_gbdt"),
        default="auto",
        help="Gradient boosting tabular backend.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Number of top selection candidates serialized into the output contract.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/batch_out.json",
        help="Output JSON file path for the TT-4 interoperability payload.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress stdout execution summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    payload = execute_smartbeef_pipeline(
        n_animals=args.animals,
        n_snps=args.snps,
        seed=args.seed,
        genotyped_fraction=args.genotyped_fraction,
        ml_backend=args.ml_backend,
        top_k_candidates=args.top_k,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )

    if not args.quiet:
        tel = payload["telemetry"]
        val = payload["machine_learning_validation"]["traits"]
        bio = payload["bioeconomic_simulation"]
        print(
            f"SmartBeef TT-4A pipeline completed | animals={args.animals} | snps={args.snps} | "
            f"runtime={tel['total_runtime_seconds']:.3f}s | output={out_path}"
        )
        print(
            f"Validation R2 | HCW={val['hot_carcass_weight_kg']['r2']:.3f} "
            f"(b1={val['hot_carcass_weight_kg']['regression_slope_b1']:.3f}) | "
            f"Marbling={val['marbling_score']['r2']:.3f} "
            f"(b1={val['marbling_score']['regression_slope_b1']:.3f}) | "
            f"WBSF={val['tenderness_shear_force_kg']['r2']:.3f} "
            f"(b1={val['tenderness_shear_force_kg']['regression_slope_b1']:.3f})"
        )
        print(
            f"Bioeconomics | mean_margin={bio['overall_mean_net_margin_brl']:.2f} BRL | "
            f"top_decile_gain=+{bio['young_cohort_top_decile_selection_differential']['net_margin_gain_brl_per_animal']:.2f} BRL | "
            f"ghg_reduction={bio['young_cohort_top_decile_selection_differential']['relative_ghg_intensity_reduction_pct']:.2f}%"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
