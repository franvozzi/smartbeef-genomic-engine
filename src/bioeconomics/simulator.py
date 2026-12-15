from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from data.synthetic_generator import EconomicParameters, SyntheticPopulation


@dataclass(frozen=True, slots=True)
class BioeconomicSimulationResults:
    residual_feed_intake_kg_day: NDArray[np.float64]
    expected_dmi_kg_day: NDArray[np.float64]
    quality_bonus_tier: NDArray[np.int8]
    bonus_brl_per_arroba: NDArray[np.float64]
    gross_revenue_brl: NDArray[np.float64]
    total_cost_brl: NDArray[np.float64]
    carbon_emissions_kg_co2e: NDArray[np.float64]
    carbon_intensity_kg_co2e_per_kg_hcw: NDArray[np.float64]
    relative_ghg_intensity: NDArray[np.float64]
    carbon_adjustment_brl: NDArray[np.float64]
    net_margin_brl: NDArray[np.float64]
    bioeconomic_index_brl: NDArray[np.float64]
    overall_mean_net_margin_brl: float
    feedlot_mean_net_margin_brl: float
    pasture_mean_net_margin_brl: float
    mean_carbon_intensity: float
    top_decile_margin_gain_brl: float
    top_decile_ghg_reduction_pct: float


def compute_residual_feed_intake(
    body_weight_yearling_kg: NDArray[np.float64],
    average_daily_gain_kg: NDArray[np.float64],
    days_on_feed: NDArray[np.float64],
    dry_matter_intake_kg: NDArray[np.float64],
    finishing_system: NDArray[np.int8],
    reference_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    mid_weight = body_weight_yearling_kg + 0.5 * average_daily_gain_kg * days_on_feed
    metabolic_bw = np.power(np.maximum(mid_weight, 1.0), 0.75)

    design = np.column_stack(
        [
            np.ones_like(metabolic_bw),
            metabolic_bw,
            average_daily_gain_kg,
            finishing_system.astype(np.float64),
        ]
    )

    fit_mask = (
        reference_mask
        if reference_mask is not None
        else np.ones(metabolic_bw.size, dtype=bool)
    )
    coeffs, _, _, _ = np.linalg.lstsq(
        design[fit_mask],
        dry_matter_intake_kg[fit_mask],
        rcond=None,
    )
    expected_dmi = design @ coeffs
    rfi = dry_matter_intake_kg - expected_dmi
    return rfi, expected_dmi


def run_bioeconomic_simulation(
    population: SyntheticPopulation,
    evaluated_carcass_weight_kg: NDArray[np.float64],
    evaluated_marbling_score: NDArray[np.float64],
    evaluated_tenderness_wbsf_kg: NDArray[np.float64],
    gebv_carcass_weight: NDArray[np.float64],
    gebv_marbling: NDArray[np.float64],
    gebv_tenderness: NDArray[np.float64],
    reference_mask: NDArray[np.bool_] | None = None,
    economics: EconomicParameters | None = None,
) -> BioeconomicSimulationResults:
    econ = economics if economics is not None else population.economics
    n_animals = population.n_animals

    hcw = np.maximum(evaluated_carcass_weight_kg, 80.0)
    marb = evaluated_marbling_score
    wbsf = evaluated_tenderness_wbsf_kg

    rfi, expected_dmi = compute_residual_feed_intake(
        body_weight_yearling_kg=population.body_weight_yearling_kg,
        average_daily_gain_kg=population.average_daily_gain_kg,
        days_on_feed=population.days_on_feed,
        dry_matter_intake_kg=population.dry_matter_intake_kg,
        finishing_system=population.finishing_system,
        reference_mask=reference_mask,
    )

    tier2_mask = (marb >= econ.marbling_tier2_threshold) & (
        wbsf <= econ.tenderness_max_wbsf_kg
    )
    tier1_mask = (
        (~tier2_mask)
        & (marb >= econ.marbling_tier1_threshold)
        & (wbsf <= (econ.tenderness_max_wbsf_kg + 0.40))
    )

    quality_tier = np.zeros(n_animals, dtype=np.int8)
    quality_tier[tier1_mask] = 1
    quality_tier[tier2_mask] = 2

    bonus_per_arroba = np.zeros(n_animals, dtype=np.float64)
    bonus_per_arroba[tier1_mask] = econ.tier1_bonus_brl_per_arroba
    bonus_per_arroba[tier2_mask] = econ.tier2_bonus_brl_per_arroba

    arrobas = hcw / econ.arroba_weight_kg
    gross_revenue = arrobas * (econ.arroba_price_brl + bonus_per_arroba)

    is_feedlot = population.finishing_system == 1
    diet_cost = np.where(
        is_feedlot,
        econ.feedlot_diet_cost_brl_per_kg_dm,
        econ.pasture_diet_cost_brl_per_kg_dm,
    )
    daily_overhead = np.where(
        is_feedlot,
        econ.feedlot_yardage_brl_per_day,
        econ.pasture_daily_overhead_brl_per_day,
    )

    finishing_cost = population.days_on_feed * (
        population.dry_matter_intake_kg * diet_cost + daily_overhead
    )
    total_cost = (
        econ.base_animal_cost_brl
        + econ.health_genotyping_cost_brl
        + finishing_cost
    )

    manure_co2e_day = np.where(
        is_feedlot,
        econ.feedlot_manure_co2e_per_day,
        econ.pasture_manure_co2e_per_day,
    )
    carbon_emissions = population.days_on_feed * (
        population.dry_matter_intake_kg * econ.methane_co2e_per_kg_dmi + manure_co2e_day
    )
    carbon_intensity = carbon_emissions / hcw

    baseline_mask = (
        reference_mask
        if reference_mask is not None
        else np.ones(n_animals, dtype=bool)
    )
    mean_intensity_ref = float(np.mean(carbon_intensity[baseline_mask]))
    safe_ref_intensity = max(mean_intensity_ref, 1e-8)
    relative_ghg = carbon_intensity / safe_ref_intensity

    saved_tons_co2e = ((safe_ref_intensity - carbon_intensity) * hcw) / 1000.0
    carbon_adjustment_brl = saved_tons_co2e * econ.carbon_credit_brl_per_ton_co2e

    net_margin = gross_revenue - total_cost + carbon_adjustment_brl

    genetic_hcw_value = (gebv_carcass_weight / econ.arroba_weight_kg) * econ.arroba_price_brl
    genetic_marbling_value = 24.0 * gebv_marbling
    genetic_tenderness_value = -19.5 * gebv_tenderness
    rfi_efficiency_value = -75.0 * rfi
    carbon_index_value = 45.0 * (1.0 - relative_ghg)

    bioeconomic_index = (
        genetic_hcw_value
        + genetic_marbling_value
        + genetic_tenderness_value
        + rfi_efficiency_value
        + carbon_index_value
    )

    youngest_gen = int(np.max(population.generation))
    young_mask = population.generation == youngest_gen
    young_indices = np.flatnonzero(young_mask)
    if young_indices.size >= 10:
        n_top = max(1, young_indices.size // 10)
        ranked = young_indices[np.argsort(bioeconomic_index[young_indices])[::-1]]
        top_sel = ranked[:n_top]
        top_margin_gain = float(
            np.mean(net_margin[top_sel]) - np.mean(net_margin[young_indices])
        )
        young_mean_ghg = float(np.mean(relative_ghg[young_indices]))
        top_mean_ghg = float(np.mean(relative_ghg[top_sel]))
        ghg_reduction_pct = (
            100.0 * (young_mean_ghg - top_mean_ghg) / max(young_mean_ghg, 1e-8)
        )
    else:
        top_margin_gain = 0.0
        ghg_reduction_pct = 0.0

    feedlot_margins = net_margin[is_feedlot]
    pasture_margins = net_margin[~is_feedlot]

    return BioeconomicSimulationResults(
        residual_feed_intake_kg_day=rfi,
        expected_dmi_kg_day=expected_dmi,
        quality_bonus_tier=quality_tier,
        bonus_brl_per_arroba=bonus_per_arroba,
        gross_revenue_brl=gross_revenue,
        total_cost_brl=total_cost,
        carbon_emissions_kg_co2e=carbon_emissions,
        carbon_intensity_kg_co2e_per_kg_hcw=carbon_intensity,
        relative_ghg_intensity=relative_ghg,
        carbon_adjustment_brl=carbon_adjustment_brl,
        net_margin_brl=net_margin,
        bioeconomic_index_brl=bioeconomic_index,
        overall_mean_net_margin_brl=float(np.mean(net_margin)),
        feedlot_mean_net_margin_brl=float(np.mean(feedlot_margins)) if feedlot_margins.size > 0 else 0.0,
        pasture_mean_net_margin_brl=float(np.mean(pasture_margins)) if pasture_margins.size > 0 else 0.0,
        mean_carbon_intensity=float(np.mean(carbon_intensity)),
        top_decile_margin_gain_brl=top_margin_gain,
        top_decile_ghg_reduction_pct=ghg_reduction_pct,
    )
