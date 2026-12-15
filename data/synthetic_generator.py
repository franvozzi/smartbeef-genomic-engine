from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class EconomicParameters:
    arroba_price_brl: float = 315.0
    arroba_weight_kg: float = 15.0
    feedlot_diet_cost_brl_per_kg_dm: float = 1.45
    pasture_diet_cost_brl_per_kg_dm: float = 0.52
    feedlot_yardage_brl_per_day: float = 2.10
    pasture_daily_overhead_brl_per_day: float = 0.75
    base_animal_cost_brl: float = 2450.0
    health_genotyping_cost_brl: float = 135.0
    marbling_tier1_threshold: float = 4.8
    marbling_tier2_threshold: float = 6.0
    tenderness_max_wbsf_kg: float = 4.2
    tier1_bonus_brl_per_arroba: float = 18.0
    tier2_bonus_brl_per_arroba: float = 34.0
    methane_co2e_per_kg_dmi: float = 0.62
    feedlot_manure_co2e_per_day: float = 0.48
    pasture_manure_co2e_per_day: float = 0.28
    carbon_credit_brl_per_ton_co2e: float = 65.0


@dataclass(frozen=True, slots=True)
class SyntheticPopulation:
    n_animals: int
    n_snps: int
    n_metafounders: int
    metafounder_names: tuple[str, str]
    animal_id: NDArray[np.int32]
    sire_id: NDArray[np.int32]
    dam_id: NDArray[np.int32]
    sire_pedigree_idx: NDArray[np.int32]
    dam_pedigree_idx: NDArray[np.int32]
    generation: NDArray[np.int32]
    sex: NDArray[np.int8]
    contemporary_group: NDArray[np.int32]
    finishing_system: NDArray[np.int8]
    nelore_fraction: NDArray[np.float64]
    angus_fraction: NDArray[np.float64]
    heterosis: NDArray[np.float64]
    genotyped_indices: NDArray[np.int32]
    genotypes: NDArray[np.uint8]
    base_allele_freq_nelore: NDArray[np.float64]
    base_allele_freq_angus: NDArray[np.float64]
    body_weight_yearling_kg: NDArray[np.float64]
    average_daily_gain_kg: NDArray[np.float64]
    dry_matter_intake_kg: NDArray[np.float64]
    days_on_feed: NDArray[np.float64]
    ultrasound_rea_cm2: NDArray[np.float64]
    ultrasound_rib_fat_mm: NDArray[np.float64]
    ultrasound_imf_pct: NDArray[np.float64]
    hot_carcass_weight_kg: NDArray[np.float64]
    marbling_score: NDArray[np.float64]
    tenderness_shear_force_kg: NDArray[np.float64]
    true_bv_carcass_weight: NDArray[np.float64]
    true_bv_marbling: NDArray[np.float64]
    true_bv_tenderness: NDArray[np.float64]
    economics: EconomicParameters


def _build_pedigree(
    n_animals: int,
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    if n_animals < 30:
        raise ValueError("n_animals must be at least 30 to span three generations.")

    n_gen1 = max(10, int(round(0.20 * n_animals)))
    n_gen2 = max(10, int(round(0.40 * n_animals)))
    n_gen3 = n_animals - n_gen1 - n_gen2
    if n_gen3 < 10:
        n_gen3 = 10
        n_gen2 = max(10, n_animals - n_gen1 - n_gen3)
        n_gen1 = n_animals - n_gen2 - n_gen3

    animal_id = np.arange(1, n_animals + 1, dtype=np.int32)
    sire_id = np.zeros(n_animals, dtype=np.int32)
    dam_id = np.zeros(n_animals, dtype=np.int32)
    sire_pedigree_idx = np.zeros(n_animals, dtype=np.int32)
    dam_pedigree_idx = np.zeros(n_animals, dtype=np.int32)
    generation = np.empty(n_animals, dtype=np.int32)
    sex = rng.integers(0, 2, size=n_animals, dtype=np.int8)

    n_gen1_nelore = max(4, int(round(0.60 * n_gen1)))
    n_gen1_angus = n_gen1 - n_gen1_nelore

    sex[0] = 1
    sex[1] = 0
    if n_gen1_nelore < n_gen1:
        sex[n_gen1_nelore] = 1
        if n_gen1_nelore + 1 < n_gen1:
            sex[n_gen1_nelore + 1] = 0

    generation[:n_gen1] = 1
    sire_pedigree_idx[:n_gen1_nelore] = 0
    dam_pedigree_idx[:n_gen1_nelore] = 0
    sire_pedigree_idx[n_gen1_nelore:n_gen1] = 1
    dam_pedigree_idx[n_gen1_nelore:n_gen1] = 1

    angus_fraction = np.zeros(n_animals, dtype=np.float64)
    angus_fraction[n_gen1_nelore:n_gen1] = 1.0
    heterosis = np.zeros(n_animals, dtype=np.float64)

    gen1_nelore_sires = np.flatnonzero(sex[:n_gen1_nelore] == 1)
    gen1_nelore_dams = np.flatnonzero(sex[:n_gen1_nelore] == 0)
    gen1_angus_sires = n_gen1_nelore + np.flatnonzero(sex[n_gen1_nelore:n_gen1] == 1)
    gen1_angus_dams = n_gen1_nelore + np.flatnonzero(sex[n_gen1_nelore:n_gen1] == 0)

    if gen1_nelore_sires.size == 0:
        sex[0] = 1
        gen1_nelore_sires = np.array([0], dtype=np.int64)
    if gen1_nelore_dams.size == 0:
        sex[min(1, n_gen1_nelore - 1)] = 0
        gen1_nelore_dams = np.array([min(1, n_gen1_nelore - 1)], dtype=np.int64)
    if gen1_angus_sires.size == 0:
        idx_s = min(n_gen1_nelore, n_gen1 - 1)
        sex[idx_s] = 1
        gen1_angus_sires = np.array([idx_s], dtype=np.int64)
    if gen1_angus_dams.size == 0:
        idx_d = min(n_gen1_nelore + 1, n_gen1 - 1)
        sex[idx_d] = 0
        gen1_angus_dams = np.array([idx_d], dtype=np.int64)

    g2_start = n_gen1
    g2_end = n_gen1 + n_gen2
    generation[g2_start:g2_end] = 2

    n_g2_f1 = int(round(0.60 * n_gen2))
    n_g2_nel = int(round(0.25 * n_gen2))
    n_g2_ang = n_gen2 - n_g2_f1 - n_g2_nel

    n_active_ang_sires = max(1, min(gen1_angus_sires.size, max(3, n_gen2 // 80)))
    n_active_nel_sires = max(1, min(gen1_nelore_sires.size, max(3, n_gen2 // 80)))
    active_ang_sires = rng.choice(gen1_angus_sires, size=n_active_ang_sires, replace=False)
    active_nel_sires = rng.choice(gen1_nelore_sires, size=n_active_nel_sires, replace=False)

    f1_slice = slice(g2_start, g2_start + n_g2_f1)
    nel_slice = slice(g2_start + n_g2_f1, g2_start + n_g2_f1 + n_g2_nel)
    ang_slice = slice(g2_start + n_g2_f1 + n_g2_nel, g2_end)

    s_f1 = rng.choice(active_ang_sires, size=n_g2_f1, replace=True)
    d_f1 = rng.choice(gen1_nelore_dams, size=n_g2_f1, replace=True)
    s_nel = rng.choice(active_nel_sires, size=n_g2_nel, replace=True)
    d_nel = rng.choice(gen1_nelore_dams, size=n_g2_nel, replace=True)
    s_ang = rng.choice(active_ang_sires, size=n_g2_ang, replace=True)
    d_ang = rng.choice(gen1_angus_dams, size=n_g2_ang, replace=True)

    g2_sires = np.concatenate([s_f1, s_nel, s_ang]).astype(np.int32)
    g2_dams = np.concatenate([d_f1, d_nel, d_ang]).astype(np.int32)

    sire_id[g2_start:g2_end] = g2_sires + 1
    dam_id[g2_start:g2_end] = g2_dams + 1
    sire_pedigree_idx[g2_start:g2_end] = g2_sires + 2
    dam_pedigree_idx[g2_start:g2_end] = g2_dams + 2

    angus_fraction[f1_slice] = 0.5
    angus_fraction[nel_slice] = 0.0
    angus_fraction[ang_slice] = 1.0
    heterosis[f1_slice] = 1.0

    g3_start = g2_end
    generation[g3_start:] = 3

    pool_sires = np.flatnonzero(sex[:g2_end] == 1)
    pool_dams = np.flatnonzero(sex[g2_start:g2_end] == 0)
    if pool_dams.size < 2:
        pool_dams = np.flatnonzero(sex[:g2_end] == 0)

    n_elite_sires = max(2, min(pool_sires.size, max(6, n_gen3 // 60)))
    elite_sires = rng.choice(pool_sires, size=n_elite_sires, replace=False)

    g3_sires = rng.choice(elite_sires, size=n_gen3, replace=True).astype(np.int32)
    g3_dams = rng.choice(pool_dams, size=n_gen3, replace=True).astype(np.int32)

    sire_id[g3_start:] = g3_sires + 1
    dam_id[g3_start:] = g3_dams + 1
    sire_pedigree_idx[g3_start:] = g3_sires + 2
    dam_pedigree_idx[g3_start:] = g3_dams + 2

    ps = angus_fraction[g3_sires]
    pd = angus_fraction[g3_dams]
    angus_fraction[g3_start:] = 0.5 * (ps + pd)
    heterosis[g3_start:] = ps * (1.0 - pd) + (1.0 - ps) * pd

    nelore_fraction = 1.0 - angus_fraction

    return (
        animal_id,
        sire_id,
        dam_id,
        sire_pedigree_idx,
        dam_pedigree_idx,
        generation,
        sex,
        nelore_fraction,
        angus_fraction,
        heterosis,
    )


def _select_genotyped_animals(
    n_animals: int,
    generation: NDArray[np.int32],
    sire_id: NDArray[np.int32],
    genotyped_fraction: float,
    rng: np.random.Generator,
) -> NDArray[np.int32]:
    target_n = min(n_animals, max(60, int(round(n_animals * genotyped_fraction))))

    used_sires = np.unique(sire_id[sire_id > 0] - 1)
    if used_sires.size >= target_n // 3:
        chosen_sires = rng.choice(used_sires, size=max(1, target_n // 4), replace=False)
    else:
        chosen_sires = used_sires

    remaining_budget = target_n - chosen_sires.size
    selected_mask = np.zeros(n_animals, dtype=bool)
    selected_mask[chosen_sires] = True

    gen3_candidates = np.flatnonzero((generation == 3) & (~selected_mask))
    gen2_candidates = np.flatnonzero((generation == 2) & (~selected_mask))
    gen1_candidates = np.flatnonzero((generation == 1) & (~selected_mask))

    n_g3 = min(gen3_candidates.size, int(round(0.55 * remaining_budget)))
    n_g2 = min(gen2_candidates.size, int(round(0.30 * remaining_budget)))
    n_g1 = min(gen1_candidates.size, remaining_budget - n_g3 - n_g2)

    if n_g3 > 0:
        selected_mask[rng.choice(gen3_candidates, size=n_g3, replace=False)] = True
    if n_g2 > 0:
        selected_mask[rng.choice(gen2_candidates, size=n_g2, replace=False)] = True
    if n_g1 > 0:
        selected_mask[rng.choice(gen1_candidates, size=n_g1, replace=False)] = True

    current_count = int(np.count_nonzero(selected_mask))
    if current_count < target_n:
        leftover = np.flatnonzero(~selected_mask)
        extra = rng.choice(leftover, size=min(leftover.size, target_n - current_count), replace=False)
        selected_mask[extra] = True

    return np.flatnonzero(selected_mask).astype(np.int32)


def _ancestral_closure(
    genotyped_indices: NDArray[np.int32],
    sire_id: NDArray[np.int32],
    dam_id: NDArray[np.int32],
    n_animals: int,
) -> NDArray[np.int32]:
    in_closure = np.zeros(n_animals, dtype=bool)
    in_closure[genotyped_indices] = True
    for idx in range(n_animals - 1, -1, -1):
        if in_closure[idx]:
            s = int(sire_id[idx]) - 1
            d = int(dam_id[idx]) - 1
            if s >= 0:
                in_closure[s] = True
            if d >= 0:
                in_closure[d] = True
    return np.flatnonzero(in_closure).astype(np.int32)


def _simulate_mendelian_block(
    animal_subset: NDArray[np.int32],
    global_to_local: NDArray[np.int32],
    generation: NDArray[np.int32],
    sire_id: NDArray[np.int32],
    dam_id: NDArray[np.int32],
    sire_pedigree_idx: NDArray[np.int32],
    freq_nelore_block: NDArray[np.float64],
    freq_angus_block: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    n_sub = animal_subset.size
    n_block = freq_nelore_block.size
    hap_p = np.empty((n_sub, n_block), dtype=np.uint8)
    hap_m = np.empty((n_sub, n_block), dtype=np.uint8)

    sub_gen = generation[animal_subset]

    g1_local = np.flatnonzero(sub_gen == 1)
    if g1_local.size > 0:
        g1_global = animal_subset[g1_local]
        is_angus_founder = sire_pedigree_idx[g1_global] == 1
        probs = np.where(
            is_angus_founder[:, None],
            freq_angus_block[None, :],
            freq_nelore_block[None, :],
        )
        hap_p[g1_local] = (rng.random((g1_local.size, n_block)) < probs).astype(np.uint8)
        hap_m[g1_local] = (rng.random((g1_local.size, n_block)) < probs).astype(np.uint8)

    for gen_level in (2, 3):
        gk_local = np.flatnonzero(sub_gen == gen_level)
        if gk_local.size == 0:
            continue
        gk_global = animal_subset[gk_local]
        s_local = global_to_local[sire_id[gk_global] - 1]
        d_local = global_to_local[dam_id[gk_global] - 1]

        inherit_s_mat = rng.integers(0, 2, size=(gk_local.size, n_block), dtype=np.uint8)
        inherit_d_mat = rng.integers(0, 2, size=(gk_local.size, n_block), dtype=np.uint8)

        hap_p[gk_local] = np.where(inherit_s_mat == 0, hap_p[s_local], hap_m[s_local])
        hap_m[gk_local] = np.where(inherit_d_mat == 0, hap_p[d_local], hap_m[d_local])

    return hap_p + hap_m


def generate_synthetic_population(
    n_animals: int = 5000,
    n_snps: int = 50000,
    seed: int = 42,
    genotyped_fraction: float = 0.05,
    economics: EconomicParameters | None = None,
) -> SyntheticPopulation:
    if n_snps < 64:
        raise ValueError("n_snps must be at least 64.")
    if not (0.0 < genotyped_fraction <= 1.0):
        raise ValueError("genotyped_fraction must be in (0.0, 1.0].")

    econ = economics if economics is not None else EconomicParameters()
    rng = np.random.default_rng(seed)

    (
        animal_id,
        sire_id,
        dam_id,
        sire_pedigree_idx,
        dam_pedigree_idx,
        generation,
        sex,
        nelore_fraction,
        angus_fraction,
        heterosis,
    ) = _build_pedigree(n_animals=n_animals, rng=rng)

    fst = 0.22
    ancestral_p = rng.beta(2.2, 2.2, size=n_snps)
    alpha_p = np.maximum(0.25, ancestral_p * (1.0 - fst) / fst)
    beta_p = np.maximum(0.25, (1.0 - ancestral_p) * (1.0 - fst) / fst)
    freq_nelore = np.clip(rng.beta(alpha_p, beta_p), 0.04, 0.96)
    freq_angus = np.clip(rng.beta(alpha_p, beta_p), 0.04, 0.96)

    genotyped_indices = _select_genotyped_animals(
        n_animals=n_animals,
        generation=generation,
        sire_id=sire_id,
        genotyped_fraction=genotyped_fraction,
        rng=rng,
    )
    n_genotyped = genotyped_indices.size
    genotypes = np.empty((n_genotyped, n_snps), dtype=np.uint8)

    n_qtl = min(256, n_snps)
    all_animals = np.arange(n_animals, dtype=np.int32)
    qtl_dosage_all = _simulate_mendelian_block(
        animal_subset=all_animals,
        global_to_local=all_animals,
        generation=generation,
        sire_id=sire_id,
        dam_id=dam_id,
        sire_pedigree_idx=sire_pedigree_idx,
        freq_nelore_block=freq_nelore[:n_qtl],
        freq_angus_block=freq_angus[:n_qtl],
        rng=rng,
    )
    genotypes[:, :n_qtl] = qtl_dosage_all[genotyped_indices]

    if n_snps > n_qtl:
        closure_indices = _ancestral_closure(
            genotyped_indices=genotyped_indices,
            sire_id=sire_id,
            dam_id=dam_id,
            n_animals=n_animals,
        )
        global_to_local = np.full(n_animals, -1, dtype=np.int32)
        global_to_local[closure_indices] = np.arange(closure_indices.size, dtype=np.int32)
        genotyped_in_closure = global_to_local[genotyped_indices]

        block_size = 4096
        for start in range(n_qtl, n_snps, block_size):
            end = min(n_snps, start + block_size)
            dosage_block = _simulate_mendelian_block(
                animal_subset=closure_indices,
                global_to_local=global_to_local,
                generation=generation,
                sire_id=sire_id,
                dam_id=dam_id,
                sire_pedigree_idx=sire_pedigree_idx,
                freq_nelore_block=freq_nelore[start:end],
                freq_angus_block=freq_angus[start:end],
                rng=rng,
            )
            genotypes[:, start:end] = dosage_block[genotyped_in_closure]

    qtl_centered = qtl_dosage_all.astype(np.float64) - 1.0
    del qtl_dosage_all

    trait_corr = np.array(
        [
            [1.00, 0.25, -0.10, 0.72, 0.65, 0.58],
            [0.25, 1.00, -0.52, 0.18, 0.22, 0.12],
            [-0.10, -0.52, 1.00, -0.05, -0.12, 0.04],
            [0.72, 0.18, -0.05, 1.00, 0.55, 0.68],
            [0.65, 0.22, -0.12, 0.55, 1.00, 0.35],
            [0.58, 0.12, 0.04, 0.68, 0.35, 1.00],
        ],
        dtype=np.float64,
    )
    chol_qtl = np.linalg.cholesky(trait_corr)
    raw_effects = rng.standard_normal((n_qtl, 6)) @ chol_qtl.T
    raw_bv = qtl_centered @ raw_effects
    raw_bv_std = np.maximum(1e-8, np.std(raw_bv, axis=0))
    z_bv = (raw_bv - np.mean(raw_bv, axis=0)) / raw_bv_std

    tbv_hcw = 16.5 * z_bv[:, 0] + 18.0 * (angus_fraction - 0.5)
    tbv_marbling = 0.72 * z_bv[:, 1] + 1.35 * (angus_fraction - 0.5)
    tbv_wbsf = 0.42 * z_bv[:, 2] - 0.75 * (angus_fraction - 0.5)
    tbv_adg = 0.13 * z_bv[:, 3] + 0.16 * (angus_fraction - 0.5)
    tbv_rea = 4.6 * z_bv[:, 4] + 4.8 * (angus_fraction - 0.5)
    tbv_rfi = 0.48 * z_bv[:, 5] + 0.22 * (angus_fraction - 0.5)

    n_cg_per_gen = max(2, min(30, n_animals // 400))
    cg_within_gen = rng.integers(0, n_cg_per_gen, size=n_animals, dtype=np.int32)
    contemporary_group = (generation - 1) * n_cg_per_gen + cg_within_gen
    total_cg = 3 * n_cg_per_gen

    cg_finishing = (np.arange(total_cg, dtype=np.int32) % 2).astype(np.int8)
    finishing_system = cg_finishing[contemporary_group]
    cg_effects_hcw = rng.normal(0.0, 7.5, size=total_cg)
    cg_effects_marb = rng.normal(0.0, 0.22, size=total_cg)
    cg_effects_wbsf = rng.normal(0.0, 0.18, size=total_cg)

    is_male = sex.astype(np.float64)
    is_feedlot = finishing_system.astype(np.float64)

    body_weight_yearling_kg = (
        325.0
        + 26.0 * is_male
        + 14.0 * heterosis
        + 0.85 * tbv_hcw
        + 0.45 * cg_effects_hcw[contemporary_group]
        + rng.normal(0.0, 14.0, size=n_animals)
    )
    body_weight_yearling_kg = np.clip(body_weight_yearling_kg, 210.0, 520.0)

    average_daily_gain_kg = (
        0.82
        + 0.56 * is_feedlot
        + 0.14 * is_male
        + 0.11 * heterosis
        + tbv_adg
        + rng.normal(0.0, 0.12, size=n_animals)
    )
    average_daily_gain_kg = np.clip(average_daily_gain_kg, 0.35, 2.35)

    days_on_feed = np.where(
        finishing_system == 1,
        108.0 + rng.normal(0.0, 6.0, size=n_animals),
        185.0 + rng.normal(0.0, 10.0, size=n_animals),
    )
    days_on_feed = np.clip(days_on_feed, 75.0, 240.0)

    slaughter_live_weight_kg = body_weight_yearling_kg + average_daily_gain_kg * days_on_feed
    mid_test_weight_kg = body_weight_yearling_kg + 0.5 * average_daily_gain_kg * days_on_feed
    metabolic_bw = np.power(mid_test_weight_kg, 0.75)

    dry_matter_intake_kg = (
        0.068 * metabolic_bw
        + 1.95 * average_daily_gain_kg
        + 0.45 * is_feedlot
        + tbv_rfi
        + rng.normal(0.0, 0.42, size=n_animals)
    )
    dry_matter_intake_kg = np.clip(dry_matter_intake_kg, 4.5, 17.5)

    ultrasound_rea_cm2 = (
        66.0
        + 6.2 * is_male
        + 4.5 * is_feedlot
        + 2.8 * heterosis
        + 0.045 * (slaughter_live_weight_kg - 480.0)
        + tbv_rea
        + rng.normal(0.0, 3.6, size=n_animals)
    )
    ultrasound_rea_cm2 = np.clip(ultrasound_rea_cm2, 42.0, 115.0)

    ultrasound_rib_fat_mm = (
        4.6
        + 2.1 * is_feedlot
        - 0.7 * is_male
        + 1.4 * angus_fraction
        + 0.42 * tbv_marbling
        + rng.normal(0.0, 0.85, size=n_animals)
    )
    ultrasound_rib_fat_mm = np.clip(ultrasound_rib_fat_mm, 1.5, 16.0)

    ultrasound_imf_pct = (
        3.6
        + 0.65 * is_feedlot
        + 0.25 * heterosis
        + 0.78 * tbv_marbling
        + 0.16 * (ultrasound_rib_fat_mm - 5.5)
        + rng.normal(0.0, 0.48, size=n_animals)
    )
    ultrasound_imf_pct = np.clip(ultrasound_imf_pct, 1.2, 10.5)

    dressing_pct = 0.532 + 0.022 * is_feedlot + 0.008 * is_male + 0.006 * heterosis
    hot_carcass_weight_kg = (
        dressing_pct * slaughter_live_weight_kg
        + 0.55 * tbv_hcw
        + cg_effects_hcw[contemporary_group]
        + rng.normal(0.0, 8.2, size=n_animals)
    )
    hot_carcass_weight_kg = np.clip(hot_carcass_weight_kg, 165.0, 440.0)

    marbling_score = (
        4.15
        + 0.72 * is_feedlot
        - 0.20 * is_male
        + 0.30 * heterosis
        + tbv_marbling
        + 0.28 * (ultrasound_imf_pct - 4.0)
        + cg_effects_marb[contemporary_group]
        + rng.normal(0.0, 0.44, size=n_animals)
    )
    marbling_score = np.clip(marbling_score, 1.0, 9.8)

    tenderness_shear_force_kg = (
        4.65
        - 0.42 * is_feedlot
        + 0.18 * is_male
        - 0.32 * heterosis
        + tbv_wbsf
        - 0.16 * (marbling_score - 4.5)
        + cg_effects_wbsf[contemporary_group]
        + rng.normal(0.0, 0.36, size=n_animals)
    )
    tenderness_shear_force_kg = np.clip(tenderness_shear_force_kg, 2.1, 8.2)

    return SyntheticPopulation(
        n_animals=n_animals,
        n_snps=n_snps,
        n_metafounders=2,
        metafounder_names=("Nelore_Bos_indicus", "Angus_Bos_taurus"),
        animal_id=animal_id,
        sire_id=sire_id,
        dam_id=dam_id,
        sire_pedigree_idx=sire_pedigree_idx,
        dam_pedigree_idx=dam_pedigree_idx,
        generation=generation,
        sex=sex,
        contemporary_group=contemporary_group,
        finishing_system=finishing_system,
        nelore_fraction=nelore_fraction,
        angus_fraction=angus_fraction,
        heterosis=heterosis,
        genotyped_indices=genotyped_indices,
        genotypes=genotypes,
        base_allele_freq_nelore=freq_nelore,
        base_allele_freq_angus=freq_angus,
        body_weight_yearling_kg=body_weight_yearling_kg,
        average_daily_gain_kg=average_daily_gain_kg,
        dry_matter_intake_kg=dry_matter_intake_kg,
        days_on_feed=days_on_feed,
        ultrasound_rea_cm2=ultrasound_rea_cm2,
        ultrasound_rib_fat_mm=ultrasound_rib_fat_mm,
        ultrasound_imf_pct=ultrasound_imf_pct,
        hot_carcass_weight_kg=hot_carcass_weight_kg,
        marbling_score=marbling_score,
        tenderness_shear_force_kg=tenderness_shear_force_kg,
        true_bv_carcass_weight=tbv_hcw,
        true_bv_marbling=tbv_marbling,
        true_bv_tenderness=tbv_wbsf,
        economics=econ,
    )
