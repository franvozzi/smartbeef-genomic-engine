# smartbeef-genomic-engine

Scientific computing engine for multiracial beef cattle genomic evaluation, carcass quality machine learning prediction, temporal cohort validation, and bioeconomic simulation developed for the FAPESP TT-4A SmartBeef experimental prototype at FZEA/USP (`Plano_Atividades_TT4A_BioBeef_PITE3.docx`).

## Overview

`smartbeef-genomic-engine` provides an end-to-end, deterministic computational pipeline tailored to Brazilian tropical crossbreeding systems (*Bos indicus* Nelore x *Bos taurus* Angus). The engine integrates:

1. **Multiracial Single-Step GBLUP with Metafounders (`ssGBLUP`):** Models finite ancestral base populations through the $\Gamma$ covariance matrix, constructs sparse $A_\Gamma^{-1}$ directly via generalized Henderson rules, computes chunked VanRaden genomic relationship matrices ($G$), and assembles sparse $H^{-1}$ via Cholesky triangular solves without dense $N \times N$ matrix inversion.
2. **Iterative Mixed Model Equations (MME) Solver:** Solves sparse MME systems via Jacobi-preconditioned Conjugate Gradient (`scipy.sparse.linalg.cg`) to scale linearly in memory across large livestock populations.
3. **Leak-Free Tabular Machine Learning & Temporal Cohort Validation:** Combines pre-slaughter live/ultrasound phenotypes with training-only GEBVs in gradient boosted tree pipelines (`LightGBM` / `HistGradientBoostingRegressor`), strictly validating older cohorts against the independent youngest cohort ($R^2$, $\text{RMSE}$, dispersion bias $b_1$, and quantile calibration error).
4. **Bioeconomic & Greenhouse Gas Intensity Simulation:** Computes Residual Feed Intake (RFI), carcass quality bonus tiers (`BRL/arroba`), feedlot versus pasture finishing margins (`BRL/animal`), enteric and manure carbon intensity ($\text{kg CO}_2\text{e / kg HCW}$), and a unified bioeconomic selection index.
5. **TT-4 Interoperability Contract:** Outputs a versioned, deterministic JSON schema (`tt4a.smartbeef.v1`) ready for ingestion by the SmartBeef TT-4 backend service.

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        data/synthetic_generator.py                          |
|  3-Generation Multiracial Pedigree (Nelore x Angus) + 50k Mendelian SNPs    |
|  Live/Ultrasound Traits + Carcass/Meat Phenotypes + BRL Economic Parameters |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                          src/genomics/ssgblup.py                            |
|  Metafounder Gamma (2x2) + Sparse A_Gamma^-1 (Henderson) + VanRaden G       |
|  Ancestral-Closure A_22^-1 & Cholesky G^-1 -> Unified Sparse H^-1 (CSR)     |
+--------------------------------------+--------------------------------------+
                                       |
              +------------------------+------------------------+
              | Strict Temporal Split (src/ml/validation.py)    |
              | Cohorts 1 & 2 (Train) vs. Cohort 3 (Blind Test) |
              +------------------------+------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                           src/genomics/solver.py                            |
|  Sparse MME Construction (Cohort 3 Targets Masked) + Jacobi PCG Solver      |
|  Across-Breed GEBVs: Hot Carcass Weight, Marbling Score, WBSF Tenderness    |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|              src/ml/carcass_predictor.py & src/ml/validation.py             |
|  StandardScaler + LightGBM / HistGBDT on Early Ultrasound Traits + GEBVs    |
|  Youngest-Cohort Validation: R^2, RMSE, Regression Slope (b1), Calibration  |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                       src/bioeconomics/simulator.py                         |
|  Residual Feed Intake (RFI) + Feedlot/Pasture Costs + Carcass Bonus Tiers   |
|  Carbon Intensity (kg CO2e/kg HCW) + Net Margin & Bioeconomic Index (BRL)   |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                              src/pipeline.py                                |
|  CLI Orchestrator -> Standardized JSON Contract (tt4a.smartbeef.v1)         |
+-----------------------------------------------------------------------------+
```

## Repository Structure

```text
smartbeef-genomic-engine/
├── data/
│   └── synthetic_generator.py
├── src/
│   ├── __init__.py
│   ├── genomics/
│   │   ├── __init__.py
│   │   ├── ssgblup.py
│   │   └── solver.py
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── carcass_predictor.py
│   │   └── validation.py
│   ├── bioeconomics/
│   │   ├── __init__.py
│   │   └── simulator.py
│   └── pipeline.py
├── benchmarks/
│   └── profile_memory_speed.py
├── tests/
│   └── test_reproducibility.py
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Mathematical Formulation

### 1. Multiracial Single-Step GBLUP with Metafounders

Let $m = 2$ ancestral metafounders represent the base *Bos indicus* (Nelore) and *Bos taurus* (Angus) populations with marker allele frequency matrix $P \in [0, 1]^{m \times M}$ across $M$ diallelic SNPs. Following Legarra et al. (2015), the ancestral relationship matrix $\Gamma \in \mathbb{R}^{m \times m}$ is estimated on the $p_0 = 0.5$ reference scale:

$$\Gamma = \frac{8}{M} (P - 0.5)(P - 0.5)^\top$$

For a chronologically ordered pedigree of $N$ animals indexed after the $m$ metafounders, every individual $i \in \{m, \dots, m + N - 1\}$ has known ancestral nodes $(s_i, d_i)$ pointing either to biological parents or to base metafounders. Under the triangular decomposition $A_\Gamma = (I - P_{\text{ped}})^{-1} \operatorname{blkdiag}(\Gamma, D) (I - P_{\text{ped}})^{-\top}$, the Mendelian sampling variance for animal $i$ is:

$$d_i = 1 - \frac{1}{4}\left(A_{\Gamma, s_i s_i} + A_{\Gamma, d_i d_i}\right)$$

The sparse precision matrix $A_\Gamma^{-1}$ of dimension $(m + N) \times (m + N)$ is assembled directly in $\mathcal{O}(N)$ operations without forming or inverting $A_\Gamma$:

$$A_\Gamma^{-1} = (I - P_{\text{ped}})^\top \operatorname{blkdiag}(\Gamma^{-1}, D^{-1}) (I - P_{\text{ped}})$$

For the subset of $N_g$ genotyped animals, the cross-population genomic relationship matrix $G_0$ (VanRaden Method 1 anchored at ancestral allele frequency $0.5$ for compatibility with $A_\Gamma$) is accumulated across marker blocks and blended with the exact ancestral-closure pedigree block $A_{\Gamma, 22}$:

$$G_0 = \frac{2}{M} (M_{012} - \mathbf{1})(M_{012} - \mathbf{1})^\top, \qquad G = (1 - \alpha) G_0 + \alpha A_{\Gamma, 22}, \quad \alpha = 0.05$$

Using Cholesky factorizations $L_G L_G^\top = G$ and $L_{A_{22}} L_{A_{22}}^\top = A_{\Gamma, 22}$ via triangular forward/backward substitution, the single-step precision matrix $H^{-1}$ is assembled in compressed sparse row (CSR) format:

$$H^{-1} = A_\Gamma^{-1} + \begin{bmatrix} 0 & 0 \\ 0 & G^{-1} - A_{\Gamma, 22}^{-1} \end{bmatrix}$$

### 2. Sparse Mixed Model Equations and PCG Solver

For observed training-cohort phenotypes $y_{\text{obs}} = X\beta + Zu + e$ with heritability $h^2$ and variance ratio $\lambda = (1 - h^2) / h^2$, Henderson's Mixed Model Equations are:

$$\begin{bmatrix} X^\top X & X^\top Z \\ Z^\top X & Z^\top Z + \lambda H^{-1} \end{bmatrix} \begin{bmatrix} \hat{\beta} \\ \hat{u} \end{bmatrix} = \begin{bmatrix} X^\top y_{\text{obs}} \\ Z^\top y_{\text{obs}} \end{bmatrix}$$

Here $X$ encodes observed contemporary-group by sex cells (ensuring full column rank) and $Z$ maps phenotyped animals to random genetic effects $\hat{u} = [\hat{u}_{\text{mf}}^\top, \widehat{\text{GEBV}}^\top]^\top$. Because $X$ has full column rank, $H^{-1} \succ 0$, and $\lambda > 0$, the MME coefficient matrix $C$ is strictly symmetric positive definite and is solved iteratively via Preconditioned Conjugate Gradient (`scipy.sparse.linalg.cg`) with Jacobi preconditioner $M^{-1} = \operatorname{diag}(C)^{-1}$ to relative residual tolerance $\le 10^{-8}$.

### 3. Temporal Cohort Validation and Calibration

To prevent temporal data leakage, animals are partitioned strictly by generation: older cohorts ($g \in \{1, 2\}$) form the training set and the youngest cohort ($g = 3$) forms the blind validation set. Cohort 3 slaughter phenotypes are excluded from MME right-hand sides, feature standardization, gradient boosting training, and RFI regression. On the youngest cohort, prediction quality is evaluated via $R^2$, $\text{RMSE}$, quantile calibration error, and the Legarra-Reverter dispersion regression slope:

$$y_{\text{test}} = b_0 + b_1 \hat{y}_{\text{test}} + \varepsilon, \qquad b_1 = \frac{\operatorname{Cov}(y_{\text{test}}, \hat{y}_{\text{test}})}{\operatorname{Var}(\hat{y}_{\text{test}})}$$

where $b_1 \approx 1.0$ indicates unbiased prediction dispersion for selection decisions.

### 4. Bioeconomic Margin, RFI, and Carbon Intensity

Residual Feed Intake ($\text{kg DM/day}$) is computed from the reference regression on metabolic mid-test weight ($BW_{\text{mid}}^{0.75}$), average daily gain ($\text{ADG}$), and finishing regime ($F \in \{0, 1\}$):

$$\text{RFI}_i = \text{DMI}_i - \left(\hat{\alpha}_0 + \hat{\alpha}_1 BW_{\text{mid}, i}^{0.75} + \hat{\alpha}_2 \text{ADG}_i + \hat{\alpha}_3 F_i\right)$$

Net economic margin ($\text{BRL/animal}$) combines carcass arroba revenue ($\text{HCW}_i / 15$), marbling and Warner-Bratzler shear force (WBSF) quality bonus tiers, feedlot or pasture diet/yardage costs over days on feed ($\text{DOF}_i$), and carbon intensity adjustments relative to the reference herd baseline ($\bar{I}_{\text{CO2e}}$ in $\text{kg CO}_2\text{e / kg HCW}$):

$$I_{\text{CO2e}, i} = \frac{\text{DOF}_i \left(\text{DMI}_i f_{\text{CH4}} + e_{\text{manure}, i}\right)}{\text{HCW}_i}, \qquad \text{Margin}_i = \frac{\text{HCW}_i}{15}\left(P_{@} + B_{\text{tier}, i}\right) - C_{\text{total}, i} + \Delta C_{\text{CO2e}, i}$$

## Installation and Usage

### Local Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### End-to-End CLI Execution (TT-4 JSON Contract)

```bash
python -m src.pipeline --animals 15000 --seed 42 --output results/batch_out.json
```

Supported CLI arguments:

- `--animals`: Total simulated population across 3 generations (default: `5000`).
- `--snps`: Marker density of the SNP genotype panel (default: `50000`).
- `--seed`: Deterministic pseudo-random seed (default: `42`).
- `--genotyped-fraction`: Proportion of animals genotyped on the high-density chip (default: `0.05`).
- `--ml-backend`: Tabular gradient boosting engine (`auto`, `lightgbm`, `hist_gbdt`).
- `--top-k`: Number of top-ranked young selection candidates exported in the JSON payload (default: `25`).
- `--output`: Destination file path for the `tt4a.smartbeef.v1` JSON contract.
- `--quiet`: Suppress standard output summary logs.

### Running Unit Tests

```bash
pytest -v
```

The `pytest` suite (`tests/test_reproducibility.py`) verifies:

1. Positive definiteness of $\Gamma$ and machine-precision exactness of Henderson's $A_\Gamma^{-1} A_\Gamma = I$.
2. Sparse $H^{-1}$ symmetry, positive definiteness, and exactness against the analytical Legarra single-step $H$ matrix ($H^{-1} H = I$).
3. PCG solver convergence (`relative_residual < 1e-8`) and numerical agreement with direct sparse factorization.
4. Bit-for-bit zero data leakage invariance when youngest-cohort slaughter phenotypes are adversarially corrupted.
5. Deterministic JSON output reproducibility across repeated executions.
6. RFI orthogonality on the reference cohort and calibration bin completeness.

### Docker Execution

```bash
docker build -t smartbeef-genomic-engine:latest .
docker run --rm -v "$(pwd)/results:/app/results" smartbeef-genomic-engine:latest \
    --animals 15000 --seed 42 --output results/batch_out.json
```

## Scaling Benchmarks (Runtime and Peak Memory)

Measured via `python -m benchmarks.profile_memory_speed` (`tracemalloc` peak heap allocation, Python 3.12, Apple Silicon arm64, $M = 50,000$ SNPs, 5% genotyped reference/candidate fraction, 3-trait ssGBLUP PCG + 3-trait LightGBM + bioeconomic simulation):

| Animals (N) | Genotyped (Ng) | SNPs (M) | H^-1 Nonzeros | Data Gen (s) | H^-1 Build (s) | PCG Solver 3-Trait (s) | ML + Val (s) | Total Runtime (s) | Peak RAM (MB) |
|------------:|---------------:|---------:|--------------:|-------------:|---------------:|-----------------------:|-------------:|------------------:|--------------:|
| 5,000 | 250 | 50,000 | 92,236 | 0.215 | 0.155 | 0.076 | 0.336 | 0.791 | 40.80 |
| 20,000 | 1,000 | 50,000 | 1,119,828 | 0.821 | 0.858 | 0.692 | 0.976 | 3.365 | 176.70 |
| 50,000 | 2,500 | 50,000 | 6,550,392 | 2.736 | 5.490 | 4.186 | 2.959 | 15.600 | 575.46 |

By avoiding dense $N \times N$ matrix inversion (which would require $> 20\text{ GB}$ just to store a single $50,002 \times 50,002$ float64 matrix), the sparse Henderson + ancestral-closure Cholesky + Jacobi-PCG architecture evaluates 50,000 multiracial animals with 50,000 SNPs across three traits in **15.60 seconds** using **575.46 MB** of peak memory.

## References

1. Henderson, C. R. (1976). A simple method for computing the inverse of a numerator relationship matrix used in prediction of breeding values. *Biometrics*, 32(1), 69-83.
2. Koch, R. M., Swiger, L. A., Chambers, D., & Gregory, K. E. (1963). Efficiency of feed use in beef cattle. *Journal of Animal Science*, 22(2), 486-494.
3. VanRaden, P. M. (2008). Efficient methods to compute genomic predictions. *Journal of Dairy Science*, 91(11), 4414-4423.
4. Legarra, A., Christensen, O. F., Vitezica, Z. G., Aguilar, I., & Misztal, I. (2015). Ancestral relationships using metafounders: finite ancestral populations and across population relationships. *Genetics*, 200(2), 455-468.
5. Legarra, A., & Reverter, A. (2018). Semi-parametric estimates of population accuracy and bias of predictions of breeding values and future phenotypes using the LR method. *Genetics Selection Evolution*, 50(1), 53.
