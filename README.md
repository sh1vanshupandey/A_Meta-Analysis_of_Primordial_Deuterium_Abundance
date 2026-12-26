# A Meta-analysis of Primordial Deuterium Abundance Measurements

A provenance-aware statistical analysis of published primordial deuterium
abundance measurements spanning 1994–2026.

**Researcher:** Shivanshu Pandey  
**Supervisor:** Prof. Shantanu Desai  
**Affiliation:** Department of Physics, Indian Institute of Technology Hyderabad

## Overview

This project investigates the statistical consistency of published primordial
deuterium abundance determinations using a reproducible Python-based
computational framework.

The analysis extends the methodology developed in our previous primordial
helium abundance meta-analysis to deuterium measurements. It examines
central abundance estimates, reported uncertainties, residual distributions,
historical trends and differences between observational and theoretical
determinations.

## Dataset

The analysis uses the primordial deuterium abundance compilation of
de Grijs et al. (2026).

| Description | Details |
|---|---:|
| Publication period | 1994–2026 |
| Original abundance determinations | 957 |
| Usable unweighted determinations | 880 |
| Usable weighted determinations | 825 |
| Bibliographic records | 113 |

The dataset separates individual observations, observational compilations
and Big Bang nucleosynthesis (BBN) predictions into different provenance
categories.

The original dataset is preserved without modification. Cleaned datasets
and computational results are generated separately.

## Statistical Methods

The analysis includes:

- Arithmetic mean, inverse-variance weighted mean and median statistics.
- Gott et al. binomial-rank median confidence intervals.
- Ramakrishnan and Desai median uncertainty approximation.
- Normalised and symmetrised residual analysis.
- Gaussian, Laplace, Cauchy and Student's t distribution fitting.
- Kolmogorov–Smirnov goodness-of-fit diagnostics.
- Scale and degrees-of-freedom optimisation.
- Weight concentration and sensitivity analysis.
- Provenance, absorber and historical epoch comparisons.

A detailed description is available in [METHODOLOGY.md](METHODOLOGY.md).

## Main Results

The central abundance estimates for the three primary provenance
categories are:

| Category | N | Arithmetic mean | Weighted mean | Median |
|---|---:|---:|---:|---:|
| New individual observations | 75 | 4.399 ± 0.654 | 2.4697 ± 0.0143 | 2.608 |
| New observational compilations | 66 | 2.973 ± 0.235 | 2.5429 ± 0.0023 | 2.546 |
| New BBN predictions | 82 | 2.572 ± 0.019 | 2.538317 ± 0.000089 | 2.555 |

All abundance estimates are expressed in units of 10^5 D/H.

For the new individual observational sample, the median estimate is

$$
10^5(\mathrm{D/H})_{\mathrm{med}}
=
2.608^{+0.012}_{-0.028}.
$$

### Key Findings

- The residual distributions show poor agreement with a Gaussian
  distribution at unit scale.
- Agreement with Gaussian distributions improves after scale optimisation.
- Laplace and Student's t distributions describe several residual
  definitions more closely than Gaussian distributions.
- A small number of highly weighted determinations can substantially
  influence the weighted mean.
- Historical comparisons indicate convergence towards modern primordial
  deuterium abundance estimates.

### Preferred Residual Distributions

For the new individual observational sample, the distributions with
the smallest optimised KS distances are:

| Residual | Distribution | Optimised scale |
|---|---|---:|
| Arithmetic mean | Gaussian | 3.42 |
| Weighted mean (WM+) | Laplace | 1.90 |
| Weighted mean (WM−) | Student's t | 1.86 |
| Median | Laplace | 1.56 |

The reported KS probabilities are nominal and exploratory because
symmetrisation and parameter optimisation affect their statistical
interpretation.

## Selected Figures

### Historical Evolution of Deuterium Abundance

![Deuterium abundance versus publication year](figures/png/01_DH_vs_year.png)

### Residual Distribution Fits

![Symmetrised residual distribution fits](figures/png/08_symmetrized_pdf_overlays_OBS_INDIV_NEW.png)

All ten final figures are available in the `figures/` directory in
PNG, PDF and EPS formats.

## Repository Structure

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── excluded/
├── figures/
│   ├── png/
│   ├── pdf/
│   └── eps/
├── logs/
├── references/
├── results/
│   ├── statistics/
│   ├── residuals/
│   ├── distributions/
│   ├── ks_tests/
│   └── subsamples/
├── scripts/
│   ├── 01_load_data.py
│   ├── 02_basic_statistics.py
│   ├── 03_residual_analysis.py
│   ├── 04_distribution_fits.py
│   ├── 05_ks_tests.py
│   ├── 06_tracer_analysis.py
│   └── 07_final_project_plots.py
├── tables/
├── tests/
├── DATA_DICTIONARY.md
├── METHODOLOGY.md
├── PROGRESS.md
├── README.md
└── requirements.txt
```

## Computational Pipeline

| Script | Purpose |
|---|---|
| `01_load_data.py` | Load, clean and classify the original dataset |
| `02_basic_statistics.py` | Calculate central estimates and weight concentration |
| `03_residual_analysis.py` | Calculate normalised and symmetrised residuals |
| `04_distribution_fits.py` | Fit probability distributions |
| `05_ks_tests.py` | Perform KS diagnostics and scale optimisation |
| `06_tracer_analysis.py` | Analyse provenance categories, absorbers and historical epochs |
| `07_final_project_plots.py` | Generate final publication figures |

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/sh1vanshupandey/A_Meta-Analysis_of_Primordial_Deuterium_Abundance.git
cd A_Meta-Analysis_of_Primordial_Deuterium_Abundance
```

Repository access is required if the repository is private.

### 2. Create a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the required libraries

```bash
python -m pip install -r requirements.txt
```

The main Python libraries used are:

- NumPy
- Pandas
- SciPy
- Matplotlib

### 4. Run the analysis

Execute the following scripts sequentially from the project root:

```bash
python scripts/01_load_data.py
python scripts/02_basic_statistics.py
python scripts/03_residual_analysis.py
python scripts/04_distribution_fits.py
python scripts/05_ks_tests.py
python scripts/06_tracer_analysis.py
python scripts/07_final_project_plots.py
```

The scripts generate the processed datasets, statistical results,
summary tables, audit logs and publication figures in their
respective directories.

## Documentation

- [DATA_DICTIONARY.md](DATA_DICTIONARY.md): Dataset structure, variables
  and output definitions.
- [METHODOLOGY.md](METHODOLOGY.md): Mathematical and statistical
  framework.
- [PROGRESS.md](PROGRESS.md): Research progress, completed stages
  and remaining work.

## Limitations

The compiled dataset contains repeated determinations, overlapping
observational compilations and theoretical predictions that may share
underlying information.

The statistical results should therefore be interpreted with
appropriate consideration of catalogue dependence, measurement
heterogeneity and the assumptions of the adopted statistical methods.

## Data and References

The source compilation is credited to de Grijs et al. (2026).

The principal statistical methods follow Gott et al. (2001),
Ramakrishnan and Desai (2023), Rackers et al. (2024), and the methodology
developed in our primordial helium abundance meta-analysis.

The complete bibliography and scientific interpretation are provided
in the associated research manuscript.

## Project Status

The baseline computational analysis has been completed, and the
manuscript is undergoing final scientific verification and revision
for intended submission to the *Journal of Astrophysics and Astronomy*.

Last updated: 26 December 2026.