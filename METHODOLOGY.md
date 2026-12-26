# Statistical Methodology

## 1. Research Objective

The objective of this project is to perform a provenance-aware statistical
meta-analysis of published primordial deuterium abundance determinations
spanning 1994–2026.

The analysis investigates:

- Central estimates of primordial deuterium abundance.
- Consistency of reported measurement uncertainties.
- Gaussianity and the shape of normalised residual distributions.
- The influence of high-weight determinations on weighted estimates.
- Differences between observational and theoretical provenance categories.
- Historical evolution of abundance determinations and their uncertainties.
- Statistical differences between individual quasar absorption systems.

The statistical framework follows that adopted in the preceding
meta-analysis of primordial helium abundance measurements, with
modifications appropriate to the structure of the deuterium compilation.

## 2. Data Preparation and Cleaning

**Script:** `scripts/01_load_data.py`

The original compilation contains 957 abundance determinations and
113 bibliographic records.

The abundance records are separated from bibliographic entries, and
publication dates, abundance values, uncertainties and absorber
identifiers are organised into a consistent computational structure.

The original raw dataset is preserved without modification.

### 2.1 Abundance Convention

All abundance determinations are expressed as

$$
y_i = 10^5(\mathrm{D/H})_i.
$$

All abundance estimates and their uncertainties are reported using
this convention.

### 2.2 Treatment of Asymmetric Uncertainties

For measurements with asymmetric upper and lower uncertainties,
the representative symmetric uncertainty is defined as

$$
\sigma_i =
\sigma_{\mathrm{sym},i}
=
\frac{\sigma_{+,i}+\sigma_{-,i}}{2}.
$$

The original asymmetric uncertainties are retained separately and
used when displaying reported measurement uncertainties.

### 2.3 Inclusion and Exclusion Criteria

The weighted analysis excludes records with:

- Missing or non-positive abundance values.
- Upper or lower limits.
- Missing or negative uncertainties.
- Both uncertainties equal to zero.
- Non-positive symmetric uncertainties.

A total of 825 determinations satisfy the weighted-analysis inclusion
criteria.

Records satisfying the abundance and non-limit criteria are retained
for unweighted inclusion sensitivity analysis, even if their reported
uncertainties are unsuitable for inverse-variance weighting.

This produces an unweighted sample of 880 determinations.

### 2.4 Provenance Classification

The determinations are separated into six provenance categories:

| Category | Description |
|---|---|
| `OBS_INDIV_NEW` | New individual observational determinations |
| `OBS_COMP_NEW` | New observational compilation estimates |
| `BBN_PRED_NEW` | New theoretical BBN predictions |
| `OBS_INDIV_REV` | Revisited individual observational determinations |
| `OBS_COMP_REV` | Revisited observational compilation estimates |
| `BBN_PRED_REV` | Revisited theoretical BBN predictions |

The primary analysis focuses on the three NEW provenance categories.

Potential duplicate records are flagged and documented rather than
automatically removed.

The provenance categories are not assumed to represent mutually
independent statistical samples.

## 3. Central Statistical Estimators

**Script:** `scripts/02_basic_statistics.py`

Three complementary central estimators are considered:

1. Arithmetic mean.
2. Inverse-variance weighted mean.
3. Sample median.

### 3.1 Arithmetic Mean

For a sample of N abundance determinations, the arithmetic mean is

$$
M_{\mathrm{am}}
=
\frac{1}{N}\sum_{i=1}^{N} y_i.
$$

Following the empirical uncertainty convention adopted in the helium
meta-analysis and Rackers et al. (2024), its uncertainty is calculated as

$$
\sigma_{\mathrm{am}}
=
\sqrt{
\frac{1}{N^2}
\sum_{i=1}^{N}
(y_i-M_{\mathrm{am}})^2
}.
$$

The arithmetic mean assigns equal importance to every determination.

It is consequently sensitive to extreme abundance values.

The uncertainty estimates the dispersion of the measurements around
their arithmetic mean. Its interpretation as a sampling uncertainty
requires appropriate independence and population assumptions.

### 3.2 Inverse-Variance Weighted Mean

The inverse-variance weights are defined as

$$
w_i=\frac{1}{\sigma_i^2}.
$$

The weighted mean is

$$
M_{\mathrm{wm}}
=
\frac{
\sum_{i=1}^{N}w_i y_i
}{
\sum_{i=1}^{N}w_i
}.
$$

Its formal uncertainty is

$$
\sigma_{\mathrm{wm}}
=
\left(
\sum_{i=1}^{N}w_i
\right)^{-1/2}.
$$

Measurements with smaller reported uncertainties receive greater
statistical weight.

The formal uncertainty assumes independent measurements with properly
specified variances. Shared observations, duplicated values and
underestimated uncertainties may invalidate this interpretation.

### 3.3 Median Statistics

The sample median is

$$
M_{\mathrm{med}}
=
\operatorname{median}(y_1,y_2,\ldots,y_N).
$$

Median statistics provide a central estimator that is less sensitive
to extreme abundance values and do not require inverse-variance
weighting.

Following the binomial-rank method of Gott et al. (2001), the probability
that the population median lies within a particular interval between
ordered measurements is related to

$$
P_i=
\frac{1}{2^N}
\binom{N}{i}.
$$

The cumulative binomial probabilities are used to select the rank
interval closest to the target confidence level of 68.27 percent.

The discrete coverage of the selected interval is recorded because
it need not equal the nominal target exactly.

The median is reported as

$$
M_{\mathrm{med}}
^{+\sigma_{\mathrm{med},+}}
_{-\sigma_{\mathrm{med},-}}.
$$

The binomial-rank confidence interval assumes independent
determinations drawn from a population with a well-defined median.

Repeated and correlated catalogue entries can affect the interpretation
of these confidence intervals.

Zero-width intervals arising from repeated identical abundance values
must not be interpreted as perfect measurement precision.

### 3.4 Ramakrishnan and Desai Median Uncertainty

As an additional uncertainty estimate, the asymptotic median
uncertainty approximation of Ramakrishnan and Desai (2023) is

$$
\sigma_{\mathrm{med,RD}}
=
s_y\sqrt{\frac{\pi}{2N}},
$$

where the sample standard deviation is

$$
s_y
=
\sqrt{
\frac{1}{N-1}
\sum_{i=1}^{N}
(y_i-M_{\mathrm{am}})^2
}.
$$

This expression is the large-sample Gaussian approximation for the
standard error of the sample median.

It is retained as a complementary uncertainty diagnostic rather
than assumed to be exact for heterogeneous or non-Gaussian samples.

## 4. Weight Concentration and Sensitivity Analysis

**Script:** `scripts/02_basic_statistics.py`

### 4.1 Fractional Statistical Weights

The fractional contribution of measurement i to the total
inverse-variance weight is

$$
f_i=
\frac{w_i}{\sum_j w_j}.
$$

By definition,

$$
\sum_i f_i=1.
$$

The cumulative weight fractions of the highest-weight one, three,
five and ten determinations are calculated.

These quantities identify whether the weighted mean is dominated by
a small number of particularly precise catalogue entries.

### 4.2 Effective Number of Weighted Measurements

The effective number associated with the distribution of statistical
weights is

$$
N_{\mathrm{eff}}
=
\frac{1}{\sum_i f_i^2}
=
\frac{
\left(\sum_i w_i\right)^2
}{
\sum_i w_i^2
}.
$$

If every determination receives equal weight,

$$
N_{\mathrm{eff}}=N.
$$

If one determination dominates the total weight,

$$
N_{\mathrm{eff}}\rightarrow 1.
$$

This is a weight-concentration diagnostic rather than an estimate
of the actual number of independent physical measurements.

### 4.3 Leave-Top-Out Sensitivity

The weighted mean and its formal uncertainty are recalculated after
excluding the highest-weight determination and the five
highest-weight determinations.

The resulting estimates are compared with those obtained using
the full analysis sample.

### 4.4 Unweighted Inclusion Sensitivity

Arithmetic means and medians are additionally calculated using
records that possess valid abundance values but cannot participate
in inverse-variance weighting.

This examines the sensitivity of unweighted central estimators
to uncertainty-based inclusion criteria.

## 5. Normalised Residual Analysis

**Script:** `scripts/03_residual_analysis.py`

Four definitions of normalised residuals are investigated.

### 5.1 Arithmetic Mean Residual

$$
r_{\mathrm{am},i}
=
\frac{
y_i-M_{\mathrm{am}}
}{
\sqrt{
\sigma_i^2+\sigma_{\mathrm{am}}^2
}
}.
$$

### 5.2 Unadjusted Weighted Mean Residual

$$
r_{\mathrm{wm+},i}
=
\frac{
y_i-M_{\mathrm{wm}}
}{
\sqrt{
\sigma_i^2+\sigma_{\mathrm{wm}}^2
}
}.
$$

This definition neglects the covariance between an individual
measurement and the weighted mean calculated from the same sample.

### 5.3 Covariance-Adjusted Weighted Mean Residual

$$
r_{\mathrm{wm-},i}
=
\frac{
y_i-M_{\mathrm{wm}}
}{
\sqrt{
\sigma_i^2-\sigma_{\mathrm{wm}}^2
}
}.
$$

For independent measurements with specified variances, the covariance
between an individual measurement and the inverse-variance weighted
mean is

$$
\operatorname{Cov}(y_i,M_{\mathrm{wm}})
=
\sigma_{\mathrm{wm}}^2.
$$

Consequently,

$$
\operatorname{Var}(y_i-M_{\mathrm{wm}})
=
\sigma_i^2-\sigma_{\mathrm{wm}}^2.
$$

Entries with non-positive denominator variance are masked rather
than artificially modified.

The covariance adjustment does not account for additional
correlations between different catalogue entries.

### 5.4 Median Residual

$$
r_{\mathrm{med},i}
=
\frac{
y_i-M_{\mathrm{med}}
}{
\sqrt{
\sigma_i^2+\sigma_{\mathrm{med},i}^2
}
}.
$$

The directional median uncertainty is selected according to

$$
\sigma_{\mathrm{med},i}
=
\begin{cases}
\sigma_{\mathrm{med},+},
& y_i\geq M_{\mathrm{med}},\\
\sigma_{\mathrm{med},-},
& y_i<M_{\mathrm{med}}.
\end{cases}
$$

This preserves the asymmetric character of the Gott confidence
interval in the residual definition.

These residual definitions follow the adopted diagnostic framework
and do not constitute a complete covariance model for the catalogue.

## 6. Symmetrisation and Residual Containment

Each valid residual sample is reflected about zero:

$$
\mathcal{R}
=
\{-r_i,+r_i\}_{i=1}^{N}.
$$

The resulting sample contains 2N entries, allowing comparisons with
zero-centred symmetric probability distributions.

The reflected entries are deterministically related and do not
represent additional independent measurements.

The fractions of original residuals lying within one, two and
three nominal standard deviations are also calculated:

$$
F_k
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf{1}(|r_i|\leq k),
\qquad k=1,2,3.
$$

For a standard Gaussian distribution, the corresponding fractions
are approximately:

| Interval | Gaussian containment |
|---|---:|
| Within one standard deviation | 68.27% |
| Within two standard deviations | 95.45% |
| Within three standard deviations | 99.73% |

These values provide reference diagnostics for assessing the
dispersion of the normalised residuals.

## 7. Probability Distribution Fitting

**Script:** `scripts/04_distribution_fits.py`

Four symmetric probability density functions are fitted to the
symmetrised residuals using maximum-likelihood estimation.

The location parameter is fixed at zero for every distribution.

### 7.1 Gaussian Distribution

$$
f_G(x;\sigma)
=
\frac{1}{\sqrt{2\pi}\sigma}
\exp\left(
-\frac{x^2}{2\sigma^2}
\right).
$$

The scale parameter is the Gaussian standard deviation.

### 7.2 Laplace Distribution

$$
f_L(x;b)
=
\frac{1}{2b}
\exp\left(
-\frac{|x|}{b}
\right).
$$

The parameter b describes the scale of the exponential tails.

### 7.3 Cauchy Distribution

$$
f_C(x;\gamma)
=
\frac{\gamma}{
\pi(x^2+\gamma^2)
}.
$$

The parameter gamma is the Cauchy scale.

The Cauchy distribution has substantially heavier tails than
the Gaussian distribution and does not possess a finite variance.

### 7.4 Student's t Distribution

$$
f_t(x;\nu,s)
=
\frac{
\Gamma[(\nu+1)/2]
}{
s\sqrt{\pi\nu}\Gamma(\nu/2)
}
\left(
1+\frac{x^2}{\nu s^2}
\right)^{-(\nu+1)/2}.
$$

Here:

- nu denotes the degrees of freedom.
- s denotes the scale parameter.
- Gamma denotes the gamma function.

Smaller degrees of freedom correspond to heavier tails.

The Student's t distribution approaches the Gaussian distribution
in the limit of large degrees of freedom.

### 7.5 Maximum-Likelihood Estimation

For a residual sample and a candidate probability density function,
the fitted parameters maximise

$$
\ln\mathcal{L}(\boldsymbol{\theta})
=
\sum_{j=1}^{2N}
\ln f(r_j;\boldsymbol{\theta}).
$$

The fits are performed using the corresponding SciPy distribution
fitting routines with the location fixed at zero.

Because the reflected residuals are dependent, the resulting fitted
parameters are interpreted as descriptive distribution fits.

## 8. Kolmogorov–Smirnov Goodness-of-Fit Analysis

**Script:** `scripts/05_ks_tests.py`

The unbinned one-sample Kolmogorov–Smirnov test is used to compare
the empirical cumulative distribution of the normalised residuals
with the cumulative distribution of each candidate probability model.

The KS distance is defined as

$$
D
=
\sup_x
\left|
F_{\mathrm{emp}}(x)-F_{\mathrm{model}}(x)
\right|.
$$

Smaller values of D indicate closer agreement between the empirical
and reference cumulative distributions.

The analysis examines both nominal unit-scale distributions and
distributions after scale optimisation.

### 8.1 Unit-Scale Analysis

The first comparison uses

$$
S=1.
$$

The resulting KS distance and nominal probability are denoted by

$$
D_1,\qquad p_1.
$$

For the Gaussian model, this comparison examines agreement with a
standard zero-centred Gaussian distribution.

For the other models, unit scale refers to the corresponding
distribution-specific scale parameter and does not necessarily
imply unit variance.

### 8.2 Scale Optimisation

A scale factor S is introduced through

$$
r_i(S)=\frac{r_i}{S}.
$$

For example, the rescaled weighted mean residual is

$$
r_{\mathrm{wm-},i}(S)
=
\frac{
y_i-M_{\mathrm{wm}}
}{
S\sqrt{
\sigma_i^2-\sigma_{\mathrm{wm}}^2
}
}.
$$

Similarly, the other three residual definitions are divided by S.

The scale is optimised within

$$
0.05\leq S\leq 5.0
$$

using bounded scalar optimisation to maximise the nominal KS
probability.

For a fixed sample size, this is equivalent in principle to
minimising the KS distance.

The quantities obtained after optimisation are denoted by

$$
S^*,\qquad D^*,\qquad p^*.
$$

Preferred distributions are identified using the smallest obtained
optimised KS distance.

A preferred distribution does not necessarily provide an acceptable
absolute fit.

### 8.3 Student's t Degrees-of-Freedom Optimisation

For the Student's t model, the degrees of freedom are searched over

$$
\nu\in\{2,3,\ldots,50\}.
$$

For each integer value of nu, the scale factor is optimised.

The combination yielding the largest nominal KS probability is retained,
with its degrees of freedom denoted by

$$
\nu^*.
$$

The unit-scale Student's t comparison is evaluated at this selected
value of nu.

Its unit-scale nominal probability therefore also reflects
data-dependent parameter selection.

### 8.4 Interpretation of Nominal KS Probabilities

The reflected residual pairs are not statistically independent.

Furthermore, the residuals depend on central estimators calculated
from the same measurements, and the scale and Student's t degrees
of freedom are selected using the same residual samples.

Consequently, the standard one-sample KS probability calibration
does not strictly apply.

The reported probabilities are interpreted as nominal, exploratory
goodness-of-fit diagnostics rather than formally calibrated
hypothesis-test probabilities.

Neither a large nominal probability nor the smallest KS distance
constitutes proof that a particular probability distribution is
the underlying measurement-error distribution.

### 8.5 Difference Between MLE and KS Parameters

Maximum-likelihood estimation determines parameters by maximising
the likelihood of the observed residual values.

KS optimisation determines parameters by improving agreement
between empirical and theoretical cumulative distributions.

Since these procedures optimise different objective functions,
their fitted scale parameters and Student's t degrees of freedom
need not agree.

## 9. Provenance, Absorber and Historical Subgroup Analysis

**Script:** `scripts/06_tracer_analysis.py`

The full statistical framework is extended to scientifically
motivated subgroups.

### 9.1 Provenance Categories

Central estimates are calculated separately for each of the six
provenance categories.

This prevents new individual observations, compilations and
theoretical predictions from being interpreted as a single
homogeneous set of independent measurements.

### 9.2 Individual Quasar Absorbers

Absorber-specific analysis is carried out for systems represented
by more than ten catalogue records.

Two observational samples are examined:

- New individual determinations alone.
- New and revisited individual determinations combined.

The record-count threshold identifies frequently represented
absorbers rather than the number of independent observations.

### 9.3 Historical Epoch Analysis

Abundance determinations are divided into two historical epochs:

- Pre-2014: publication year less than 2014.
- Post-2014: publication year greater than or equal to 2014.

Central estimates and residual distributions are compared between
the two epochs to investigate historical changes in abundance
determinations.

The adopted 2014 division is a predefined analysis choice
rather than a statistically estimated change point.

### 9.4 Subgroup KS Analysis

The four normalised residual definitions and corresponding KS
distribution comparisons are calculated for subgroups containing
more than ten records.

The subgroup analyses use the same candidate distributions,
scale optimisation interval and integer Student's t
degrees-of-freedom grid as the primary analysis.

A residual sample must additionally satisfy the minimum valid
reflected-entry requirement implemented in the script.

## 10. Pairwise Discrepancy Statistics

To quantify differences between subgroup central estimates, the
pairwise discrepancy statistic is defined as

$$
Z_{ij}
=
\frac{
|M_i-M_j|
}{
\sqrt{\sigma_i^2+\sigma_j^2}
}.
$$

For asymmetric median uncertainties, a representative symmetric
uncertainty is calculated as

$$
\sigma_{\mathrm{med,sym}}
=
\frac{
\sigma_{\mathrm{med},+}
+
\sigma_{\mathrm{med},-}
}{2}.
$$

Pairwise comparisons are performed using weighted means and medians.

The statistic does not include covariance between subgroup estimates.

Because several provenance categories and absorber groups share
underlying measurements, Z is interpreted as a descriptive
normalised discrepancy rather than a formally calibrated
Gaussian significance.

## 11. Between-Group Dispersion

The dispersion of selected subgroup medians is quantified using
their sample standard deviation:

$$
s_{\mathrm{group}}
=
\sqrt{
\frac{1}{K-1}
\sum_{j=1}^{K}
(M_j-\overline{M})^2
}.
$$

Here K denotes the number of selected subgroups.

The interquartile range is also calculated for dominant absorber medians.

These quantities characterise the heterogeneity of subgroup
central estimates rather than establish an independent systematic
uncertainty on the primordial abundance.

## 12. Publication Figures

**Script:** `scripts/07_final_project_plots.py`

The final plotting script generates ten figures:

1. Deuterium abundance versus publication year.
2. New determinations with asymmetric uncertainty bars.
3. Abundance and uncertainty histograms.
4. Evolution of reported uncertainties with publication year.
5. Provenance composition.
6. Subgroup central estimates.
7. Raw normalised residuals.
8. Symmetrised normalised residuals.
9. Symmetrised residuals with fitted probability density functions.
10. Absorber-specific median abundance estimates.

The following literature reference values are displayed where
appropriate:

$$
10^5(\mathrm{D/H})_{\mathrm{PDG}}=2.508,
$$

and

$$
10^5(\mathrm{D/H})_{\mathrm{Cooke\,2014}}
=
2.53\pm0.04.
$$

All final figures are exported in 300 dpi PNG, vector PDF and
EPS formats with publication-oriented typography and line widths.

The raw and symmetrised residual-only histograms are normalised
within the displayed residual interval.

For the final probability density overlay figure, histogram
heights are normalised using the complete finite residual sample:

$$
h_j=
\frac{n_j}{N_{\mathrm{sym}}\Delta r_j}.
$$

Here n_j is the number of residuals in histogram bin j,
N_sym is the total number of finite reflected residuals,
and Delta r_j is the bin width.

This preserves consistency with the fitted probability density
functions, which are obtained from the complete residual sample
rather than only the displayed interval.

## 13. Scientific Limitations

The principal limitations of this analysis include:

- Statistical dependence between repeated catalogue entries.
- Overlap between individual observations and compilation estimates.
- Possible systematic differences between absorber systems.
- The use of a symmetric representation of asymmetric uncertainties.
- Concentration of inverse-variance weights in a few determinations.
- Dependence introduced by estimating central values from the same data.
- Dependence between zero-reflected residual pairs.
- Data-dependent optimisation of probability distribution parameters.
- The exploratory interpretation of nominal KS probabilities.
- The distinction between computational data-quality criteria and
  physical validation of individual abundance determinations.

Individual catalogue entries requiring physical reinterpretation
or source-level corrections should be investigated through
separate documented sensitivity analyses.

The baseline computational results should not be interpreted as
a precision estimate based exclusively on independent primordial
deuterium measurements.

## 14. Methodological References

The principal methodological references include:

- Gott et al. (2001): Median statistics and binomial-rank intervals.
- Ramakrishnan and Desai (2023): Median uncertainty approximation.
- Rackers et al. (2024): Statistical analysis of measurement compilations.
- Cooke et al. (2014): Observational deuterium abundance reference.
- Particle Data Group (2025 update): Reference deuterium abundance.
- de Grijs et al. (2026): Source deuterium abundance compilation.
- The preceding primordial helium abundance meta-analysis.

Full bibliographic details are provided in the associated research
manuscript and reference materials.