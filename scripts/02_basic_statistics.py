"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/02_basic_statistics.py
Purpose : Compute global central estimators (Arithmetic Mean, Inverse-Variance
          Weighted Mean, Sample Median with exact Gott et al. 2001 binomial
          68.27% CIs and Ramakrishnan & Desai 2023 asymptotic median error),
          dispersion metrics (SD, MAD, IQR, reduced chi-square), and inverse-
          variance weight concentration / leave-top-out sensitivity across
          provenance-separated datasets.
================================================================================
"""

import json
import os
import numpy as np
import pandas as pd
from scipy.special import comb

# ------------------------------------------------------------------------------
# Configuration & Directory Setup
# ------------------------------------------------------------------------------

PROCESSED_DIR = os.path.join("data", "processed")
RESULTS_DIR = os.path.join("results", "statistics")
TABLES_DIR = "tables"
LOGS_DIR = "logs"

for d in [RESULTS_DIR, TABLES_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)


def gott_binomial_median_ci(
    values: np.ndarray,
    target_cl: float = 0.6827
) -> dict:
    """
    Compute the sample median and exact Gott et al. (2001) binomial rank
    confidence interval (default 68.27%, i.e., 1-sigma), plus actual discrete
    coverage and Ramakrishnan & Desai (2023) asymptotic median error.
    """

    sorted_vals = np.sort(np.asarray(values, dtype=float))
    n = len(sorted_vals)

    if n == 0:
        return {
            "median": np.nan,
            "lower_bound": np.nan,
            "upper_bound": np.nan,
            "sigma_minus": np.nan,
            "sigma_plus": np.nan,
            "left_idx": None,
            "right_idx": None,
            "actual_coverage": np.nan,
            "sigma_med_RD": np.nan,
        }

    median_val = float(np.median(sorted_vals))

    if n == 1:
        return {
            "median": median_val,
            "lower_bound": median_val,
            "upper_bound": median_val,
            "sigma_minus": 0.0,
            "sigma_plus": 0.0,
            "left_idx": 0,
            "right_idx": 0,
            "actual_coverage": 1.0,
            "sigma_med_RD": 0.0,
        }

    alpha = 1.0 - target_cl

    if n <= 1000:
        p_binom = np.array(
            [
                comb(n, i, exact=False) * (0.5**n)
                for i in range(n + 1)
            ]
        )

        p_binom = p_binom / p_binom.sum()

    else:
        from scipy.stats import norm

        i_idx = np.arange(n + 1)

        p_binom = norm.pdf(
            i_idx,
            loc=0.5 * n,
            scale=0.5 * np.sqrt(n)
        )

        p_binom = p_binom / p_binom.sum()

    cumsum = np.cumsum(p_binom)

    left_idx = int(
        np.argmin(np.abs(cumsum - alpha / 2.0))
    )

    right_idx = int(
        np.argmin(
            np.abs(cumsum - (1.0 - alpha / 2.0))
        )
    )

    left_idx = max(0, min(left_idx, n - 1))
    right_idx = max(0, min(right_idx, n - 1))

    lower_bound = float(sorted_vals[left_idx])
    upper_bound = float(sorted_vals[right_idx])

    sigma_minus = median_val - lower_bound
    sigma_plus = upper_bound - median_val

    actual_area = float(
        cumsum[right_idx] - cumsum[left_idx]
    )

    std_val = float(
        np.std(sorted_vals, ddof=1)
    )

    sigma_med_rd = float(
        std_val * np.sqrt(np.pi / (2.0 * n))
    )

    return {
        "median": median_val,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "sigma_minus": float(sigma_minus),
        "sigma_plus": float(sigma_plus),
        "left_idx": left_idx,
        "right_idx": right_idx,
        "actual_coverage": actual_area,
        "sigma_med_RD": sigma_med_rd,
    }


def compute_central_estimators(
    df_sub: pd.DataFrame,
    label: str
) -> dict:
    """
    Compute AM, WM, Median (Gott + RD), dispersion metrics (SD, MAD, IQR,
    reduced chi-square), and inverse-variance weight concentration for a subset.
    """

    y = df_sub["y_D"].dropna().to_numpy(dtype=float)
    n = len(y)

    # 1. Arithmetic Mean & Standard Error (Eq. 5 of Rackers et al. 2024)

    am = float(np.mean(y)) if n > 0 else np.nan

    sigma_am = (
        float(np.sqrt(np.sum((y - am) ** 2) / (n**2)))
        if n > 0
        else np.nan
    )

    std = (
        float(np.std(y, ddof=1))
        if n > 1
        else (0.0 if n == 1 else np.nan)
    )

    var = (
        float(np.var(y, ddof=1))
        if n > 1
        else (0.0 if n == 1 else np.nan)
    )

    if n > 0:
        q25, q75 = np.percentile(y, [25, 75])
        iqr = float(q75 - q25)

        mad = float(
            np.median(np.abs(y - np.median(y)))
        )

    else:
        iqr = np.nan
        mad = np.nan

    # 2. Median Statistics (Gott et al. 2001 & Ramakrishnan & Desai 2023)

    med_info = gott_binomial_median_ci(y)

    # 3. Inverse-Variance Weighted Mean (sigma_sym > 0)

    w_df = df_sub[df_sub["sigma_sym"] > 0].copy()
    n_w = len(w_df)

    if n_w > 0:

        w = 1.0 / (
            w_df["sigma_sym"].to_numpy(dtype=float) ** 2
        )

        y_w = w_df["y_D"].to_numpy(dtype=float)

        w_sum = float(np.sum(w))

        wm = float(
            np.sum(y_w * w) / w_sum
        )

        sigma_wm = float(
            np.sqrt(1.0 / w_sum)
        )

        chi2 = float(
            np.sum(w * ((y_w - wm) ** 2))
        )

        dof = max(n_w - 1, 1)

        chi2_red = (
            float(chi2 / dof)
            if n_w > 1
            else np.nan
        )

        birge_ratio = (
            float(np.sqrt(chi2_red))
            if n_w > 1
            else np.nan
        )

        w_frac = w / w_sum

        w_df["weight"] = w
        w_df["weight_frac"] = w_frac

        w_df_sorted = w_df.sort_values(
            "weight_frac",
            ascending=False
        )

        top1_share = float(
            w_df_sorted["weight_frac"].iloc[0]
        )

        top3_share = float(
            w_df_sorted["weight_frac"].iloc[:3].sum()
        )

        top5_share = float(
            w_df_sorted["weight_frac"].iloc[:5].sum()
        )

        top10_share = float(
            w_df_sorted["weight_frac"].iloc[:10].sum()
        )

        n_eff_weights = float(
            1.0 / np.sum(w_frac**2)
        )

        def wm_without_top_k(k: int) -> tuple[float, float]:

            if n_w <= k:
                return np.nan, np.nan

            rem = w_df_sorted.iloc[k:]

            w_r = rem["weight"].to_numpy(dtype=float)
            y_r = rem["y_D"].to_numpy(dtype=float)

            wm_r = float(
                np.sum(y_r * w_r) / np.sum(w_r)
            )

            sig_r = float(
                np.sqrt(1.0 / np.sum(w_r))
            )

            return wm_r, sig_r

        wm_no_top1, sig_no_top1 = wm_without_top_k(1)

        wm_no_top5, sig_no_top5 = wm_without_top_k(5)

        abs_col = w_df[
            "absorber_system_canonical"
        ].fillna("UNSPECIFIED")

        abs_weights = (
            w_df.assign(abs_grp=abs_col)
            .groupby("abs_grp")["weight_frac"]
            .agg(
                count="count",
                total_weight_frac="sum"
            )
            .sort_values(
                "total_weight_frac",
                ascending=False
            )
            .reset_index()
        )

        top_absorbers = abs_weights.head(5).to_dict(
            orient="records"
        )

        top5_records = w_df_sorted[
            [
                "bibcode",
                "year",
                "category",
                "y_D",
                "sigma_sym",
                "absorber_system_canonical",
                "weight_frac",
            ]
        ].head(5)

        top5_records_list = top5_records.to_dict(
            orient="records"
        )

    else:

        wm = sigma_wm = chi2 = chi2_red = birge_ratio = np.nan

        top1_share = top3_share = top5_share = np.nan

        top10_share = n_eff_weights = np.nan

        wm_no_top1 = sig_no_top1 = np.nan

        wm_no_top5 = sig_no_top5 = np.nan

        top_absorbers = []

        top5_records_list = []

    return {
        "subset": label,
        "N": int(n),
        "N_weighted": int(n_w),
        "mean": am,
        "sigma_mean": sigma_am,
        "weighted_mean": wm,
        "sigma_weighted": sigma_wm,
        "median": med_info["median"],
        "sigma_minus": med_info["sigma_minus"],
        "sigma_plus": med_info["sigma_plus"],
        "gott_lower_bound": med_info["lower_bound"],
        "gott_upper_bound": med_info["upper_bound"],
        "gott_actual_coverage": med_info["actual_coverage"],
        "sigma_med_RD": med_info["sigma_med_RD"],
        "std": std,
        "variance": var,
        "iqr": iqr,
        "mad": mad,
        "min": float(np.min(y)) if n > 0 else np.nan,
        "max": float(np.max(y)) if n > 0 else np.nan,
        "chi2": chi2,
        "chi2_reduced": chi2_red,
        "birge_ratio": birge_ratio,
        "weight_top1_share": top1_share,
        "weight_top3_share": top3_share,
        "weight_top5_share": top5_share,
        "weight_top10_share": top10_share,
        "n_eff_weights": n_eff_weights,
        "wm_excl_top1": wm_no_top1,
        "sigma_wm_excl_top1": sig_no_top1,
        "wm_excl_top5": wm_no_top5,
        "sigma_wm_excl_top5": sig_no_top5,
        "top5_weighted_records": top5_records_list,
        "top5_absorber_weights": top_absorbers,
    }


def main() -> None:

    print("=" * 78)
    print("02_basic_statistics.py : Central Estimators & Weight Concentration")
    print("=" * 78)

    df_weighted = pd.read_csv(
        os.path.join(
            PROCESSED_DIR,
            "deuterium_cleaned_weighted.csv"
        )
    )

    df_unweighted = pd.read_csv(
        os.path.join(
            PROCESSED_DIR,
            "deuterium_cleaned_unweighted.csv"
        )
    )

    subsets = {

        "OBS_INDIV_NEW": df_weighted[
            df_weighted["category"] == "OBS_INDIV_NEW"
        ].copy(),

        "OBS_COMP_NEW": df_weighted[
            df_weighted["category"] == "OBS_COMP_NEW"
        ].copy(),

        "BBN_PRED_NEW": df_weighted[
            df_weighted["category"] == "BBN_PRED_NEW"
        ].copy(),

        "OBS_INDIV_ALL": df_weighted[
            df_weighted["category"].isin(
                ["OBS_INDIV_NEW", "OBS_INDIV_REV"]
            )
        ].copy(),

        "OBS_ALL_CLEAN": df_weighted[
            df_weighted["category"].str.startswith(
                "OBS_", na=False
            )
        ].copy(),

        "ALL_CLEAN_WEIGHTED": df_weighted.copy(),
    }

    unweighted_checks = {}

    for cat in [
        "OBS_INDIV_NEW",
        "OBS_COMP_NEW",
        "BBN_PRED_NEW"
    ]:

        sub_u = df_unweighted[
            df_unweighted["category"] == cat
        ]

        y_u = sub_u["y_D"].to_numpy(dtype=float)

        med_u = gott_binomial_median_ci(y_u)

        am_u = (
            float(np.mean(y_u))
            if len(y_u) > 0
            else np.nan
        )

        sig_am_u = (
            float(
                np.sqrt(
                    np.sum((y_u - am_u) ** 2)
                    / (len(y_u) ** 2)
                )
            )
            if len(y_u) > 0
            else np.nan
        )

        unweighted_checks[cat] = {
            "N_unweighted": int(len(y_u)),
            "AM_unweighted": am_u,
            "sigma_AM_unweighted": sig_am_u,
            "Median_unweighted": med_u["median"],
            "sigma_minus_unweighted": med_u["sigma_minus"],
            "sigma_plus_unweighted": med_u["sigma_plus"],
        }

    all_results = {}
    summary_rows = []
    concentration_rows = []

    for name, sub_df in subsets.items():

        res = compute_central_estimators(
            sub_df,
            name
        )

        all_results[name] = res

        summary_rows.append(
            {
                "Subset": name,
                "N": res["N"],
                "AM": res["mean"],
                "AM_Err": res["sigma_mean"],
                "WM": res["weighted_mean"],
                "WM_Err": res["sigma_weighted"],
                "Median": res["median"],
                "Med_Gott_Lower": res["sigma_minus"],
                "Med_Gott_Upper": res["sigma_plus"],
                "Gott_Coverage_Pct": (
                    res["gott_actual_coverage"] * 100.0
                ),
                "Med_RD_Err": res["sigma_med_RD"],
                "Std_Dev": res["std"],
                "IQR": res["iqr"],
                "MAD": res["mad"],
                "Chi2_Reduced": res["chi2_reduced"],
            }
        )

        concentration_rows.append(
            {
                "Subset": name,
                "N": res["N"],
                "N_eff_Weights": res["n_eff_weights"],
                "Top1_Weight_Pct": (
                    res["weight_top1_share"] * 100.0
                ),
                "Top3_Weight_Pct": (
                    res["weight_top3_share"] * 100.0
                ),
                "Top5_Weight_Pct": (
                    res["weight_top5_share"] * 100.0
                ),
                "Top10_Weight_Pct": (
                    res["weight_top10_share"] * 100.0
                ),
                "WM_Full": res["weighted_mean"],
                "WM_Excl_Top1": res["wm_excl_top1"],
                "WM_Excl_Top5": res["wm_excl_top5"],
            }
        )

    df_summary = pd.DataFrame(summary_rows)

    df_conc = pd.DataFrame(concentration_rows)

    df_unw = pd.DataFrame.from_dict(
        unweighted_checks,
        orient="index"
    ).reset_index(
        names="Subset"
    )

    df_summary.to_csv(
        os.path.join(
            TABLES_DIR,
            "02_central_estimators_summary.csv"
        ),
        index=False,
    )

    df_conc.to_csv(
        os.path.join(
            TABLES_DIR,
            "02_weight_concentration_summary.csv"
        ),
        index=False,
    )

    df_unw.to_csv(
        os.path.join(
            TABLES_DIR,
            "02_unweighted_inclusion_sensitivity.csv"
        ),
        index=False,
    )

    output_json = {
        "subsets": all_results,
        "unweighted_inclusion_sensitivity": unweighted_checks,
    }

    with open(
        os.path.join(
            RESULTS_DIR,
            "central_estimates.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output_json,
            f,
            indent=4
        )

    print("\n--- CENTRAL ESTIMATORS (10^5 D/H) ---")

    cols_show = [
        "Subset",
        "N",
        "AM",
        "AM_Err",
        "WM",
        "WM_Err",
        "Median",
        "Med_Gott_Lower",
        "Med_Gott_Upper",
        "Chi2_Reduced",
    ]

    print(
        df_summary[cols_show].to_string(index=False)
    )

    print("\n--- INVERSE-VARIANCE WEIGHT CONCENTRATION ---")

    print(
        df_conc.to_string(index=False)
    )

    print(
        "\n--- UNWEIGHTED INCLUSION SENSITIVITY "
        "(including sigma=0 non-limits) ---"
    )

    print(
        df_unw.to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("02_basic_statistics.py Completed Successfully")
    print("=" * 78)


if __name__ == "__main__":
    main()