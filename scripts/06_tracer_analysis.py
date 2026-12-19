"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/06_tracer_analysis.py
Purpose : Perform D/H subgroup meta-analysis (adapted from Helium's tracer
          analysis) across three natural structures:

          (a) Provenance categories (OBS_INDIV_NEW, OBS_COMP_NEW,
              BBN_PRED_NEW, OBS_INDIV_REV, OBS_COMP_REV, BBN_PRED_REV)

          (b) Dominant individual quasar absorption systems (N > 10)
              within OBS_INDIV_NEW and pooled OBS_INDIV_ALL

          (c) Historical epochs (Pre-2014 vs. 2014-2026 convergence)

          Computes subgroup central estimators, subgroup normalized
          residuals, exploratory KS tests for subgroups with N > 10,
          pairwise Z_ij discrepancies (cf. Table 6 of JAA Helium paper),
          and descriptive between-group dispersion metrics.
================================================================================
"""

import json
import os
import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.special import comb
from scipy.stats import cauchy, kstest, laplace, norm, t as student_t

# ------------------------------------------------------------------------------
# Configuration & Directory Setup
# ------------------------------------------------------------------------------

PROCESSED_DIR = os.path.join("data", "processed")
SUBSAMPLES_DIR = os.path.join("results", "subsamples")
TABLES_DIR = "tables"

for d in [SUBSAMPLES_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

NU_MIN, NU_MAX = 2, 50
S_MIN, S_MAX = 0.05, 5.0


def gott_binomial_median(
    data: np.ndarray,
    target_cl: float = 0.6827
) -> tuple[float, float, float]:
    """
    Calculate sample median and exact Gott et al. (2001)
    68.27% binomial CIs.
    """

    sorted_d = np.sort(np.asarray(data, dtype=float))

    n = len(sorted_d)

    if n == 0:
        return np.nan, np.nan, np.nan

    med = float(np.median(sorted_d))

    if n == 1:
        return med, 0.0, 0.0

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

        i_idx = np.arange(n + 1)

        p_binom = norm.pdf(
            i_idx,
            loc=0.5 * n,
            scale=0.5 * np.sqrt(n)
        )

        p_binom = p_binom / p_binom.sum()

    cumsum = np.cumsum(p_binom)

    left_idx = max(
        0,
        min(
            int(np.argmin(np.abs(cumsum - alpha / 2.0))),
            n - 1
        )
    )

    right_idx = max(
        0,
        min(
            int(
                np.argmin(
                    np.abs(cumsum - (1.0 - alpha / 2.0))
                )
            ),
            n - 1
        )
    )

    return (
        med,
        float(med - sorted_d[left_idx]),
        float(sorted_d[right_idx] - med)
    )


def compute_subgroup_stats(
    df_sub: pd.DataFrame,
    group_type: str,
    group_name: str
) -> dict:
    """
    Compute AM, WM, Median (Gott + RD), and reduced chi-square
    for a subgroup.
    """

    y = df_sub["y_D"].dropna().to_numpy(dtype=float)

    n = len(y)

    am = float(np.mean(y))

    sig_am = (
        float(
            np.sqrt(
                np.sum((y - am) ** 2) / (n**2)
            )
        )
        if n > 1
        else 0.0
    )

    std = (
        float(np.std(y, ddof=1))
        if n > 1
        else 0.0
    )

    sig_med_rd = (
        float(std * np.sqrt(np.pi / (2.0 * n)))
        if n > 0
        else np.nan
    )

    med, sig_minus, sig_plus = gott_binomial_median(y)

    w_sub = df_sub[df_sub["sigma_sym"] > 0]

    if len(w_sub) > 0:

        w = 1.0 / (
            w_sub["sigma_sym"].to_numpy(dtype=float) ** 2
        )

        y_w = w_sub["y_D"].to_numpy(dtype=float)

        wm = float(
            np.sum(y_w * w) / np.sum(w)
        )

        sig_wm = float(
            np.sqrt(1.0 / np.sum(w))
        )

        chi2_red = (
            float(
                np.sum(w * ((y_w - wm) ** 2))
                / (len(w_sub) - 1)
            )
            if len(w_sub) > 1
            else np.nan
        )

    else:

        wm, sig_wm, chi2_red = np.nan, np.nan, np.nan

    return {
        "Group_Type": group_type,
        "Subgroup": group_name,
        "N": int(n),
        "AM": am,
        "AM_Err": sig_am,
        "WM": wm,
        "WM_Err": sig_wm,
        "Median": med,
        "Med_Gott_Lower": sig_minus,
        "Med_Gott_Upper": sig_plus,
        "Med_Gott_Sym": 0.5 * (sig_minus + sig_plus),
        "Med_RD_Err": sig_med_rd,
        "Chi2_Reduced": chi2_red,
    }


def compute_subgroup_residuals(
    df_sub: pd.DataFrame,
    est: dict
) -> dict[str, np.ndarray]:
    """
    Compute subgroup-wise normalized residuals and return
    symmetrized arrays.
    """

    y = df_sub["y_D"].to_numpy(dtype=float)

    sig = df_sub["sigma_sym"].to_numpy(dtype=float)

    r_am = (
        (y - est["AM"])
        / np.sqrt(sig**2 + est["AM_Err"] ** 2)
    )

    r_wm_plus = (
        (y - est["WM"])
        / np.sqrt(sig**2 + est["WM_Err"] ** 2)
    )

    var_diff = sig**2 - est["WM_Err"] ** 2

    r_wm_minus = np.full(
        len(df_sub),
        np.nan,
        dtype=float
    )

    mask = var_diff > 0

    r_wm_minus[mask] = (
        (y[mask] - est["WM"])
        / np.sqrt(var_diff[mask])
    )

    sig_med_dir = np.where(
        y >= est["Median"],
        est["Med_Gott_Upper"],
        est["Med_Gott_Lower"]
    )

    r_med = (
        (y - est["Median"])
        / np.sqrt(sig**2 + sig_med_dir**2)
    )

    def sym(arr: np.ndarray) -> np.ndarray:

        clean = arr[np.isfinite(arr)]

        return np.concatenate([-clean, clean])

    return {
        "am": sym(r_am),
        "wm_plus": sym(r_wm_plus),
        "wm_minus": sym(r_wm_minus),
        "median": sym(r_med),
    }


def ks_test_dist(
    r: np.ndarray,
    dist_name: str,
    scale: float,
    df_t: int | None = None
):
    """
    Unbinned one-sample KS test at scale factor S.
    """

    scaled_r = r / scale

    if dist_name == "Gaussian":
        return kstest(scaled_r, norm.cdf)

    if dist_name == "Laplace":
        return kstest(scaled_r, laplace.cdf)

    if dist_name == "Cauchy":
        return kstest(scaled_r, cauchy.cdf)

    if dist_name == "Student-t":
        return kstest(
            scaled_r,
            lambda x: student_t.cdf(x, df=df_t)
        )

    raise ValueError(f"Unknown distribution: {dist_name}")


def optimize_scale(
    r: np.ndarray,
    dist_name: str,
    df_t: int | None = None
) -> tuple[float, float, float]:
    """
    Optimize scale factor S* in [0.05, 5.0]
    to maximize KS p-value.
    """

    res = minimize_scalar(
        lambda s: -ks_test_dist(
            r,
            dist_name,
            s,
            df_t
        ).pvalue,
        bounds=(S_MIN, S_MAX),
        method="bounded",
    )

    s_opt = float(res.x)

    ks_res = ks_test_dist(
        r,
        dist_name,
        s_opt,
        df_t
    )

    return (
        s_opt,
        float(ks_res.statistic),
        float(ks_res.pvalue)
    )


def run_ks_suite(r_sym: np.ndarray) -> dict:
    """
    Run exploratory KS suite (S=1.0 and optimized S*)
    for a symmetrized residual array.
    """

    out = {}

    for dist in [
        "Gaussian",
        "Laplace",
        "Cauchy"
    ]:

        res_s1 = ks_test_dist(
            r_sym,
            dist,
            1.0
        )

        s_opt, d_opt, p_opt = optimize_scale(
            r_sym,
            dist
        )

        out[dist] = {
            "S1_D": float(res_s1.statistic),
            "S1_p_exploratory": float(res_s1.pvalue),
            "S_opt": float(s_opt),
            "D_opt": float(d_opt),
            "p_opt_exploratory": float(p_opt),
            "df_nu": np.nan,
        }

    best_t = None

    for nu in range(NU_MIN, NU_MAX + 1):

        s_opt, d_opt, p_opt = optimize_scale(
            r_sym,
            "Student-t",
            df_t=nu
        )

        if best_t is None or p_opt > best_t["p"]:

            best_t = {
                "S": s_opt,
                "D": d_opt,
                "p": p_opt,
                "nu": nu
            }

    res_s1_t = ks_test_dist(
        r_sym,
        "Student-t",
        1.0,
        df_t=best_t["nu"]
    )

    out["Student-t"] = {
        "S1_D": float(res_s1_t.statistic),
        "S1_p_exploratory": float(res_s1_t.pvalue),
        "S_opt": float(best_t["S"]),
        "D_opt": float(best_t["D"]),
        "p_opt_exploratory": float(best_t["p"]),
        "df_nu": int(best_t["nu"]),
    }

    return out


def compute_pairwise_z(
    stats_list: list[dict],
    comparison_set: str
) -> list[dict]:
    """
    Compute pairwise

        Z_ij = |Est_i - Est_j| / sqrt(sigma_i^2 + sigma_j^2)

    for both Weighted Mean and Median (using symmetrized Gott error),
    following Table 6 of the JAA Helium paper.
    """

    rows = []

    m = len(stats_list)

    for i in range(m):

        for j in range(i + 1, m):

            a, b = stats_list[i], stats_list[j]

            z_wm = (
                abs(a["WM"] - b["WM"])
                / np.sqrt(
                    a["WM_Err"] ** 2
                    + b["WM_Err"] ** 2
                )
            )

            z_med = (
                abs(a["Median"] - b["Median"])
                / np.sqrt(
                    a["Med_Gott_Sym"] ** 2
                    + b["Med_Gott_Sym"] ** 2
                )
            )

            rows.append(
                {
                    "Comparison_Set": comparison_set,
                    "Group_A": a["Subgroup"],
                    "Group_B": b["Subgroup"],
                    "N_A": a["N"],
                    "N_B": b["N"],
                    "Delta_WM": a["WM"] - b["WM"],
                    "Z_WM": float(z_wm),
                    "Delta_Median": a["Median"] - b["Median"],
                    "Z_Median": float(z_med),
                }
            )

    return rows


def main() -> None:

    print("=" * 78)

    print(
        "06_tracer_analysis.py : "
        "Provenance, Absorber & Epoch Subgroup Analysis"
    )

    print("=" * 78)

    df = pd.read_csv(
        os.path.join(
            PROCESSED_DIR,
            "deuterium_cleaned_weighted.csv"
        )
    )

    df["epoch"] = np.where(
        df["year"] < 2014,
        "Pre-2014 (<2014)",
        "Post-2014 (>=2014)"
    )

    subgroup_frames = []

    # --------------------------------------------------------------------------
    # (a) Provenance Categories
    # --------------------------------------------------------------------------

    for cat in [
        "OBS_INDIV_NEW",
        "OBS_COMP_NEW",
        "BBN_PRED_NEW",
        "OBS_INDIV_REV",
        "OBS_COMP_REV",
        "BBN_PRED_REV",
    ]:

        sub = df[df["category"] == cat]

        if len(sub) > 0:

            subgroup_frames.append(
                ("Provenance", cat, sub)
            )

    # --------------------------------------------------------------------------
    # (b) Dominant Individual Quasar Absorbers (N > 10)
    # --------------------------------------------------------------------------

    df_indiv_new = df[
        df["category"] == "OBS_INDIV_NEW"
    ]

    abs_counts_new = df_indiv_new[
        "absorber_system_canonical"
    ].value_counts()

    for abs_name, cnt in abs_counts_new.items():

        if cnt > 10:

            subgroup_frames.append(
                (
                    "Absorber_OBS_INDIV_NEW",
                    abs_name,
                    df_indiv_new[
                        df_indiv_new["absorber_system_canonical"]
                        == abs_name
                    ]
                )
            )

    other_new = df_indiv_new[
        ~df_indiv_new["absorber_system_canonical"].isin(
            abs_counts_new[
                abs_counts_new > 10
            ].index
        )
    ]

    if len(other_new) > 0:

        subgroup_frames.append(
            (
                "Absorber_OBS_INDIV_NEW",
                "Other_Systems_NEW",
                other_new
            )
        )

    df_indiv_all = df[
        df["category"].isin(
            ["OBS_INDIV_NEW", "OBS_INDIV_REV"]
        )
    ]

    abs_counts_all = df_indiv_all[
        "absorber_system_canonical"
    ].value_counts()

    for abs_name, cnt in abs_counts_all.items():

        if cnt > 10:

            subgroup_frames.append(
                (
                    "Absorber_OBS_INDIV_ALL",
                    abs_name,
                    df_indiv_all[
                        df_indiv_all["absorber_system_canonical"]
                        == abs_name
                    ]
                )
            )

    # --------------------------------------------------------------------------
    # (c) Historical Epochs (Pre-2014 vs. 2014-2026)
    # --------------------------------------------------------------------------

    for base_name, mask in [

        (
            "OBS_INDIV_NEW",
            df["category"] == "OBS_INDIV_NEW"
        ),

        (
            "OBS_COMP_NEW",
            df["category"] == "OBS_COMP_NEW"
        ),

        (
            "BBN_PRED_NEW",
            df["category"] == "BBN_PRED_NEW"
        ),

        (
            "OBS_INDIV_ALL",
            df["category"].isin(
                ["OBS_INDIV_NEW", "OBS_INDIV_REV"]
            )
        ),

    ]:

        for ep in [
            "Pre-2014 (<2014)",
            "Post-2014 (>=2014)"
        ]:

            sub = df[
                mask & (df["epoch"] == ep)
            ]

            if len(sub) > 0:

                subgroup_frames.append(
                    (
                        f"Epoch_{base_name}",
                        ep,
                        sub
                    )
                )

    # --------------------------------------------------------------------------
    # Compute Central Estimators & Exploratory KS Tests (for N > 10)
    # --------------------------------------------------------------------------

    est_rows = []
    ks_rows = []
    ks_json = {}

    for g_type, g_name, sub_df in subgroup_frames:

        est = compute_subgroup_stats(
            sub_df,
            g_type,
            g_name
        )

        est_rows.append(est)

        if est["N"] > 10:

            sym_dict = compute_subgroup_residuals(
                sub_df,
                est
            )

            ks_key = f"{g_type}::{g_name}"

            ks_json[ks_key] = {}

            for res_name, r_sym in sym_dict.items():

                if len(r_sym) >= 6:

                    ks_res = run_ks_suite(r_sym)

                    ks_json[ks_key][res_name] = ks_res

                    for dist_name, v in ks_res.items():

                        ks_rows.append(
                            {
                                "Group_Type": g_type,
                                "Subgroup": g_name,
                                "N": est["N"],
                                "Estimator": res_name,
                                "Distribution": dist_name,
                                "S1_D": v["S1_D"],
                                "S1_p_exploratory": v[
                                    "S1_p_exploratory"
                                ],
                                "S_opt": v["S_opt"],
                                "D_opt": v["D_opt"],
                                "p_opt_exploratory": v[
                                    "p_opt_exploratory"
                                ],
                                "df_nu": v["df_nu"],
                            }
                        )

    df_est = pd.DataFrame(est_rows)

    df_ks = pd.DataFrame(ks_rows)

    # --------------------------------------------------------------------------
    # Pairwise Z_ij Comparisons
    # --------------------------------------------------------------------------

    pairwise_rows = []

    prov_primary = [
        r for r in est_rows
        if r["Group_Type"] == "Provenance"
        and r["Subgroup"] in [
            "OBS_INDIV_NEW",
            "OBS_COMP_NEW",
            "BBN_PRED_NEW",
            "OBS_INDIV_REV"
        ]
    ]

    pairwise_rows.extend(
        compute_pairwise_z(
            prov_primary,
            "Provenance_Primary"
        )
    )

    for ep_type in [
        "Epoch_OBS_INDIV_NEW",
        "Epoch_OBS_COMP_NEW",
        "Epoch_BBN_PRED_NEW",
        "Epoch_OBS_INDIV_ALL"
    ]:

        ep_list = [
            r for r in est_rows
            if r["Group_Type"] == ep_type
        ]

        pairwise_rows.extend(
            compute_pairwise_z(
                ep_list,
                ep_type
            )
        )

    abs_new_list = [
        r for r in est_rows
        if r["Group_Type"] == "Absorber_OBS_INDIV_NEW"
    ]

    pairwise_rows.extend(
        compute_pairwise_z(
            abs_new_list,
            "Absorber_OBS_INDIV_NEW"
        )
    )

    df_pairwise = pd.DataFrame(pairwise_rows)

    # --------------------------------------------------------------------------
    # Descriptive between-group spread
    # (analogous to Helium's u_tr check, framed descriptively)
    # --------------------------------------------------------------------------

    abs_all_meds = np.array(
        [
            r["Median"]
            for r in est_rows
            if r["Group_Type"] == "Absorber_OBS_INDIV_ALL"
        ]
    )

    prov_new_meds = np.array(
        [
            r["Median"]
            for r in est_rows
            if r["Group_Type"] == "Provenance"
            and r["Subgroup"].endswith("_NEW")
        ]
    )

    spread_summary = {

        "absorber_Ngt10_median_std_OBS_INDIV_ALL": (
            float(np.std(abs_all_meds, ddof=1))
            if len(abs_all_meds) > 1
            else np.nan
        ),

        "absorber_Ngt10_median_iqr_OBS_INDIV_ALL": (
            float(
                np.percentile(abs_all_meds, 75)
                - np.percentile(abs_all_meds, 25)
            )
            if len(abs_all_meds) > 1
            else np.nan
        ),

        "provenance_NEW_median_std": (
            float(np.std(prov_new_meds, ddof=1))
            if len(prov_new_meds) > 1
            else np.nan
        ),

        "methodological_note": (
            "Descriptive between-group spread only; unlike Helium's "
            "independent observational tracers, D/H provenance categories "
            "and pooled absorbers share underlying observations and are "
            "not statistically independent."
        ),
    }

    # --------------------------------------------------------------------------
    # Export tables & JSON
    # --------------------------------------------------------------------------

    df_est.to_csv(
        os.path.join(
            TABLES_DIR,
            "06_subgroup_central_estimates.csv"
        ),
        index=False
    )

    df_ks.to_csv(
        os.path.join(
            TABLES_DIR,
            "06_subgroup_ks_summary.csv"
        ),
        index=False
    )

    df_pairwise.to_csv(
        os.path.join(
            TABLES_DIR,
            "06_pairwise_Z_comparisons.csv"
        ),
        index=False
    )

    with open(
        os.path.join(
            SUBSAMPLES_DIR,
            "subgroup_ks_results.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            ks_json,
            f,
            indent=4,
            default=lambda x: None if pd.isna(x) else x
        )

    with open(
        os.path.join(
            SUBSAMPLES_DIR,
            "between_group_spread.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            spread_summary,
            f,
            indent=4
        )

    # --------------------------------------------------------------------------
    # Console Summaries
    # --------------------------------------------------------------------------

    print(
        "\n--- SUBGROUP CENTRAL ESTIMATORS (10^5 D/H) ---"
    )

    cols_show = [
        "Group_Type",
        "Subgroup",
        "N",
        "AM",
        "WM",
        "WM_Err",
        "Median",
        "Med_Gott_Lower",
        "Med_Gott_Upper",
        "Chi2_Reduced"
    ]

    print(
        df_est[cols_show].to_string(index=False)
    )

    print(
        "\n--- PAIRWISE Z_ij COMPARISONS (Provenance & Epochs) ---"
    )

    pw_show = df_pairwise[
        df_pairwise["Comparison_Set"].isin(
            [
                "Provenance_Primary",
                "Epoch_OBS_INDIV_NEW",
                "Epoch_OBS_COMP_NEW",
                "Absorber_OBS_INDIV_NEW"
            ]
        )
    ]

    print(
        pw_show[
            [
                "Comparison_Set",
                "Group_A",
                "Group_B",
                "Delta_WM",
                "Z_WM",
                "Delta_Median",
                "Z_Median"
            ]
        ].to_string(index=False)
    )

    print(
        "\n--- EXPLORATORY SUBGROUP KS BEST FITS "
        "(median residual, N > 10) ---"
    )

    ks_med = df_ks[
        df_ks["Estimator"] == "median"
    ]

    if len(ks_med) > 0:

        best_ks_idx = ks_med.groupby(
            ["Group_Type", "Subgroup"]
        )["D_opt"].idxmin()

        print(
            ks_med.loc[
                best_ks_idx,
                [
                    "Group_Type",
                    "Subgroup",
                    "N",
                    "Distribution",
                    "S_opt",
                    "D_opt",
                    "p_opt_exploratory",
                    "df_nu"
                ],
            ].to_string(index=False)
        )

    print("\n" + "=" * 78)

    print(
        "06_tracer_analysis.py Completed Successfully"
    )

    print("=" * 78)


if __name__ == "__main__":
    main()