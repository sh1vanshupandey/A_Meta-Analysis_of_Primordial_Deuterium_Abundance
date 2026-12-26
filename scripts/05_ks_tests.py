"""
05_ks_tests.py
"""

import json
import os
import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar
from scipy.stats import cauchy, kstest, laplace, norm, t as student_t

# ------------------------------------------------------------------------------
# Configuration & Directory Setup
# ------------------------------------------------------------------------------

RESIDUALS_DIR = os.path.join("results", "residuals")
KS_DIR = os.path.join("results", "ks_tests")
TABLES_DIR = "tables"

for d in [KS_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

SUBSETS = [
    "OBS_INDIV_NEW",
    "OBS_COMP_NEW",
    "BBN_PRED_NEW",
    "OBS_INDIV_ALL"
]

RESIDUAL_COLUMNS = {
    "am": "Sym_r_am",
    "wm_plus": "Sym_r_wm_plus",
    "wm_minus": "Sym_r_wm_minus",
    "median": "Sym_r_med",
}

NU_MIN, NU_MAX = 2, 50
S_MIN, S_MAX = 0.05, 5.0


def ks_test_distribution(
    r: np.ndarray,
    dist_name: str,
    scale: float,
    df_t: int | None = None
):
    """
    Run one-sample KS test on r / scale against standard
    zero-centered CDF.
    """
    scaled_r = r / scale

    if dist_name == "Gaussian":
        return kstest(scaled_r, norm.cdf)

    if dist_name == "Laplace":
        return kstest(scaled_r, laplace.cdf)

    if dist_name == "Cauchy":
        return kstest(scaled_r, cauchy.cdf)

    if dist_name == "Student-t":
        if df_t is None:
            raise ValueError("Degrees of freedom (nu) required for Student-t.")

        return kstest(scaled_r, lambda x: student_t.cdf(x, df=df_t))

    raise ValueError(f"Unknown distribution: {dist_name}")


def optimize_scale(
    r: np.ndarray,
    dist_name: str,
    df_t: int | None = None
) -> tuple[float, float, float]:
    """
    Optimize scale S in [S_MIN, S_MAX] to maximize KS p-value.
    """
    res = minimize_scalar(
        lambda s: -ks_test_distribution(r, dist_name, s, df_t).pvalue,
        bounds=(S_MIN, S_MAX),
        method="bounded",
    )

    s_opt = float(res.x)
    ks_res = ks_test_distribution(r, dist_name, s_opt, df_t)

    return s_opt, float(ks_res.statistic), float(ks_res.pvalue)


def optimize_student_t(r: np.ndarray) -> dict:
    """
    Grid search integer nu in {2, ..., 50} and optimize scale S*.
    """
    best = None

    for nu in range(NU_MIN, NU_MAX + 1):
        s_opt, d_opt, p_opt = optimize_scale(r, "Student-t", df_t=nu)

        if best is None or p_opt > best["p"]:
            best = {
                "S": s_opt,
                "D": d_opt,
                "p": p_opt,
                "df": nu
            }

    return best


def analyze_residuals(r_sym: np.ndarray) -> dict:
    """
    Run S=1.0 and optimized S* KS tests for all four distributions.
    """
    out = {}

    for dist in ["Gaussian", "Laplace", "Cauchy"]:
        res_s1 = ks_test_distribution(r_sym, dist, 1.0)
        s_opt, d_opt, p_opt = optimize_scale(r_sym, dist)

        out[dist] = {
            "S1_D": float(res_s1.statistic),
            "S1_pvalue_exploratory": float(res_s1.pvalue),
            "S_opt": float(s_opt),
            "D_opt": float(d_opt),
            "p_opt_exploratory": float(p_opt),
            "df": None,
        }

    st = optimize_student_t(r_sym)

    res_s1_t = ks_test_distribution(
        r_sym, "Student-t", 1.0, df_t=st["df"]
    )

    out["Student-t"] = {
        "S1_D": float(res_s1_t.statistic),
        "S1_pvalue_exploratory": float(res_s1_t.pvalue),
        "S_opt": float(st["S"]),
        "D_opt": float(st["D"]),
        "p_opt_exploratory": float(st["p"]),
        "df": int(st["df"]),
    }

    return out


def main() -> None:
    print("=" * 78)
    print("05_ks_tests.py : Exploratory KS Goodness-of-Fit")
    print("=" * 78)

    print(
        "Note: Symmetrized reflected pairs (2N) violate the standard one-sample\n"
        "KS independence assumption. Same-sample optimization of S* and nu*\n"
        "also affects p-value calibration; nominal p-values are exploratory\n"
        "diagnostics."
    )

    all_results = {}
    summary_rows = []

    for subset in SUBSETS:
        sym_path = os.path.join(
            RESIDUALS_DIR, f"symmetrized_residuals_{subset}.csv"
        )

        if not os.path.exists(sym_path):
            print(f"Warning: {sym_path} not found. Skipping {subset}.")
            continue

        df_sym = pd.read_csv(sym_path)
        all_results[subset] = {}
        subset_rows = []

        for est_name, col_name in RESIDUAL_COLUMNS.items():
            if col_name not in df_sym.columns:
                continue

            r_sym = df_sym[col_name].dropna().to_numpy(dtype=float)

            if len(r_sym) < 4:
                continue

            res_dict = analyze_residuals(r_sym)
            all_results[subset][est_name] = res_dict

            for dist_name, v in res_dict.items():
                row = {
                    "Subset": subset,
                    "Estimator": est_name,
                    "Sym_2N": int(len(r_sym)),
                    "Distribution": dist_name,
                    "S1_D": v["S1_D"],
                    "S1_p_exploratory": v["S1_pvalue_exploratory"],
                    "S_opt": v["S_opt"],
                    "D_opt": v["D_opt"],
                    "p_opt_exploratory": v["p_opt_exploratory"],
                    "df_nu": v["df"] if v["df"] is not None else np.nan,
                }

                subset_rows.append(row)
                summary_rows.append(row)

        pd.DataFrame(subset_rows).to_csv(
            os.path.join(KS_DIR, f"ks_results_{subset}.csv"),
            index=False
        )

    df_summary = pd.DataFrame(summary_rows)

    df_summary.to_csv(
        os.path.join(TABLES_DIR, "05_ks_tests_summary.csv"),
        index=False
    )

    with open(
        os.path.join(KS_DIR, "ks_results.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(all_results, f, indent=4)

    print(
        "\n--- KS GOODNESS-OF-FIT DIAGNOSTICS: "
        "OBS_INDIV_NEW (2N = 150) ---"
    )

    sub_show = df_summary[df_summary["Subset"] == "OBS_INDIV_NEW"][
        [
            "Estimator",
            "Distribution",
            "S1_D",
            "S1_p_exploratory",
            "S_opt",
            "D_opt",
            "p_opt_exploratory",
            "df_nu",
        ]
    ]

    print(sub_show.to_string(index=False))

    print("\n--- BEST KS FIT (LOWEST D_opt) PER SUBSET & ESTIMATOR ---")

    best_idx = df_summary.groupby(
        ["Subset", "Estimator"]
    )["D_opt"].idxmin()

    best_show = df_summary.loc[
        best_idx,
        [
            "Subset",
            "Estimator",
            "Distribution",
            "S_opt",
            "D_opt",
            "p_opt_exploratory",
            "df_nu",
        ],
    ]

    print(best_show.to_string(index=False))

    print("\n" + "=" * 78)
    print("05_ks_tests.py Completed Successfully")
    print("=" * 78)


if __name__ == "__main__":
    main()