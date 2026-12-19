"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/03_residual_analysis.py
Purpose : Compute all four normalized residual definitions (r_am, r_wm+,
          r_wm-, r_med with asymmetric Gott errors) and zero-reflection
          symmetrized residuals ({-r_i, +r_i}, 2N values) for each
          provenance-separated subset. Masks non-positive denominators
          in r_wm- as NaN (no clipping), computes 1/2/3-sigma containment
          fractions, and exports diagnostic tables and comparison histograms.
================================================================================
"""

import json
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Configuration & Directory Setup
# ------------------------------------------------------------------------------

PROCESSED_DIR = os.path.join("data", "processed")
STATS_FILE = os.path.join("results", "statistics", "central_estimates.json")
RESIDUALS_DIR = os.path.join("results", "residuals")
TABLES_DIR = "tables"
FIG_PNG_DIR = os.path.join("figures", "png")
FIG_PDF_DIR = os.path.join("figures", "pdf")

for d in [RESIDUALS_DIR, TABLES_DIR, FIG_PNG_DIR, FIG_PDF_DIR]:
    os.makedirs(d, exist_ok=True)


def compute_subset_residuals(
    df_sub: pd.DataFrame,
    est: dict
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    Compute r_am, r_wm+, r_wm-, and r_med for a given subset using its
    own central estimates, plus zero-reflection symmetrized arrays
    ({-r_i, +r_i}).
    """

    df_out = df_sub.copy().reset_index(drop=True)

    y = df_out["y_D"].to_numpy(dtype=float)
    sig = df_out["sigma_sym"].to_numpy(dtype=float)

    mean = est["mean"]
    sig_mean = est["sigma_mean"]

    wm = est["weighted_mean"]
    sig_wm = est["sigma_weighted"]

    med = est["median"]
    sig_plus = est["sigma_plus"]
    sig_minus = est["sigma_minus"]

    # 1. Arithmetic Mean normalized residual (r_am)

    df_out["r_am"] = (
        (y - mean) / np.sqrt(sig**2 + sig_mean**2)
    )

    # 2. Weighted Mean unadjusted (uncorrelated) residual (r_wm+)

    df_out["r_wm_plus"] = (
        (y - wm) / np.sqrt(sig**2 + sig_wm**2)
    )

    # 3. Weighted Mean covariance-adjusted residual (r_wm-)
    # Strictly mask sigma^2 <= sigma_wm^2 as NaN
    # (no artificial clipping)

    var_diff = sig**2 - sig_wm**2

    r_wm_minus = np.full(
        len(df_out),
        np.nan,
        dtype=float
    )

    valid_mask = var_diff > 0

    r_wm_minus[valid_mask] = (
        (y[valid_mask] - wm)
        / np.sqrt(var_diff[valid_mask])
    )

    df_out["r_wm_minus"] = r_wm_minus

    # 4. Median normalized residual (r_med)
    # Using directional Gott binomial errors

    sig_med_dir = np.where(
        y >= med,
        sig_plus,
        sig_minus
    )

    df_out["r_med"] = (
        (y - med) / np.sqrt(sig**2 + sig_med_dir**2)
    )

    # Construct zero-reflection symmetrized arrays:
    # {-r_i, +r_i} (2N values)

    sym_dict = {}
    summary_rows = []

    res_cols = [
        ("r_am", "Sym_r_am"),
        ("r_wm_plus", "Sym_r_wm_plus"),
        ("r_wm_minus", "Sym_r_wm_minus"),
        ("r_med", "Sym_r_med"),
    ]

    for raw_col, sym_col in res_cols:

        valid_raw = (
            df_out[raw_col]
            .dropna()
            .to_numpy(dtype=float)
        )

        sym_arr = np.concatenate(
            [-valid_raw, valid_raw]
        )

        sym_dict[sym_col] = sym_arr

        n_valid = len(valid_raw)

        n_masked = len(df_out) - n_valid

        if n_valid > 0:

            abs_r = np.abs(valid_raw)

            summary_rows.append(
                {
                    "Subset": est["subset"],

                    "Residual": raw_col,

                    "N_total": len(df_out),

                    "N_valid": n_valid,

                    "N_masked_NaN": n_masked,

                    "Sym_2N": len(sym_arr),

                    "Raw_Mean": float(
                        np.mean(valid_raw)
                    ),

                    "Raw_Median": float(
                        np.median(valid_raw)
                    ),

                    "Raw_SD": (
                        float(np.std(valid_raw, ddof=1))
                        if n_valid > 1
                        else 0.0
                    ),

                    "Sym_SD": (
                        float(np.std(sym_arr, ddof=1))
                        if len(sym_arr) > 1
                        else 0.0
                    ),

                    "Frac_1sigma_Pct": float(
                        np.mean(abs_r <= 1.0) * 100.0
                    ),

                    "Frac_2sigma_Pct": float(
                        np.mean(abs_r <= 2.0) * 100.0
                    ),

                    "Frac_3sigma_Pct": float(
                        np.mean(abs_r <= 3.0) * 100.0
                    ),

                    "Min": float(
                        np.min(valid_raw)
                    ),

                    "Max": float(
                        np.max(valid_raw)
                    ),
                }
            )

    # Pad symmetrized arrays to equal length for DataFrame export

    max_len = (
        max(len(v) for v in sym_dict.values())
        if sym_dict
        else 0
    )

    df_sym = pd.DataFrame(
        {
            k: np.pad(
                v,
                (0, max_len - len(v)),
                constant_values=np.nan
            )
            for k, v in sym_dict.items()
        }
    )

    return df_out, df_sym, summary_rows


def plot_residual_comparison(
    df_res: pd.DataFrame,
    df_sym: pd.DataFrame,
    subset_name: str
) -> None:
    """
    Plot r_wm+ vs r_wm- and symmetrized r_med
    for the primary subset.
    """

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    bins = np.linspace(-6, 6, 31)

    r_plus = df_res["r_wm_plus"].dropna()
    r_minus = df_res["r_wm_minus"].dropna()

    ax1.hist(
        r_plus[(r_plus >= -6) & (r_plus <= 6)],
        bins=bins,
        alpha=0.55,
        color="#009e73",
        edgecolor="black",
        label=f"r_wm+ (unadjusted, N={len(r_plus)})",
    )

    ax1.hist(
        r_minus[(r_minus >= -6) & (r_minus <= 6)],
        bins=bins,
        alpha=0.55,
        color="#0072b2",
        edgecolor="black",
        label=f"r_wm- (cov-adjusted, N={len(r_minus)})",
    )

    ax1.axvline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2
    )

    ax1.set_xlabel(
        "Normalized Residual ($N_\\sigma$)"
    )

    ax1.set_ylabel("Count")

    ax1.set_title(
        f"{subset_name}: $r_{{wm+}}$ vs. $r_{{wm-}}$"
    )

    ax1.legend(fontsize=9)

    ax1.grid(
        True,
        linestyle=":",
        alpha=0.5
    )

    sym_med = df_sym["Sym_r_med"].dropna()

    ax2.hist(
        sym_med[(sym_med >= -6) & (sym_med <= 6)],
        bins=bins,
        alpha=0.7,
        color="#d55e00",
        edgecolor="black",
        density=True,
        label=f"Symmetrized $r_{{med}}$ (2N={len(sym_med)})",
    )

    ax2.axvline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2
    )

    ax2.set_xlabel(
        "Symmetrized Residual ($N_\\sigma$)"
    )

    ax2.set_ylabel("Probability Density")

    ax2.set_title(
        f"{subset_name}: Zero-Reflected Median Residuals"
    )

    ax2.legend(fontsize=9)

    ax2.grid(
        True,
        linestyle=":",
        alpha=0.5
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIG_PNG_DIR,
            f"03_residuals_{subset_name}.png"
        ),
        dpi=300
    )

    plt.savefig(
        os.path.join(
            FIG_PDF_DIR,
            f"03_residuals_{subset_name}.pdf"
        )
    )

    plt.close(fig)


def main() -> None:

    print("=" * 78)
    print("03_residual_analysis.py : Normalized & Symmetrized Residuals")
    print("=" * 78)

    df_weighted = pd.read_csv(
        os.path.join(
            PROCESSED_DIR,
            "deuterium_cleaned_weighted.csv"
        )
    )

    with open(
        STATS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        stats_json = json.load(f)

    subsets = {

        "OBS_INDIV_NEW": df_weighted[
            df_weighted["category"] == "OBS_INDIV_NEW"
        ],

        "OBS_COMP_NEW": df_weighted[
            df_weighted["category"] == "OBS_COMP_NEW"
        ],

        "BBN_PRED_NEW": df_weighted[
            df_weighted["category"] == "BBN_PRED_NEW"
        ],

        "OBS_INDIV_ALL": df_weighted[
            df_weighted["category"].isin(
                ["OBS_INDIV_NEW", "OBS_INDIV_REV"]
            )
        ],
    }

    all_summary_rows = []

    for name, df_sub in subsets.items():

        est = stats_json["subsets"][name]

        df_res, df_sym, rows = compute_subset_residuals(
            df_sub,
            est
        )

        all_summary_rows.extend(rows)

        df_res.to_csv(
            os.path.join(
                RESIDUALS_DIR,
                f"residuals_{name}.csv"
            ),
            index=False
        )

        df_sym.to_csv(
            os.path.join(
                RESIDUALS_DIR,
                f"symmetrized_residuals_{name}.csv"
            ),
            index=False
        )

        if name in [
            "OBS_INDIV_NEW",
            "OBS_COMP_NEW",
            "BBN_PRED_NEW"
        ]:

            plot_residual_comparison(
                df_res,
                df_sym,
                name
            )

    df_summary = pd.DataFrame(
        all_summary_rows
    )

    df_summary.to_csv(
        os.path.join(
            TABLES_DIR,
            "03_residual_summary.csv"
        ),
        index=False
    )

    cols_show = [
        "Subset",
        "Residual",
        "N_valid",
        "N_masked_NaN",
        "Raw_Mean",
        "Sym_SD",
        "Frac_1sigma_Pct",
        "Frac_2sigma_Pct",
        "Frac_3sigma_Pct",
    ]

    print(
        "\n--- NORMALIZED RESIDUAL DIAGNOSTICS "
        "(Gaussian ref: 68.3% / 95.5% / 99.7%) ---"
    )

    print(
        df_summary[cols_show].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("03_residual_analysis.py Completed Successfully")
    print("=" * 78)


if __name__ == "__main__":
    main()