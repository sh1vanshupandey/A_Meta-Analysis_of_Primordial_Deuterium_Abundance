"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/04_distribution_fits.py
Purpose : Fit zero-centered (floc=0) Gaussian, Laplace, Cauchy, and
          Student's-t distributions via Maximum Likelihood Estimation (MLE)
          to the symmetrized normalized residuals of each provenance-separated
          subset. Generates PDF fit overlay plots (PNG + PDF) and exports
          parameter summary tables.
================================================================================
"""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import cauchy, laplace, norm, t as student_t

# ------------------------------------------------------------------------------
# Configuration & Directory Setup
# ------------------------------------------------------------------------------

RESIDUALS_DIR = os.path.join("results", "residuals")
DIST_DIR = os.path.join("results", "distributions")
TABLES_DIR = "tables"
FIG_PNG_DIR = os.path.join("figures", "png")
FIG_PDF_DIR = os.path.join("figures", "pdf")

for d in [DIST_DIR, TABLES_DIR, FIG_PNG_DIR, FIG_PDF_DIR]:
    os.makedirs(d, exist_ok=True)

SUBSETS = [
    "OBS_INDIV_NEW",
    "OBS_COMP_NEW",
    "BBN_PRED_NEW",
    "OBS_INDIV_ALL",
]

RESIDUAL_COLUMNS = [
    "Sym_r_am",
    "Sym_r_wm_plus",
    "Sym_r_wm_minus",
    "Sym_r_med",
]


def fit_distributions(residuals: np.ndarray) -> dict:
    """
    Fit Gaussian, Laplace, Cauchy, and Student's-t distributions via MLE
    with location locked at zero (floc=0) to isolate error scale and tail
    shape.
    """

    _, sigma_g = norm.fit(residuals, floc=0)

    _, scale_l = laplace.fit(residuals, floc=0)

    _, scale_c = cauchy.fit(residuals, floc=0)

    nu_t, _, scale_t = student_t.fit(residuals, floc=0)

    return {
        "Gaussian": {
            "loc": 0.0,
            "scale": float(sigma_g),
            "nu": np.nan,
        },
        "Laplace": {
            "loc": 0.0,
            "scale": float(scale_l),
            "nu": np.nan,
        },
        "Cauchy": {
            "loc": 0.0,
            "scale": float(scale_c),
            "nu": np.nan,
        },
        "Student-t": {
            "loc": 0.0,
            "scale": float(scale_t),
            "nu": float(nu_t),
        },
    }


def compute_loglik_aic(
    residuals: np.ndarray,
    params: dict
) -> dict:
    """
    Compute log-likelihood and AIC for each zero-centered fitted model.
    """

    out = {}
    n = len(residuals)

    for dist_name, p in params.items():

        s = p["scale"]

        if dist_name == "Gaussian":

            ll = float(
                np.sum(
                    norm.logpdf(
                        residuals,
                        loc=0,
                        scale=s
                    )
                )
            )

            k = 1

        elif dist_name == "Laplace":

            ll = float(
                np.sum(
                    laplace.logpdf(
                        residuals,
                        loc=0,
                        scale=s
                    )
                )
            )

            k = 1

        elif dist_name == "Cauchy":

            ll = float(
                np.sum(
                    cauchy.logpdf(
                        residuals,
                        loc=0,
                        scale=s
                    )
                )
            )

            k = 1

        elif dist_name == "Student-t":

            nu = p["nu"]

            ll = float(
                np.sum(
                    student_t.logpdf(
                        residuals,
                        df=nu,
                        loc=0,
                        scale=s
                    )
                )
            )

            k = 2

        else:

            raise ValueError(
                f"Unknown distribution: {dist_name}"
            )

        aic = 2 * k - 2 * ll

        out[dist_name] = {
            "loglik": ll,
            "aic": float(aic),
            "n_obs": int(n),
        }

    return out


def plot_distribution_fit(
    residuals: np.ndarray,
    params: dict,
    subset_name: str,
    col_name: str
) -> None:
    """
    Plot histogram of symmetrized residuals with all four fitted PDFs.
    """

    fig, ax = plt.subplots(figsize=(9, 6))

    clipped = residuals[
        (residuals >= -6.0) &
        (residuals <= 6.0)
    ]

    ax.hist(
        clipped,
        bins=30,
        density=True,
        alpha=0.38,
        color="#888888",
        edgecolor="black",
        label=f"Symmetrized Residuals (2N={len(residuals)})",
    )

    x = np.linspace(-6.0, 6.0, 2000)

    # Gaussian distribution

    s_g = params["Gaussian"]["scale"]

    ax.plot(
        x,
        norm.pdf(x, 0, s_g),
        linewidth=2.2,
        linestyle="-",
        color="#0072b2",
        label=f"Gaussian ($\\sigma$={s_g:.3f})",
    )

    # Laplace distribution

    s_l = params["Laplace"]["scale"]

    ax.plot(
        x,
        laplace.pdf(x, 0, s_l),
        linewidth=2.2,
        linestyle="--",
        color="#009e73",
        label=f"Laplace ($b$={s_l:.3f})",
    )

    # Cauchy distribution

    s_c = params["Cauchy"]["scale"]

    ax.plot(
        x,
        cauchy.pdf(x, 0, s_c),
        linewidth=2.2,
        linestyle=":",
        color="#e69f00",
        label=f"Cauchy ($\\gamma$={s_c:.3f})",
    )

    # Student's-t distribution

    nu_t = params["Student-t"]["nu"]
    s_t = params["Student-t"]["scale"]

    ax.plot(
        x,
        student_t.pdf(x, nu_t, 0, s_t),
        linewidth=2.2,
        linestyle="-.",
        color="#d55e00",
        label=f"Student-t ($\\nu$={nu_t:.2f}, $s$={s_t:.3f})",
    )

    clean_res = col_name.replace("Sym_", "")

    ax.set_xlabel(
        "Symmetrized Error Residual ($N_\\sigma$)",
        fontsize=11
    )

    ax.set_ylabel(
        "Probability Density",
        fontsize=11
    )

    ax.set_title(
        f"{subset_name}: Zero-Centered Distribution Fits ({clean_res})",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_xlim(-6.0, 6.0)

    ax.legend(
        fontsize=9.5,
        loc="upper right",
        frameon=True
    )

    ax.grid(
        True,
        linestyle=":",
        alpha=0.55
    )

    plt.tight_layout()

    out_stem = f"04_fit_{subset_name}_{clean_res}"

    plt.savefig(
        os.path.join(
            FIG_PNG_DIR,
            f"{out_stem}.png"
        ),
        dpi=300
    )

    plt.savefig(
        os.path.join(
            FIG_PDF_DIR,
            f"{out_stem}.pdf"
        )
    )

    plt.close(fig)


def main() -> None:

    print("=" * 78)
    print("04_distribution_fits.py : Zero-Centered MLE Distribution Fits")
    print("=" * 78)

    all_rows = []

    for subset in SUBSETS:

        sym_path = os.path.join(
            RESIDUALS_DIR,
            f"symmetrized_residuals_{subset}.csv"
        )

        if not os.path.exists(sym_path):

            print(
                f"Warning: {sym_path} not found. "
                f"Skipping {subset}."
            )

            continue

        df_sym = pd.read_csv(sym_path)

        subset_rows = []

        for col in RESIDUAL_COLUMNS:

            if col not in df_sym.columns:
                continue

            residuals = (
                df_sym[col]
                .dropna()
                .to_numpy(dtype=float)
            )

            if len(residuals) < 4:
                continue

            params = fit_distributions(residuals)

            fit_stats = compute_loglik_aic(
                residuals,
                params
            )

            for dist_name in [
                "Gaussian",
                "Laplace",
                "Cauchy",
                "Student-t",
            ]:

                row = {
                    "Subset": subset,
                    "Residual": col,
                    "Sym_2N": int(len(residuals)),
                    "Distribution": dist_name,
                    "Location_fixed": 0.0,
                    "Scale": params[dist_name]["scale"],
                    "Nu": params[dist_name]["nu"],
                    "LogLik": fit_stats[dist_name]["loglik"],
                    "AIC": fit_stats[dist_name]["aic"],
                }

                subset_rows.append(row)
                all_rows.append(row)

            # Generate plots for the three primary *_NEW subsets

            if subset in [
                "OBS_INDIV_NEW",
                "OBS_COMP_NEW",
                "BBN_PRED_NEW",
            ]:

                plot_distribution_fit(
                    residuals,
                    params,
                    subset,
                    col
                )

        df_sub_out = pd.DataFrame(subset_rows)

        df_sub_out.to_csv(
            os.path.join(
                DIST_DIR,
                f"fit_parameters_{subset}.csv"
            ),
            index=False
        )

    df_all = pd.DataFrame(all_rows)

    df_all.to_csv(
        os.path.join(
            TABLES_DIR,
            "04_distribution_fits_summary.csv"
        ),
        index=False
    )

    # Print concise summary for primary subset (OBS_INDIV_NEW)
    # and all best-AIC models

    print("\n--- ZERO-CENTERED MLE FITS: OBS_INDIV_NEW (2N = 150) ---")

    sub_show = df_all[
        df_all["Subset"] == "OBS_INDIV_NEW"
    ][
        [
            "Residual",
            "Distribution",
            "Scale",
            "Nu",
            "AIC",
        ]
    ]

    print(
        sub_show.to_string(index=False)
    )

    print("\n--- BEST-AIC MODEL PER SUBSET & RESIDUAL DEFINITION ---")

    best_idx = df_all.groupby(
        ["Subset", "Residual"]
    )["AIC"].idxmin()

    best_df = df_all.loc[
        best_idx,
        [
            "Subset",
            "Residual",
            "Distribution",
            "Scale",
            "Nu",
            "AIC",
        ]
    ]

    print(
        best_df.to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("04_distribution_fits.py Completed Successfully")
    print("=" * 78)


if __name__ == "__main__":
    main()