"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/07_final_project_plots.py
Purpose : Generate publication-quality diagnostic and summary figures for the
          30-year (1994-2026) primordial deuterium (10^5 D/H) meta-analysis,
          adapted from the Helium pipeline. Produces 300 dpi PNG, vector PDF,
          and EPS figures in figures/png/, figures/pdf/, and figures/eps/,
          benchmarked against PDG 2025 (2.508) and Cooke et al. (2014) (2.53).
================================================================================
"""

import json
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import cauchy, laplace, norm, t as student_t

# ------------------------------------------------------------------------------
# Plotting Aesthetics & Directory Setup
# ------------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 13.5,
        "text.usetex": False,
    }
)

PROCESSED_DIR = os.path.join("data", "processed")
STATS_FILE = os.path.join("results", "statistics", "central_estimates.json")
RESIDUALS_DIR = os.path.join("results", "residuals")
DIST_DIR = os.path.join("results", "distributions")
TABLES_DIR = "tables"

FIG_PNG_DIR = os.path.join("figures", "png")
FIG_PDF_DIR = os.path.join("figures", "pdf")
FIG_EPS_DIR = os.path.join("figures", "eps")

LOGS_DIR = "logs"

for d in [
    FIG_PNG_DIR,
    FIG_PDF_DIR,
    FIG_EPS_DIR,
    LOGS_DIR
]:
    os.makedirs(d, exist_ok=True)


# Reference Cosmological Benchmarks (10^5 D/H)

PDG_2025_DH = 2.508

COOKE_2014_DH = 2.53
COOKE_2014_ERR = 0.04

CAT_COLORS = {
    "OBS_INDIV_NEW": "#0072b2",
    "OBS_COMP_NEW": "#009e73",
    "BBN_PRED_NEW": "#d55e00",
    "OBS_INDIV_REV": "#999999",
    "OBS_COMP_REV": "#cc79a7",
    "BBN_PRED_REV": "#e69f00",
}


def save_figure(fig: plt.Figure, stem: str) -> None:
    """
    Save figure in 300 dpi PNG, vector PDF, and EPS formats.
    """

    fig.savefig(
        os.path.join(FIG_PNG_DIR, f"{stem}.png"),
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(FIG_PDF_DIR, f"{stem}.pdf"),
        bbox_inches="tight"
    )

    fig.savefig(
        os.path.join(FIG_EPS_DIR, f"{stem}.eps"),
        bbox_inches="tight"
    )

    plt.close(fig)


def main() -> None:

    print("=" * 78)
    print("07_final_project_plots.py : Generating Publication-Quality Figures")
    print("=" * 78)

    df = pd.read_csv(
        os.path.join(
            PROCESSED_DIR,
            "deuterium_cleaned_weighted.csv"
        )
    )

    df_res = pd.read_csv(
        os.path.join(
            RESIDUALS_DIR,
            "residuals_OBS_INDIV_NEW.csv"
        )
    )

    df_sym = pd.read_csv(
        os.path.join(
            RESIDUALS_DIR,
            "symmetrized_residuals_OBS_INDIV_NEW.csv"
        )
    )

    df_fit = pd.read_csv(
        os.path.join(
            DIST_DIR,
            "fit_parameters_OBS_INDIV_NEW.csv"
        )
    )

    df_sub = pd.read_csv(
        os.path.join(
            TABLES_DIR,
            "06_subgroup_central_estimates.csv"
        )
    )

    with open(
        STATS_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        stats_json = json.load(f)

    # --------------------------------------------------------------------------
    # Plot 1: 10^5 (D/H) vs. Publication Year (Colored by Provenance)
    # --------------------------------------------------------------------------

    print("Generating Plot 1: DH_vs_year (Full & Zoomed)...")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True
    )

    order = [
        "OBS_INDIV_REV",
        "OBS_COMP_REV",
        "BBN_PRED_REV",
        "OBS_INDIV_NEW",
        "OBS_COMP_NEW",
        "BBN_PRED_NEW",
    ]

    for cat in order:

        sub = df[df["category"] == cat]

        if len(sub) == 0:
            continue

        is_rev = cat.endswith("_REV")

        ax1.scatter(
            sub["frac_year"],
            sub["y_D"],
            s=18 if is_rev else 36,
            alpha=0.35 if is_rev else 0.85,
            color=CAT_COLORS[cat],
            label=f"{cat} (N={len(sub)})",
            edgecolors="none",
        )

        ax2.scatter(
            sub["frac_year"],
            sub["y_D"],
            s=18 if is_rev else 36,
            alpha=0.35 if is_rev else 0.85,
            color=CAT_COLORS[cat],
            edgecolors="none",
        )

    for ax in (ax1, ax2):

        ax.axhline(
            PDG_2025_DH,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="PDG 2025 (2.508)"
        )

        ax.axhspan(
            COOKE_2014_DH - COOKE_2014_ERR,
            COOKE_2014_DH + COOKE_2014_ERR,
            color="#009e73",
            alpha=0.12,
            label="Cooke+2014 (2.53 ± 0.04)",
        )

        ax.axvline(
            2014.0,
            color="gray",
            linestyle=":",
            linewidth=1.0,
            alpha=0.8
        )

    ax1.set_yscale("log")

    ax1.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$ [Log Scale]",
        fontweight="bold"
    )

    ax1.set_title(
        "30 Years of Primordial Deuterium Determinations "
        "by Provenance (1994–2026)",
        fontweight="bold"
    )

    ax1.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        facecolor="white"
    )

    ax2.set_ylim(1.5, 4.5)

    ax2.set_xlabel(
        "Publication Year",
        fontweight="bold"
    )

    ax2.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$ [Consensus Zoom]",
        fontweight="bold"
    )

    ax2.set_title(
        "Convergence Toward the Modern Consensus Band "
        "(2014 Transition Marked)",
        fontweight="bold"
    )

    plt.tight_layout()

    save_figure(fig, "01_DH_vs_year")

    # --------------------------------------------------------------------------
    # Plot 2: Primary *_NEW Determinations with Asymmetric Error Bars vs. Year
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 2: DH_vs_year_errorbars (Primary *_NEW)..."
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for cat, marker in [
        ("OBS_INDIV_NEW", "o"),
        ("OBS_COMP_NEW", "s"),
        ("BBN_PRED_NEW", "^")
    ]:

        sub = df[df["category"] == cat]

        ax.errorbar(
            sub["frac_year"],
            sub["y_D"],
            yerr=[
                sub["sigma_minus_raw"],
                sub["sigma_plus_raw"]
            ],
            fmt=marker,
            color=CAT_COLORS[cat],
            ms=4.5,
            alpha=0.75,
            capsize=2,
            elinewidth=1.0,
            label=f"{cat} (N={len(sub)})",
        )

    ax.axhline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="PDG 2025 (2.508)"
    )

    ax.axhspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color="#009e73",
        alpha=0.12,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.axvline(
        2014.0,
        color="gray",
        linestyle=":",
        linewidth=1.1
    )

    ax.set_ylim(0.5, 6.0)

    ax.set_xlabel(
        "Publication Year",
        fontweight="bold"
    )

    ax.set_ylabel(
        r"$10^5\,(\mathrm{D/H}) \pm 1\sigma$",
        fontweight="bold"
    )

    ax.set_title(
        "Primary New Determinations with Reported "
        "Uncertainties (1994–2026)",
        fontweight="bold"
    )

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white"
    )

    plt.tight_layout()

    save_figure(fig, "02_DH_vs_year_errorbars")

    # --------------------------------------------------------------------------
    # Plot 3: Histograms of D/H Values & Log10 Uncertainties (OBS_INDIV_NEW)
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 3: Histograms of Values & Log-Uncertainties..."
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    sub_new = df[
        df["category"] == "OBS_INDIV_NEW"
    ]

    med_new = stats_json[
        "subsets"
    ]["OBS_INDIV_NEW"]["median"]

    vals_zoom = sub_new["y_D"][
        sub_new["y_D"] <= 6.0
    ]

    ax1.hist(
        vals_zoom,
        bins=24,
        color="#56b4e9",
        edgecolor="black",
        alpha=0.75
    )

    ax1.axvline(
        med_new,
        color="#d55e00",
        linestyle="--",
        linewidth=1.8,
        label=f"Median ({med_new:.3f})"
    )

    ax1.axvline(
        PDG_2025_DH,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=f"PDG 2025 ({PDG_2025_DH})"
    )

    ax1.set_xlabel(
        r"$10^5\,(\mathrm{D/H})$ (zoomed $\leq 6.0$)",
        fontweight="bold"
    )

    ax1.set_ylabel(
        "Count",
        fontweight="bold"
    )

    ax1.set_title(
        f"OBS_INDIV_NEW Value Distribution (N={len(sub_new)})",
        fontweight="bold"
    )

    ax1.legend(
        loc="upper right",
        frameon=True
    )

    log_sig = np.log10(
        sub_new["sigma_sym"]
    )

    ax2.hist(
        log_sig,
        bins=22,
        color="#e69f00",
        edgecolor="black",
        alpha=0.75
    )

    ax2.set_xlabel(
        r"$\log_{10}(\sigma_{\mathrm{sym}})$ "
        r"[$10^5\,\mathrm{D/H}$]",
        fontweight="bold"
    )

    ax2.set_ylabel(
        "Count",
        fontweight="bold"
    )

    ax2.set_title(
        "Distribution of Log10 Reported Uncertainties",
        fontweight="bold"
    )

    plt.tight_layout()

    save_figure(fig, "03_histograms_combined")

    # --------------------------------------------------------------------------
    # Plot 4: Precision Evolution (Uncertainty vs. Year, Log Scale)
    # --------------------------------------------------------------------------

    print("Generating Plot 4: Uncertainty vs. Year...")

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for cat in [
        "OBS_INDIV_NEW",
        "OBS_COMP_NEW",
        "BBN_PRED_NEW"
    ]:

        sub = df[df["category"] == cat]

        ax.scatter(
            sub["frac_year"],
            sub["sigma_sym"],
            s=36,
            alpha=0.8,
            color=CAT_COLORS[cat],
            edgecolors="black",
            linewidths=0.4,
            label=f"{cat} (N={len(sub)})",
        )

    ax.axvline(
        2014.0,
        color="gray",
        linestyle=":",
        linewidth=1.1,
        label="2014 Transition"
    )

    ax.set_yscale("log")

    ax.set_xlabel(
        "Publication Year",
        fontweight="bold"
    )

    ax.set_ylabel(
        r"Symmetric Uncertainty $\sigma_{\mathrm{sym}}$ "
        r"[$10^5\,\mathrm{D/H}$]",
        fontweight="bold"
    )

    ax.set_title(
        "Evolution of Quoted Primordial D/H Precision Over 30 Years",
        fontweight="bold"
    )

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white"
    )

    plt.tight_layout()

    save_figure(fig, "04_uncertainty_vs_year")

    # --------------------------------------------------------------------------
    # Plot 5: Provenance Composition Bar Chart
    # --------------------------------------------------------------------------

    print("Generating Plot 5: Provenance Counts...")

    fig, ax = plt.subplots(figsize=(8.5, 5))

    counts = df["category"].value_counts()

    colors = [
        CAT_COLORS[c]
        for c in counts.index
    ]

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors,
        edgecolor="black",
        alpha=0.85
    )

    for b in bars:

        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 6,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_xticks(
        np.arange(len(counts))
    )

    ax.set_xticklabels(
        counts.index,
        rotation=25,
        ha="right"
    )

    ax.set_xlabel(
        "Provenance Category",
        fontweight="bold"
    )

    ax.set_ylabel(
        "Number of Clean Weighted Records",
        fontweight="bold"
    )

    ax.set_title(
        "Provenance Composition of the Clean D/H Database (N = 825)",
        fontweight="bold"
    )

    ax.set_ylim(
        0,
        counts.max() * 1.12
    )

    plt.tight_layout()

    save_figure(fig, "05_provenance_counts")

    # --------------------------------------------------------------------------
    # Plot 6: Subgroup Central Estimates (Provenance & Epochs)
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 6: Subgroup Central Estimates & Medians..."
    )

    sel = df_sub[
        (df_sub["Group_Type"] == "Provenance")
        |
        (
            df_sub["Group_Type"].isin(
                [
                    "Epoch_OBS_INDIV_NEW",
                    "Epoch_OBS_COMP_NEW"
                ]
            )
        )
    ].copy()

    sel["Label"] = np.where(
        sel["Group_Type"] == "Provenance",
        sel["Subgroup"],
        sel["Group_Type"].str.replace("Epoch_", "")
        + "\n"
        + sel["Subgroup"],
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    x_pos = np.arange(len(sel))

    ax.errorbar(
        x_pos - 0.14,
        sel["WM"],
        yerr=sel["WM_Err"],
        fmt="s",
        color="#0072b2",
        capsize=4,
        elinewidth=1.5,
        label="Weighted Mean (WM)",
    )

    ax.errorbar(
        x_pos + 0.14,
        sel["Median"],
        yerr=[
            sel["Med_Gott_Lower"],
            sel["Med_Gott_Upper"]
        ],
        fmt="^",
        color="#009e73",
        capsize=4,
        elinewidth=1.5,
        label="Median (Gott 68.27% CI)",
    )

    ax.axhline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="PDG 2025 (2.508)"
    )

    ax.axhspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color="#009e73",
        alpha=0.10,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.set_xticks(x_pos)

    ax.set_xticklabels(
        sel["Label"],
        rotation=25,
        ha="right",
        fontsize=8.5
    )

    ax.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$",
        fontweight="bold"
    )

    ax.set_title(
        "Weighted Mean vs. Median Across Provenance & Historical Epochs",
        fontweight="bold"
    )

    ax.set_ylim(1.9, 3.2)

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white"
    )

    plt.tight_layout()

    save_figure(fig, "06_subgroup_central_estimates")

    # --------------------------------------------------------------------------
    # Plot 7: Raw Normalized Residuals (OBS_INDIV_NEW)
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 7: Global Raw Residuals (OBS_INDIV_NEW)..."
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(8, 11),
        sharex=True
    )

    raw_specs = [
        (
            "r_am",
            "Arithmetic Mean Residuals ($r_{\\mathrm{am}}$)",
            "#d55e00"
        ),

        (
            "r_wm_plus",
            "Weighted Mean Residuals Unadjusted ($r_{\\mathrm{wm+}}$)",
            "#009e73"
        ),

        (
            "r_wm_minus",
            "Weighted Mean Residuals Cov-Adjusted ($r_{\\mathrm{wm-}}$)",
            "#0072b2"
        ),

        (
            "r_med",
            "Median Residuals ($r_{\\mathrm{med}}$)",
            "#cc79a7"
        ),
    ]

    for ax, (col, title, color) in zip(
        axes,
        raw_specs
    ):

        vals = df_res[col].dropna()

        ax.hist(
            vals[
                (vals >= -6) &
                (vals <= 6)
            ],
            bins=24,
            density=True,
            color=color,
            edgecolor="black",
            alpha=0.75
        )

        ax.axvline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.2
        )

        ax.set_ylabel(
            "Density",
            fontweight="bold"
        )

        ax.set_title(
            title,
            fontweight="bold",
            fontsize=11
        )

        ax.set_xlim(-6, 6)

    axes[-1].set_xlabel(
        "Normalized Residual ($N_\\sigma$)",
        fontweight="bold"
    )

    fig.suptitle(
        "OBS_INDIV_NEW (N = 75): Raw Normalized Residual Distributions",
        fontweight="bold",
        y=1.01
    )

    plt.tight_layout()

    save_figure(fig, "07_raw_residuals_OBS_INDIV_NEW")

    # --------------------------------------------------------------------------
    # Plot 8: Symmetrized Residuals + Fitted PDF Overlays (OBS_INDIV_NEW)
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 8: Symmetrized Residuals with PDF Overlays..."
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        sharex=True
    )

    sym_specs = [
        (
            "Sym_r_am",
            "Symmetrized $r_{\\mathrm{am}}$"
        ),

        (
            "Sym_r_wm_plus",
            "Symmetrized $r_{\\mathrm{wm+}}$"
        ),

        (
            "Sym_r_wm_minus",
            "Symmetrized $r_{\\mathrm{wm-}}$"
        ),

        (
            "Sym_r_med",
            "Symmetrized $r_{\\mathrm{med}}$"
        ),
    ]

    x_grid = np.linspace(
        -6.0,
        6.0,
        1500
    )

    for ax, (col, title) in zip(
        axes.flat,
        sym_specs
    ):

        vals = df_sym[col].dropna()

        ax.hist(
            vals[
                (vals >= -6) &
                (vals <= 6)
            ],
            bins=28,
            density=True,
            color="#bbbbbb",
            edgecolor="black",
            alpha=0.55,
            label="Data (2N=150)",
        )

        sub_fit = df_fit[
            df_fit["Residual"] == col
        ].set_index("Distribution")

        ax.plot(
            x_grid,
            norm.pdf(
                x_grid,
                0,
                sub_fit.loc["Gaussian", "Scale"]
            ),
            color="#0072b2",
            lw=2.0,
            label="Gaussian"
        )

        ax.plot(
            x_grid,
            laplace.pdf(
                x_grid,
                0,
                sub_fit.loc["Laplace", "Scale"]
            ),
            color="#009e73",
            lw=2.0,
            ls="--",
            label="Laplace"
        )

        ax.plot(
            x_grid,
            cauchy.pdf(
                x_grid,
                0,
                sub_fit.loc["Cauchy", "Scale"]
            ),
            color="#e69f00",
            lw=2.0,
            ls=":",
            label="Cauchy"
        )

        ax.plot(
            x_grid,
            student_t.pdf(
                x_grid,
                sub_fit.loc["Student-t", "Nu"],
                0,
                sub_fit.loc["Student-t", "Scale"]
            ),
            color="#d55e00",
            lw=2.0,
            ls="-.",
            label="Student-t",
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.set_xlim(-6, 6)

        ax.legend(
            fontsize=8.5,
            loc="upper right"
        )

    for ax in axes[1, :]:

        ax.set_xlabel(
            "Symmetrized Residual ($N_\\sigma$)",
            fontweight="bold"
        )

    for ax in axes[:, 0]:

        ax.set_ylabel(
            "Probability Density",
            fontweight="bold"
        )

    fig.suptitle(
        "OBS_INDIV_NEW: Symmetrized Residuals & Zero-Centered MLE Fits",
        fontweight="bold",
        y=1.01
    )

    plt.tight_layout()

    save_figure(
        fig,
        "08_symmetrized_pdf_overlays_OBS_INDIV_NEW"
    )

    # --------------------------------------------------------------------------
    # Plot 9: Top Quasar Absorber Medians (OBS_INDIV_ALL, N > 10)
    # --------------------------------------------------------------------------

    print(
        "Generating Plot 9: Dominant Quasar Absorber Medians..."
    )

    abs_df = df_sub[
        df_sub["Group_Type"] == "Absorber_OBS_INDIV_ALL"
    ].sort_values(
        "N",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(9.5, 6.5))

    y_pos = np.arange(len(abs_df))

    ax.errorbar(
        abs_df["Median"],
        y_pos,
        xerr=[
            abs_df["Med_Gott_Lower"],
            abs_df["Med_Gott_Upper"]
        ],
        fmt="o",
        color="#0072b2",
        ecolor="#0072b2",
        capsize=3,
        ms=5.5,
        label="Absorber Median (Gott 68.27% CI)",
    )

    ax.axvline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="PDG 2025 (2.508)"
    )

    ax.axvspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color="#009e73",
        alpha=0.12,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.set_yticks(y_pos)

    ax.set_yticklabels(
        [
            f"{s} (N={n})"
            for s, n in zip(
                abs_df["Subgroup"],
                abs_df["N"]
            )
        ]
    )

    ax.set_xlim(1.0, 5.0)

    ax.set_xlabel(
        r"Median $10^5\,(\mathrm{D/H})$ "
        r"(zoomed $1.0\text{–}5.0$; "
        r"early outliers Q0014+813/Q1718+4807 > 18)",
        fontweight="bold"
    )

    ax.set_title(
        "Median D/H Across Dominant Quasar Absorption Systems (N > 10)",
        fontweight="bold"
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white"
    )

    plt.tight_layout()

    save_figure(fig, "09_absorber_medians")

    # --------------------------------------------------------------------------
    # Save Plot Metadata Log
    # --------------------------------------------------------------------------

    meta = {
        "total_clean_weighted": int(len(df)),

        "figures_generated": 9,

        "formats": [
            "png (300 dpi)",
            "pdf",
            "eps"
        ],

        "benchmarks": {
            "PDG_2025": PDG_2025_DH,
            "Cooke_2014": COOKE_2014_DH,
            "Cooke_2014_err": COOKE_2014_ERR,
        },
    }

    with open(
        os.path.join(
            LOGS_DIR,
            "07_plot_summary.json"
        ),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            meta,
            f,
            indent=4
        )

    print("\n" + "=" * 78)

    print(
        "07_final_project_plots.py Completed Successfully "
        "(9 figures x 3 formats)"
    )

    print("=" * 78)


if __name__ == "__main__":
    main()