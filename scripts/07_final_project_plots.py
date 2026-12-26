"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/07_final_project_plots.py

Purpose : Generate high-detail JAA-style publication figures for the 30-year
          (1994-2026) primordial deuterium (10^5 D/H) meta-analysis following
          Information for Authors_JOAA_7 May.pdf:

            - Helvetica preferred; target >= 8 pt at print scale
            - Target lines >= 0.5 pt at print scale
            - Vector EPS-safe opaque colours
            - No redundant in-figure titles
            - External legends to preserve scientific details
            - Wider publication-quality figures
            - Consistent raw and symmetrised residual histograms

Outputs : 10 figures in 300 dpi PNG, vector PDF and EPS formats.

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
# JAA Plotting Aesthetics
# ------------------------------------------------------------------------------

plt.style.use("seaborn-v0_8-whitegrid")

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Helvetica",
            "Nimbus Sans",
            "Arial",
            "DejaVu Sans"
        ],
        "font.size": 16.0,
        "axes.labelsize": 17.0,
        "axes.titlesize": 17.0,
        "xtick.labelsize": 15.5,
        "ytick.labelsize": 15.5,
        "legend.fontsize": 15.0,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.6,
        "grid.linewidth": 1.0,
        "patch.linewidth": 1.1,
        "xtick.major.width": 1.2,
        "ytick.major.width": 1.2,

        # Font embedding and mathematical rendering

        "text.usetex": False,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "mathtext.fontset": "dejavusans",
    }
)


# ------------------------------------------------------------------------------
# Input and Output Directories
# ------------------------------------------------------------------------------

PROCESSED_DIR = os.path.join("data", "processed")

STATS_FILE = os.path.join(
    "results",
    "statistics",
    "central_estimates.json"
)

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


# ------------------------------------------------------------------------------
# Reference Cosmological Benchmarks (10^5 D/H)
# ------------------------------------------------------------------------------

PDG_2025_DH = 2.508

COOKE_2014_DH = 2.53

COOKE_2014_ERR = 0.04

COOKE_BAND_HEX = "#d9f0e8"


# ------------------------------------------------------------------------------
# Provenance Colours
# ------------------------------------------------------------------------------

CAT_COLORS = {
    "OBS_INDIV_NEW": "#0072b2",
    "OBS_COMP_NEW": "#009e73",
    "BBN_PRED_NEW": "#d55e00",
    "OBS_INDIV_REV": "#c7c7c7",
    "OBS_COMP_REV": "#ddb2ca",
    "BBN_PRED_REV": "#f2cf8d",
}


# ------------------------------------------------------------------------------
# Common Residual Histogram Settings
# ------------------------------------------------------------------------------

RESIDUAL_MIN = -6.0

RESIDUAL_MAX = 6.0

RESIDUAL_BINS = np.linspace(
    RESIDUAL_MIN,
    RESIDUAL_MAX,
    25
)


# ------------------------------------------------------------------------------
# External Legend Function
# ------------------------------------------------------------------------------

def legend_above(fig, ax, ncol, top):
    """
    Place the legend above the plotting area.

    A separate strip is reserved for the legend so that it does not
    obscure measurements, uncertainty bars or fitted distributions.
    """

    handles, labels = ax.get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=ncol,
        frameon=True,
        facecolor="white",
        framealpha=1.0,
        fontsize=15.0,
        handletextpad=0.5,
        columnspacing=1.0,
    )

    fig.tight_layout(
        rect=(0, 0, 1, top)
    )


# ------------------------------------------------------------------------------
# Figure Saving Function
# ------------------------------------------------------------------------------

def save_figure(fig: plt.Figure, stem: str) -> None:
    """
    Save figure in 300 dpi PNG, vector PDF and EPS formats.
    """

    fig.savefig(
        os.path.join(FIG_PNG_DIR, f"{stem}.png"),
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        os.path.join(FIG_PDF_DIR, f"{stem}.pdf"),
        bbox_inches="tight",
    )

    fig.savefig(
        os.path.join(FIG_EPS_DIR, f"{stem}.eps"),
        bbox_inches="tight",
    )

    plt.close(fig)


# ------------------------------------------------------------------------------
# Main Function
# ------------------------------------------------------------------------------

def main() -> None:

    print("=" * 78)

    print(
        "07_final_project_plots.py : "
        "Generating High-Detail JAA-Style Figures"
    )

    print("=" * 78)


    # --------------------------------------------------------------------------
    # Load Input Data
    # --------------------------------------------------------------------------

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


    # ==========================================================================
    # Plot 1: 10^5 (D/H) vs. Publication Year (Full & Zoomed)
    # ==========================================================================

    print("Generating Plot 1: 01_DH_vs_year...")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(9.6, 8.2),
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

    for ax in (ax1, ax2):

        ax.axhspan(
            COOKE_2014_DH - COOKE_2014_ERR,
            COOKE_2014_DH + COOKE_2014_ERR,
            color=COOKE_BAND_HEX,
            zorder=0,
            label="Cooke+2014",
        )

        ax.axhline(
            PDG_2025_DH,
            color="black",
            linestyle="--",
            linewidth=1.5,
            zorder=2,
            label="PDG 2025 (2.508)",
        )

        ax.axvline(
            2014.0,
            color="#666666",
            linestyle=":",
            linewidth=1.4,
            zorder=1
        )

    for cat in order:

        sub = df[df["category"] == cat]

        if len(sub) == 0:
            continue

        is_rev = cat.endswith("_REV")

        ax1.scatter(
            sub["frac_year"],
            sub["y_D"],
            s=18 if is_rev else 38,
            color=CAT_COLORS[cat],
            zorder=3 if is_rev else 4,
            label=f"{cat} ({len(sub)})",
            edgecolors="none",
        )

        ax2.scatter(
            sub["frac_year"],
            sub["y_D"],
            s=18 if is_rev else 38,
            color=CAT_COLORS[cat],
            zorder=3 if is_rev else 4,
            edgecolors="none",
        )

    ax1.set_yscale("log")

    ax1.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$ [Log]"
    )

    ax2.set_ylim(1.5, 4.5)

    ax2.set_xlabel("Publication Year")

    ax2.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$ [Zoom]"
    )

    legend_above(
        fig,
        ax1,
        ncol=3,
        top=0.83
    )

    save_figure(
        fig,
        "01_DH_vs_year"
    )


    # ==========================================================================
    # Plot 2: Primary NEW Determinations with Asymmetric Error Bars
    # ==========================================================================

    print("Generating Plot 2: 02_DH_vs_year_errorbars...")

    fig, ax = plt.subplots(
        figsize=(9.6, 6.2)
    )

    ax.axhspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color=COOKE_BAND_HEX,
        zorder=0,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.axhline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label="PDG 2025 (2.508)",
    )

    ax.axvline(
        2014.0,
        color="#666666",
        linestyle=":",
        linewidth=1.4,
        zorder=1
    )

    for cat, marker in [
        ("OBS_INDIV_NEW", "o"),
        ("OBS_COMP_NEW", "s"),
        ("BBN_PRED_NEW", "^"),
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
            ms=5.5,
            capsize=2.5,
            elinewidth=1.2,
            capthick=1.1,
            zorder=3,
            label=f"{cat} ({len(sub)})",
        )

    ax.set_ylim(0.5, 6.0)

    ax.set_xlabel("Publication Year")

    ax.set_ylabel(
        r"$10^5\,(\mathrm{D/H}) \pm 1\sigma$"
    )

    legend_above(
        fig,
        ax,
        ncol=2,
        top=0.81
    )

    save_figure(
        fig,
        "02_DH_vs_year_errorbars"
    )


    # ==========================================================================
    # Plot 3: Histograms of D/H Values and Log10 Uncertainties
    # ==========================================================================

    print("Generating Plot 3: 03_histograms_combined...")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(10.0, 5.0)
    )

    sub_new = df[
        df["category"] == "OBS_INDIV_NEW"
    ]

    med_new = stats_json[
        "subsets"
    ][
        "OBS_INDIV_NEW"
    ][
        "median"
    ]

    vals_zoom = sub_new["y_D"][
        sub_new["y_D"] <= 6.0
    ]

    ax1.hist(
        vals_zoom,
        bins=22,
        color="#88ccee",
        edgecolor="black",
        linewidth=1.1,
    )

    ax1.axvline(
        med_new,
        color="#d55e00",
        linestyle="--",
        linewidth=2.0,
        label=f"Median ({med_new:.3f})",
    )

    ax1.axvline(
        PDG_2025_DH,
        color="black",
        linestyle=":",
        linewidth=1.8,
        label=f"PDG ({PDG_2025_DH})",
    )

    ax1.set_xlabel(
        r"$10^5\,(\mathrm{D/H})$ ($\leq 6.0$)"
    )

    ax1.set_ylabel("Count")

    log_sig = np.log10(
        sub_new["sigma_sym"]
    )

    ax2.hist(
        log_sig,
        bins=20,
        color="#f0b95b",
        edgecolor="black",
        linewidth=1.1,
    )

    ax2.set_xlabel(
        r"$\log_{10}(\sigma_{\mathrm{sym}})$"
    )

    ax2.set_ylabel("Count")

    legend_above(
        fig,
        ax1,
        ncol=2,
        top=0.87
    )

    save_figure(
        fig,
        "03_histograms_combined"
    )


    # ==========================================================================
    # Plot 4: Precision Evolution (Uncertainty vs. Year)
    # ==========================================================================

    print("Generating Plot 4: 04_uncertainty_vs_year...")

    fig, ax = plt.subplots(
        figsize=(9.6, 5.8)
    )

    for cat in [
        "OBS_INDIV_NEW",
        "OBS_COMP_NEW",
        "BBN_PRED_NEW"
    ]:

        sub = df[df["category"] == cat]

        ax.scatter(
            sub["frac_year"],
            sub["sigma_sym"],
            s=40,
            color=CAT_COLORS[cat],
            edgecolors="black",
            linewidths=1.0,
            label=f"{cat} ({len(sub)})",
        )

    ax.axvline(
        2014.0,
        color="#666666",
        linestyle=":",
        linewidth=1.4,
        label="2014"
    )

    ax.set_yscale("log")

    ax.set_xlabel("Publication Year")

    ax.set_ylabel(
        r"$\sigma_{\mathrm{sym}}$ [$10^5\,\mathrm{D/H}$]"
    )

    legend_above(
        fig,
        ax,
        ncol=2,
        top=0.83
    )

    save_figure(
        fig,
        "04_uncertainty_vs_year"
    )


    # ==========================================================================
    # Plot 5: Provenance Composition Bar Chart
    # ==========================================================================

    print("Generating Plot 5: 05_provenance_counts...")

    fig, ax = plt.subplots(
        figsize=(6.2, 4.6)
    )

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
        linewidth=1.1,
    )

    for b in bars:

        ax.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 8,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            fontsize=15.0,
        )

    ax.set_xticks(
        np.arange(len(counts))
    )

    ax.set_xticklabels(
        counts.index,
        rotation=25,
        ha="right"
    )

    ax.set_xlabel("Provenance Category")

    ax.set_ylabel("Clean Weighted Records")

    ax.set_ylim(
        0,
        counts.max() * 1.15
    )

    plt.tight_layout()

    save_figure(
        fig,
        "05_provenance_counts"
    )


    # ==========================================================================
    # Plot 6: Subgroup Central Estimates (Provenance & Epochs)
    # ==========================================================================

    print("Generating Plot 6: 06_subgroup_central_estimates...")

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


    # Wrap subgroup labels to prevent overlapping text.

    sel["Label"] = [
        group.replace("_", "\n")
        if kind == "Provenance"
        else kind.removeprefix("Epoch_").replace("_", "\n")
        + (
            "\n<2014"
            if group.startswith("Pre")
            else "\n≥2014"
        )
        for kind, group in zip(
            sel["Group_Type"],
            sel["Subgroup"]
        )
    ]

    fig, ax = plt.subplots(
        figsize=(10.8, 6.4)
    )

    x_pos = np.arange(len(sel))

    ax.axhspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color=COOKE_BAND_HEX,
        zorder=0,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.axhline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.5,
        zorder=1,
        label="PDG 2025 (2.508)",
    )


    # Weighted mean

    ax.errorbar(
        x_pos - 0.14,
        sel["WM"],
        yerr=sel["WM_Err"],
        fmt="s",
        color="#0072b2",
        ms=6.5,
        capsize=4.0,
        elinewidth=1.6,
        capthick=1.3,
        zorder=3,
        label="Weighted Mean",
    )


    # Median with asymmetric Gott confidence intervals

    ax.errorbar(
        x_pos + 0.14,
        sel["Median"],
        yerr=[
            sel["Med_Gott_Lower"],
            sel["Med_Gott_Upper"]
        ],
        fmt="^",
        color="#009e73",
        ms=6.5,
        capsize=4.0,
        elinewidth=1.6,
        capthick=1.3,
        zorder=3,
        label="Median (Gott CI)",
    )

    ax.set_xticks(x_pos)

    ax.set_xticklabels(
        sel["Label"],
        rotation=0,
        ha="center",
        fontsize=15.5
    )

    ax.set_ylabel(
        r"$10^5\,(\mathrm{D/H})$"
    )


    # Include the complete uncertainty intervals.

    lo = min(
        (
            sel["WM"] - sel["WM_Err"]
        ).min(),

        (
            sel["Median"] - sel["Med_Gott_Lower"]
        ).min(),

        1.9
    )

    hi = max(
        (
            sel["WM"] + sel["WM_Err"]
        ).max(),

        (
            sel["Median"] + sel["Med_Gott_Upper"]
        ).max(),

        3.2
    )

    ax.set_ylim(
        lo - 0.03,
        hi + 0.06
    )

    legend_above(
        fig,
        ax,
        ncol=2,
        top=0.84
    )

    save_figure(
        fig,
        "06_subgroup_central_estimates"
    )


    # ==========================================================================
    # Plot 7: Raw Normalised Residuals (OBS_INDIV_NEW)
    # ==========================================================================

    print("Generating Plot 7: 07_raw_residuals_OBS_INDIV_NEW...")

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(6.2, 8.2),
        sharex=True
    )

    raw_specs = [
        (
            "r_am",
            r"$r_{\mathrm{am}}$",
            "#e08e62"
        ),

        (
            "r_wm_plus",
            r"$r_{\mathrm{wm+}}$",
            "#66c2a5"
        ),

        (
            "r_wm_minus",
            r"$r_{\mathrm{wm-}}$",
            "#6baed6"
        ),

        (
            "r_med",
            r"$r_{\mathrm{med}}$",
            "#df9ec2"
        ),
    ]

    for ax, (col, tag, color) in zip(
        axes,
        raw_specs
    ):

        vals = df_res[col].dropna()

        ax.hist(
            vals[
                (vals >= RESIDUAL_MIN)
                &
                (vals <= RESIDUAL_MAX)
            ],
            bins=RESIDUAL_BINS,
            density=True,
            color=color,
            edgecolor="black",
            linewidth=1.1,
        )

        ax.axvline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.6
        )

        ax.set_ylabel("Density")

        ax.text(
            0.96,
            0.84,
            tag,
            transform=ax.transAxes,
            ha="right",
            va="top"
        )

        ax.set_xlim(
            RESIDUAL_MIN,
            RESIDUAL_MAX
        )

    axes[-1].set_xlabel(
        r"Normalised Residual ($N_\sigma$)"
    )

    plt.tight_layout()

    save_figure(
        fig,
        "07_raw_residuals_OBS_INDIV_NEW"
    )


    # ==========================================================================
    # Plot 7B: Symmetrised Normalised Residuals (OBS_INDIV_NEW)
    # ==========================================================================

    print(
        "Generating Plot 7B: "
        "07b_symmetrized_residuals_OBS_INDIV_NEW..."
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(6.2, 8.2),
        sharex=True
    )

    sym_hist_specs = [
        (
            "Sym_r_am",
            r"$r_{\mathrm{am}}$",
            "#e08e62"
        ),

        (
            "Sym_r_wm_plus",
            r"$r_{\mathrm{wm+}}$",
            "#66c2a5"
        ),

        (
            "Sym_r_wm_minus",
            r"$r_{\mathrm{wm-}}$",
            "#6baed6"
        ),

        (
            "Sym_r_med",
            r"$r_{\mathrm{med}}$",
            "#df9ec2"
        ),
    ]

    for ax, (col, tag, color) in zip(
        axes,
        sym_hist_specs
    ):

        vals = df_sym[col].dropna()

        ax.hist(
            vals[
                (vals >= RESIDUAL_MIN)
                &
                (vals <= RESIDUAL_MAX)
            ],
            bins=RESIDUAL_BINS,
            density=True,
            color=color,
            edgecolor="black",
            linewidth=1.1,
        )

        ax.axvline(
            0.0,
            color="black",
            linestyle="--",
            linewidth=1.6
        )

        ax.set_ylabel("Density")

        ax.text(
            0.96,
            0.84,
            tag,
            transform=ax.transAxes,
            ha="right",
            va="top"
        )

        ax.set_xlim(
            RESIDUAL_MIN,
            RESIDUAL_MAX
        )

    axes[-1].set_xlabel(
        r"Symmetrised Residual ($N_\sigma$)"
    )

    plt.tight_layout()

    save_figure(
        fig,
        "07b_symmetrized_residuals_OBS_INDIV_NEW"
    )


    # ==========================================================================
    # Plot 8: Symmetrised Residuals with Fitted PDF Overlays
    # ==========================================================================

    print(
        "Generating Plot 8: "
        "08_symmetrized_pdf_overlays_OBS_INDIV_NEW..."
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.0, 7.4),
        sharex=True,
        sharey=True
    )

    sym_specs = [
        (
            "Sym_r_am",
            r"$r_{\mathrm{am}}$"
        ),

        (
            "Sym_r_wm_plus",
            r"$r_{\mathrm{wm+}}$"
        ),

        (
            "Sym_r_wm_minus",
            r"$r_{\mathrm{wm-}}$"
        ),

        (
            "Sym_r_med",
            r"$r_{\mathrm{med}}$"
        ),
    ]

    x_grid = np.linspace(
        RESIDUAL_MIN,
        RESIDUAL_MAX,
        1500
    )

    for idx, (ax, (col, tag)) in enumerate(
        zip(axes.flat, sym_specs)
    ):

        vals = df_sym[col].dropna().to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            raise ValueError(f"No finite residuals available for {col}")

        counts, bin_edges = np.histogram(
            vals,
            bins=RESIDUAL_BINS
        )

        bin_widths = np.diff(bin_edges)

        # Normalise using the complete finite residual sample.
        density = counts / (vals.size * bin_widths)

        ax.bar(
            bin_edges[:-1],
            density,
            width=bin_widths,
            align="edge",
            color="#d9d9d9",
            edgecolor="black",
            linewidth=1.0,
            label="Data",
        )

        sub_fit = df_fit[
            df_fit["Residual"] == col
        ].set_index("Distribution")


        # Gaussian distribution

        ax.plot(
            x_grid,
            norm.pdf(
                x_grid,
                0,
                sub_fit.loc[
                    "Gaussian",
                    "Scale"
                ]
            ),
            color="#0072b2",
            lw=2.0,
            label="Gaussian",
        )


        # Laplace distribution

        ax.plot(
            x_grid,
            laplace.pdf(
                x_grid,
                0,
                sub_fit.loc[
                    "Laplace",
                    "Scale"
                ]
            ),
            color="#009e73",
            lw=2.0,
            ls="--",
            label="Laplace",
        )


        # Cauchy distribution

        ax.plot(
            x_grid,
            cauchy.pdf(
                x_grid,
                0,
                sub_fit.loc[
                    "Cauchy",
                    "Scale"
                ]
            ),
            color="#e69f00",
            lw=2.0,
            ls=":",
            label="Cauchy",
        )


        # Student's t distribution

        ax.plot(
            x_grid,
            student_t.pdf(
                x_grid,
                sub_fit.loc[
                    "Student-t",
                    "Nu"
                ],
                0,
                sub_fit.loc[
                    "Student-t",
                    "Scale"
                ],
            ),
            color="#d55e00",
            lw=2.0,
            ls="-.",
            label="Student-t",
        )

        ax.set_title(tag)

        ax.set_xlim(
            RESIDUAL_MIN,
            RESIDUAL_MAX
        )

        ax.set_xticks(
            [-4, -2, 0, 2, 4]
        )

    for ax in axes[1, :]:

        ax.set_xlabel(
            r"Symmetrised Residual ($N_\sigma$)"
        )

    for ax in axes[:, 0]:

        ax.set_ylabel(
            "Probability Density"
        )


    # One common legend above all four panels.

    legend_above(
        fig,
        axes[0, 0],
        ncol=5,
        top=0.90
    )

    save_figure(
        fig,
        "08_symmetrized_pdf_overlays_OBS_INDIV_NEW"
    )


    # ==========================================================================
    # Plot 9: Top Quasar Absorber Medians (OBS_INDIV_ALL, N > 10)
    # ==========================================================================

    print("Generating Plot 9: 09_absorber_medians...")

    abs_df = df_sub[
        df_sub["Group_Type"] == "Absorber_OBS_INDIV_ALL"
    ].sort_values(
        "N",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(9.6, 8.0)
    )

    y_pos = np.arange(
        len(abs_df)
    )

    ax.axvspan(
        COOKE_2014_DH - COOKE_2014_ERR,
        COOKE_2014_DH + COOKE_2014_ERR,
        color=COOKE_BAND_HEX,
        zorder=0,
        label="Cooke+2014 (2.53 ± 0.04)",
    )

    ax.axvline(
        PDG_2025_DH,
        color="black",
        linestyle="--",
        linewidth=1.5,
        zorder=1,
        label="PDG 2025 (2.508)",
    )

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
        capsize=3.5,
        elinewidth=1.5,
        capthick=1.3,
        ms=6.5,
        zorder=3,
        label="Absorber Median (Gott CI)",
    )

    ax.set_yticks(y_pos)

    ax.set_yticklabels(
        [
            f"{s} ({n})"
            for s, n in zip(
                abs_df["Subgroup"],
                abs_df["N"]
            )
        ]
    )


    # --------------------------------------------------------------------------
    # Logarithmic abundance axis
    #
    # The previous linear interval (1, 5) excluded two high historical
    # absorber medians. The logarithmic axis preserves all absorber
    # estimates and uncertainty intervals.
    # --------------------------------------------------------------------------

    ax.set_xscale("log")

    low = (
        abs_df["Median"] - abs_df["Med_Gott_Lower"]
    ).min()

    high = (
        abs_df["Median"] + abs_df["Med_Gott_Upper"]
    ).max()


    # Fall back to a linear axis if future data include non-positive bounds.

    if low <= 0:

        ax.set_xscale("linear")

        ax.set_xlim(
            low - 0.1,
            high + 0.1
        )

    else:

        lo = min(
            1.0,
            low * 0.9
        )

        hi = max(
            5.0,
            high * 1.12
        )

        ax.set_xlim(
            lo,
            hi
        )

        ticks = [
            v
            for v in (
                1,
                2,
                3,
                4,
                5,
                10,
                20,
                50,
                100
            )
            if lo <= v <= hi
        ]

        ax.set_xticks(
            ticks,
            labels=[
                str(v)
                for v in ticks
            ]
        )

        ax.minorticks_off()

    axis_note = (
        " (log scale)"
        if ax.get_xscale() == "log"
        else ""
    )

    ax.set_xlabel(
        r"Median $10^5\,(\mathrm{D/H})$"
        + axis_note
    )

    legend_above(
        fig,
        ax,
        ncol=2,
        top=0.87
    )

    save_figure(
        fig,
        "09_absorber_medians"
    )


    # ==========================================================================
    # Save Plot Metadata Log
    # ==========================================================================

    meta = {
        "total_clean_weighted": int(len(df)),

        "figures_generated": 10,

        "formats": [
            "png (300 dpi)",
            "pdf",
            "eps"
        ],

        "jaa_style_requested": True,

        "residual_histogram_normalisation":
            "density within displayed range",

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


    # ==========================================================================
    # Completion Message
    # ==========================================================================

    print("\n" + "=" * 78)

    print(
        "07_final_project_plots.py Completed Successfully "
        "(10 JAA-style figures x 3 formats)"
    )

    print("=" * 78)


# ------------------------------------------------------------------------------
# Entry Point
# ------------------------------------------------------------------------------

if __name__ == "__main__":

    main()