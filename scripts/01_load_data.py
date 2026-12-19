"""
================================================================================
Primordial Deuterium Meta-Analysis Project

File    : scripts/01_load_data.py
Purpose : Load, audit, validate, and clean the Primordial Deuterium Master
          Database without modifying the raw file. Standardizes columns,
          parses dates, preserves asymmetric uncertainties, logs all
          exclusions (limits, zero/missing uncertainties), flags
          exact/potential duplicates and repeated absorber systems,
          separates provenance categories, and exports validated datasets,
          bibliography, and audit tables.
================================================================================
"""

import json
import os
import sys
import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Configuration & Directory Setup (Relative to project root)
# ------------------------------------------------------------------------------

RAW_FILE = os.path.join(
    "data", "raw", "Primordial_Deuterium_Master_Database_with_Bibliography.csv"
)

DIRS = [
    os.path.join("data", "processed"),
    os.path.join("data", "excluded"),
    "tables",
    "logs",
]

for d in DIRS:
    os.makedirs(d, exist_ok=True)


def parse_publication_year(date_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """
    Parse 'YYYY/MM' strings into integer year and fractional decimal year.
    Entries with month '00' (unknown month) are assigned mid-year (YYYY + 0.5)
    for plotting while preserving the exact integer year and raw string.
    """

    parts = (
        date_series.astype("string")
        .str.strip()
        .str.split("/", n=1, expand=True)
        .reindex(columns=[0, 1])
    )

    year_text = parts[0].astype("string")

    year = pd.to_numeric(
        year_text.where(year_text.str.fullmatch(r"\d{4}", na=False)),
        errors="coerce"
    ).astype("Int64")

    month = pd.to_numeric(
        parts[1],
        errors="coerce"
    ).fillna(0).astype(float)

    frac_year = year.astype(float) + np.where(
        (month >= 1) & (month <= 12),
        (month - 0.5) / 12.0,
        0.5
    )

    return year, pd.Series(frac_year, index=date_series.index)


def main() -> None:

    print("=" * 78)
    print("01_load_data.py : Primordial Deuterium Database Audit & Cleaning")
    print("=" * 78)

    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(
            f"Raw dataset not found at '{RAW_FILE}'. "
            "Run this script from the project root directory."
        )

    # 1. Load raw dataset without modifying it

    df_raw = pd.read_csv(RAW_FILE)

    print(f"Loaded raw CSV: {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")

    # Separate DATA and BIBLIOGRAPHY records

    df_bib = df_raw[df_raw["record_type"] == "BIBLIOGRAPHY"].copy()

    df_bib = df_bib[
        ["bibliography_key", "bibliography_reference"]
    ].dropna(how="all")

    df_bib.to_csv(
        os.path.join("data", "processed", "bibliography.csv"),
        index=False
    )

    df = df_raw[
        df_raw["record_type"] == "DATA"
    ].copy().reset_index(drop=True)

    df.insert(0, "raw_row_id", df.index)

    n_data_total = len(df)

    print(f"DATA records : {n_data_total}")
    print(f"BIBLIOGRAPHY records: {len(df_bib)}")

    # 2. Standardize column names & preserve original values

    df = df.rename(
        columns={
            "value_DH_x1e5": "y_D",
            "plus_error_x1e5": "sigma_plus_raw",
            "minus_error_x1e5": "sigma_minus_raw",
            "absorber redshift": "absorber_redshift",
            "Notes": "notes",
        }
    )

    # Parse publication dates

    df["year"], df["frac_year"] = parse_publication_year(
        df["publication_date"]
    )

    # Ensure numeric types for abundance and uncertainties

    for col in ["y_D", "sigma_plus_raw", "sigma_minus_raw"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Symmetric mean uncertainty (for inverse-variance weighting comparability)
    # Asymmetric values are preserved in sigma_plus_raw and sigma_minus_raw.

    df["sigma_sym"] = 0.5 * (
        df["sigma_plus_raw"] + df["sigma_minus_raw"]
    )

    df["is_asymmetric"] = (
        df["sigma_plus_raw"] != df["sigma_minus_raw"]
    )

    # 3. Identify exclusion flags (without silent removal)

    notes_str = df["notes"].fillna("").astype(str)

    df["is_limit"] = notes_str.str.contains(
        "limit", case=False, regex=False
    )

    df["is_missing_val"] = (
        df["y_D"].isna() | (df["y_D"] <= 0)
    )

    df["is_missing_err"] = (
        df["sigma_plus_raw"].isna() |
        df["sigma_minus_raw"].isna()
    )

    df["is_neg_err"] = (
        (df["sigma_plus_raw"] < 0) |
        (df["sigma_minus_raw"] < 0)
    )

    df["is_zero_err"] = (
        (df["sigma_plus_raw"] == 0) &
        (df["sigma_minus_raw"] == 0)
    )

    df["is_one_sided_zero_err"] = (
        (df["sigma_plus_raw"] == 0) ^
        (df["sigma_minus_raw"] == 0)
    )

    # Usability flags

    # Unweighted (AM / Median): valid y_D and NOT a limit

    df["usable_unweighted"] = (
        (~df["is_missing_val"]) &
        (~df["is_limit"])
    )

    # Weighted / Residual: usable_unweighted AND strictly positive symmetric error

    df["usable_weighted"] = (
        df["usable_unweighted"] &
        (~df["is_missing_err"]) &
        (~df["is_neg_err"]) &
        (~df["is_zero_err"]) &
        (df["sigma_sym"] > 0)
    )

    # Assign explicit exclusion reason for records not usable in weighted/residual analysis

    reasons = []

    for _, row in df.iterrows():

        r_list = []

        if row["is_missing_val"]:
            r_list.append("missing_or_nonpositive_value")

        if row["is_limit"]:
            r_list.append("upper_or_lower_limit")

        if row["is_missing_err"]:
            r_list.append("missing_uncertainty")

        if row["is_neg_err"]:
            r_list.append("negative_uncertainty")

        if row["is_zero_err"]:
            r_list.append("zero_uncertainty")

        reasons.append("; ".join(r_list) if r_list else "")

    df["exclusion_reason"] = reasons

    # 4. Flag exact & potential duplicates (retained and documented, not deleted)

    dup_subset = [
        "bibcode",
        "category",
        "y_D",
        "absorber_system_canonical"
    ]

    df["is_exact_subset_dup"] = df.duplicated(
        subset=dup_subset, keep=False
    )

    # Provenance group tags

    df["is_new"] = df["category"].astype("string").str.endswith("_NEW")

    df["is_obs"] = df["category"].astype("string").str.startswith("OBS_")

    df["is_bbn"] = df["category"].astype("string").str.startswith("BBN_")

    # Sort chronologically by fractional year, then bibcode

    df = df.sort_values(
        ["frac_year", "bibcode", "raw_row_id"]
    ).reset_index(drop=True)

    # 5. Partition into clean (weighted-usable), unweighted-only, and excluded

    df_clean_weighted = df[df["usable_weighted"]].copy()

    df_clean_unweighted = df[df["usable_unweighted"]].copy()

    df_excluded = df[~df["usable_weighted"]].copy()

    df_duplicates = df[df["is_exact_subset_dup"]].copy()

    # Provenance-specific clean subsets (for downstream scripts 02–07)

    df_obs_indiv_new = df_clean_weighted[
        df_clean_weighted["category"] == "OBS_INDIV_NEW"
    ].copy()

    df_obs_comp_new = df_clean_weighted[
        df_clean_weighted["category"] == "OBS_COMP_NEW"
    ].copy()

    df_bbn_pred_new = df_clean_weighted[
        df_clean_weighted["category"] == "BBN_PRED_NEW"
    ].copy()

    # 6. Export datasets

    df.to_csv(
        os.path.join("data", "processed", "deuterium_all_annotated.csv"),
        index=False,
    )

    df_clean_weighted.to_csv(
        os.path.join("data", "processed", "deuterium_cleaned_weighted.csv"),
        index=False,
    )

    df_clean_unweighted.to_csv(
        os.path.join("data", "processed", "deuterium_cleaned_unweighted.csv"),
        index=False,
    )

    df_obs_indiv_new.to_csv(
        os.path.join("data", "processed", "deuterium_obs_indiv_new.csv"),
        index=False,
    )

    df_obs_comp_new.to_csv(
        os.path.join("data", "processed", "deuterium_obs_comp_new.csv"),
        index=False,
    )

    df_bbn_pred_new.to_csv(
        os.path.join("data", "processed", "deuterium_bbn_pred_new.csv"),
        index=False,
    )

    df_excluded.to_csv(
        os.path.join("data", "excluded", "excluded_measurements.csv"),
        index=False,
    )

    df_duplicates.to_csv(
        os.path.join("data", "excluded", "potential_duplicates.csv"),
        index=False,
    )

    # 7. Provenance summary table & validation report

    cat_summary = (
        df.groupby("category")
        .agg(
            total_rows=("raw_row_id", "count"),
            limits=("is_limit", "sum"),
            zero_error=("is_zero_err", "sum"),
            asymmetric_err=("is_asymmetric", "sum"),
            usable_unweighted=("usable_unweighted", "sum"),
            usable_weighted=("usable_weighted", "sum"),
        )
        .reset_index()
    )

    cat_summary.to_csv(
        os.path.join("tables", "01_provenance_audit_summary.csv"),
        index=False
    )

    # Consistency check

    assert len(df_clean_weighted) + len(df_excluded) == n_data_total, (
        "Accounting mismatch between clean weighted and excluded rows!"
    )

    audit_log = {
        "python_version": sys.version.split(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "raw_total_rows": int(len(df_raw)),
        "bibliography_rows": int(len(df_bib)),
        "data_rows": int(n_data_total),
        "usable_unweighted_rows": int(len(df_clean_unweighted)),
        "usable_weighted_rows": int(len(df_clean_weighted)),
        "excluded_from_weighted_rows": int(len(df_excluded)),
        "limit_rows": int(df["is_limit"].sum()),
        "zero_error_rows": int(df["is_zero_err"].sum()),
        "asymmetric_error_rows_all": int(df["is_asymmetric"].sum()),
        "exact_subset_duplicate_rows": int(len(df_duplicates)),
        "year_min": int(df["year"].min()) if df["year"].notna().any() else None,
        "year_max": int(df["year"].max()) if df["year"].notna().any() else None,
        "clean_weighted_by_category": {
            k: int(v)
            for k, v in df_clean_weighted["category"].value_counts().items()
        },
    }

    with open(
        os.path.join("logs", "01_cleaning_log.json"),
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(audit_log, f, indent=4)

    print("\n" + "-" * 78)
    print("PROVENANCE & CLEANING SUMMARY")
    print("-" * 78)

    print(cat_summary.to_string(index=False))

    print("-" * 78)

    print(f"Total DATA rows : {n_data_total}")
    print(f"Usable (Unweighted AM/Med) : {len(df_clean_unweighted)}")
    print(f"Usable (Weighted/Residuals) : {len(df_clean_weighted)}")
    print(f"Excluded (from Weighted) : {len(df_excluded)}")
    print(f"Primary OBS_INDIV_NEW clean : {len(df_obs_indiv_new)}")
    print(f"Primary OBS_COMP_NEW clean : {len(df_obs_comp_new)}")
    print(f"Primary BBN_PRED_NEW clean : {len(df_bbn_pred_new)}")

    print("=" * 78)
    print("01_load_data.py Completed Successfully")
    print("=" * 78)


if __name__ == "__main__":
    main()