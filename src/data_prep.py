"""
data_prep.py — Data cleaning and feature engineering for Crop Yield Prediction.

This script loads the raw crop yield CSV, applies cleaning and feature engineering,
and saves the processed dataset to data/processed/crop_yield_cleaned.csv.

Cleaning steps:
  1. Strip whitespace from categorical columns
  2. Filter to top 8 crops by frequency for manageable scope
  3. Remove rows with zero yield (no meaningful prediction target)
  4. Cap outliers at the 99th percentile per crop
  5. Sanity-check Yield ≈ Production / Area and flag mismatches
  6. Label-encode categorical features (Crop, Season, State)
  7. Log-transform skewed numeric features (Area, Production, Fertilizer, Pesticide)
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "crop_yield.csv")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "crop_yield_cleaned.csv")
ENCODERS_PATH = os.path.join(PROJECT_ROOT, "models", "label_encoders.pkl")

# Top 8 crops by row count — covers diverse crop types (cereals, pulses,
# oilseeds, cash crops) while keeping enough data per group for robust modeling.
TOP_CROPS = [
    "Rice", "Maize", "Moong(Green Gram)", "Urad",
    "Groundnut", "Sesamum", "Potato", "Sugarcane",
]


def load_raw_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and print basic diagnostics."""
    df = pd.read_csv(path)
    print(f"[load] Shape: {df.shape}")
    print(f"[load] Columns: {list(df.columns)}")
    print(f"[load] Dtypes:\n{df.dtypes}")
    print(f"[load] Null counts:\n{df.isnull().sum()}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply cleaning transformations:
      - Strip whitespace from string columns
      - Filter to top crops
      - Remove zero-yield rows
      - Cap outliers per crop at the 99th percentile
    """
    df = df.copy()

    # 1. Strip whitespace from categorical columns (Season has trailing spaces)
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].str.strip()
    print(f"[clean] After stripping whitespace: {df.shape}")

    # 2. Filter to top 8 crops
    df = df[df["Crop"].isin(TOP_CROPS)].reset_index(drop=True)
    print(f"[clean] After filtering to top {len(TOP_CROPS)} crops: {df.shape}")

    # 3. Remove rows where Yield is zero or negative — can't predict "no harvest"
    df = df[df["Yield"] > 0].reset_index(drop=True)
    print(f"[clean] After removing zero/negative yield: {df.shape}")

    # 4. Cap yield outliers at the 99th percentile *per crop*
    #    (Different crops have vastly different yield scales, so global capping
    #    would distort low-yield crops like Sesamum)
    p99_per_crop = df.groupby("Crop")["Yield"].quantile(0.99)
    df["Yield_cap"] = df["Crop"].map(p99_per_crop)
    df["Yield"] = df[["Yield", "Yield_cap"]].min(axis=1)
    df.drop(columns=["Yield_cap"], inplace=True)
    print(f"[clean] After capping yield outliers at p99 per crop: {df.shape}")

    return df


def add_yield_check(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a sanity-check column comparing Yield to Production/Area.
    Flags rows where the ratio diverges by more than 10%.
    """
    df = df.copy()

    # Avoid division by zero
    df["Yield_Computed"] = np.where(
        df["Area"] > 0,
        df["Production"] / df["Area"],
        np.nan,
    )

    # Relative difference: |Yield - Computed| / Yield
    df["Yield_Mismatch"] = np.where(
        (df["Yield_Computed"].notna()) & (df["Yield"] > 0),
        np.abs(df["Yield"] - df["Yield_Computed"]) / df["Yield"],
        np.nan,
    )

    mismatch_count = (df["Yield_Mismatch"] > 0.10).sum()
    total_valid = df["Yield_Mismatch"].notna().sum()
    print(f"[check] Yield mismatches (>10% off): {mismatch_count} / {total_valid} rows")

    # Drop helper columns — they were for diagnostics only
    df.drop(columns=["Yield_Computed", "Yield_Mismatch"], inplace=True)

    return df


def encode_and_engineer(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Feature engineering:
      - Label-encode Crop, Season, State
      - Log-transform skewed features (Area, Production, Fertilizer, Pesticide)

    Returns:
        (processed DataFrame, dict of label encoder mappings)
    """
    df = df.copy()
    encoders = {}

    # Label-encode categorical columns
    # We store the mapping so the Streamlit app can decode/encode user inputs.
    for col in ["Crop", "Season", "State"]:
        categories = sorted(df[col].unique())
        cat_to_int = {cat: i for i, cat in enumerate(categories)}
        encoders[col] = cat_to_int
        df[f"{col}_encoded"] = df[col].map(cat_to_int)
        print(f"[encode] {col}: {len(categories)} categories")

    # Log-transform heavily right-skewed numeric features
    # Adding 1 to avoid log(0); these features have minimum values > 0 after cleaning
    # but some could be very small.
    for col in ["Area", "Production", "Fertilizer", "Pesticide"]:
        df[f"{col}_log"] = np.log1p(df[col])
        print(f"[engineer] Log-transformed {col} -> {col}_log")

    return df, encoders


def save_processed(df: pd.DataFrame, encoders: dict) -> None:
    """Save cleaned data and label encoders."""
    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(ENCODERS_PATH), exist_ok=True)

    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"[save] Cleaned data saved to {PROCESSED_DATA_PATH}")

    joblib.dump(encoders, ENCODERS_PATH)
    print(f"[save] Label encoders saved to {ENCODERS_PATH}")


def main():
    """Run the full data preparation pipeline."""
    print("=" * 60)
    print("CROP YIELD PREDICTION -- DATA PREPARATION")
    print("=" * 60)

    # Load
    df = load_raw_data()

    # Clean
    df = clean_data(df)

    # Sanity check
    df = add_yield_check(df)

    # Feature engineering
    df, encoders = encode_and_engineer(df)

    # Summary
    print("\n[summary] Final dataset:")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Crops: {sorted(df['Crop'].unique())}")
    print(f"  Year range: {df['Crop_Year'].min()} - {df['Crop_Year'].max()}")
    print(f"  Yield stats:\n{df['Yield'].describe()}")

    # Save
    save_processed(df, encoders)

    print("\n[OK] Data preparation complete.")


if __name__ == "__main__":
    main()
