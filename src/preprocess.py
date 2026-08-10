"""
preprocess.py
Loads raw CICIDS2017 CSV files, cleans them, engineers/selects features,
and produces train/test splits ready for model training.

Usage:
    python src/preprocess.py --input_dir data/raw --output_dir data/processed --mode binary
    python src/preprocess.py --input_dir data/raw --output_dir data/processed --mode multiclass
"""

import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# CICIDS2017 label column is usually named " Label" (note leading space in original CSVs)
LABEL_CANDIDATES = ["Label", " Label", "label"]

# Columns that are identifiers / leak info / not useful as features
DROP_COLS = [
    "Flow ID", "Source IP", " Source IP", "Src IP",
    "Destination IP", " Destination IP", "Dst IP",
    "Timestamp", " Timestamp",
    "Source Port", " Source Port", "Src Port",
    "Destination Port", " Destination Port", "Dst Port",
    "Protocol", " Protocol",
    "SimillarHTTP", "Unnamed: 0",
]


def find_label_col(df: pd.DataFrame) -> str:
    for c in LABEL_CANDIDATES:
        if c in df.columns:
            return c
    raise ValueError(f"Could not find label column. Columns present: {list(df.columns)[:10]}...")


def load_all_csvs(input_dir: str) -> pd.DataFrame:
    csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {input_dir}. "
            "Download CICIDS2017 CSVs (MachineLearningCSV.zip) from the official UNB source "
            "and place them here."
        )
    print(f"Found {len(csv_files)} CSV files. Loading...")
    dfs = []
    for f in csv_files:
        print(f"  loading {os.path.basename(f)}")
        df = pd.read_csv(f, low_memory=False, encoding="latin1")
        df.columns = df.columns.str.strip()  # strip stray whitespace in headers
        dfs.append(df)
    # Fix known mojibake: original CSVs use an en-dash in "Web Attack – X" labels
    # that gets mangled to "ï¿½" when read as latin1. Normalize it here.
    full = pd.concat(dfs, ignore_index=True)
    print(f"Combined shape: {full.shape}")
    return full


def fix_label_encoding(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    df = df.copy()
    df[label_col] = (
        df[label_col]
        .astype(str)
        .str.replace("\ufffd", "-", regex=False)  # mojibake replacement char -> plain hyphen
        .str.strip()
    )
    return df


def clean(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    df = df.copy()
    # Drop identifier / leakage columns if present
    for c in DROP_COLS:
        c_stripped = c.strip()
        if c_stripped in df.columns:
            df = df.drop(columns=[c_stripped])

    # Replace inf values, drop rows with NaN (common issue in CICIDS2017 flow stats)
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df)} rows with NaN/Inf ({len(df)} remaining)")

    # Drop exact duplicate rows (CICIDS2017 has known duplicates across files)
    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df)} duplicate rows ({len(df)} remaining)")

    return df


def make_labels(df: pd.DataFrame, label_col: str, mode: str, model_dir: str):
    if mode == "binary":
        y = (df[label_col].astype(str).str.strip() != "BENIGN").astype(int)
        classes = {0: "BENIGN", 1: "ATTACK"}
    else:
        le = LabelEncoder()
        y = le.fit_transform(df[label_col].astype(str).str.strip())
        classes = {i: c for i, c in enumerate(le.classes_)}
        joblib.dump(le, os.path.join(model_dir, "label_encoder.pkl"))
    return y, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/raw")
    ap.add_argument("--output_dir", default="data/processed")
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--sample_frac", type=float, default=1.0,
                     help="Use <1.0 to subsample for faster iteration during development")
    args = ap.parse_args()

    # Keep binary and multiclass runs fully separate so re-running one mode
    # never clobbers the other's processed data or trained models.
    output_dir = os.path.join(args.output_dir, args.mode)
    model_dir = os.path.join("models", args.mode)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    args.output_dir = output_dir  # downstream code in this function uses args.output_dir

    df = load_all_csvs(args.input_dir)
    label_col = find_label_col(df)
    df = fix_label_encoding(df, label_col)

    # Warn about classes too rare for a reliable stratified test split.
    # Note this explicitly in your thesis methodology/limitations section.
    counts = df[label_col].value_counts()
    rare = counts[counts < 50]
    if len(rare) > 0 and args.mode == "multiclass":
        print("\n[WARNING] The following classes have <50 samples total, meaning the")
        print("test split will contain very few (often 0-2) examples per class.")
        print("Any per-class F1/precision/recall for these will not be statistically")
        print("reliable - report this as a known dataset limitation, not a model failure:")
        for label, count in rare.items():
            print(f"    {label}: {count} samples")
        print()

    if args.sample_frac < 1.0:
        df = df.sample(frac=args.sample_frac, random_state=42)
        print(f"Subsampled to {len(df)} rows for development speed")

    df = clean(df, label_col)
    y, classes = make_labels(df, label_col, args.mode, model_dir)
    X = df.drop(columns=[label_col])

    # Keep only numeric feature columns
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(model_dir, "feature_names.pkl"))
    joblib.dump(classes, os.path.join(model_dir, "class_mapping.pkl"))

    np.save(os.path.join(args.output_dir, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(args.output_dir, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(args.output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.output_dir, "y_test.npy"), y_test)

    print("\n--- Preprocessing complete ---")
    print(f"Mode: {args.mode}")
    print(f"Features: {len(feature_names)}")
    print(f"Train samples: {X_train_scaled.shape[0]}, Test samples: {X_test_scaled.shape[0]}")
    print(f"Class distribution (train): {pd.Series(y_train).value_counts().to_dict()}")
    print(f"Class mapping: {classes}")


if __name__ == "__main__":
    main()
