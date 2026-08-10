"""
preprocess_nslkdd.py
Preprocesses the NSL-KDD dataset, adapting the same overall pipeline design
used for CICIDS2017 (mode-specific binary/multiclass output, stratified
handling, rare-class warnings) to NSL-KDD's different structure:
  - 41 features instead of 77 (no flow-level packet statistics)
  - 3 categorical features (protocol_type, service, flag) requiring
    one-hot encoding, rather than being dropped as identifiers
  - A pre-defined train/test split (KDDTrain+.txt / KDDTest+.txt) used
    as-is, rather than our own 80/20 split, since this is the field-
    standard split most prior NSL-KDD literature reports against
  - A 5-class attack taxonomy (Normal, DoS, Probe, R2L, U2R) built from
    ~40 specific attack-name labels via a standard category mapping

Usage:
    python evaluation/preprocess_nslkdd.py --input_dir data/raw_nslkdd \
        --output_dir data/processed_nslkdd --mode binary
    python evaluation/preprocess_nslkdd.py --input_dir data/raw_nslkdd \
        --output_dir data/processed_nslkdd --mode multiclass
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level",
]

# Standard NSL-KDD attack-name -> 5-class category mapping, consistent with
# the taxonomy established in Tavallaee et al. (2009) and used throughout
# subsequent NSL-KDD literature.
CATEGORY_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "mailbomb": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def load_split(path):
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES)
    # Strip any trailing '.' some NSL-KDD distributions include on labels
    df["label"] = df["label"].astype(str).str.strip().str.rstrip(".")
    return df


def map_categories(df):
    df = df.copy()
    unmapped = set(df["label"].unique()) - set(CATEGORY_MAP.keys())
    if unmapped:
        print(f"[WARNING] Unmapped label(s) found, categorizing as 'Unknown': {unmapped}")
        for label in unmapped:
            CATEGORY_MAP[label] = "Unknown"
    df["category"] = df["label"].map(CATEGORY_MAP)
    return df


def one_hot_align(train_df, test_df, categorical_cols):
    """One-hot encodes categorical columns, then aligns train/test columns
    so both have identical feature sets even if a rare category (e.g. a
    service type) appears in only one split."""
    combined = pd.concat([train_df, test_df], keys=["train", "test"])
    encoded = pd.get_dummies(combined, columns=categorical_cols)
    train_encoded = encoded.xs("train")
    test_encoded = encoded.xs("test")
    return train_encoded, test_encoded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", default="data/raw_nslkdd",
                     help="Directory containing KDDTrain+.txt and KDDTest+.txt")
    ap.add_argument("--output_dir", default="data/processed_nslkdd")
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    args = ap.parse_args()

    output_dir = os.path.join(args.output_dir, args.mode)
    model_dir = os.path.join("models_nslkdd", args.mode)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    train_path = os.path.join(args.input_dir, "KDDTrain+.txt")
    test_path = os.path.join(args.input_dir, "KDDTest+.txt")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Expected KDDTrain+.txt and KDDTest+.txt in {args.input_dir}. "
            "Download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html "
            "and place both files there."
        )

    print("Loading NSL-KDD train/test splits...")
    train_df = load_split(train_path)
    test_df = load_split(test_path)
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    train_df = map_categories(train_df)
    test_df = map_categories(test_df)

    # Rare-class warning, same principle as the CICIDS2017 pipeline
    print("\nClass distribution (train, 5-category):")
    counts = train_df["category"].value_counts()
    print(counts)
    rare = counts[counts < 50]
    if len(rare) > 0:
        print(f"\n[WARNING] Categories with <50 training samples: {dict(rare)}")

    categorical_cols = ["protocol_type", "service", "flag"]
    drop_cols = ["label", "category", "difficulty_level"]

    train_features = train_df.drop(columns=drop_cols)
    test_features = test_df.drop(columns=drop_cols)
    train_features, test_features = one_hot_align(train_features, test_features, categorical_cols)

    if args.mode == "binary":
        y_train = (train_df["category"] != "Normal").astype(int).values
        y_test = (test_df["category"] != "Normal").astype(int).values
        classes = {0: "Normal", 1: "Attack"}
    else:
        le = LabelEncoder()
        y_train = le.fit_transform(train_df["category"])
        y_test = le.transform(test_df["category"])
        classes = {i: c for i, c in enumerate(le.classes_)}
        joblib.dump(le, os.path.join(model_dir, "label_encoder.pkl"))

    feature_names = list(train_features.columns)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(train_features.values.astype(float))
    X_test_scaled = scaler.transform(test_features.values.astype(float))

    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(feature_names, os.path.join(model_dir, "feature_names.pkl"))
    joblib.dump(classes, os.path.join(model_dir, "class_mapping.pkl"))

    np.save(os.path.join(output_dir, "X_train.npy"), X_train_scaled)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test_scaled)
    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)

    print(f"\n--- Preprocessing complete ({args.mode} mode) ---")
    print(f"Features: {len(feature_names)} (after one-hot encoding)")
    print(f"Train: {X_train_scaled.shape[0]} samples, Test: {X_test_scaled.shape[0]} samples")
    print(f"Class mapping: {classes}")


if __name__ == "__main__":
    main()