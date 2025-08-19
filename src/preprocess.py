from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, List
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

def clean_target(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Make sure target column is numeric 0/1.
    - Accepts patterns like "- 50000", "50000+", ">50K", "<=50K", "yes/no", "0/1", etc.
    - Strips spaces and trailing punctuation.
    Raises ValueError if unseen values remain.
    """
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not in dataframe")

    s = df[target]

    # Numeric straight-through
    if pd.api.types.is_numeric_dtype(s):
        df[target] = s.round().astype(int)
        return df

    # Normalize strings
    clean = (s.astype(str)
               .str.strip()
               .str.replace(r"[.,]", "", regex=True)
               .str.lower())

    # Direct replacements for the common HW format
    mapping = {
        "- 50000": 0, "-50000": 0, "<=50000": 0, "<=50k": 0, "<50k": 0, "-50k": 0,
        "50000+": 1, "+50000": 1, ">=50000": 1, ">=50k": 1, ">50k": 1, "50k+": 1,
        "yes": 1, "no": 0,
        "1": 1, "0": 0,
        "true": 1, "false": 0
    }
    mapped = clean.replace(mapping).astype(object)

    # Coerce to numeric and validate
    mapped_num = pd.to_numeric(mapped, errors="coerce")
    if mapped_num.isna().any():
        bad = clean[mapped_num.isna()].value_counts().head(12)
        raise ValueError("Unrecognized target values; please extend mapping. Top unseen values:\n" + bad.to_string())

    df[target] = mapped_num.round().astype(int)
    return df

def detect_column_types(df: pd.DataFrame, target: str, cfg) -> Dict[str, List[str]]:
    X = df.drop(columns=[target])
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    # Treat small-range integer-like columns as categorical
    small_int_as_cat = []
    for c in list(num_cols):
        if pd.api.types.is_integer_dtype(X[c]) and X[c].nunique() <= cfg.numeric_as_categorical_max_unique:
            small_int_as_cat.append(c)
    num_cols = [c for c in num_cols if c not in small_int_as_cat]

    cat_cols = [c for c in X.columns if c not in num_cols]
    low_card = [c for c in cat_cols if X[c].nunique(dropna=True) <= cfg.low_cardinality_max_unique]
    high_card = [c for c in cat_cols if X[c].nunique(dropna=True) >= cfg.high_cardinality_min_unique]
    return {"numeric": num_cols, "cat_low": low_card, "cat_high": high_card}

def build_preprocessor(cat_low, cat_high, numeric) -> ColumnTransformer:
    """
    Returns a ColumnTransformer with placeholders:
      - 'ohe' for low-card categorical (OneHotEncoder)
      - 'target' for high-card categorical (replaced by TargetEncoder in train.py)
      - 'num' for numeric (StandardScaler)
    Imputation is added in train.py to keep this function simple.
    """
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    num = StandardScaler(with_mean=True, with_std=True)
    transformers = []
    if cat_low:
        transformers.append(("ohe", ohe, cat_low))
    if cat_high:
        transformers.append(("target", "passthrough", cat_high))
    if numeric:
        transformers.append(("num", num, numeric))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)

def split_data(df: pd.DataFrame, target: str, test_size: float, random_state: int, stratify: bool=True):
    X = df.drop(columns=[target])
    y = df[target]
    strat = y if stratify else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)
