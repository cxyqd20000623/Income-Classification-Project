#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EDA script with CLI.
Saves PNGs/CSVs to --out_dir instead of showing plots.
Uses only matplotlib (no seaborn) for portability.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional, List
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------
# Small helpers
# -------------------------------
def _ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def _maybe_sample(df: pd.DataFrame, n: Optional[int], random_state: int = 42) -> pd.DataFrame:
    if n is None or n <= 0 or n >= len(df):
        return df
    return df.sample(n=n, random_state=random_state)

def _infer_target_from_config(config_path: Optional[str]) -> Optional[str]:
    if not config_path:
        return None
    try:
        import yaml  # optional
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        # common keys
        for k in ["target_column", "target", "label_col"]:
            if k in cfg and cfg[k]:
                return cfg[k]
    except Exception:
        pass
    return None

# -------------------------------
# Plots
# -------------------------------
def save_missingness(df: pd.DataFrame, out_dir: Path) -> None:
    miss = df.isna().sum().sort_values(ascending=False)
    if (miss > 0).any():
        plt.figure(figsize=(10, max(3, 0.2 * len(miss))))
        plt.barh(miss.index, miss.values)
        plt.xlabel("Missing count")
        plt.tight_layout()
        plt.savefig(out_dir / "eda_missingness.png", dpi=150)
        plt.close()

        (miss.to_frame("missing_count")
             .assign(missing_rate=lambda t: t["missing_count"] / len(df))
             .to_csv(out_dir / "eda_missingness.csv"))
    else:
        # write an empty file to indicate no missing
        (out_dir / "eda_missingness_NONE.txt").write_text("No missing values detected.\n", encoding="utf-8")

def save_target_distribution(df: pd.DataFrame, target: str, out_dir: Path) -> None:
    if target not in df.columns:
        return
    counts = df[target].value_counts(dropna=False).sort_index()
    plt.figure(figsize=(6,4))
    plt.bar([str(k) for k in counts.index], counts.values)
    plt.title(f"Target distribution: {target}")
    plt.xlabel(target)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_dir / f"eda_target_{target}.png", dpi=150)
    plt.close()
    counts.to_csv(out_dir / f"eda_target_{target}.csv")

def save_numeric_histograms(df: pd.DataFrame, out_dir: Path, bins: int = 30, per_file: bool = True) -> None:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return
    if per_file:
        for c in num_cols:
            data = df[c].dropna().to_numpy()
            plt.figure(figsize=(6,4))
            plt.hist(data, bins=bins)
            plt.title(f"Histogram: {c}")
            plt.xlabel(c)
            plt.ylabel("count")
            plt.tight_layout()
            plt.savefig(out_dir / f"eda_hist_{c}.png", dpi=150)
            plt.close()
    else:
        # grid into one image (if there are many, this can be huge)
        k = len(num_cols)
        ncol = 3
        nrow = int(np.ceil(k / ncol))
        plt.figure(figsize=(ncol*4, nrow*3))
        for i, c in enumerate(num_cols, 1):
            ax = plt.subplot(nrow, ncol, i)
            ax.hist(df[c].dropna().to_numpy(), bins=bins)
            ax.set_title(c, fontsize=9)
        plt.tight_layout()
        plt.savefig(out_dir / "eda_hist_numeric_grid.png", dpi=150)
        plt.close()

def save_correlation_heatmap(df: pd.DataFrame, out_dir: Path, max_features: int = 40) -> None:
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] == 0:
        return
    # If too many numeric features, take top-variance subset for readability
    if num_df.shape[1] > max_features:
        variances = num_df.var().sort_values(ascending=False)
        keep = variances.index[:max_features].tolist()
        num_df = num_df[keep]
    corr = num_df.corr(numeric_only=True)
    plt.figure(figsize=(max(6, 0.35 * corr.shape[1]), max(5, 0.35 * corr.shape[0])))
    plt.imshow(corr, interpolation="nearest")
    plt.colorbar()
    plt.xticks(range(corr.shape[1]), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(corr.shape[0]), corr.index, fontsize=7)
    plt.title("Correlation heatmap (numerics)")
    plt.tight_layout()
    plt.savefig(out_dir / "eda_corr_heatmap.png", dpi=150)
    plt.close()
    corr.to_csv(out_dir / "eda_corr_matrix.csv")

def save_categorical_bars(df: pd.DataFrame, out_dir: Path, target: Optional[str], max_cat: int = 30, top_k: int = 20) -> None:
    # Object / category columns
    cat_cols = [c for c in df.columns if c not in df.select_dtypes(include=[np.number]).columns]
    for c in cat_cols:
        vc = df[c].astype(str).value_counts(dropna=False)
        if len(vc) > max_cat:
            vc = vc.iloc[:max_cat]
        # Overall counts
        plt.figure(figsize=(max(6, 0.25 * len(vc)), 4))
        plt.bar(vc.index.astype(str), vc.values)
        plt.title(f"Counts: {c}")
        plt.xticks(rotation=90, fontsize=7)
        plt.tight_layout()
        plt.savefig(out_dir / f"eda_cat_counts_{c}.png", dpi=150)
        plt.close()
        vc.to_csv(out_dir / f"eda_cat_counts_{c}.csv")

        # If target present & binary-like, plot positive rate by top categories
        if target and target in df.columns:
            try:
                # pick top_k categories by count
                topcats = df[c].astype(str).value_counts().index[:top_k]
                sub = df[df[c].astype(str).isin(topcats)].copy()
                # attempt to coerce target to numeric (in case of '0/1' strings)
                y = pd.to_numeric(sub[target], errors="coerce")
                grp = sub.groupby(c)[target].mean(numeric_only=True)
                grp = grp.sort_values(ascending=False)
                plt.figure(figsize=(max(6, 0.25 * len(grp)), 4))
                plt.bar(grp.index.astype(str), grp.values)
                plt.title(f"Positive rate by {c} (target={target})")
                plt.xticks(rotation=90, fontsize=7)
                plt.tight_layout()
                plt.savefig(out_dir / f"eda_cat_posrate_{c}.png", dpi=150)
                plt.close()
                grp.to_csv(out_dir / f"eda_cat_posrate_{c}.csv")
            except Exception:
                # skip if target not numeric
                pass

def save_basic_summary(df: pd.DataFrame, out_dir: Path) -> None:
    # Shapes & dtypes
    info = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()}
    }
    Path(out_dir / "eda_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    # describe numerics
    desc = df.describe(include=[np.number])
    desc.to_csv(out_dir / "eda_describe_numeric.csv")
    # describe objects
    desc_obj = df.describe(include=["object"])
    desc_obj.to_csv(out_dir / "eda_describe_object.csv")

# -------------------------------
# Main
# -------------------------------
def main():
    p = argparse.ArgumentParser(description="Run EDA and save outputs to --out_dir")
    p.add_argument("--data", required=True, help="Path to CSV (e.g., data/dataset.csv)")
    p.add_argument("--out_dir", required=True, help="Where to save EDA outputs (e.g., artifacts)")
    p.add_argument("--config", default=None, help="Optional config.yaml to infer target_column")
    p.add_argument("--target", default=None, help="Target column name (overrides --config)")
    p.add_argument("--sample", type=int, default=None, help="Random sample size for very large CSVs")
    p.add_argument("--bins", type=int, default=30)
    p.add_argument("--max_cat", type=int, default=30, help="Max categories per plot")
    p.add_argument("--top_k", type=int, default=20, help="Top-K categories for pos-rate plots")
    p.add_argument("--grid_hist", action="store_true", help="Put numeric histograms into a single grid image")
    args = p.parse_args()

    out_dir = _ensure_dir(args.out_dir)

    # Load data
    df = pd.read_csv(args.data)
    df = _maybe_sample(df, args.sample)

    # Determine target
    target = args.target or _infer_target_from_config(args.config)
    # If no target is found, try common defaults
    if target is None:
        for cand in ["label", "income_gt_50k", "income"]:
            if cand in df.columns:
                target = cand
                break

    # Run EDA
    save_basic_summary(df, out_dir)
    save_missingness(df, out_dir)
    if target is not None:
        save_target_distribution(df, target, out_dir)
    save_numeric_histograms(df, out_dir, bins=args.bins, per_file=(not args.grid_hist))
    save_correlation_heatmap(df, out_dir)
    save_categorical_bars(df, out_dir, target=target, max_cat=args.max_cat, top_k=args.top_k)

    # Done
    print("[OK] EDA finished. Outputs are saved to:", out_dir)

if __name__ == "__main__":
    main()
