from __future__ import annotations

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Reuse config + label cleaning (for safety), but DO NOT use target encoding (to avoid leakage)
try:
    from config import Config
    from preprocess import clean_target  # only to ensure label is usable if present
except Exception:
    # fallback if running as a flat script
    from src.config import Config
    from src.preprocess import clean_target

def build_cluster_preprocessor(df: pd.DataFrame, target_col: str | None) -> tuple[Pipeline, list[str]]:
    """Build a preprocessing pipeline for unsupervised clustering:
       - OneHotEncoder for ALL categorical columns (including high-card)  -> avoid target leakage
       - StandardScaler for numeric columns
    Returns (pipeline, feature_names_after_transform) - names will be filled after fit using get_feature_names_out.
    """
    X = df.drop(columns=[target_col], errors="ignore") if target_col else df.copy()

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = ColumnTransformer([
        ("num", StandardScaler(with_mean=True, with_std=True), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    ], remainder="drop", verbose_feature_names_out=False)

    pipe = Pipeline([("pre", pre)])
    return pipe, num_cols + cat_cols

def choose_k_by_silhouette(X: np.ndarray, k_min: int, k_max: int, random_state: int = 42, sample_weight=None):
    ks = list(range(k_min, k_max + 1))
    scores = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X, sample_weight=sample_weight)
        try:
            sc = silhouette_score(X, labels, metric="euclidean", sample_size=min(len(X), 10000), random_state=random_state)
        except Exception:
            sc = np.nan
        scores.append(sc)
    best_idx = int(np.nanargmax(np.asarray(scores)))
    return ks[best_idx], ks, scores

def main():
    ap = argparse.ArgumentParser(description="K-Means clustering (unsupervised segmentation)")
    ap.add_argument("--data", required=True, help="CSV path")
    ap.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    ap.add_argument("--k", type=int, default=None, help="If set, use this K directly; otherwise search by silhouette")
    ap.add_argument("--k_min", type=int, default=2)
    ap.add_argument("--k_max", type=int, default=10)
    ap.add_argument("--pca", action="store_true", help="Save a 2D PCA scatter plot colored by clusters")
    ap.add_argument("--out_prefix", default="artifacts/cluster", help="Prefix for outputs")
    args = ap.parse_args()

    cfg = Config(args.config)
    df = pd.read_csv(args.data)

    # Ensure target exists if present, but we will NOT use it for clustering features
    if cfg.target_column in df.columns:
        try:
            df = clean_target(df, cfg.target_column)
        except Exception:
            # If mapping fails, we simply don't touch it — clustering features won't use it anyway
            pass

    # Optional sample weights
    sample_weight = None
    if getattr(cfg, "weight_column", None) and cfg.weight_column in df.columns:
        # sklearn KMeans supports sample_weight
        sample_weight = df[cfg.weight_column].to_numpy()

    # Build preprocessor & fit -> get dense matrix
    pre_pipe, _ = build_cluster_preprocessor(df, cfg.target_column if cfg.target_column else None)
    X = df.drop(columns=[cfg.target_column], errors="ignore") if cfg.target_column in df.columns else df.copy()
    Z = pre_pipe.fit_transform(X)  # dense due to sparse_output=False

    # Choose K
    if args.k is None:
        best_k, ks, scores = choose_k_by_silhouette(Z, args.k_min, args.k_max, random_state=cfg.random_state, sample_weight=sample_weight)
    else:
        best_k = int(args.k)
        ks, scores = [], []

    # Fit final K-Means
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=cfg.random_state)
    labels = kmeans.fit_predict(Z, sample_weight=sample_weight)

    # Outputs
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    # 1) Assignments
    assign_df = pd.DataFrame({
        "index": np.arange(len(df)),
        "cluster": labels
    })
    if cfg.target_column in df.columns:
        assign_df[cfg.target_column] = df[cfg.target_column].values
    assign_df.to_csv(out_prefix.with_suffix(".assignments.csv"), index=False, encoding="utf-8")

    # 2) Summary (means of standardized numerics + proportions of one-hot categories)
    #    We can recompute transformed features to get interpretable means on one-hots (proportions)
    pre = pre_pipe.named_steps["pre"]
    feat_names = pre.get_feature_names_out()
    Z_df = pd.DataFrame(Z, columns=feat_names)
    Z_df["cluster"] = labels
    summary = Z_df.groupby("cluster").mean()
    summary.to_csv(out_prefix.with_suffix(".summary.csv"), encoding="utf-8")

    # 3) Silhouette curve
    if ks:
        plt.figure()
        plt.plot(ks, scores, marker="o")
        plt.xlabel("K (number of clusters)")
        plt.ylabel("Silhouette Score")
        plt.title("Silhouette vs K")
        plt.tight_layout()
        plt.savefig(out_prefix.with_suffix(".silhouette.png"))
        plt.close()

    # 4) PCA scatter (optional)
    if args.pca:
        p = PCA(n_components=2, random_state=cfg.random_state)
        Z2 = p.fit_transform(Z)
        plt.figure()
        plt.scatter(Z2[:, 0], Z2[:, 1], c=labels, s=6)
        plt.title(f"K-Means Clusters (K={best_k}) — PCA 2D")
        plt.tight_layout()
        plt.savefig(out_prefix.with_suffix(".pca.png"))
        plt.close()

    # 5) Save meta
    with open(out_prefix.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({
            "best_k": int(best_k),
            "k_grid": ks,
            "silhouette_scores": scores,
            "n_samples": int(Z.shape[0]),
            "n_features_after_encoding": int(Z.shape[1])
        }, f, indent=2)

    print(f"[OK] K-Means finished: K={best_k}")
    print(f"[OK] assignments -> {out_prefix.with_suffix('.assignments.csv')}")
    print(f"[OK] summary     -> {out_prefix.with_suffix('.summary.csv')}")
    if ks:
        print(f"[OK] silhouette  -> {out_prefix.with_suffix('.silhouette.png')}")
    if args.pca:
        print(f"[OK] pca plot    -> {out_prefix.with_suffix('.pca.png')}")

if __name__ == "__main__":
    main()
