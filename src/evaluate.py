from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# Use the project's Config class which loads YAML in its __init__
from config import Config  # Config(path) -> object with fields, incl. artifacts_dir, models_dir
from preprocess import clean_target


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute standard classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "threshold": float(threshold),
    }


def find_best_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Search the threshold that maximizes F1 via PR curve sweep."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # thresholds length is len(precisions)-1
    f1s = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1s))
    return float(thresholds[best_idx])


def load_pipeline(models_dir: Path) -> object:
    """Try several common filenames to locate the trained sklearn Pipeline."""
    candidates = [
        models_dir / "pipeline.joblib",
        models_dir / "logreg_pipeline.joblib",
        models_dir / "xgb_pipeline.joblib",
    ]
    for p in candidates:
        if p.exists():
            return load(p)
    raise FileNotFoundError(f"No trained pipeline found. Checked: {', '.join(str(c) for c in candidates)}")


def plot_curves(y_true: np.ndarray, y_prob: np.ndarray, out_dir: Path) -> None:
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / "roc_curve.png", bbox_inches="tight", dpi=120)
    plt.close()

    # PR
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    plt.figure()
    plt.plot(recalls, precisions)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.savefig(out_dir / "pr_curve.png", bbox_inches="tight", dpi=120)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/dataset.csv", help="CSV with features + target")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--threshold", type=float, default=None, help="Optional fixed threshold; if omitted, F1-opt will also be reported")
    args = parser.parse_args()

    # Use Config as implemented in this repo: Config(path) reads YAML in __init__
    cfg = Config(args.config)

    data_path = Path(args.data)
    out_dir = Path(cfg.artifacts_dir)
    models_dir = Path(cfg.models_dir)

    # Load data
    df = pd.read_csv(data_path)

    # Ensure target is numeric 0/1
    target_col = getattr(cfg, "target_column", None) or getattr(cfg, "target", None) or "label"
    df = clean_target(df, target_col)

    X = df.drop(columns=[target_col])
    y_true = df[target_col].astype(int).to_numpy()

    # Load pipeline & predict probs
    pipe = load_pipeline(models_dir)
    if hasattr(pipe, "predict_proba"):
        y_prob = pipe.predict_proba(X)[:, 1]
    elif hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(X)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        y_prob = scores
    else:
        raise AttributeError("Pipeline has neither predict_proba nor decision_function.")

    # Save arrays for downstream
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "y_test.npy", y_true)
    np.save(out_dir / "y_prob.npy", y_prob)

    # Metrics @ default 0.5
    results = {"default": compute_classification_metrics(y_true, y_prob, threshold=0.5)}

    # Fixed or best-F1 threshold
    if args.threshold is not None:
        thr = float(args.threshold)
        results["fixed_threshold"] = compute_classification_metrics(y_true, y_prob, threshold=thr)
        (out_dir / "threshold.txt").write_text(str(thr), encoding="utf-8")
        best_metrics = results["fixed_threshold"]
    else:
        thr = find_best_threshold_f1(y_true, y_prob)
        results["best_threshold"] = compute_classification_metrics(y_true, y_prob, threshold=thr)
        (out_dir / "threshold.txt").write_text(str(thr), encoding="utf-8")
        best_metrics = results["best_threshold"]

    # Save metrics.json
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Curves
    plot_curves(y_true, y_prob, out_dir)

    # Console print
    print(json.dumps(best_metrics, indent=2))
    print(f"Saved plots: {out_dir/'roc_curve.png'} {out_dir/'pr_curve.png'}")


if __name__ == "__main__":
    main()
