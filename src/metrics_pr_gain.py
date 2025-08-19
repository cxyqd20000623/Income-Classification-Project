"""
metrics_pr_gain.py
Compute PR-AUC, Precision@K, Cumulative Gain & Lift curves for the latest trained pipeline.

Usage (from project root):
  python src/metrics_pr_gain.py --data data/dataset.csv --config config.yaml --ks 0.01 0.05 0.1

Outputs (default: artifacts/):
  - pr_curve.png
  - gain_curve.png
  - lift_curve.png
  - pr_gain_metrics.json
"""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import precision_recall_curve, auc

from joblib import load

# local helpers
try:
    from config import Config  # your project Config class (Config(path))
except Exception:
    Config = None
from preprocess import clean_target


def load_cfg(path: str):
    """Load config via your Config class if available, else fallback to yaml dict."""
    if Config is not None:
        try:
            return Config(path)
        except Exception:
            pass
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return type("Cfg", (), yaml.safe_load(f))  # simple object-like


def load_pipeline(models_dir: Path):
    """Try common filenames to locate trained pipeline."""
    for name in ["pipeline.joblib", "logreg_pipeline.joblib", "xgb_pipeline.joblib"]:
        p = models_dir / name
        if p.exists():
            return load(p)
    raise FileNotFoundError(f"No trained pipeline found under {models_dir}.")


def precision_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: float) -> float:
    """Compute Precision@K where k is a fraction (e.g., 0.1 for top 10%)."""
    n = len(y_scores)
    top = max(1, int(np.ceil(n * k)))
    order = np.argsort(-y_scores)  # descending
    return float(np.mean(y_true[order][:top]))


def plot_pr_curve(recalls, precisions, pr_auc: float, out_png: Path):
    plt.figure()
    plt.plot(recalls, precisions, label=f"PR (AUC={pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", dpi=120)
    plt.close()


def plot_gain_curve(y_true: np.ndarray, y_scores: np.ndarray, out_png: Path):
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    cum_pos = np.cumsum(y_sorted)
    total_pos = y_true.sum() + 1e-12
    x = np.arange(1, len(y_true) + 1) / len(y_true)
    y = cum_pos / total_pos

    plt.figure()
    plt.plot(x, y, label="Model")
    plt.plot(x, x, linestyle="--", label="Random")
    plt.xlabel("Proportion of population targeted")
    plt.ylabel("Proportion of positives captured")
    plt.title("Cumulative Gain Curve")
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", dpi=120)
    plt.close()


def plot_lift_curve(y_true: np.ndarray, y_scores: np.ndarray, out_png: Path):
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    cum_pos = np.cumsum(y_sorted)
    total_pos = y_true.sum() + 1e-12
    x = np.arange(1, len(y_true) + 1) / len(y_true)
    gains = cum_pos / total_pos
    lift = gains / (x + 1e-12)

    plt.figure()
    plt.plot(x, lift, label="Model Lift")
    plt.plot([0, 1], [1, 1], linestyle="--", label="Random")
    plt.xlabel("Proportion of population targeted")
    plt.ylabel("Lift")
    plt.title("Lift Curve")
    plt.legend()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/dataset.csv")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--ks", nargs="*", type=float, default=[0.01, 0.05, 0.1],
                        help="Fractions for Precision@K, e.g., 0.01 0.05 0.1")
    args = parser.parse_args()

    # load cfg & dirs
    try:
        cfg = load_cfg(args.config)
        artifacts_dir = Path(getattr(cfg, "artifacts_dir", "artifacts"))
        models_dir = Path(getattr(cfg, "models_dir", "models"))
        target_col = getattr(cfg, "target_column", "label")
    except Exception:
        artifacts_dir = Path("artifacts")
        models_dir = Path("models")
        target_col = "label"

    # load data
    df = pd.read_csv(args.data)
    df = clean_target(df, target_col)
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(int).to_numpy()

    # load pipeline & probability
    pipe = load_pipeline(models_dir)
    if hasattr(pipe, "predict_proba"):
        y_prob = pipe.predict_proba(X)[:, 1]
    elif hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(X)
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    else:
        raise AttributeError("Pipeline has neither predict_proba nor decision_function.")

    # PR-AUC
    precisions, recalls, thresholds = precision_recall_curve(y, y_prob)
    pr_auc = float(auc(recalls, precisions))

    # Precision@K
    prec_at_k = {f"precision@{int(k*100)}%": precision_at_k(y, y_prob, k) for k in args.ks}

    # Plots
    plot_pr_curve(recalls, precisions, pr_auc, artifacts_dir / "pr_curve.png")
    plot_gain_curve(y, y_prob, artifacts_dir / "gain_curve.png")
    plot_lift_curve(y, y_prob, artifacts_dir / "lift_curve.png")

    # Save summary
    summary = {
        "pr_auc": pr_auc,
        "precision_at_k": prec_at_k,
        "note": "Curves saved as pr_curve.png, gain_curve.png, lift_curve.png"
    }
    with open(artifacts_dir / "pr_gain_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved plots to: {artifacts_dir}")

if __name__ == "__main__":
    main()
