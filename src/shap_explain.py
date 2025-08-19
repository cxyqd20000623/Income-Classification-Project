from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from joblib import load
import shap
import matplotlib.pyplot as plt
from config import Config

def main(args):
    cfg = Config(args.config)
    pipe = load(cfg.models_dir / "logreg_pipeline.joblib") if args.model_path is None else load(args.model_path)
    # Extract XGB model if pipeline
    try:
        xgb = pipe.named_steps["clf"]
        pre = pipe.named_steps["pre"]
    except Exception:
        xgb = pipe
        pre = None

    df = pd.read_csv(args.data)
    X = df.drop(columns=[cfg.target_column])
    X_proc = pre.transform(X) if pre is not None else X

    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_proc)

    plt.figure()
    shap.summary_plot(shap_values, X_proc, show=False, plot_type="bar")
    out_bar = cfg.artifacts_dir / "shap_importance_bar.png"
    plt.savefig(out_bar, bbox_inches="tight")

    plt.figure()
    shap.summary_plot(shap_values, X_proc, show=False)
    out_bees = cfg.artifacts_dir / "shap_summary.png"
    plt.savefig(out_bees, bbox_inches="tight")

    print("Saved:", out_bar, out_bees)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SHAP explanations for XGB model.")
    parser.add_argument("--data", type=str, required=True, help="CSV containing features + target (target will be dropped)")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model_path", type=str, default=None, help="Path to a saved pipeline (joblib)")
    args = parser.parse_args()
    main(args)
