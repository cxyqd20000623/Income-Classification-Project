
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Humanize cluster summary:
- For numeric features that were standardized (z-scores), convert back to original units: x = z * sigma + mu
- For one-hot categorical columns, keep as proportions (0..1)
Writes:
  artifacts/cluster.summary_human.csv
  artifacts/cluster.summary_human.md
Usage:
  python scripts/cluster_humanize.py --data data/dataset.csv --summary artifacts/cluster.summary.csv --out_dir artifacts
"""
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

def to_md_table(df: pd.DataFrame) -> str:
    cols = df.columns.tolist()
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"]*len(cols)) + " |")
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--summary", default="artifacts/cluster.summary.csv")
    ap.add_argument("--out_dir", default="artifacts")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    summ = pd.read_csv(args.summary)

    # Identify numeric features in raw data
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Compute mu, sigma (population std to match StandardScaler default)
    mu = df[numeric_cols].mean(numeric_only=True)
    sigma = df[numeric_cols].std(numeric_only=True, ddof=0).replace(0, 1.0)

    # Prepare output
    out = summ.copy()
    # For each numeric col that exists in the summary, inverse-transform
    num_in_summary = [c for c in numeric_cols if c in out.columns]
    for c in num_in_summary:
        out[c] = out[c] * sigma[c] + mu[c]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "cluster.summary_human.csv"
    md_path = out_dir / "cluster.summary_human.md"

    # Round nicely for readability
    out_round = out.copy()
    for c in out_round.columns:
        if c == "cluster":
            continue
        if c in num_in_summary:
            out_round[c] = out_round[c].round(2)
        else:
            # proportions: keep 3 decimals
            out_round[c] = out_round[c].round(3)

    out_round.to_csv(csv_path, index=False, encoding="utf-8")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Cluster Summary (Human-readable)\n\n")
        f.write("Numeric features converted back to original units; categorical one-hot columns shown as proportions.\n\n")
        f.write(to_md_table(out_round))

    print(f"[OK] Wrote {csv_path}")
    print(f"[OK] Wrote {md_path}")

if __name__ == "__main__":
    main()
