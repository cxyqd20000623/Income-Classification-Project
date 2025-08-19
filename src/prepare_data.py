import pandas as pd
import os

def main():
    # Paths (assumes files are placed in project root or data/)
    columns_path = "data/census-bureau.columns"
    data_path = "data/census-bureau.data"
    out_path = "data/dataset.csv"

    if not os.path.exists(columns_path):
        raise FileNotFoundError(f"Missing {columns_path}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}")

    # Load column names
    with open(columns_path, "r") as f:
        columns = [line.strip() for line in f.readlines()]

    # Load data
    df = pd.read_csv(data_path, header=None, names=columns)

    # Save CSV
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} with shape {df.shape}")

if __name__ == "__main__":
    main()
