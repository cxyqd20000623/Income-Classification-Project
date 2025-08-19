# Income Classification Project

This project builds machine learning models (Logistic Regression and XGBoost) to predict income classification based on demographic and employment-related features.  
It also includes exploratory data analysis (EDA), clustering, and humanized cluster interpretation.

---

## Step 1. Setup Environment
```bash
# Create conda environment
conda create -n income python=3.10 -y

# Activate environment
conda activate income

# Install dependencies
pip install -r requirements.txt
```

---

## Step 2. Prepare Data
```bash
python src/prepare_data.py --input data/raw.csv --output data/dataset.csv
```

- Input: `data/raw.csv` (raw dataset)  
- Output: `data/dataset.csv` (clean dataset used by all later steps)  

---

## Step 3. Exploratory Data Analysis (EDA)
```bash
python src/eda.py --data data/dataset.csv 
```

- Generates descriptive statistics, histograms, categorical distributions, and correlation heatmaps.  
- Output files (CSV, PNG) are saved in the `artifacts/` folder.

---

## Step 4. Train Models
### Logistic Regression
```bash
python src/train.py --config config.yaml --model lr --data data/dataset.csv 
```

### XGBoost
```bash
python src/train.py --config config.yaml --model xgb --data data/dataset.csv 
```

- Models are saved in the `models/` folder.  
- Training results and logs are saved in `artifacts/`.

---

## Step 5. Evaluate Models
```bash
python src/evaluate.py --data data/dataset.csv --config config.yaml
```

- Computes evaluation metrics (accuracy, precision, recall, F1, AUC).  
- Saves ROC and Precision-Recall curves in `artifacts/`.

---

## Step 6. Clustering and Interpretation
```bash
python src/clustering.py --data data/dataset.csv 
python src/cluster_humanize.py --data data/dataset.csv --summary artifacts/cluster.summary.csv 
```

- Produces cluster assignments and interpretable summaries.  
- Outputs are saved in `artifacts/`.

---

## Notes
- Run **steps in order** (Prepare → EDA → Train → Evaluate → Cluster).  
- If you have already run `prepare_data.py` once and `data/dataset.csv` exists, you can start directly from **Step 3 (EDA)** or **Step 4 (Training)**.  
- If you changed the raw dataset (`data/raw.csv`), you **must re-run Step 2**.
