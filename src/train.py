
from __future__ import annotations

import argparse, json
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from scipy.stats import randint, uniform

from config import Config
from preprocess import clean_target, detect_column_types, build_preprocessor, split_data
from metrics import compute_metrics, find_best_threshold_f1

def make_pipeline(pre: ColumnTransformer):
    import category_encoders as ce
    steps = []
    for name, trans, cols in pre.transformers:
        if name == "target" and cols:
            te = ce.TargetEncoder(handle_unknown="value", handle_missing="value")
            steps.append((name, Pipeline(steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("target_enc", te),
            ]), cols))
        elif name == "ohe":
            steps.append((name, Pipeline(steps=[
                ("impute", SimpleImputer(strategy="most_frequent")),
                (name, trans),
            ]), cols))
        elif name == "num":
            steps.append((name, Pipeline(steps=[
                ("impute", SimpleImputer(strategy="median")),
                (name, trans),
            ]), cols))
        else:
            steps.append((name, trans, cols))
    return ColumnTransformer(transformers=steps, remainder="drop", verbose_feature_names_out=False)

def build_model(name: str, random_state: int):
    if name == "lr":
        return LogisticRegression(solver="liblinear", penalty="l2", max_iter=1000, random_state=random_state)
    elif name == "xgb":
        return XGBClassifier(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=random_state)
    else:
        raise ValueError(f"Unknown model {name}")

def main(args):
    cfg = Config(args.config)
    df = pd.read_csv(args.data)

    # 1) Clean target to numeric 0/1 here
    df = clean_target(df, cfg.target_column)

    # Optional sample weights
    sample_weight = None
    if cfg.weight_column and cfg.weight_column in df.columns:
        sample_weight = df[cfg.weight_column]

    # 2) Type detection & preprocessor
    types = detect_column_types(df, cfg.target_column, cfg)
    pre = build_preprocessor(types["cat_low"], types["cat_high"], types["numeric"])
    pre = make_pipeline(pre)

    # 3) Split
    X_train, X_test, y_train, y_test = split_data(df, cfg.target_column, cfg.test_size, cfg.random_state, stratify=True)

    # 4) Align weights
    sw_train = None
    if sample_weight is not None and hasattr(X_train, "index"):
        sw_train = sample_weight.loc[X_train.index]

    # 5) Model & pipeline
    model = build_model(args.model, cfg.random_state)
    pipe = Pipeline(steps=[("pre", pre), ("clf", model)])

    # 6) Optional tuning for XGB
    if args.model == "xgb" and (args.tune or args.fast_tune):
        # param space (with scale_pos_weight)
        xt = cfg.xgb_tuning
        if not xt:
            xt = {
                "n_estimators": [200, 600],
                "max_depth": [3, 10],
                "learning_rate": [0.01, 0.2],
                "subsample": [0.6, 0.4],
                "colsample_bytree": [0.6, 0.4],
                "min_child_weight": [1, 10],
                "gamma": [0, 5],
            }
        def _randint(lo, hi): return randint(int(lo), int(hi))
        def _uniform(lo, width): return uniform(float(lo), float(width))
        param_dist = {
            "clf__n_estimators": _randint(*xt["n_estimators"]),
            "clf__max_depth": _randint(*xt["max_depth"]),
            "clf__learning_rate": _uniform(*xt["learning_rate"]),
            "clf__subsample": _uniform(*xt["subsample"]),
            "clf__colsample_bytree": _uniform(*xt["colsample_bytree"]),
            "clf__min_child_weight": _randint(*xt["min_child_weight"]),
            "clf__gamma": _uniform(*xt["gamma"]),
            "clf__scale_pos_weight": [1, 2, 5, 10],
        }

        if args.fast_tune:
            # FAST: single holdout split indices relative to the FULL training set
            idx = np.arange(len(y_train))
            tr_idx, val_idx = train_test_split(
                idx, test_size=0.2, stratify=y_train, random_state=cfg.random_state
            )
            cv = [(tr_idx, val_idx)]
            # NOTE: we DO NOT subset X_train / y_train.
            # We pass full X_train/y_train to search.fit with cv indices, to avoid out-of-bounds.
        else:
            cv = 3  # standard 3-fold

        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=args.tune_iter,
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=cfg.random_state,
            verbose=1,
        )

        if sw_train is not None:
            search.fit(X_train, y_train, clf__sample_weight=sw_train)
        else:
            search.fit(X_train, y_train)

        pipe = search.best_estimator_

    # 7) Fit final
    if sw_train is not None:
        pipe.fit(X_train, y_train, clf__sample_weight=sw_train)
    else:
        pipe.fit(X_train, y_train)

    # 8) Save model
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.models_dir / "pipeline.joblib"
    dump(pipe, out)

    # 9) Evaluate + threshold
    y_prob = pipe.predict_proba(X_test)[:, 1]
    thr = find_best_threshold_f1(y_test, y_prob) if cfg.threshold_strategy == "f1_opt" else float(cfg.fixed_threshold)
    m_def = compute_metrics(y_test, y_prob, threshold=0.5)
    m_best = compute_metrics(y_test, y_prob, threshold=thr)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.save(cfg.artifacts_dir / "y_prob.npy", y_prob)
    np.save(cfg.artifacts_dir / "y_test.npy", np.asarray(y_test).astype(int))
    with open(cfg.artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"default_threshold": m_def, "best_threshold": m_best}, f, indent=2)
    with open(cfg.artifacts_dir / "threshold.txt", "w", encoding="utf-8") as f:
        f.write(str(thr))

    print("Saved:", out)
    print("Default metrics:", m_def)
    print("Best-threshold metrics:", m_best)
    print("Best threshold:", thr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merged pipeline with fast holdout tuning option (fixed indexing)")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--model", type=str, default="lr", choices=["lr","xgb"])
    parser.add_argument("--tune", action="store_true", help="XGB randomized search with 3-fold CV")
    parser.add_argument("--fast_tune", action="store_true", help="XGB randomized search with a single holdout split for speed")
    parser.add_argument("--tune_iter", type=int, default=20, help="RandomizedSearchCV n_iter")
    args = parser.parse_args()
    main(args)
