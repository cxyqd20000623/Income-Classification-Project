import yaml
from pathlib import Path

class Config:
    def __init__(self, path: str | Path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.random_state = cfg.get("random_state", 42)
        self.test_size = cfg.get("test_size", 0.2)
        self.target_column = cfg.get("target_column", "target")
        self.weight_column = cfg.get("weight_column") or None
        self.low_cardinality_max_unique = cfg.get("low_cardinality_max_unique", 20)
        self.high_cardinality_min_unique = cfg.get("high_cardinality_min_unique", 21)
        self.numeric_as_categorical_max_unique = cfg.get("numeric_as_categorical_max_unique", 30)
        self.threshold_strategy = cfg.get("threshold_strategy", "f1_opt")
        self.fixed_threshold = cfg.get("fixed_threshold", 0.5)
        self.artifacts_dir = Path(cfg.get("artifacts_dir", "artifacts"))
        self.models_dir = Path(cfg.get("models_dir", "models"))
        self.xgb_tuning = cfg.get("xgb_tuning")
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
