from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"      # EDA charts (Project 1 part)
ML_DIR = BASE_DIR / "outputs" / "ml"              # ML charts + tables + metrics
MODEL_DIR = BASE_DIR / "models"                   # saved scikit-learn model

RAW_JSON_PATH = DATA_DIR / "raw_universities.json"
CSV_PATH = DATA_DIR / "cleaned_universities.csv"
DB_PATH = DATA_DIR / "universities.db"
REJECTED_CSV_PATH = DATA_DIR / "rejected_records.csv"
STATS_PATH = DATA_DIR / "run_stats.json"

MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = ML_DIR / "metrics.json"
CV_RESULTS_PATH = ML_DIR / "cv_results.csv"