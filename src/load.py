import json
import logging
import sqlite3

import pandas as pd

from src.config import CSV_PATH, DATA_DIR, DB_PATH, REJECTED_CSV_PATH, STATS_PATH

logger = logging.getLogger(__name__)


def save_csv(df: pd.DataFrame, path=CSV_PATH) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    logger.info("Saved %d rows to %s", len(df), path)


def save_sqlite(df: pd.DataFrame, rejected_df: pd.DataFrame, db_path=DB_PATH) -> None:
    """Write two tables: 'universities' (clean) and 'rejected_records'."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("universities", conn, if_exists="replace", index=False)
        rejected_df.to_sql("rejected_records", conn, if_exists="replace", index=False)
    logger.info("Saved tables 'universities' and 'rejected_records' to %s", db_path)


def save_rejected(rejected_df: pd.DataFrame, path=REJECTED_CSV_PATH) -> None:
    rejected_df.to_csv(path, index=False, encoding="utf-8")
    logger.info("Saved %d rejected records to %s", len(rejected_df), path)


def save_stats(stats: dict, path=STATS_PATH) -> None:
    """Small JSON file so the dashboard can show valid/rejected counts."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def read_clean_csv(path=CSV_PATH) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def read_stats(path=STATS_PATH) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)