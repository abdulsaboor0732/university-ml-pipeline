import argparse
import logging

from src import eda, extract, load, ml
from src.transform import transform_records

logger = logging.getLogger("pipeline")


def run_pipeline(countries=None, train_model=True):
    logger.info("STEP 1/5 EXTRACT: calling the Hipolabs API...")
    raw = extract.fetch_universities(countries)

    logger.info("STEP 2/5 TRANSFORM: validating (Pydantic) and cleaning (pandas)...")
    df, rejected_df, stats = transform_records(raw)

    logger.info("STEP 3/5 LOAD: writing SQLite + CSV...")
    load.save_csv(df)
    load.save_sqlite(df, rejected_df)
    load.save_rejected(rejected_df)
    load.save_stats(stats)

    logger.info("STEP 4/5 EDA: statistics and charts...")
    eda.run_eda(df, stats)

    if train_model:
        logger.info("STEP 5/5 ML: scikit-learn pipeline + GridSearchCV...")
        try:
            ml.run_ml(df)
        except ValueError as exc:     
            logger.warning("ML step skipped: %s", exc)

    logger.info("Pipeline finished successfully.")
    return df, stats


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="University ETL + EDA + ML pipeline")
    parser.add_argument("--countries", nargs="+",
                        help='Country names, e.g. --countries Pakistan "United States"')
    parser.add_argument("--skip-ml", action="store_true",
                        help="Run only ETL + EDA (no model training)")
    args = parser.parse_args()
    run_pipeline(args.countries, train_model=not args.skip_ml)