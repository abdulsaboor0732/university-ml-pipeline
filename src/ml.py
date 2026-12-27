import json
import logging

import os
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib
matplotlib.use("Agg")                      
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CV_RESULTS_PATH, METRICS_PATH, ML_DIR, MODEL_DIR, MODEL_PATH

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")
BLUE = "#4C72B0"

TARGET = "is_academic_domain"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

CATEGORICAL = ["country_code"]
TEXT = "name"                                  
NUMERIC = ["domain_count", "web_page_count", "name_length", "word_count"]
BINARY = ["has_state_province", "website_is_https"]
FEATURES = CATEGORICAL + [TEXT] + NUMERIC + BINARY


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["country_code"] = df["country_code"].astype(str).str.upper()
    out["name"] = df["name"].fillna("").astype(str)
    out["domain_count"] = df["domain_count"]
    out["web_page_count"] = df["web_page_count"]
    out["name_length"] = out["name"].str.len()
    out["word_count"] = out["name"].str.split().str.len()
    out["has_state_province"] = df["state_province"].notna().astype(int)
    out["website_is_https"] = (df["primary_website"].fillna("").astype(str)
                               .str.lower().str.startswith("https").astype(int))
    return out[FEATURES]


def build_pipeline() -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("text", TfidfVectorizer(lowercase=True, min_df=2), TEXT),
        ("num", numeric_pipe, NUMERIC),
        ("bin", "passthrough", BINARY),
    ])
    return Pipeline([("prep", preprocessor),
                     ("clf", LogisticRegression(max_iter=1000))])


PARAM_GRID = [
    {  
        "clf": [LogisticRegression(max_iter=1000)],
        "clf__C": [0.1, 1, 10],
        "prep__text__max_features": [500, 1000],
    },
    {  
        "clf": [RandomForestClassifier(random_state=RANDOM_STATE)],
        "clf__n_estimators": [50, 100],
        "clf__max_depth": [10, 20],
        "prep__text__max_features": [500, 1000],
    },
]


def score_model(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
    }


def _clean_params(params: dict) -> dict:
    return {k: (type(v).__name__ if k == "clf" else v) for k, v in params.items()}


def _cv_table(search: GridSearchCV) -> pd.DataFrame:
    params = search.cv_results_["params"]
    table = pd.DataFrame({
        "rank": search.cv_results_["rank_test_score"],
        "model": [type(p["clf"]).__name__ for p in params],
        "settings": [", ".join(f"{k}={v}" for k, v in p.items() if k != "clf")
                     for p in params],
        "mean_cv_f1": search.cv_results_["mean_test_score"].round(4),
        "std_cv_f1": search.cv_results_["std_test_score"].round(4),
        "mean_fit_seconds": search.cv_results_["mean_fit_time"].round(2),
    })
    return table.sort_values("rank").reset_index(drop=True)


def top_features(model: Pipeline, n: int = 15) -> pd.Series:
    """Most influential features: |coefficient| (LogReg) or importance (RF)."""
    names = model.named_steps["prep"].get_feature_names_out()
    clf = model.named_steps["clf"]
    scores = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_importances_
    s = pd.Series(abs(scores), index=names)
    return s.sort_values(ascending=False).head(n)


def _save(fig, filename: str) -> None:
    ML_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(ML_DIR / filename, dpi=120)
    plt.close(fig)


def make_charts(model, X_test, y_test, y_pred, y_proba, cv_table, model_name) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Other domain", "Academic domain"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix - Test Set ({model_name})")
    ax.grid(False)
    _save(fig, "01_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random guessing")
    ax.set_title("ROC Curve - Test Set")
    ax.legend(loc="lower right")
    _save(fig, "02_roc_curve.png")

    best_per_model = cv_table.groupby("model")["mean_cv_f1"].max().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(data=best_per_model, x="model", y="mean_cv_f1", color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.3f")
    ax.set_ylim(0, 1)
    ax.set_title("Best Cross-Validated F1 Score per Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Mean CV F1 (5-fold, train set)")
    _save(fig, "03_model_comparison.png")

    top = top_features(model).reset_index()
    top.columns = ["feature", "importance"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=top, x="importance", y="feature", color=BLUE, ax=ax)
    ax.set_title(f"Top 15 Most Influential Features ({model_name})")
    ax.set_xlabel("|coefficient| or feature importance")
    ax.set_ylabel("Feature")
    _save(fig, "04_top_features.png")


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Run the full ML workflow and return the metrics dictionary."""
    X = prepare_features(df)
    y = df[TARGET].astype(int)

    if y.nunique() < 2 or y.value_counts().min() < 20:
        raise ValueError("Not enough data to train (need at least 20 examples of "
                         "each class). Run the pipeline for ALL countries.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    logger.info("Split: %d train rows, %d test rows", len(X_train), len(X_test))

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_scores = score_model(y_test, baseline.predict(X_test),
                                  baseline.predict_proba(X_test)[:, 1])

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(build_pipeline(), PARAM_GRID, cv=cv, scoring="f1",
                          n_jobs=-1, refit=True)
    logger.info("GridSearchCV: trying every combination with %d-fold CV...", CV_FOLDS)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    model_name = type(best.named_steps["clf"]).__name__
    logger.info("Best model: %s | CV F1 = %.4f", model_name, search.best_score_)

    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1]
    test_scores = score_model(y_test, y_pred, y_proba)
    print("\nClassification report (TEST set):")
    print(classification_report(y_test, y_pred,
                                target_names=["Other domain", "Academic domain"]))

    cv_table = _cv_table(search)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ML_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH, compress=3)
    cv_table.to_csv(CV_RESULTS_PATH, index=False)
    make_charts(best, X_test, y_test, y_pred, y_proba, cv_table, model_name)

    tn, fp, fn, tp = (int(v) for v in pd.crosstab(y_test, y_pred)
                      .reindex(index=[0, 1], columns=[0, 1], fill_value=0).to_numpy().ravel())
    metrics = {
        "target": TARGET,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "academic_pct": round(float(y.mean() * 100), 2),
        "features_used": FEATURES,
        "best_model": model_name,
        "best_params": _clean_params(search.best_params_),
        "best_cv_f1": round(float(search.best_score_), 4),
        "test": test_scores,
        "baseline_test": baseline_scores,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved model to %s", MODEL_PATH)
    return metrics


def print_summary(m: dict) -> None:
    print("\n" + "=" * 60)
    print("MACHINE LEARNING SUMMARY")
    print("=" * 60)
    print(f"Target            : {m['target']} ({m['academic_pct']}% positive)")
    print(f"Train / test rows : {m['n_train']} / {m['n_test']}")
    print(f"Best model        : {m['best_model']}")
    print(f"Best settings     : {m['best_params']}")
    print(f"CV F1 (train)     : {m['best_cv_f1']}")
    print(f"TEST scores       : {m['test']}")
    print(f"Baseline (dummy)  : {m['baseline_test']}")


def run_ml(df: pd.DataFrame) -> dict:
    metrics = train_and_evaluate(df)
    print_summary(metrics)
    return metrics


def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def predict_one(model, name, country_code, domain_count, web_page_count,
                has_state_province, uses_https):
    row = pd.DataFrame([{
        "name": name,
        "country_code": country_code,
        "domain_count": domain_count,
        "web_page_count": web_page_count,
        "state_province": "x" if has_state_province else None,
        "primary_website": "https://example.org" if uses_https else "http://example.org",
    }])
    proba = float(model.predict_proba(prepare_features(row))[0, 1])
    return int(proba >= 0.5), proba