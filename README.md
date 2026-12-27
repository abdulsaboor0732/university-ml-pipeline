# scikit-learn ML Pipeline: University Domain Classification

Project 2 for *Programming for AI*. It extends an ETL + EDA project
(Hipolabs World Universities API → pandas/Pydantic → SQLite/CSV) with an
end-to-end **scikit-learn Pipeline**: preprocessing + model, **cross-validated
hyperparameter search**, and evaluation on a **held-out test set**. Everything
is shown in a Streamlit web app.

## 1. Problem
Can we predict whether a university uses an **academic domain** (`.edu`, or
`edu.*` / `ac.*` such as `ox.ac.uk`) from information that is *not* the domain
itself? Binary classification: `is_academic_domain` = 1 / 0.

## 2. Data
- Source: Hipolabs World Universities API (free, no key, ~10,000 universities).
- ETL: extract (timeout, retries, cache) → validate with Pydantic v2 →
  clean with pandas → load into `data/universities.db` (SQLite) and
  `data/cleaned_universities.csv`.

## 3. Features (inputs)
| Feature | Type | Preprocessing |
|---|---|---|
| `country_code` | categorical | OneHotEncoder (`handle_unknown="ignore"`) |
| `name` | text | TfidfVectorizer |
| `domain_count`, `web_page_count`, `name_length`, `word_count` | numeric | median imputer + StandardScaler |
| `has_state_province`, `website_is_https` | binary 0/1 | passthrough |

**Leakage prevention:** `tld`, `domain_type`, `has_edu_domain`, `primary_domain`
and `all_domains` are NOT used, because the target is built from them.

## 4. ML workflow
1. Stratified 80/20 train/test split (`random_state=42`). The test set is used once.
2. Baseline: `DummyClassifier(strategy="most_frequent")`.
3. One `Pipeline` = `ColumnTransformer` (preprocessing) + classifier.
4. `GridSearchCV` with 5-fold stratified CV on the training set, scoring = F1.
   It searches Logistic Regression (`C`) and Random Forest (`n_estimators`,
   `max_depth`), plus the TF-IDF `max_features`.
5. Best pipeline evaluated on the test set: accuracy, precision, recall, F1,
   ROC-AUC, confusion matrix.
6. Saved to `models/best_model.joblib`.

Results (fill in from `outputs/ml/metrics.json` after you run it):
- Best model: ...
- Test accuracy / F1 / ROC-AUC: ... (baseline: ...)

## 5. Outputs
| Path | Content |
|---|---|
| `data/universities.db`, `data/cleaned_universities.csv` | cleaned data |
| `models/best_model.joblib` | trained pipeline |
| `outputs/ml/metrics.json`, `cv_results.csv` | scores and all CV results |
| `outputs/ml/*.png` | confusion matrix, ROC curve, model comparison, top features |
| `outputs/charts/*.png` | EDA charts from the ETL part |

## 6. Project structure
```
main.py            CLI: ETL -> EDA -> ML
app.py             Streamlit dashboard (3 tabs)
src/config.py      paths
src/extract.py     API download
src/transform.py   Pydantic validation + pandas cleaning
src/load.py        SQLite + CSV writers
src/eda.py         statistics + EDA charts
src/ml.py          scikit-learn pipeline, search, evaluation, prediction
```

## 7. Run locally
```bash
python -m venv venv
venv\Scripts\activate             # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python main.py                    # full pipeline incl. model training (1-3 min)
python main.py --skip-ml          # ETL + EDA only
streamlit run app.py              # dashboard at http://localhost:8501
```

## 8. Deploy (Streamlit Community Cloud)
1. Push the project to a public GitHub repository (include `data/`, `models/`, `outputs/`).
2. Go to https://share.streamlit.io → Create app → pick the repo, branch `main`, file `app.py`.
3. Advanced settings → choose a Python version → Deploy.

## 9. Limitations
- The label comes from domain naming rules, so the model learns patterns such as
  "country X mostly uses `.ac`", and country is the strongest feature.
- Only 8 simple features are used; richer features could improve results.
- The API data may change between runs, so scores can vary slightly.