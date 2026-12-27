import pandas as pd
import streamlit as st

from main import run_pipeline
from src import eda, load, ml
from src.config import CHARTS_DIR, CSV_PATH, CV_RESULTS_PATH, ML_DIR, MODEL_PATH

st.set_page_config(page_title="University ML Pipeline", page_icon="🎓", layout="wide")
st.title("🎓 University Data: ETL + EDA + ML Pipeline")
st.caption("Hipolabs World Universities API  →  pandas/Pydantic  →  SQLite/CSV  →  "
           "scikit-learn Pipeline with GridSearchCV")


def run_etl(countries):
    with st.spinner("Running ETL + EDA + ML... (can take 1-3 minutes)"):
        try:
            run_pipeline(countries)
            st.cache_data.clear()
            st.cache_resource.clear()
            return True
        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")
            return False


def retrain(frame):
    with st.spinner("Training model with cross-validation... (about 1 minute)"):
        try:
            ml.run_ml(frame)
            st.cache_resource.clear()
        except Exception as exc:
            st.error(f"Training failed: {exc}")


@st.cache_data(show_spinner=False)
def load_data(file_version: float):
    return load.read_clean_csv(), load.read_stats()


@st.cache_resource(show_spinner=False)
def get_model(file_version: float):
    return ml.load_model()


def model_version() -> float:
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0


st.sidebar.header("Pipeline controls")
country_text = st.sidebar.text_input(
    "Countries to download (comma-separated, blank = all)",
    placeholder="Pakistan, India, Canada")
st.sidebar.caption("Tip: the ML model needs enough data, so use ALL countries.")
if st.sidebar.button("🔄 Run / Refresh full pipeline"):
    selected = [c.strip() for c in country_text.split(",") if c.strip()] or None
    run_etl(selected)

if not CSV_PATH.exists():
    run_etl(None)
if not CSV_PATH.exists():
    st.stop()

df, stats = load_data(CSV_PATH.stat().st_mtime)

if st.sidebar.button("🤖 Re-train model only"):
    retrain(df)
if not MODEL_PATH.exists():
    retrain(df)

tab_data, tab_model, tab_predict = st.tabs(
    ["📊 Data & EDA", "🤖 Model results", "🔮 Try the model"])

with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total universities", f"{len(df):,}")
    c2.metric("Countries covered", f"{df['country'].nunique():,}")
    c3.metric("Valid records", f"{stats.get('valid_records', len(df)):,}")
    c4.metric("Rejected records", f"{stats.get('rejected_records', 0):,}")

    st.subheader("Explore the data")
    f1, f2 = st.columns(2)
    chosen = f1.multiselect("Filter by country", sorted(df["country"].unique()))
    query = f2.text_input("Search university name")
    view = df
    if chosen:
        view = view[view["country"].isin(chosen)]
    if query:
        view = view[view["name"].str.contains(query, case=False, na=False)]
    st.write(f"Showing **{len(view):,}** universities")
    st.dataframe(
        view[["name", "country", "country_code", "state_province", "primary_domain",
              "primary_website", "domain_count", "web_page_count", "domain_type"]],
        width="stretch", hide_index=True,
        column_config={"primary_website": st.column_config.LinkColumn("primary_website")})
    st.download_button("⬇️ Download filtered data (CSV)",
                       view.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_universities.csv", mime="text/csv")

    st.subheader("EDA summary")
    insights = eda.compute_insights(df)
    m1, m2 = st.columns(2)
    m1.metric("Universities with multiple domains", f"{insights['multi_domain_pct']}%")
    m2.metric("Universities with multiple web pages", f"{insights['multi_webpage_pct']}%")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**Top 15 countries**")
        st.dataframe(insights["top_countries"], hide_index=True)
    with t2:
        st.markdown("**.edu vs other domains**")
        st.dataframe(insights["domain_type"], hide_index=True)
    with t3:
        st.markdown("**Numeric summary**")
        st.dataframe(insights["numeric_summary"])
    with st.expander("Missing values per column"):
        st.dataframe(eda.missing_summary(df))

    st.subheader("EDA charts")
    if not list(CHARTS_DIR.glob("*.png")):
        eda.generate_charts(df)
    cols = st.columns(2)
    for i, path in enumerate(sorted(CHARTS_DIR.glob("*.png"))):
        cols[i % 2].image(str(path), width="stretch")

with tab_model:
    metrics = ml.load_metrics()
    if not metrics:
        st.warning("No trained model yet. Click 'Re-train model only' in the sidebar.")
    else:
        st.markdown(
            f"**Task:** predict whether a university has an *academic domain* "
            f"(`.edu`, `edu.*`, `ac.*`) from its country, name text, number of "
            f"domains/web pages, state/province and https usage. "
            f"**Target balance:** {metrics['academic_pct']}% academic.")
        st.caption("Domain columns (tld, domain_type, ...) are NOT used as features, "
                   "otherwise the model would simply read the answer (data leakage).")

        st.subheader("Held-out test set results")
        test, base = metrics["test"], metrics["baseline_test"]
        cols = st.columns(5)
        for col, key, label in zip(
                cols, ["accuracy", "precision", "recall", "f1", "roc_auc"],
                ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]):
            col.metric(label, f"{test[key]:.3f}", delta=f"{test[key] - base[key]:+.3f} vs baseline")
        st.caption(f"Baseline = a dummy model that always predicts the majority class. "
                   f"Train rows: {metrics['n_train']:,} | Test rows: {metrics['n_test']:,}")

        st.subheader("Best model (chosen by 5-fold cross-validation)")
        st.write(f"**{metrics['best_model']}**  |  mean CV F1 on train set: "
                 f"**{metrics['best_cv_f1']}**")
        st.json(metrics["best_params"], expanded=False)

        if CV_RESULTS_PATH.exists():
            st.markdown("**Top 10 hyperparameter combinations tried**")
            st.dataframe(pd.read_csv(CV_RESULTS_PATH).head(10),
                         width="stretch", hide_index=True)

        st.subheader("Charts")
        cols = st.columns(2)
        for i, path in enumerate(sorted(ML_DIR.glob("*.png"))):
            cols[i % 2].image(str(path), width="stretch")

with tab_predict:
    st.write("Enter details of a university and the trained pipeline will predict "
             "whether it uses an academic domain.")
    model = get_model(model_version())
    if model is None:
        st.info("Model not available yet. Train it from the sidebar.")
    else:
        codes = sorted(df["country_code"].dropna().astype(str).unique())
        with st.form("predict_form"):
            name = st.text_input("University name", "Example Institute of Technology")
            code = st.selectbox("Country code", codes,
                                index=codes.index("US") if "US" in codes else 0)
            n_domains = st.number_input("Number of domains", 1, 10, 1)
            n_pages = st.number_input("Number of web pages", 1, 10, 1)
            has_state = st.checkbox("State/province is listed")
            https = st.checkbox("Website uses https", value=True)
            go = st.form_submit_button("Predict")
        if go:
            label, prob = ml.predict_one(model, name, code, n_domains, n_pages,
                                         has_state, https)
            if label == 1:
                st.success(f"Prediction: ACADEMIC domain (probability {prob:.1%})")
            else:
                st.warning(f"Prediction: OTHER domain (academic probability {prob:.1%})")