import logging

import matplotlib
matplotlib.use("Agg")                    
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import CHARTS_DIR

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")
BLUE = "#4C72B0"


def print_overview(df: pd.DataFrame, stats: dict) -> None:
    print("\n" + "=" * 60)
    print("EDA REPORT")
    print("=" * 60)
    print(f"\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nColumn data types:")
    print(df.dtypes.to_string())
    if stats:
        print("\nRecord counts:")
        print(f"  Total downloaded : {stats.get('total_records')}")
        print(f"  Valid            : {stats.get('valid_records')}")
        print(f"  Rejected         : {stats.get('rejected_records')}")
        print(f"  Duplicates dropped: {stats.get('duplicates_removed')}")
        print(f"  Final (loaded)   : {stats.get('final_records')}")


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isna().sum()
    out = pd.DataFrame({"missing": missing,
                        "missing_pct": (missing / len(df) * 100).round(2)})
    return out


def compute_insights(df: pd.DataFrame) -> dict:
    top_countries = (df["country"].value_counts().head(15)
                     .rename_axis("country").reset_index(name="universities"))

    domain_type = (df["domain_type"].value_counts()
                   .rename_axis("domain_type").reset_index(name="universities"))
    domain_type["percent"] = (domain_type["universities"] / len(df) * 100).round(1)

    top10 = df["country"].value_counts().head(10).index
    academic_share = (df[df["country"].isin(top10)]
                      .groupby("country")["is_academic_domain"].mean().mul(100).round(1)
                      .sort_values(ascending=False)
                      .reset_index(name="academic_domain_pct"))

    return {
        "top_countries": top_countries,
        "multi_domain_pct": round(df["has_multiple_domains"].mean() * 100, 2),
        "multi_webpage_pct": round((df["web_page_count"] > 1).mean() * 100, 2),
        "domain_type": domain_type,
        "numeric_summary": df[["domain_count", "web_page_count"]].describe().round(2),
        "top_tlds": (df["tld"].value_counts().head(10)
                     .rename_axis("tld").reset_index(name="universities")),
        "academic_share": academic_share,
    }


def print_insights(insights: dict, df: pd.DataFrame) -> None:
    print("\nMissing / null summary:")
    print(missing_summary(df).to_string())
    print("\nSummary statistics (numeric columns):")
    print(insights["numeric_summary"].to_string())
    print(f"\nCountries covered: {df['country'].nunique()}")
    print("\nTop 15 countries by university count:")
    print(insights["top_countries"].to_string(index=False))
    print(f"\nUniversities with multiple domains : {insights['multi_domain_pct']}%")
    print(f"Universities with multiple web pages: {insights['multi_webpage_pct']}%")
    print("\n.edu vs academic vs other domains:")
    print(insights["domain_type"].to_string(index=False))
    print("\nTop 10 primary TLDs:")
    print(insights["top_tlds"].to_string(index=False))


def _save(fig, filename: str):
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def generate_charts(df: pd.DataFrame) -> dict:
    ins = compute_insights(df)
    paths = {}

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=ins["top_countries"], x="universities", y="country",
                color=BLUE, ax=ax)
    ax.set_title("Top 15 Countries by Number of Universities")
    ax.set_xlabel("Number of universities")
    ax.set_ylabel("Country")
    paths["01_top_countries.png"] = _save(fig, "01_top_countries.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=ins["domain_type"], x="domain_type", y="universities",
                color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0])
    ax.set_title("Domain Patterns: .edu vs Other Academic vs Other")
    ax.set_xlabel("Domain type")
    ax.set_ylabel("Number of universities")
    paths["02_domain_types.png"] = _save(fig, "02_domain_types.png")

    counts = df["domain_count"].clip(upper=4).value_counts().sort_index()
    labels = ["4+" if i >= 4 else str(i) for i in counts.index]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(x=labels, y=counts.values, color=BLUE, ax=ax)
    ax.bar_label(ax.containers[0])
    ax.set_title("Number of Domains Listed per University")
    ax.set_xlabel("Domains per university")
    ax.set_ylabel("Number of universities")
    paths["03_domains_per_university.png"] = _save(fig, "03_domains_per_university.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=ins["academic_share"], x="academic_domain_pct", y="country",
                color=BLUE, ax=ax)
    ax.set_xlim(0, 100)
    ax.set_title("Share of Universities with an Academic Domain (Top 10 Countries)")
    ax.set_xlabel("% of universities (.edu / edu. / ac. domains)")
    ax.set_ylabel("Country")
    paths["04_academic_share_by_country.png"] = _save(fig, "04_academic_share_by_country.png")

    logger.info("Saved %d charts to %s", len(paths), CHARTS_DIR)
    return paths


def run_eda(df: pd.DataFrame, stats: dict) -> dict:
    print_overview(df, stats)
    insights = compute_insights(df)
    print_insights(insights, df)
    generate_charts(df)
    return insights