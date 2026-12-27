import json
import logging
import re
from typing import Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

logger = logging.getLogger(__name__)

class UniversityRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str
    country: str
    alpha_two_code: str = Field(pattern=r"^[A-Z]{2}$")
    state_province: Optional[str] = Field(default=None, alias="state-province")
    domains: list[str] = Field(default_factory=list)
    web_pages: list[str] = Field(default_factory=list)

    @field_validator("name", "country")
    @classmethod
    def not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("alpha_two_code", mode="before")
    @classmethod
    def clean_code(cls, value):
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("state_province", mode="before")
    @classmethod
    def clean_state(cls, value):
        if not isinstance(value, str):
            return None
        return value.strip() or None

    @field_validator("domains", mode="before")
    @classmethod
    def clean_domains(cls, value):
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("domains must be a list")
        cleaned = []
        for item in value:
            if not isinstance(item, str):
                continue
            d = re.sub(r"^https?://", "", item.strip().lower()).split("/")[0]
            if d.startswith("www."):
                d = d[4:]
            if d and d not in cleaned:
                cleaned.append(d)
        return cleaned

    @field_validator("web_pages", mode="before")
    @classmethod
    def clean_web_pages(cls, value):
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("web_pages must be a list")
        cleaned = []
        for item in value:
            if not isinstance(item, str):
                continue
            url = item.strip()
            if url.lower().startswith(("http://", "https://")) and url not in cleaned:
                cleaned.append(url)
        return cleaned


def validate_records(raw_records: list):
    valid, rejected = [], []
    for record in raw_records:
        try:
            valid.append(UniversityRecord.model_validate(record).model_dump())
        except ValidationError as exc:
            reasons = "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            rejected.append({"raw_record": json.dumps(record, default=str),
                             "error": reasons})
            logger.debug("Rejected record: %s", reasons)
    return valid, rejected

def classify_domains(domains: list) -> str:
    if any(d.endswith(".edu") for d in domains):
        return "edu"
    if any(re.search(r"\.(edu|ac)\.", d) for d in domains):
        return "academic_other"
    return "other"


def build_dataframe(valid_records: list) -> pd.DataFrame:
    df = pd.DataFrame(valid_records).rename(columns={"alpha_two_code": "country_code"})

    for col in ["name", "country"]:
        df[col] = df[col].str.replace(r"\s+", " ", regex=True).str.strip()

    key = df["name"].str.lower() + "|" + df["country_code"]
    df = df.loc[~key.duplicated()].reset_index(drop=True)

    df["primary_domain"] = df["domains"].apply(lambda d: d[0] if d else None)
    df["primary_website"] = df["web_pages"].apply(lambda w: w[0] if w else None)
    df["domain_count"] = df["domains"].str.len()
    df["web_page_count"] = df["web_pages"].str.len()
    df["has_multiple_domains"] = df["domain_count"] > 1
    df["tld"] = df["primary_domain"].str.split(".").str[-1]    
    df["domain_type"] = df["domains"].apply(classify_domains)
    df["has_edu_domain"] = df["domain_type"] == "edu"
    df["is_academic_domain"] = df["domain_type"] != "other"

    df["all_domains"] = df["domains"].str.join(";")
    df["all_web_pages"] = df["web_pages"].str.join(";")
    df = df.drop(columns=["domains", "web_pages"])

    columns = ["name", "country", "country_code", "state_province",
               "primary_domain", "primary_website", "all_domains", "all_web_pages",
               "domain_count", "web_page_count", "has_multiple_domains",
               "tld", "domain_type", "has_edu_domain", "is_academic_domain"]
    return df[columns].sort_values(["country", "name"]).reset_index(drop=True)


def transform_records(raw_records: list):

    valid, rejected = validate_records(raw_records)
    if not valid:
        raise ValueError("No valid records after validation - nothing to load.")

    df = build_dataframe(valid)
    rejected_df = pd.DataFrame(rejected, columns=["raw_record", "error"])

    stats = {
        "total_records": len(raw_records),
        "valid_records": len(valid),
        "rejected_records": len(rejected),
        "duplicates_removed": len(valid) - len(df),
        "final_records": len(df),
    }
    logger.info("Validation: %d valid, %d rejected, %d duplicates removed",
                stats["valid_records"], stats["rejected_records"],
                stats["duplicates_removed"])
    return df, rejected_df, stats