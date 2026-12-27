import json
import logging
import time

import requests

from src.config import DATA_DIR, RAW_JSON_PATH

logger = logging.getLogger(__name__)

API_URL = "http://universities.hipolabs.com/search"
TIMEOUT_SECONDS = 30  
MAX_RETRIES = 2        


class ExtractionError(Exception):
    """Raised when no data can be obtained (API down and no cache)."""


def _request_api(params: dict, timeout: int):
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            response = requests.get(API_URL, params=params, timeout=timeout)
            response.raise_for_status()      
            data = response.json()            
            if not isinstance(data, list):
                raise ValueError("API did not return a list")
            return data
        except (requests.RequestException, ValueError) as exc:
            logger.warning("API attempt %d failed for %s: %s", attempt, params, exc)
            time.sleep(2)                     
    return None


def _load_cache(countries):
    if not RAW_JSON_PATH.exists():
        raise ExtractionError("API unreachable and no cached data available.")
    logger.warning("Using cached data from %s", RAW_JSON_PATH)
    with open(RAW_JSON_PATH, encoding="utf-8") as f:
        cached = json.load(f)
    if countries:
        wanted = [c.lower() for c in countries]
        cached = [r for r in cached
                  if any(w in str(r.get("country", "")).lower() for w in wanted)]
    return cached


def fetch_universities(countries=None, timeout: int = TIMEOUT_SECONDS) -> list:
    queries = [{"country": c} for c in countries] if countries else [{}]
    raw, failed = [], 0

    for params in queries:
        data = _request_api(params, timeout)
        if data is None:
            failed += 1
            continue
        if not data:
            logger.warning("No results for %s (check spelling?)", params)
        raw.extend(data)

    if failed == len(queries):
        return _load_cache(countries)

    if not countries:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(RAW_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(raw, f)

    logger.info("Downloaded %d raw records", len(raw))
    return raw