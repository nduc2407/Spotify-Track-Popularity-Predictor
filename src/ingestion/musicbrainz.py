"""MusicBrainz API client for record label, label country, and release enrichment."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.utils.io import DiskCache

logger = logging.getLogger(__name__)


class MusicBrainzClient:
    """Rate-limited MusicBrainz client (strictly <= 1 request/second per policy)."""

    BASE_URL = "https://musicbrainz.org/ws/2"

    def __init__(
        self,
        user_agent: str = "SpotifyPopularityAcademicResearch/0.1 (contact@university.edu)",
        cache_dir: str | Path = ".cache/ingestion",
        max_retries: int = 3,
        rate_limit_rps: float = 1.0,
    ) -> None:
        self.user_agent = user_agent
        self.cache = DiskCache(cache_dir)
        self.max_retries = max_retries
        self.min_interval = 1.0 / min(max(rate_limit_rps, 0.1), 1.0)
        self._last_call = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()

    def lookup_by_isrc(self, isrc: str) -> dict[str, Any]:
        """Fetch recording/release label and country metadata for an ISRC."""
        cached = self.cache.get("musicbrainz_isrc", isrc)
        if cached is not None:
            return cached

        url = f"{self.BASE_URL}/isrc/{isrc}"
        params = {"inc": "releases+labels", "fmt": "json"}
        headers = {"User-Agent": self.user_agent}

        for attempt in range(1, self.max_retries + 1):
            try:
                self._throttle()
                resp = requests.get(url, params=params, headers=headers, timeout=15)
                if resp.status_code == 404:
                    empty = {"isrc": isrc, "record_label": None, "label_country": None}
                    self.cache.set("musicbrainz_isrc", isrc, empty)
                    return empty
                resp.raise_for_status()
                payload = resp.json()
                parsed = self._parse_isrc_payload(isrc, payload)
                self.cache.set("musicbrainz_isrc", isrc, parsed)
                return parsed
            except Exception as exc:
                if attempt == self.max_retries:
                    logger.warning("MusicBrainz lookup failed for %s: %s", isrc, exc)
                    return {"isrc": isrc, "record_label": None, "label_country": None}
                time.sleep(1.5**attempt)
        return {"isrc": isrc, "record_label": None, "label_country": None}

    @staticmethod
    def _parse_isrc_payload(isrc: str, payload: dict[str, Any]) -> dict[str, Any]:
        recordings = payload.get("recordings") or []
        if not recordings:
            return {"isrc": isrc, "record_label": None, "label_country": None}
        releases = recordings[0].get("releases") or []
        if not releases:
            return {"isrc": isrc, "record_label": None, "label_country": None}

        first_release = releases[0]
        country = first_release.get("country")
        label_info = first_release.get("label-info") or []
        label_name = None
        if label_info and isinstance(label_info[0].get("label"), dict):
            label_name = label_info[0]["label"].get("name")

        return {
            "isrc": isrc,
            "record_label": label_name,
            "label_country": country,
            "mb_release_date": first_release.get("date"),
        }

    def enrich_dataframe(self, df: pd.DataFrame, isrc_col: str = "isrc") -> pd.DataFrame:
        """Enrich a DataFrame of tracks by ISRC."""
        unique_isrcs = [str(x) for x in df[isrc_col].dropna().unique() if str(x).strip()]
        records = [self.lookup_by_isrc(code) for code in unique_isrcs]
        if not records:
            return df
        mb_df = pd.DataFrame(records)
        return df.merge(mb_df, on=isrc_col, how="left", suffixes=("", "_mb"))
