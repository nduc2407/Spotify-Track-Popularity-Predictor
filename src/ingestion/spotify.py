"""Spotify Web API, Kaggle dataset loader, and weekly popularity snapshot collector."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import DiskCache, load_dataframe, save_dataframe

logger = logging.getLogger(__name__)


class KaggleSpotifyLoader:
    """Loader for base Kaggle Spotify Tracks dataset with provenance metadata."""

    def __init__(self, dataset_version: str = "v1.0", collection_date: str | None = None) -> None:
        self.dataset_version = dataset_version
        self.collection_date = collection_date or datetime.now(UTC).strftime("%Y-%m-%d")

    def load(self, path: str | Path) -> pd.DataFrame:
        df = load_dataframe(path).copy()
        df["source_version"] = self.dataset_version
        df["collection_date"] = self.collection_date
        return df


class SpotifyAPIClient:
    """Resilient Spotify Web API wrapper with retry, rate-limiting, and disk cache."""

    def __init__(
        self,
        cache_dir: str | Path = ".cache/ingestion",
        batch_size: int = 50,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
        rate_limit_rps: float = 5.0,
    ) -> None:
        self.cache = DiskCache(cache_dir)
        self.batch_size = min(batch_size, 50)
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.min_interval = 1.0 / max(rate_limit_rps, 0.1)
        self._last_call = 0.0
        self._client: Any = None

    def _get_spotipy(self) -> Any:
        if self._client is not None:
            return self._client
        import spotipy
        from spotipy.oauth2 import SpotifyClientCredentials

        client_id = os.getenv("SPOTIPY_CLIENT_ID")
        client_secret = os.getenv("SPOTIPY_CLIENT_SECRET")
        if not client_id or not client_secret:
            raise OSError(
                "Missing SPOTIPY_CLIENT_ID / SPOTIPY_CLIENT_SECRET environment variables."
            )
        auth_manager = SpotifyClientCredentials(client_id=client_id, client_secret=client_secret)
        self._client = spotipy.Spotify(auth_manager=auth_manager)
        return self._client

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()

    def _call_with_retry(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(1, self.max_retries + 1):
            try:
                self._throttle()
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt == self.max_retries:
                    raise
                sleep_sec = self.backoff_factor**attempt
                logger.warning(
                    "Spotify API error (%s) on attempt %d/%d; retrying in %.1fs",
                    exc,
                    attempt,
                    self.max_retries,
                    sleep_sec,
                )
                time.sleep(sleep_sec)
        return None

    def fetch_tracks_metadata(self, track_ids: list[str]) -> pd.DataFrame:
        """Fetch track metadata, ISRC, preview URL, and primary artist IDs."""
        records: list[dict[str, Any]] = []
        uncached: list[str] = []

        for tid in track_ids:
            cached = self.cache.get("spotify_track", tid)
            if cached is not None:
                records.append(cached)
            else:
                uncached.append(tid)

        if uncached:
            sp = self._get_spotipy()
            for idx in range(0, len(uncached), self.batch_size):
                batch = uncached[idx : idx + self.batch_size]
                resp = self._call_with_retry(sp.tracks, batch)
                for item in (resp or {}).get("tracks", []):
                    if not item:
                        continue
                    artists = item.get("artists") or [{}]
                    album = item.get("album") or {}
                    parsed = {
                        "track_id": item["id"],
                        "isrc": (item.get("external_ids") or {}).get("isrc"),
                        "popularity_live": item.get("popularity"),
                        "preview_url": item.get("preview_url"),
                        "artist_id": artists[0].get("id"),
                        "num_artists": len(artists),
                        "album_type": album.get("album_type"),
                        "release_date": album.get("release_date"),
                        "track_number": item.get("track_number"),
                        "total_tracks": album.get("total_tracks"),
                    }
                    self.cache.set("spotify_track", item["id"], parsed)
                    records.append(parsed)

        return pd.DataFrame(records)

    def collect_weekly_snapshot(
        self, track_ids: list[str], snapshot_path: str | Path, week_index: int
    ) -> pd.DataFrame:
        """Append a weekly popularity snapshot for temporal trajectory modeling (RQ7)."""
        live_df = self.fetch_tracks_metadata(track_ids)
        now_iso = datetime.now(UTC).strftime("%Y-%m-%d")
        snap = pd.DataFrame(
            {
                "track_id": live_df["track_id"],
                "snapshot_date": now_iso,
                "weeks_since_release": week_index,
                "popularity": live_df["popularity_live"],
            }
        )
        target = Path(snapshot_path)
        if target.exists() or target.with_suffix(".pkl").exists():
            existing = load_dataframe(target)
            snap = pd.concat([existing, snap], ignore_index=True)
        save_dataframe(snap, target)
        return snap


def generate_synthetic_spotify_dataset(
    n_tracks: int = 400,
    n_artists: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic multimodal synthetic dataset for CI, testing, and dry-run pipelines."""
    rng = np.random.default_rng(seed)
    artist_ids = [f"art_{i:04d}" for i in range(n_artists)]
    artist_names = [f"Artist {i:04d}" for i in range(n_artists)]
    artist_followers_map = {aid: int(np.exp(rng.uniform(6.0, 15.5))) for aid in artist_ids}
    artist_base_skill = {aid: rng.normal(0.0, 12.0) for aid in artist_ids}

    genres = ["pop", "hip-hop", "rock", "edm", "latin", "indie", "r-n-b", "k-pop"]
    languages = ["en", "es", "ko", "vi", "fr", "pt"]
    countries = ["US", "GB", "KR", "VN", "ES", "BR", "DE"]
    labels = [
        "Universal Music Group",
        "Sony Music Entertainment",
        "Warner Records",
        "Indie Star Records",
        "Bedroom Collective",
        "Sub Pop",
    ]
    album_types = ["single", "album", "compilation"]

    chosen_idx = rng.integers(0, n_artists, size=n_tracks)
    years = rng.integers(2016, 2026, size=n_tracks)
    months = rng.integers(1, 13, size=n_tracks)
    days = rng.integers(1, 28, size=n_tracks)

    rows: list[dict[str, Any]] = []
    for i in range(n_tracks):
        aid = artist_ids[chosen_idx[i]]
        aname = artist_names[chosen_idx[i]]
        danceability = float(np.clip(rng.beta(5, 3), 0.0, 1.0))
        energy = float(np.clip(rng.beta(5, 3), 0.0, 1.0))
        valence = float(np.clip(rng.beta(4, 4), 0.0, 1.0))
        loudness = float(np.clip(rng.normal(-6.5, 3.0), -40.0, 2.0))
        speechiness = float(np.clip(rng.beta(1.5, 8), 0.0, 1.0))
        acousticness = float(np.clip(rng.beta(2, 5), 0.0, 1.0))
        instrumentalness = float(np.clip(rng.beta(1, 12), 0.0, 1.0))
        liveness = float(np.clip(rng.beta(2, 8), 0.0, 1.0))
        tempo = float(np.clip(rng.normal(120.0, 24.0), 50.0, 220.0))
        followers = artist_followers_map[aid]
        genre = str(rng.choice(genres, p=[0.24, 0.18, 0.14, 0.12, 0.10, 0.09, 0.07, 0.06]))
        lang = (
            "en"
            if genre in {"pop", "rock", "hip-hop"} and rng.random() < 0.75
            else str(rng.choice(languages))
        )
        label = str(rng.choice(labels))
        country = "US" if lang == "en" and rng.random() < 0.6 else str(rng.choice(countries))

        # Construct realistic target signal (audio + strong artist signal + noise + occasional 0s)
        latent_pop = (
            18.0
            + 12.0 * danceability
            + 8.0 * energy
            + 4.0 * valence
            + 3.2 * np.log1p(followers)
            + artist_base_skill[aid]
            + (4.5 if "Universal" in label or "Sony" in label or "Warner" in label else 0.0)
            + rng.normal(0.0, 7.5)
        )
        popularity = int(np.clip(round(latent_pop), 0, 100))
        if rng.random() < 0.06:
            popularity = 0

        row: dict[str, Any] = {
            "track_id": f"trk_{i:06d}",
            "isrc": f"USRC1{years[i] % 100:02d}{i:05d}",
            "track_name": f"Song Title {i} (feat. Guest)" if i % 7 == 0 else f"Track Number {i}",
            "artist_id": aid,
            "artist_name": aname,
            "artist_followers": followers,
            "genre": genre,
            "language": lang,
            "explicit": int(rng.random() < 0.22),
            "release_date": f"{years[i]:04d}-{months[i]:02d}-{days[i]:02d}",
            "release_year": int(years[i]),
            "num_artists": 2 if i % 7 == 0 else 1,
            "album_type": str(rng.choice(album_types, p=[0.45, 0.48, 0.07])),
            "track_number": int(rng.integers(1, 15)),
            "total_tracks": int(rng.integers(1, 18)),
            "record_label": label,
            "label_country": country,
            "danceability": danceability,
            "energy": energy,
            "loudness": loudness,
            "speechiness": speechiness,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "valence": valence,
            "tempo": tempo,
            "key": int(rng.integers(0, 12)),
            "mode": int(rng.integers(0, 2)),
            "duration_ms": int(rng.normal(205_000, 35_000)),
            "time_signature": int(rng.choice([3, 4, 5], p=[0.06, 0.90, 0.04])),
            "lyrics_word_count": int(max(20, rng.normal(260, 80))),
            "lyrics_ttr": float(np.clip(rng.normal(0.45, 0.12), 0.05, 1.0)),
            "lyrics_sentiment": float(np.clip(rng.normal(0.1, 0.45), -1.0, 1.0)),
            "lyrics_topic_id": int(rng.integers(0, 8)),
            "popularity": popularity,
        }
        # Pre-extracted synthetic lyrics & audio embedding dimensions (no raw text/audio stored)
        for d in range(16):
            row[f"lyrics_emb_{d}"] = float(0.15 * valence + rng.normal(0.0, 1.0))
        for d in range(16):
            row[f"audio_emb_{d}"] = float(
                0.20 * energy + 0.15 * danceability + rng.normal(0.0, 1.0)
            )
        rows.append(row)

    return pd.DataFrame(rows)
