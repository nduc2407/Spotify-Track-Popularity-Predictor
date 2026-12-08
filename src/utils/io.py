"""Storage utilities for Parquet, DuckDB queries, and dataset hashing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


def compute_dataframe_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 fingerprint of a DataFrame for MLflow lineage."""
    row_hashes = pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes()
    col_meta = json.dumps(
        [(str(col), str(dtype)) for col, dtype in zip(df.columns, df.dtypes, strict=False)]
    ).encode("utf-8")
    digest = hashlib.sha256(col_meta + row_hashes).hexdigest()
    return digest[:16]


def save_dataframe(df: pd.DataFrame, path: str | Path) -> Path:
    """Save DataFrame to Parquet (or pickle/csv fallback if pyarrow/fastparquet unavailable)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix == ".parquet":
        try:
            df.to_parquet(target, index=False)
            return target
        except ImportError:
            fallback = target.with_suffix(".pkl")
            df.to_pickle(fallback)
            return fallback
    elif target.suffix == ".csv":
        df.to_csv(target, index=False)
        return target
    else:
        df.to_pickle(target)
        return target


def load_dataframe(path: str | Path) -> pd.DataFrame:
    """Load DataFrame from Parquet, CSV, or fallback pickle."""
    target = Path(path)
    if target.suffix == ".parquet":
        if target.exists():
            return pd.read_parquet(target)
        pkl_fallback = target.with_suffix(".pkl")
        if pkl_fallback.exists():
            return pd.read_pickle(pkl_fallback)
        csv_fallback = target.with_suffix(".csv")
        if csv_fallback.exists():
            return pd.read_csv(csv_fallback)
    elif target.suffix == ".csv":
        return pd.read_csv(target)
    elif target.suffix == ".pkl":
        return pd.read_pickle(target)
    raise FileNotFoundError(f"Dataset file not found: {target}")


def query_duckdb(sql: str, tables: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Run an analytical SQL query over Parquet files or registered DataFrames via DuckDB."""
    import duckdb

    conn = duckdb.connect(database=":memory:")
    try:
        if tables:
            for name, frame in tables.items():
                conn.register(name, frame)
        return conn.execute(sql).df()
    finally:
        conn.close()


def DiskCache(cache_dir: str | Path) -> Any:
    """Lightweight JSON disk cache helper for API ingestion responses."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)

    class _JsonDiskCache:
        def _key_path(self, namespace: str, key: str) -> Path:
            hashed = hashlib.sha256(f"{namespace}:{key}".encode()).hexdigest()[:24]
            ns_dir = root / namespace
            ns_dir.mkdir(parents=True, exist_ok=True)
            return ns_dir / f"{hashed}.json"

        def get(self, namespace: str, key: str) -> dict[str, Any] | None:
            p = self._key_path(namespace, key)
            if p.exists():
                with open(p, encoding="utf-8") as fh:
                    return json.load(fh)
            return None

        def set(self, namespace: str, key: str, payload: dict[str, Any]) -> None:
            p = self._key_path(namespace, key)
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False)

    return _JsonDiskCache()
