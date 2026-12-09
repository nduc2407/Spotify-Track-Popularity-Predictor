"""Privacy & copyright-compliant lyrics feature extractor.

IMPORTANT LEGAL CONSTRAINT (Sections 3.1, 5E, 14):
Raw lyrics text MUST NEVER be persisted to disk, logged, or redistributed.
Only derived statistical features and dense embeddings are cached/saved.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

_POSITIVE_LEXICON = {
    "love",
    "happy",
    "shine",
    "bright",
    "dance",
    "joy",
    "dream",
    "good",
    "smile",
    "party",
}
_NEGATIVE_LEXICON = {
    "sad",
    "pain",
    "cry",
    "dark",
    "lonely",
    "broken",
    "hurt",
    "hate",
    "tears",
    "lost",
}


class LyricsFeatureExtractor:
    """In-memory extractor converting transient lyrics text into numerical features only."""

    def __init__(
        self,
        embedding_model_name: str = "intfloat/multilingual-e5-base",
        use_pretrained_encoder: bool = False,
        store_raw_text: bool = False,
    ) -> None:
        if store_raw_text:
            raise ValueError(
                "Compliance violation: store_raw_text=True is disallowed. "
                "Only extracted NLP statistics and vectors may be stored."
            )
        self.embedding_model_name = embedding_model_name
        self.use_pretrained_encoder = use_pretrained_encoder
        self._encoder: Any = None

    def _load_encoder(self) -> Any:
        if self._encoder is None and self.use_pretrained_encoder:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model_name)
        return self._encoder

    @staticmethod
    def extract_lexical_stats(text: str) -> dict[str, float]:
        """Compute length, type-token ratio (TTR), and lightweight sentiment score."""
        if not text or not text.strip():
            return {
                "lyrics_char_len": 0.0,
                "lyrics_word_count": 0.0,
                "lyrics_ttr": 0.0,
                "lyrics_sentiment": 0.0,
            }
        tokens = re.findall(r"\b\w+\b", text.lower())
        word_count = len(tokens)
        if word_count == 0:
            return {
                "lyrics_char_len": float(len(text)),
                "lyrics_word_count": 0.0,
                "lyrics_ttr": 0.0,
                "lyrics_sentiment": 0.0,
            }
        unique_count = len(set(tokens))
        pos = sum(1 for tok in tokens if tok in _POSITIVE_LEXICON)
        neg = sum(1 for tok in tokens if tok in _NEGATIVE_LEXICON)
        sentiment = (pos - neg) / max(pos + neg, 1)
        return {
            "lyrics_char_len": float(len(text)),
            "lyrics_word_count": float(word_count),
            "lyrics_ttr": float(unique_count / word_count),
            "lyrics_sentiment": float(sentiment),
        }

    def process_transient_batch(
        self, items: list[dict[str, str]], fallback_dim: int = 32
    ) -> pd.DataFrame:
        """Process [{'track_id': ..., 'lyrics_text': ...}] into safe numeric features."""
        rows: list[dict[str, Any]] = []
        texts = [item.get("lyrics_text", "") or "" for item in items]

        encoder = self._load_encoder()
        if encoder is not None and texts:
            prefixed = [f"passage: {t}" if t else "passage: empty" for t in texts]
            embeddings = np.asarray(encoder.encode(prefixed, normalize_embeddings=True))
        else:
            embeddings = np.zeros((len(items), fallback_dim), dtype=np.float32)

        for idx, item in enumerate(items):
            stats = self.extract_lexical_stats(texts[idx])
            record: dict[str, Any] = {"track_id": item["track_id"], **stats}
            for dim_i, val in enumerate(embeddings[idx]):
                record[f"lyrics_emb_{dim_i}"] = float(val)
            rows.append(record)

        # Transient `texts` goes out of scope immediately; output contains zero raw text
        return pd.DataFrame(rows)
