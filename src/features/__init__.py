"""Feature Store Registry: Build modular feature pipelines from config or ablation lists."""

from __future__ import annotations

from typing import Any

from src.features.album import AlbumFeatureBlock
from src.features.artist import ArtistFeatureBlock
from src.features.audio import AudioFeatureBlock
from src.features.base import BaseFeatureBlock, FeaturePipeline
from src.features.lyrics import LyricsFeatureBlock
from src.features.meta import MetadataFeatureBlock
from src.features.signal import SignalFeatureBlock

ALL_BLOCK_IDS = ("A", "B", "C", "D", "E", "F")


def build_feature_pipeline(
    model_cfg: dict[str, Any] | None = None,
    enabled_blocks: list[str] | None = None,
    seed: int = 42,
) -> FeaturePipeline:
    """Instantiate a FeaturePipeline with selected blocks (for normal training or E1/E2 ablation)."""
    fb_cfg = (model_cfg or {}).get("feature_blocks", {})

    def _is_on(block_letter: str, cfg_key: str, default: bool = True) -> bool:
        if enabled_blocks is not None:
            return block_letter in enabled_blocks
        return bool(fb_cfg.get(cfg_key, {}).get("enabled", default))

    blocks: list[BaseFeatureBlock] = []

    if _is_on("A", "A_audio", True):
        acfg = fb_cfg.get("A_audio", {})
        blocks.append(
            AudioFeatureBlock(
                numeric_cols=acfg.get("numeric_cols"),
                scale_numeric=acfg.get("scaler", "standard") == "standard",
            )
        )

    if _is_on("B", "B_metadata", True):
        bcfg = fb_cfg.get("B_metadata", {})
        blocks.append(
            MetadataFeatureBlock(
                target_encode_cols=bcfg.get("target_encode_cols"),
                oof_folds=int(bcfg.get("oof_folds", 5)),
                smoothing=float(bcfg.get("oof_smoothing", 10.0)),
                seed=seed,
            )
        )

    if _is_on("C", "C_artist", True):
        ccfg = fb_cfg.get("C_artist", {})
        blocks.append(
            ArtistFeatureBlock(
                hit_threshold=float(ccfg.get("hit_threshold", 75.0)),
            )
        )

    if _is_on("D", "D_album", True):
        dcfg = fb_cfg.get("D_album", {})
        blocks.append(
            AlbumFeatureBlock(
                major_label_keywords=dcfg.get("major_label_keywords"),
            )
        )

    if _is_on("E", "E_lyrics", False):
        ecfg = fb_cfg.get("E_lyrics", {})
        blocks.append(
            LyricsFeatureBlock(
                pca_components=int(ecfg.get("pca_components", 32)),
            )
        )

    if _is_on("F", "F_signal", False):
        fcfg = fb_cfg.get("F_signal", {})
        blocks.append(
            SignalFeatureBlock(
                pca_components=int(fcfg.get("pca_components", 64)),
            )
        )

    return FeaturePipeline(blocks)


__all__ = [
    "ALL_BLOCK_IDS",
    "AlbumFeatureBlock",
    "ArtistFeatureBlock",
    "AudioFeatureBlock",
    "BaseFeatureBlock",
    "FeaturePipeline",
    "LyricsFeatureBlock",
    "MetadataFeatureBlock",
    "SignalFeatureBlock",
    "build_feature_pipeline",
]
