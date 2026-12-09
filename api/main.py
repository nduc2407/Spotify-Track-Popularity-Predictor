"""FastAPI Serving Application (Section 10.1).

Endpoints:
- POST /predict
- POST /whatif
- GET  /similar/{track_id}
- GET  /health
- GET  /model-info
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from api.schemas import (
    FeatureContribution,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    SimilarTrackItem,
    WhatIfRequest,
    WhatIfResponse,
)
from src.explain.shap_utils import compute_feature_attributions, top_k_contributors_for_instance
from src.explain.whatif import SimilarTrackRecommender, WhatIfSimulator
from src.pipeline.runner import SpotifyPopularityPipeline

logger = logging.getLogger("spotify_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = FastAPI(
    title="Spotify Track Popularity Predictor API",
    version="0.1.0",
    description=(
        "Multimodal popularity inference, conformal intervals, SHAP explanations & What-If."
    ),
)

_STATE: dict[str, Any] = {}
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
RATE_LIMIT_MAX_REQ = int(os.getenv("API_RATE_LIMIT_PER_MIN", "120"))


def _get_bundle() -> dict[str, Any]:
    if "bundle" in _STATE:
        return _STATE["bundle"]

    bundle_path = Path(os.getenv("SERVING_BUNDLE_PATH", "outputs/serving_bundle.pkl"))
    if bundle_path.exists():
        with open(bundle_path, "rb") as fh:
            bundle = pickle.load(fh)
    else:
        logger.info("No serialized bundle found at %s; bootstrapping default bundle.", bundle_path)
        pipeline = SpotifyPopularityPipeline()
        train_df, _, _ = pipeline.prepare_data(use_synthetic_if_missing=True)
        bundle = pipeline.train_and_export_serving_bundle(train_df, artifact_path=bundle_path)

    bundle["recommender"] = SimilarTrackRecommender(
        bundle["catalog_df"], bundle["catalog_features"]
    )
    bundle["whatif"] = WhatIfSimulator(bundle["feature_pipeline"], bundle["point_model"])
    _STATE["bundle"] = bundle
    return bundle


@app.middleware("http")
async def audit_and_rate_limit_middleware(request: Request, call_next: Any) -> Any:
    """Enforce per-IP sliding-window rate limiting and privacy-safe structured request logging."""
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    q = _RATE_BUCKETS[client_ip]
    while q and now - q[0] > 60.0:
        q.popleft()
    if len(q) >= RATE_LIMIT_MAX_REQ:
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})
    q.append(now)

    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # Privacy-safe log: logs route, status, and latency without sensitive user payloads
    logger.info(
        "method=%s path=%s status=%d latency_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


def _resolve_track_row(
    bundle: dict[str, Any], track_id: str | None, features_obj: Any
) -> pd.DataFrame:
    if features_obj is not None:
        return pd.DataFrame([features_obj.model_dump()])
    catalog: pd.DataFrame = bundle["catalog_df"]
    matched = catalog.loc[catalog["track_id"].astype(str) == str(track_id)]
    if matched.empty:
        raise HTTPException(status_code=404, detail=f"track_id '{track_id}' not found in catalog.")
    return matched.iloc[:1].copy().reset_index(drop=True)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    b = _get_bundle()
    return ModelInfoResponse(
        model_version=str(b["model_version"]),
        trained_at=str(b["trained_at"]),
        enabled_blocks=list(b["enabled_blocks"]),
        metrics=dict(b["validation_metrics"]),
    )


@app.post("/predict", response_model=PredictResponse)
def predict_popularity(req: PredictRequest) -> PredictResponse:
    b = _get_bundle()
    row_df = _resolve_track_row(b, req.track_id, req.features)
    fp = b["feature_pipeline"]
    feat_df = fp.transform(row_df)
    x_mat = feat_df.to_numpy(dtype=np.float32)

    pop_score = float(b["point_model"].predict(x_mat)[0])
    _, lo, hi = b["conformal_model"].predict_interval(x_mat)

    shap_vals = compute_feature_attributions(
        b["point_model"], x_mat, b["background_features"], fp.feature_names
    )
    top5 = top_k_contributors_for_instance(shap_vals[0], fp.feature_names, k=5)

    return PredictResponse(
        track_id=str(row_df["track_id"].iloc[0]),
        popularity=pop_score,
        interval_80=(float(lo[0]), float(hi[0])),
        top_contributors=[FeatureContribution(**item) for item in top5],
    )


@app.post("/whatif", response_model=WhatIfResponse)
def simulate_whatif(req: WhatIfRequest) -> WhatIfResponse:
    b = _get_bundle()
    row_df = _resolve_track_row(b, req.track_id, req.base_features)
    try:
        res = b["whatif"].simulate(row_df, req.changes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WhatIfResponse(**res)


@app.get("/similar/{track_id}", response_model=list[SimilarTrackItem])
def get_similar_tracks(
    track_id: str, k: int = Query(default=5, ge=1, le=25)
) -> list[SimilarTrackItem]:
    b = _get_bundle()
    try:
        items = b["recommender"].find_similar_higher_popularity(track_id=track_id, k=k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [SimilarTrackItem(**item) for item in items]
