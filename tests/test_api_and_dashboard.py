"""In-process integration tests for FastAPI endpoints and Streamlit 3-tab dashboard."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_fastapi_all_endpoints() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json() == {"status": "ok"}

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert "model_version" in info and "metrics" in info

    r_pred = client.post(
        "/predict",
        json={
            "features": {
                "track_name": "Neon Midnight",
                "artist_followers": 120000,
                "genre": "pop",
                "danceability": 0.78,
                "energy": 0.82,
                "valence": 0.64,
                "tempo": 124.0,
            }
        },
    )
    assert r_pred.status_code == 200
    pred_body = r_pred.json()
    assert 0.0 <= pred_body["popularity"] <= 100.0
    assert len(pred_body["interval_80"]) == 2
    assert pred_body["interval_80"][0] <= pred_body["interval_80"][1]
    assert len(pred_body["top_contributors"]) == 5

    r_whatif = client.post(
        "/whatif",
        json={
            "base_features": {"danceability": 0.50, "energy": 0.50, "tempo": 110.0},
            "changes": {"danceability": 0.88, "energy": 0.85},
        },
    )
    assert r_whatif.status_code == 200
    assert "delta" in r_whatif.json()


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert len(at.exception) == 0, f"Streamlit raised exceptions: {at.exception}"
