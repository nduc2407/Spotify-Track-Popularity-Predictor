"""Streamlit Dashboard (Section 10.2).

Three interactive tabs:
1. Dự đoán (Prediction, 80% Conformal Interval, SHAP Attribution, What-If Sliders & Similar Tracks)
2. Khám phá (Interactive EDA & 2D Feature Projection / UMAP-PCA Clusters)
3. Mô hình (Model Comparison, Feature Block Ablation & Subgroup Fairness Audit)
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.explain.shap_utils import (
    aggregate_block_level_shap,
    compute_feature_attributions,
    top_k_contributors_for_instance,
)
from src.explain.whatif import SimilarTrackRecommender, WhatIfSimulator
from src.features.base import LinearPCAReducer
from src.pipeline.runner import SpotifyPopularityPipeline


@st.cache_resource
def load_serving_bundle() -> dict[str, Any]:
    bundle_path = Path("outputs/serving_bundle.pkl")
    if bundle_path.exists():
        with open(bundle_path, "rb") as fh:
            return pickle.load(fh)
    pipeline = SpotifyPopularityPipeline()
    train_df, _, _ = pipeline.prepare_data(use_synthetic_if_missing=True)
    return pipeline.train_and_export_serving_bundle(train_df, artifact_path=bundle_path)


def parse_spotify_track_id(text: str) -> str:
    """Extract track_id from a Spotify URL (`open.spotify.com/track/<id>`) or raw ID string."""
    match = re.search(r"track/([A-Za-z0-9_]+)", text.strip())
    return match.group(1) if match else text.strip()


def render_prediction_tab(bundle: dict[str, Any]) -> None:
    st.subheader("Dự đoán Popularity, SHAP & Phân tích What-If")
    catalog: pd.DataFrame = bundle["catalog_df"]
    fp = bundle["feature_pipeline"]

    col_left, col_right = st.columns([1, 1])
    with col_left:
        url_or_id = st.text_input(
            "Dán link Spotify hoặc chọn Track ID có sẵn",
            value=str(catalog["track_id"].iloc[0]),
        )
        tid = parse_spotify_track_id(url_or_id)
        matched = catalog.loc[catalog["track_id"].astype(str) == tid]
        base_row = matched.iloc[0].to_dict() if not matched.empty else catalog.iloc[0].to_dict()

        danceability = st.slider("Danceability", 0.0, 1.0, float(base_row["danceability"]), 0.01)
        energy = st.slider("Energy", 0.0, 1.0, float(base_row["energy"]), 0.01)
        valence = st.slider("Valence", 0.0, 1.0, float(base_row["valence"]), 0.01)
        tempo = st.slider("Tempo (BPM)", 45.0, 220.0, float(base_row["tempo"]), 1.0)
        followers = st.number_input(
            "Artist Followers", min_value=0, value=int(base_row.get("artist_followers", 10000))
        )

    query_row = dict(base_row)
    query_row.update(
        {
            "danceability": danceability,
            "energy": energy,
            "valence": valence,
            "tempo": tempo,
            "artist_followers": followers,
        }
    )
    q_df = pd.DataFrame([query_row])
    x_q = fp.transform(q_df).to_numpy(dtype=np.float32)

    score = float(bundle["point_model"].predict(x_q)[0])
    _, lo, hi = bundle["conformal_model"].predict_interval(x_q)

    with col_right:
        st.metric("Predicted Popularity (0–100)", f"{score:.1f}")
        st.caption(f"Khoảng dự đoán Conformal 80%: **[{lo[0]:.1f}, {hi[0]:.1f}]**")

        shap_vals = compute_feature_attributions(
            bundle["point_model"], x_q, bundle["background_features"], fp.feature_names
        )
        top5 = top_k_contributors_for_instance(shap_vals[0], fp.feature_names, k=5)
        st.markdown("**Top 5 yếu tố đóng góp (SHAP):**")
        st.dataframe(pd.DataFrame(top5), use_container_width=True)

        block_shap = aggregate_block_level_shap(shap_vals, fp.feature_names, fp.block_feature_map)[
            "local_block_contributions"
        ]
        block_df = pd.DataFrame(
            [{"Khối": k, "Đóng góp SHAP": float(v[0])} for k, v in block_shap.items()]
        )
        st.bar_chart(block_df.set_index("Khối"))

    st.divider()
    whatif = WhatIfSimulator(fp, bundle["point_model"])
    sim_res = whatif.simulate(
        base_row,
        {"danceability": danceability, "energy": energy, "valence": valence, "tempo": tempo},
    )
    st.info(
        f"**What-If Delta so với bản gốc:** {sim_res['delta']:+.2f} điểm "
        f"({sim_res['original_popularity']:.1f} -> {sim_res['new_popularity']:.1f}). "
        f"{sim_res['disclaimer']}"
    )

    if not matched.empty:
        rec = SimilarTrackRecommender(catalog, bundle["catalog_features"])
        sims = rec.find_similar_higher_popularity(tid, k=5)
        st.markdown("**Bài hát tương tự có Popularity cao hơn:**")
        st.dataframe(pd.DataFrame(sims), use_container_width=True)


def render_exploration_tab(bundle: dict[str, Any]) -> None:
    st.subheader("Khám phá dữ liệu (EDA) & Cụm bài hát 2D")
    catalog: pd.DataFrame = bundle["catalog_df"]
    genres = sorted(catalog["genre"].dropna().astype(str).unique())
    selected_genres = st.multiselect("Lọc theo Genre", genres, default=genres[:4])
    sub = catalog.loc[catalog["genre"].isin(selected_genres)] if selected_genres else catalog

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Phân bố Popularity**")
        hist_vals, hist_edges = np.histogram(sub["popularity"], bins=20, range=(0, 100))
        st.bar_chart(
            pd.DataFrame(
                {"Count": hist_vals},
                index=[
                    f"{int(hist_edges[i])}-{int(hist_edges[i + 1])}" for i in range(len(hist_vals))
                ],
            )
        )
    with c2:
        st.markdown("**Popularity trung bình theo Genre**")
        st.bar_chart(sub.groupby("genre")["popularity"].mean())

    st.markdown("**Không gian nhúng bài hát 2D (UMAP / SVD Projection)**")
    feats = bundle["catalog_features"]
    try:
        import umap  # type: ignore[import-not-found]

        coords = umap.UMAP(n_components=2, random_state=42).fit_transform(feats)
    except ImportError:
        coords = LinearPCAReducer(n_components=2).fit(feats).transform(feats)

    proj_df = pd.DataFrame(
        {
            "dim_1": coords[:, 0],
            "dim_2": coords[:, 1],
            "genre": catalog["genre"].astype(str),
            "popularity": catalog["popularity"],
        }
    )
    st.scatter_chart(proj_df, x="dim_1", y="dim_2", color="genre")


def render_models_tab(bundle: dict[str, Any]) -> None:
    st.subheader("So sánh mô hình, Ablation & Công bằng (Fairness)")
    st.json(bundle["validation_metrics"])

    exp_path = Path("outputs/experiment_results.json")
    base_path = Path("outputs/baseline_metrics.json")
    if base_path.exists():
        with open(base_path, encoding="utf-8") as fh:
            bdata = json.load(fh)
        fairness = bdata.get("cv_evaluation", {}).get("fairness", {}).get("dimensions", {})
        for dim_name, dim_report in fairness.items():
            st.markdown(
                f"**Kiểm toán công bằng theo `{dim_name}` "
                f"(Max MAE Gap = {dim_report['mae_gap']:.2f}):**"
            )
            st.dataframe(pd.DataFrame(dim_report["subgroups"]), use_container_width=True)

    if exp_path.exists():
        with open(exp_path, encoding="utf-8") as fh:
            edata = json.load(fh)
        st.markdown("**Kết quả Thí nghiệm đã lưu (`outputs/experiment_results.json`):**")
        st.json(edata)
    else:
        st.caption(
            "Chạy `python -m src.pipeline.cli experiment --code core` "
            "để xuất bảng Ablation E1 & So sánh Split E3."
        )


def main() -> None:
    st.set_page_config(page_title="Spotify Track Popularity Predictor", layout="wide")
    st.title("Spotify Track Popularity Predictor")
    bundle = load_serving_bundle()

    tab_pred, tab_eda, tab_mod = st.tabs(["Dự đoán", "Khám phá", "Mô hình"])
    with tab_pred:
        render_prediction_tab(bundle)
    with tab_eda:
        render_exploration_tab(bundle)
    with tab_mod:
        render_models_tab(bundle)


if __name__ == "__main__":
    main()
