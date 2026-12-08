# Research Notebooks Roadmap

Các notebook phân tích tương tác gọi trực tiếp các module chuẩn hóa trong `src/` để đảm bảo tính tái lập:

1. `01_eda.ipynb` — Khám phá phân phối `popularity` (đặc biệt nhóm `popularity = 0`), tương quan đặc trưng âm thanh và phân bố genre/ngôn ngữ.
2. `02_data_quality_and_dedup.ipynb` — Kiểm tra quy tắc gộp trùng ISRC và báo cáo kiểm định Pandera (`src/pipeline/cleaning.py`).
3. `03_feature_ablation_and_leakage.ipynb` — Thực nghiệm `E1`, `E2`, `E3`: chứng minh mức độ phóng đại $R^2$ khi split ngẫu nhiên (`S1`) so với `S2_group_artist` và `S3_temporal`.
4. `04_tabular_boosting_tuning.ipynb` — Tuning Optuna TPE và Stacking Ensemble (`src/models/tabular.py`).
5. `05_multimodal_fusion.ipynb` — Huấn luyện `MultimodalPopularityPredictor` với Gated Attention và Modality Dropout (`E4`, `E10`).
6. `06_temporal_trajectory.ipynb` — Dự báo quỹ đạo `t+4`, `t+12` tuần sau phát hành (`src/models/temporal.py`, `E9`).
7. `07_shap_and_fairness_audit.ipynb` — Phân tích Block-level SHAP và kiểm toán công bằng theo genre, ngôn ngữ, khu vực (`E8`).
8. `08_error_analysis.ipynb` — Phân tích Top 50 bài sai số lớn nhất và hiện tượng kéo về trung bình theo phân vị (`analyze_prediction_errors`).
