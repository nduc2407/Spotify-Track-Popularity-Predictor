# Model Card — Spotify Track Popularity Predictor

## 1. Tổng quan mô hình
- **Bài toán**: Dự đoán độ nổi tiếng bài hát (`popularity` trong `[0, 100]`), phân loại nhóm hit top 15%, xếp hạng trong cùng `genre/năm` và dự đoán khoảng bất định 80% (Conformalized Quantile Regression).
- **Kiến trúc**:
  - **Tabular**: Dummy, Ridge/Lasso, Random Forest/ExtraTrees, LightGBM/XGBoost/CatBoost, MLP.
  - **Multimodal Fusion (`MultimodalFusionNet`)**: Nhánh Tabular (Khối A–D) + Nhánh Lyrics (Khối E) + Nhánh Audio Signal (Khối F) kết hợp qua **Gated Attention** và **Modality Dropout**.
  - **Temporal (`TemporalPopularityForecaster`)**: Dự báo quỹ đạo `t+4`, `t+12` tuần bằng đặc trưng trễ (lag) và `GRU`/`LSTM`.

## 2. Giao thức đánh giá & Chống rò rỉ dữ liệu (Anti-Leakage)
- Tập `holdout_test` được tách khóa riêng ngay từ đầu theo nhóm nghệ sĩ (`group_artist`).
- Mọi phép chuẩn hóa, PCA, Out-of-Fold Target Encoding và thống kê lịch sử nghệ sĩ (`release_date < current_release_date`) đều được `fit` độc lập bên trong từng fold huấn luyện.
- Báo cáo trung bình ± độ lệch chuẩn trên `5 fold × 3 seed`, kiểm định Wilcoxon signed-rank hiệu chỉnh Holm-Bonferroni và khoảng tin cậy Bootstrap 95%.

## 3. Khuyến nghị đạo đức & Hạn chế
- **Tương quan không phải nhân quả**: Kết quả giải thích SHAP và công cụ What-If chỉ phản ánh mối tương quan thống kê trong dữ liệu lịch sử, không mang ý nghĩa can thiệp nhân quả.
- **Không dùng để loại bỏ nghệ sĩ**: Mô hình có sai số cao hơn trên nhóm nghệ sĩ mới (`cold-start`) và các thị trường ngoài Anh-Mỹ (được báo cáo minh bạch qua module `src/evaluation/fairness.py`). Tuyệt đối không dùng điểm dự đoán tự động để cắt hợp đồng hay từ chối nghệ sĩ.
