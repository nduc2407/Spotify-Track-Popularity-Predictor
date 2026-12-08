# Spotify Track Popularity Predictor

Hệ thống phân tích và dự đoán độ nổi tiếng (`popularity` 0–100) của bài hát đa phương thức (Tabular Audio/Metadata/Artist/Album + Lyrics Embeddings + Raw Audio Signal), tích hợp chống rò rỉ dữ liệu theo thời gian & nghệ sĩ, diễn giải Block-level SHAP, công cụ What-If, kiểm toán công bằng (Fairness) và giám sát Drift sau triển khai.

## Kiến trúc Pipeline

```text
[Kaggle | Spotify API | MusicBrainz | Lyrics Extractor]
   ↓  src/ingestion/ (retry, rate-limit, disk cache; không lưu lời gốc/audio gốc)
[Raw Store: Parquet + DVC]
   ↓  src/pipeline/cleaning.py + src/validation/schemas.py (gộp trùng ISRC, Pandera)
[Feature Store: src/features/ — 6 khối độc lập A..F chống data leakage]
   ↓  src/evaluation/splits.py (Holdout khóa riêng + S1 Random / S2 Artist / S3 Temporal / S4 Genre)
[Models: src/models/ — Tabular, Multimodal Gated Attention, Temporal GRU/Lag, Conformal CQR]
   ↓  src/evaluation/ + MLflow (5 fold × 3 seed, Wilcoxon + Holm-Bonferroni, Bootstrap 95% CI)
[Serving: FastAPI (api/) + Streamlit (app/) + Drift Monitoring (src/monitoring/)]
```

## Cấu trúc thư mục

- `configs/`: Cấu hình `data.yaml`, `model.yaml`, `exp.yaml`
- `src/ingestion/`: `spotify.py`, `musicbrainz.py`, `lyrics.py`
- `src/validation/`: `schemas.py` (Pandera domain & uniqueness schemas)
- `src/features/`: 6 khối đặc trưng độc lập (`audio.py`, `meta.py`, `artist.py`, `album.py`, `lyrics.py`, `signal.py`)
- `src/models/`: `tabular.py`, `multimodal.py`, `temporal.py`, `quantile.py`
- `src/evaluation/`: `splits.py`, `metrics.py`, `fairness.py`, `stats_tests.py`
- `src/explain/`: `shap_utils.py`, `whatif.py`
- `src/monitoring/`: `drift.py` (PSI, KS test, Evidently, MAE degradation alert)
- `src/pipeline/`: `cleaning.py`, `runner.py`, `cli.py`
- `api/`: FastAPI (`main.py`, `schemas.py`)
- `app/`: Streamlit 3-tab dashboard (`streamlit_app.py`)
- `tests/`: Unit tests kiểm tra đặc biệt chống rò rỉ thời gian/nghệ sĩ và toàn bộ pipeline

## Hướng dẫn chạy nhanh

```bash
# 1. Cài đặt môi trường
pip install -e ".[dev]"

# 2. Làm sạch, kiểm định Pandera & tách tập Holdout
python -m src.pipeline.cli clean

# 3. Huấn luyện CV chống leakage & xuất bundle phục vụ API/Dashboard
python -m src.pipeline.cli train

# 4. Chạy thí nghiệm nghiên cứu (ví dụ: E1 Ablation, E3 So sánh Split Leakage, E11 Conformal)
python -m src.pipeline.cli experiment --code core

# 5. Chạy kiểm thử đơn vị
pytest tests/ -v

# 6. Khởi chạy toàn bộ hệ thống (MLflow + FastAPI + Streamlit) qua Docker
docker compose up --build
```
