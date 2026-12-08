# Data Card — Spotify Track Popularity Predictor

## 1. Nguồn dữ liệu & Phiên bản
| Nguồn | Mục đích sử dụng | Ghi chú tuân thủ |
|---|---|---|
| Kaggle Spotify Tracks Dataset | Audio features (Khối A), popularity nền, genre | Ghi nhận `source_version` & `collection_date` khi nạp |
| Spotify Web API (`spotipy`) | Metadata bổ sung, `artist_followers`, snapshot hàng tuần | Có retry, rate-limit và disk cache |
| MusicBrainz WS/2 | Hãng đĩa (`record_label`), quốc gia (`label_country`) | Giới hạn nghiêm ngặt `<= 1 req/sec` |
| Nguồn lời cấp phép (Lyrics) | Độ dài, TTR, sentiment, vector nhúng đa ngữ (`lyrics_emb_*`) | **Tuyệt đối không lưu hay phân phối văn bản lời bài hát** |

## 2. Quy trình hợp nhất & làm sạch
1. Chuẩn hóa khóa: `track_id`, `isrc` (uppercase alphanumeric), `normalized_title` và `normalized_artist` (lowercase, loại ký tự đặc biệt).
2. Khử trùng lặp: Nhóm các bản ghi trùng `isrc` (và dự phòng theo `(normalized_title, normalized_artist)`), giữ bản có `popularity` cao nhất.
3. Gắn cờ `is_zero_popularity` cho nhóm bài có `popularity = 0` để so sánh thực nghiệm (`E5`).
4. Kiểm định tự động bằng Pandera (`src/validation/schemas.py`).

## 3. Thiên lệch đã biết & Giới hạn sử dụng
- **Thiên lệch địa lý & ngôn ngữ**: Dữ liệu Spotify/Kaggle nghiêng mạnh về thị trường Anh-Mỹ và nghệ sĩ có lượng người nghe lớn.
- **Tính thời điểm của Popularity**: Chỉ số `popularity` của Spotify phản ánh mức độ nghe gần đây thay vì tổng lượt nghe trọn đời.
- **Giới hạn pháp lý**: Chỉ sử dụng cho mục đích nghiên cứu học thuật; không tái phân phối dữ liệu thô, lời bài hát hoặc tệp âm thanh preview.
