# Kết quả so sánh Baseline (Goodman + Viterbi) và mô hình tích hợp

- Thời điểm chạy: 2026-12-18T14:35:01
- Seed gốc: 42
- Số trial mỗi điều kiện: 30
- Số chuỗi kiểm thử: 12 (47 âm tiết)
- Tham số: spatial_sigma=15 px, tremor_time_ms=200 ms, tremor_distance_mm=3 mm
- Mô hình: model_wikipedia.pkl — 35,916,464 byte — SHA-256 `e639da5aa1e26b71…`
- Ghi chú: Baseline dùng chung Gaussian 2D, Char-trigram, Word N-gram và beam search với mô hình tích hợp nhưng bỏ nhánh SKIP và không cộng tremor_probability (không lọc rung tay); chỉ số tính trên chuỗi Telex sạch; dấu ± là khoảng tin cậy 95% (1,96·SD/√N) trên các trial.

| Nhấn lặp (%) | Chạm lệch (%) | Hệ thống | Exact match (%) | Word accuracy (%) | CER | WER | Top-1 (%) | Top-3 (%) | ms/âm tiết |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | Baseline (Goodman + Viterbi) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 100.0 | 100.0 | 11.6 |
| 0 | 0 | Mô hình tích hợp (+ lọc rung tay) | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.000 ± 0.000 | 0.000 ± 0.000 | 100.0 | 100.0 | 14.0 |
| 25 | 0 | Baseline (Goodman + Viterbi) | 0.0 ± 0.0 | 14.4 ± 1.7 | 0.195 ± 0.001 | 0.856 ± 0.017 | 14.4 | 14.4 | 15.5 |
| 25 | 0 | Mô hình tích hợp (+ lọc rung tay) | 76.1 ± 4.4 | 94.2 ± 1.1 | 0.013 ± 0.003 | 0.058 ± 0.011 | 94.2 | 99.4 | 19.2 |
| 0 | 20 | Baseline (Goodman + Viterbi) | 99.4 ± 0.8 | 99.9 ± 0.2 | 0.000 ± 0.000 | 0.001 ± 0.002 | 99.9 | 100.0 | 13.7 |
| 0 | 20 | Mô hình tích hợp (+ lọc rung tay) | 99.4 ± 0.8 | 99.9 ± 0.2 | 0.000 ± 0.000 | 0.001 ± 0.002 | 99.9 | 100.0 | 16.8 |
| 25 | 20 | Baseline (Goodman + Viterbi) | 0.0 ± 0.0 | 14.4 ± 1.7 | 0.196 ± 0.002 | 0.856 ± 0.017 | 14.4 | 14.4 | 28.1 |
| 25 | 20 | Mô hình tích hợp (+ lọc rung tay) | 75.6 ± 4.4 | 94.2 ± 1.1 | 0.013 ± 0.003 | 0.058 ± 0.011 | 94.2 | 99.2 | 35.1 |
| 50 | 40 | Baseline (Goodman + Viterbi) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.500 ± 0.006 | 1.000 ± 0.000 | 0.0 | 0.0 | 31.7 |
| 50 | 40 | Mô hình tích hợp (+ lọc rung tay) | 20.8 ± 4.2 | 64.4 ± 2.7 | 0.132 ± 0.011 | 0.356 ± 0.027 | 64.4 | 73.2 | 39.5 |

## Giải thích chỉ số

- **Baseline (Goodman + Viterbi)**: Gaussian 2D + Char-trigram + Word N-gram + beam search, không có nhánh SKIP và không cộng `tremor_probability`, nên không lọc được lần chạm lặp.
- **Mô hình tích hợp (+ lọc rung tay)**: cùng mô hình ngôn ngữ/không gian, thêm xác suất `EMIT/SKIP` theo thời gian và khoảng cách chạm để bỏ lần chạm lặp.
- **Exact match**: tỉ lệ trial có chuỗi Telex đầu ra khớp hoàn toàn chuỗi Telex sạch.
- **Word accuracy** = max(0, 1 − WER): tỉ lệ âm tiết đúng.
- **CER / WER**: khoảng cách sửa đổi (Levenshtein) mức ký tự / âm tiết chia cho độ dài chuỗi đích; càng nhỏ càng tốt.
- **Top-1 / Top-3**: tỉ lệ âm tiết đích có mặt trong 1 hoặc 3 ứng viên đầu tiên của bộ giải mã (tính cho cả hai hệ thống).
- **ms/âm tiết**: thời gian gọi bộ giải mã trung bình mỗi âm tiết (tính cho cả hai hệ thống); giá trị p95 nằm trong `comparison_summary.csv`.

## Giới hạn

- Lỗi nhấn lặp và chạm lệch được sinh bằng quy tắc tổng hợp, chưa hiệu chuẩn từ người tham gia và không đại diện lâm sàng cho bệnh Parkinson.
- Baseline không lọc rung tay theo thiết kế, nên ở các điều kiện có nhấn lặp điểm số của nó là cận dưới của cơ chế Goodman + Viterbi thuần.
- Hai hệ thống được so sánh trên cùng một mẫu chạm ở mỗi trial; seed cố định giúp chạy lại cho đúng các số liệu này.
