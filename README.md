# TouchAssist IT3160

Ứng dụng thử nghiệm bàn phím QWERTY tiếng Việt Telex, so sánh Baseline với bộ giải mã beam/Viterbi dùng Gaussian không gian, xác suất chạm lặp và N-gram Telex. Bản đánh giá offline (`evaluate_comparison.py`) dùng Baseline Goodman + Viterbi thuần (không lọc rung tay) để so sánh công bằng với mô hình tích hợp.

## Yêu cầu

- Python 3
- Các thư viện: Flask; `datasets` để huấn luyện lại mô hình
- File mô hình `model_wikipedia.pkl` ở thư mục gốc dự án

Cài các thư viện đã khai báo trong `requirements.txt` bằng:

```powershell
python -m pip install -r requirements.txt
```

## Chạy ứng dụng

Từ thư mục gốc `D:\IT3160`, chạy:

```powershell
.\venv\Scripts\python.exe app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000) trong trình duyệt. Nếu không dùng môi trường `venv` có sẵn, thay lệnh trên bằng `python app.py` sau khi cài dependencies.

## Sử dụng

- Bàn phím ảo hỗ trợ nhập Telex; nút `VN/EN` bật hoặc tắt xử lý tiếng Việt.
- `AI: Bật/Tắt` điều khiển việc gửi các lần chạm qua API Viterbi.
- `Run tay` thêm một lần chạm lặp trong luồng nhập bàn phím chính.
- Phần **So sánh Baseline và bàn phím tích hợp** nhận chuỗi Telex sạch, sau đó chạy cùng một mẫu lỗi qua hai nhánh.
- Có thể điều chỉnh tỷ lệ nhấn lặp và tỷ lệ dịch điểm chạm sang phím lân cận. Đây là mô phỏng thử nghiệm đơn giản, không phải mô hình y khoa hay dữ liệu người dùng Parkinson.

Ví dụ Telex: `xin chaof` → `xin chào`.

## Thành phần

| Tệp | Vai trò |
|---|---|
| `app.py` | Flask app, trang chính và API `POST /api/decode` |
| `ai_engine.py` | Gaussian không gian, xác suất `EMIT/SKIP`, N-gram ký tự và N-gram ngữ cảnh Telex |
| `model_wikipedia.pkl` | Mô hình Telex character-trigram và context Uni/Bi/Trigram |
| `train_wikipedia.py` | Tải Wikipedia tiếng Việt, chuyển âm tiết sang Telex và huấn luyện mô hình |
| `templates/index.html` | Giao diện, bộ gõ Telex, mô phỏng lỗi và màn hình so sánh |
| `templates/baseline.html` | Giao diện Baseline độc lập |

### API giải mã

Gửi danh sách lần chạm dạng JSON tới `/api/decode`:

```json
{
  "touches": [
    {"x": 389, "y": 59, "t": 0, "key": "t", "group": 0},
    {"x": 471, "y": 59, "t": 200, "key": "y", "group": 1}
  ]
}
```

Mỗi lần chạm cần có `key`; `x`, `y`, `t`, `group` được dùng khi có sẵn. API trả về:

```json
{"decoded_word": "ty"}
```

## Tạo lại mô hình

Chỉ cần làm bước này nếu `model_wikipedia.pkl` chưa có hoặc muốn huấn luyện lại. Từ thư mục gốc, chạy:

```powershell
.\venv\Scripts\python.exe train_wikipedia.py
```

Script tải tập con Wikipedia tiếng Việt qua Hugging Face Datasets; lần đầu có thể cần Internet và thời gian tải/xử lý. Chạy huấn luyện sẽ ghi đè `model_wikipedia.pkl`.

## Đánh giá định lượng Baseline (Goodman + Viterbi) vs mô hình tích hợp

Script `evaluate_comparison.py` chạy cùng một mẫu chạm mô phỏng (có seed) qua hai hệ thống trên bộ chuỗi Telex sạch trong `data/eval_cases.txt`, rồi tổng hợp số liệu:

- **Baseline (Goodman + Viterbi)**: dùng chung Gaussian 2D, Char-trigram, Word N-gram và beam search với `ai_engine` nhưng **không** có nhánh `SKIP` và **không** cộng `tremor_probability` — mỗi lần chạm phát đúng một ký tự nên không lọc được lần chạm lặp.
- **Mô hình tích hợp (+ lọc rung tay)**: `ai_engine.viterbi_decode_with_candidates` với đầy đủ nhánh `SKIP` và xác suất `EMIT/SKIP` theo thời gian/khoảng cách.

```powershell
.\venv\Scripts\python.exe evaluate_comparison.py --trials 30 --seed 42
```

Các tham số chính:

- `--cases`: tệp chuỗi Telex sạch (mặc định `data/eval_cases.txt`, mỗi dòng một chuỗi, dòng bắt đầu bằng `#` là chú thích).
- `--trials`: số lần chạy cho mỗi chuỗi × điều kiện (mặc định `30`).
- `--seed`: seed gốc để tái lập (mặc định `42`).
- `--conditions`: danh sách `repeat:drift` theo phần trăm (mặc định `0:0,25:0,0:20,25:20,50:40`).
- `--spatial-sigma`, `--tremor-time`, `--tremor-distance`: tham số giải mã, mặc định `15 px`, `200 ms`, `3 mm`.
- `--out`: thư mục kết quả (mặc định `results/`).

Chạy nhanh để thử: thêm `--trials 5`. Chế độ mặc định mất khoảng 5–6 phút (đo thực tế ~320 giây cho 12 chuỗi, 47 âm tiết, 5 điều kiện, hai hệ thống giải mã trên cùng mẫu chạm; thời gian dao động theo máy).

Kết quả ghi vào `results/`:

- `comparison_trials.csv`: từng trial (đầu ra Baseline/Tích hợp, CER, WER, exact, top-1/top-3, thời gian của từng hệ thống).
- `comparison_summary.csv`: tổng hợp theo điều kiện × hệ thống.
- `comparison_table.md`: bảng markdown kèm metadata (seed, số trial, tham số, SHA-256 model) để dán vào báo cáo.

Chỉ số:

- **Exact match (%)**: tỉ lệ trial có chuỗi Telex đầu ra khớp hoàn toàn chuỗi sạch.
- **Word accuracy (%)** = max(0, 1 − WER): tỉ lệ âm tiết đúng.
- **CER / WER**: khoảng cách Levenshtein mức ký tự / âm tiết chia cho độ dài chuỗi đích.
- **Top-1 / Top-3 (%)**: tỉ lệ âm tiết đích nằm trong 1/3 ứng viên đầu tiên của bộ giải mã (tính cho cả hai hệ thống).
- **ms/âm tiết**: thời gian giải mã trung bình mỗi âm tiết của từng hệ thống (p95 nằm trong `comparison_summary.csv`).
- Mỗi giá trị báo cáo dạng trung bình ± khoảng tin cậy 95% (1,96·SD/√N) trên các trial.

Chỉ số tính trên **chuỗi Telex sạch** (không qua bước render tiếng Việt ở trình duyệt) nên không cần nhân bản bộ gõ Telex JS sang Python. Mô phỏng dùng cùng công thức với `makeNoisyInput` trong `templates/index.html` nhưng thay `Math.random()` bằng `random.Random` có seed; nếu sửa công thức mô phỏng, cần cập nhật cả `simulation.py` và `templates/index.html`. Đây vẫn là lỗi mô phỏng tổng hợp, không phải dữ liệu người bệnh Parkinson.

Chạy kiểm thử:

```powershell
.\venv\Scripts\python.exe -m unittest test_evaluation -v
```

## Giới hạn hiện tại

- Mô phỏng lệch phím và nhấn lặp là các quy tắc tổng hợp; chưa được hiệu chỉnh từ dữ liệu thực nghiệm và không đại diện đầy đủ cho Parkinson.
- N-gram ngữ cảnh được huấn luyện trên các âm tiết Telex tách bằng dấu cách, không phải mô hình hiểu nghĩa hay phân đoạn từ hoàn chỉnh.
- Tọa độ mô phỏng theo layout 860x340; quy đổi 96 DPI sang mm chỉ là xấp xỉ, chưa hiệu chuẩn theo thiết bị/màn hình thực tế.
- Flask đang chạy ở chế độ debug trong cấu hình phát triển; không dùng cấu hình đó để triển khai công khai.

## Tham số không gian và run tay

- `spatial_sigma`: độ lệch chuẩn Gaussian theo pixel; mặc định `15 px`.
- `tremor_time_ms`: ngưỡng thời gian xem hai cú chạm là run tay; mặc định `200 ms`.
- `tremor_distance_mm`: ngưỡng khoảng cách quy đổi theo 96 DPI; mặc định `3 mm`.

Các tham số này có thể điều chỉnh trực tiếp trong phần so sánh. Dấu cách kết thúc âm tiết để bộ giải mã chấm xác suất ngữ cảnh; ô nhập Telex tự do và phần so sánh Baseline/AI vẫn giữ nguyên.

## Hướng cải tiến đề xuất

1. Thêm `requirements.txt` để cài lại môi trường nhất quán.
2. Viết test tự động cho quy tắc Telex, chọn ký tự Viterbi, bỏ lần chạm lặp, chạm lệch và API.
3. Ghi lại bộ dữ liệu kiểm thử có chuỗi dự định gõ và tọa độ/thời gian chạm; đánh giá Baseline và AI trên đúng cùng dữ liệu.
4. Hiệu chỉnh mô phỏng từ dữ liệu người tham gia hoặc nghiên cứu phù hợp; lưu seed để tái lập các lần chạy.
5. Hoàn thiện xử lý đầu vào API, lỗi mô hình và cấu hình triển khai; tắt debug khi chạy ngoài máy phát triển.
