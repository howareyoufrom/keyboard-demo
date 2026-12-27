# TouchAssist IT3160 — Kiến trúc hệ thống và cơ chế hoạt động

> **Phạm vi.** Tài liệu mô tả hệ thống dựa trực tiếp trên mã nguồn hiện có trong `D:\IT3160` (`app.py`, `ai_engine.py`, `train_wikipedia.py`, `templates/index.html`, `templates/baseline.html`, `requirements.txt`, `README.md`) và trên artifact `model_wikipedia.pkl` (35.916.464 bytes, `format_version = 2`).
> **Quy ước.** `tệp:dòng` là vị trí thật trong repo tại thời điểm viết. Số liệu thống kê mô hình được đọc trực tiếp từ `model_wikipedia.pkl`; các số đo thời gian được ghi rõ là "đo thử, dao động theo máy".
> **Điểm cốt lõi cần nhớ.** Các mô hình xác suất làm việc trên **chuỗi Telex ASCII** (`chaof`), không phải chữ Quốc ngữ có dấu. Việc chuyển `chaof` → `chào` do bộ gõ Telex phía trình duyệt thực hiện (`applyTelex` / `feed` trong `templates/index.html`).

## Mục lục

- [0. Tóm tắt nhanh](#0-tóm-tắt-nhanh)
- [1. Tổng quan dự án & Kiến trúc hệ thống](#1-tổng-quan-dự-án--kiến-trúc-hệ-thống)
- [2. Luồng hoạt động & Cơ chế chi tiết (End-to-End)](#2-luồng-hoạt-động--cơ-chế-chi-tiết-end-to-end)
- [3. Kiến thức nền tảng, Thuật toán & Kỹ thuật áp dụng](#3-kiến-thức-nền-tảng-thuật-toán--kỹ-thuật-áp-dụng)
- [4. Điểm mạnh](#4-điểm-mạnh)
- [5. Hạn chế, Edge cases & Giả định](#5-hạn-chế-edge-cases--giả-định)
- [6. Hướng mở rộng](#6-hướng-mở-rộng)
- [7. Phụ lục](#7-phụ-lục)

## 0. Tóm tắt nhanh

| Hạng mục | Thực tế trong code |
|---|---|
| Bài toán | Gõ QWERTY tiếng Việt bằng Telex trên bàn phím ảo, kháng hai lỗi: **nhấn lặp (tremor)** và **chạm lệch phím (drift)** |
| Web server | Flask (`app.py:1-49`), `debug=True`, cổng 5000; đúng 2 route: `GET /` và `POST /api/decode` |
| Artifact | `model_wikipedia.pkl` (~34,3 MiB), pickle dict 5 khóa, `format_version = 2`; tự tải từ HF nếu thiếu (`ai_engine.py:12-21`) |
| Ngôn ngữ của model | Telex ASCII (`a–z` + dấu cách; `w`, `dd`, phím thanh `s f r x j`) |
| Mô hình xác suất | (1) Gaussian 2D quanh tâm phím; (2) xác suất EMIT/SKIP theo Δt–khoảng cách; (3) char trigram add-α; (4) n-gram âm tiết Telex uni/bi/tri + nội suy tuyến tính |
| Bộ giải mã | Beam search trong không gian log, `BEAM_WIDTH = 256`; trả `decoded_word` + top-3 `candidates` + `elapsed_ms` |
| Luồng UI | (a) gõ Telex thuần (AI tắt), (b) gõ Telex + AI (debounce 700 ms), (c) khung "So sánh Baseline và bàn phím tích hợp" |
| Mô phỏng lỗi | Quy tắc tổng hợp phía JS: quota `repeat-rate`/`drift-rate`, Box–Muller Gaussian, quy đổi DPI 96; **không** phải dữ liệu bệnh nhân |
| Dữ liệu huấn luyện | `wikimedia/wikipedia`, config `20231101.vi`, `train[:10000]` (`train_wikipedia.py:84`); không lưu metadata vào pickle |

---

## 1. Tổng quan dự án & Kiến trúc hệ thống

### 1.1 Mục đích bài toán

- Người dùng gõ tiếng Việt trên bàn phím QWERTY ảo theo phương pháp **Telex**: gõ chữ cái và "phím chức năng" để tạo dấu (`aa→â`, `aw→ă`, `ee→ê`, `oo→ô`, `ow→ơ`, `uw→ư`, `dd→đ`; `s` sắc, `f` huyền, `r` hỏi, `x` ngã, `j` nặng, `z` xóa dấu — xem `templates/index.html:101-105`).
- Dự án mô phỏng hai dạng lỗi điển hình của người run tay trên bàn phím cảm ứng:
  - **Nhấn lặp (double-tap/tremor)**: một phím bị chạm hai lần trong thời gian rất ngắn và khoảng cách rất nhỏ → phát sinh ký tự thừa (ví dụ chuỗi đúng `chaof` bị chạm thành `chaaof`).
  - **Chạm lệch phím (drift)**: tọa độ chạm rơi gần phím lân cận → bàn phím "nhận" sai ký tự (ví dụ `o` bị nhận thành `p` → `chapf`).
- **Baseline** (`templates/baseline.html` và nhánh trái của khung so sánh, `templates/index.html:124-129`): bàn phím nhận trực tiếp ký tự của phím bị chạm, đưa thẳng vào bộ gõ Telex, không có bước suy luận nào.
- **Bàn phím tích hợp (đề xuất)** (nhánh phải, `templates/index.html:130-150`): từ **cùng một mẫu chạm** (tọa độ `x, y`, thời điểm `t`, nhãn `key`), bộ giải mã xác suất ở server tìm chuỗi ký tự Telex tối đa hóa điểm số tổng hợp từ bốn mô hình (không gian – thời gian – ngôn ngữ mức ký tự – ngôn ngữ mức âm tiết). Mục tiêu: loại bỏ lần chạm lặp và "sửa" lần chạm lệch về phím có khả năng đúng.
- Phạm vi khoa học được README giới hạn rõ (`README.md:33`, `README.md:77-82`): mô phỏng lỗi là quy tắc tổng hợp, **chưa** hiệu chuẩn từ dữ liệu người tham gia và **không** đại diện đầy đủ cho bệnh Parkinson; tọa độ theo layout 860×340, quy đổi 96 DPI chỉ là xấp xỉ.

### 1.2 Các thành phần chính

| Tệp | Loại | Vai trò | Điểm vào / phụ thuộc |
|---|---|---|---|
| `app.py` | Python / Flask (49 dòng) | Web server; render trang chính; API giải mã; clamp tham số đầu vào | `app = Flask(__name__)`; import `viterbi_decode_with_candidates` từ `ai_engine`; `app.run(debug=True, port=5000)` |
| `ai_engine.py` | Python thư viện (359 dòng) | Nạp model (tại thời điểm import), định nghĩa hình học bàn phím, 4 mô hình xác suất, bộ giải mã beam/Viterbi | Import `huggingface_hub.hf_hub_download`; đọc `model_wikipedia.pkl` cùng thư mục |
| `train_wikipedia.py` | Script offline (199 dòng) | Tải Wikipedia tiếng Việt, chuyển âm tiết sang Telex, đếm char-trigram và n-gram âm tiết, lưu `model_wikipedia.pkl` | Chạy trực tiếp ở top-level (không có `if __name__ == "__main__"`); phụ thuộc `datasets` |
| `model_wikipedia.pkl` | Artifact nhị phân | Hai mô hình ngôn ngữ đã huấn luyện (char trigram + âm tiết uni/bi/tri) | Được `ai_engine.py:24-37` nạp bằng `pickle.load` |
| `templates/index.html` | HTML + CSS + JS thuần (906 dòng) | Bộ gõ Telex, bàn phím ảo, chế độ AI trực tiếp, khung so sánh Baseline/Tích hợp, hiển thị top-3 & thời gian giải mã | `render_template('index.html')`; JS gọi `POST /api/decode` bằng `fetch` |
| `templates/baseline.html` | HTML + CSS + JS thuần (279 dòng) | Bản sao độc lập của bộ gõ Telex + bàn phím ảo, **không** có phần AI/so sánh | **Không được route nào trong `app.py` trả về và không được tệp nào khác tham chiếu** (chỉ xuất hiện trong `README.md:46`) |
| `requirements.txt` | Cấu hình pip | `Flask==3.1.3`, `datasets==5.2.0`, `huggingface-hub==2.4.0` | Cài bằng `python -m pip install -r requirements.txt` |
| `README.md` | Tài liệu | Hướng dẫn chạy, mô tả API, tham số, giới hạn | Có một mục lỗi thời: vẫn đề xuất "Thêm `requirements.txt`" (`README.md:94`) dù tệp đã tồn tại |
| `docs/architecture_and_mechanisms.md` | Tài liệu (tệp này) | Phân tích kiến trúc & cơ chế | Không ảnh hưởng runtime |

Ngoài các tệp trên, repo **không** có thư mục `static/`, không có bộ test tự động, không có cấu hình logging/WSGI triển khai.

### 1.3 Sơ đồ kiến trúc

**Sơ đồ luồng dữ liệu tổng quát (Mermaid):**

```mermaid
flowchart LR
  subgraph OFF["Offline — giai đoạn A"]
    DS["Hugging Face datasets<br/>wikimedia/wikipedia<br/>20231101.vi · train[:10000]"] --> TW["train_wikipedia.py<br/>Telex hoá + 2 pass đếm"]
    TW --> PKL[("model_wikipedia.pkl<br/>format_version=2")]
  end
  subgraph SRV["Flask — giai đoạn B/C"]
    AE["ai_engine.py<br/>ensure_model() + pickle.load<br/>(chạy lúc import)"] --> DEC["_viterbi_decode<br/>beam search · B=256"]
    R1["GET /"] --> TPL["templates/index.html"]
    R2["POST /api/decode"] --> CLAMP["clamp tham số"] --> DEC
    DEC --> RES["JSON {decoded_word,<br/>candidates[3], elapsed_ms}"]
  end
  HF[("HF Hub<br/>tritrung28/keyboard-model")]
  PKL --> AE
  HF -. "hf_hub_download nếu thiếu tệp" .-> AE
  RES --> UI["Trình duyệt: bộ gõ Telex<br/>+ màn hình so sánh"]
  TPL --> UI
```

**Sơ đồ phân tầng (ASCII):**

```
┌──────────────────────────── Trình duyệt ─────────────────────────────┐
│ templates/index.html                                                 │
│   ├─ Telex engine: W={L,tone,locked}, feed(), tonePos(), render()    │
│   ├─ Bàn phím ảo ──(AI bật)──► touchBuffer ──debounce 700 ms──┐      │
│   ├─ Khung so sánh: makeNoisyInput() ──► decodeWord() ─────────┤      │
│   └─ Hiển thị: candidate top-3, decode-time, SVG trace ────────┼──┐   │
└────────────────────────────────────────────────────────────────┼──┼──┘
                                                        HTTP/JSON  │  │
┌───────────────────────────────────────────────────────────────▼──┴──┐
│ Flask app.py                                                        │
│   GET /            ─► render_template('index.html')                 │
│   POST /api/decode ─► clamp ► viterbi_decode_with_candidates        │
│                                    │                                │
│ ai_engine.py                       ▼                                │
│   ├─ _spatial_candidates()  Gaussian 2D trên 26 phím chữ            │
│   ├─ tremor_probability()   {EMIT, SKIP} từ Δt và khoảng cách       │
│   ├─ _char_probability()    trigram ký tự + add-α (α=0.1)           │
│   └─ _word_lm_score()       n-gram âm tiết + nội suy (0.45 weight)  │
│                                    │                                │
│ model_wikipedia.pkl  (pickle, chỉ đọc; nạp 1 lần lúc import)        │
└─────────────────────────────────────────────────────────────────────┘
```

**Ranh giới quan trọng:** server **không** biết giao diện đang ở chế độ nào; mọi khác biệt giữa "gõ trực tiếp", "gõ + AI" và "so sánh" nằm ở JS: cách tạo danh sách `touches`, cách chia từ trước khi gọi API, và cách hiển thị kết quả. Server luôn trả về **chuỗi Telex** + bảng điểm ứng viên.

### 1.4 Artifact `model_wikipedia.pkl`

#### 1.4.1 Schema (format_version = 2)

```text
model = {
  "format_version": 2,
  "char_counts":          { c1: { c2: { c3: count } } },   # trigram 3 ký tự, 2 lớp dict lồng
  "char_context_totals":  { (c1, c2): total },             # khóa là tuple 2 ký tự
  "char_vocabulary":      [ ... 5.623 ký tự, đã sort ... ],
  "word_model": {
      "unigrams":              { am_tiet: count },
      "bigrams":               { prev: { cur: count } },
      "trigrams":              { prev2: { prev1: { cur: count } } },
      "bigram_context_totals": { prev: total },
      "trigram_context_totals":{ (prev2, prev1): total },
      "vocabulary_size":       8000
  }
}
```

Lưu ý khóa: `word_model["unigrams"]` chứa **âm tiết Telex** (ví dụ `chaof`, `nguwowif`) chứ không phải "từ" theo nghĩa ngôn ngữ học; tên khóa `word_*` là quy ước của tác giả. Khóa của `word_model["trigrams"]` là 3 lớp dict theo ký tự chuỗi (khớp với cách `_nested_count()` duyệt), còn khóa của `trigram_context_totals` là **tuple** `(prev2, prev1)` (khớp với `WORD_MODEL["trigram_context_totals"].get(previous_two, 0)` trong `_word_probability`).

#### 1.4.2 Số liệu thực tế đọc từ artifact hiện có

| Thành phần | Giá trị |
|---|---|
| Kích thước tệp pickle | 35.916.464 bytes (~34,3 MiB), `pickle.protocol` cao nhất khi ghi |
| `format_version` | 2 |
| `char_vocabulary` | 5.623 ký tự — trong đó chỉ 27 ký tự là `a–z` và dấu cách; 5.596 ký tự còn lại là chữ Hy Lạp/Cyrillic/CJK/Hebrew/Arabic/… lọt vào từ Wikipedia |
| `char_counts` (số ký tự `c1` có mặt) | 5.462 |
| `char_context_totals` (số bigram ngữ cảnh) | 37.297 |
| `word_model.unigrams` | 8.000 âm tiết (top-8000 theo tần suất), `vocabulary_size = 8000` |
| Tổng tần suất unigram `WORD_UNIGRAM_TOTAL` | 19.165.886 |
| `bigrams` / `bigram_context_totals` | 7.946 ngữ cảnh (chỉ giữ n-gram count ≥ 2) |
| `trigrams` / `trigram_context_totals` | 447.694 ngữ cảnh (chỉ giữ n-gram count ≥ 2) |
| Mẫu âm tiết phổ biến | `vaf` (338.536), `cuar` (308.575), `laf` (264.085), `cacs` (247.701), `mootj` (204.967), `cos` (199.942), `dduwowcj` (199.815), `trong` (194.238), … |
| Unigram cụ thể dùng cho ví dụ | `chaof` = 671 lần; `xin` = 2.996 lần |
| Bigram cụ thể | `bigram_context_totals["xin"]` = 2.604; số đếm `bigrams["xin"]["chaof"]` = 16 |
| Trigram cụ thể | `trigram_context_totals[("xin", "chaof")]` = 6 |
| `<BOS>` | Có trong bảng bigram (`bigram_context_totals["<BOS>"]` = 1.378.545) và trigram, **không** có trong `unigrams`; **không bao giờ được truy vấn lúc suy luận** (xem 2.4 D5) |

#### 1.4.3 Nhánh tương thích format cũ (`ai_engine.py:28-37`)

Nếu pickle **không** phải dict có `format_version == 2`:

- `CHAR_COUNTS = _loaded_model` (toàn bộ đối tượng pickle được coi là bảng `char_counts`),
- `CHAR_CONTEXT_TOTALS = {}` → `_char_probability()` rơi vào nhánh legacy: trả về `CHAR_COUNTS[c1][c2].get(c3, 1e-5)` (giả định pickle cũ đã chứa xác suất có điều kiện đã chuẩn hóa), lỗi khóa → `1e-5`,
- `CHAR_VOCABULARY_SIZE = 30` (không dùng trong nhánh legacy),
- `WORD_MODEL = None` → `_word_probability()` trả `1e-5`, `_word_lm_score()` trả `log(1e-5) ≈ -11,5129` và **không** cộng `KNOWN_WORD_BONUS`; `WORD_UNIGRAM_TOTAL = 0`.

Artifact hiện tại đi nhánh v2, nên mọi mô tả tiếp theo dùng nhánh v2.

### 1.5 Giả định & ràng buộc kiến trúc

1. **Hình học bàn phím là một "hợp đồng" ngầm giữa Python và JS**: `ai_engine.py:39-63` và `templates/index.html:414-433` tính lại *đúng cùng công thức* cho tâm 26 phím chữ và phím dấu cách (canvas 860×340, phím 74×66, khoảng cách 8). Nếu sửa một bên, bên kia phải sửa theo; không có cấu hình dùng chung.
2. **Model là read-only khi chạy**: `ai_engine.py` chỉ đọc pickle và giữ trong RAM; mọi hằng số suy ra (`CHAR_VOCABULARY_SIZE`, `WORD_UNIGRAM_TOTAL`) tính một lần lúc import.
3. **Import có tác dụng phụ**: `import ai_engine` kéo theo import `huggingface_hub` và có thể tải model (mạng) → dù model đã tồn tại, thiếu gói `huggingface_hub` vẫn làm ứng dụng không khởi động được.
4. **Hai tệp HTML nhân bản bộ gõ Telex** (`templates/index.html:155-331` và `templates/baseline.html:66-201` gần như giống nhau) → nguy cơ lệch hành vi khi chỉ sửa một tệp.
5. **Không có lớp lưu trữ/CSRF/auth**; API là JSON thuần, không phiên, không lịch sử; mọi trạng thái ngữ cảnh (`prev_words`, `liveAIContext`) do client tự gửi lên.

---

## 2. Luồng hoạt động & Cơ chế chi tiết (End-to-End)

### 2.0 Sơ đồ tổng quát các giai đoạn

```mermaid
flowchart TD
  A["A. train_wikipedia.py (chạy tay, offline)"] --> B[("model_wikipedia.pkl")]
  B --> C["B. import ai_engine: ensure_model() + pickle.load"]
  C --> D["C. Flask: GET / trả templates/index.html"]
  D --> E["Người dùng tương tác bàn phím ảo / khung so sánh"]
  E -->|"AI tắt"| F["type() → feed() → render() → textarea"]
  E -->|"AI bật, phím chữ"| G["touchBuffer.push + duplicate + debounce 700ms"]
  E -->|"AI bật, phím space"| H0["processAITouches(true) — flush ngay"]
  E -->|"Bấm 'Chạy so sánh'"| S["makeNoisyInput() → decodeWord() theo từng từ"]
  G --> J["POST /api/decode"]
  H0 --> J
  S --> J
  J --> K["clamp tham số → viterbi_decode_with_candidates()"]
  K --> L["JSON {decoded_word, candidates[3], elapsed_ms}"]
  L --> M["displayDecodeDiagnostics() + chèn kết quả qua Telex engine"]
```

Năm giai đoạn được phân tích dưới đây: **A** tạo artifact → **B** nạp model → **C** nhận request HTTP → **D** giải mã → **E** hiển thị/tương tác giao diện.

### 2.1 Giai đoạn A — Tạo artifact (`train_wikipedia.py`)

> Điều kiện: chỉ cần chạy khi chưa có `model_wikipedia.pkl` hoặc muốn huấn luyện lại. Script chạy toàn bộ ở top-level nên **không được import** từ nơi khác. Kết quả ghi đè `model_wikipedia.pkl` đặt cạnh script (`train_wikipedia.py:191-196`).

#### A1. Tải dữ liệu

```python
dataset = load_dataset("wikimedia/wikipedia", "20231101.vi", split="train[:10000]")
```

- `train_wikipedia.py:84`: lấy **10.000 bài viết đầu tiên** của bản Wikipedia tiếng Việt snapshot `20231101.vi`; đây là dữ liệu văn bản thô (trường `text`), không qua làm sạch thủ công.
- `dataset` được duyệt **hai lần** (Pass 1 và Pass 2) qua cùng một generator `iter_telex_sentences(dataset)`; mỗi lần duyệt lại gọi `vietnamese_syllable_to_telex` cho từng token.
- Không có seed, không shuffle, không lưu tên/phiên bản dataset vào pickle → artifact **không tự mô tả** nguồn dữ liệu (xem Phụ lục D).

#### A2. Tách câu và token (`train_wikipedia.py:19-20, 63-72`)

```python
TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)   # các dãy ký tự chữ cái (loại số, dấu câu, gạch dưới)
SENTENCE_RE = re.compile(r"[.!?;\n]+")             # ranh giới câu theo dấu kết câu / xuống dòng
```

`iter_telex_sentences()`:
1. `article["text"].lower()` → chuyển toàn bộ chữ thường.
2. `SENTENCE_RE.split(...)` → chia câu tại các cụm `.` `!` `?` `;` và `\n` (dấu phẩy, hai chấm, ngoặc… **không** phải ranh giới).
3. `TOKEN_RE.findall(sentence)` → lấy các dãy chữ cái liên tiếp; dấu câu/số bị loại.
4. Mỗi token → `vietnamese_syllable_to_telex(token)`; loại các kết quả rỗng.
5. `yield` danh sách âm tiết Telex của câu (nếu không rỗng).

Ghi chú: bước 1 diễn ra **trước** NFD; nếu văn bản nguồn ở dạng tổ hợp rời (decomposed) thì các dấu kết hợp sẽ bị `TOKEN_RE` coi là ranh giới và làm vỡ token — dữ liệu Wikipedia hiện dùng dạng dựng sẵn (NFC) nên không xảy ra trong artifact hiện tại, nhưng đây là giả định chưa được kiểm tra tự động.

#### A3. Chuyển âm tiết Quốc ngữ → Telex (`train_wikipedia.py:9-18, 26-60`)

Bảng ghép dấu kết hợp Unicode (`VOWEL_MARKS`):

| Code point | Tên | Ý nghĩa trong Telex |
|---|---|---|
| `U+0302` | circumflex | nhân đôi nguyên âm: `a→aa`, `e→ee`, `o→oo` |
| `U+0306` | breve | thêm `w`: `a→aw` |
| `U+031B` | horn | thêm `w`: `o→ow`, `u→uw` |
| `U+0301` `U+0300` `U+0309` `U+0303` `U+0323` | sắc, huyền, hỏi, ngã, nặng | ghi nhớ `s`, `f`, `r`, `x`, `j` rồi **nối vào cuối âm tiết** |

Thuật toán `vietnamese_syllable_to_telex(syllable)`:

1. `unicodedata.normalize("NFD", syllable.lower())` → tách chữ gốc và dấu kết hợp.
2. Duyệt từng ký tự gốc:
   - `đ` → phát `"dd"` (ký tự `đ` không phân rã được trong NFD nên phải so khớp riêng).
   - Ký tự không phải chữ cái → bỏ qua (`if not char.isalpha(): continue`).
   - Thu gom **tất cả** dấu kết hợp ngay sau ký tự gốc vào danh sách `marks`.
   - Phát ký tự gốc; nếu là nguyên âm (`a e i o u y`):
     - có `circumflex` → phát thêm chính nguyên âm đó,
     - có `breve` hoặc `horn` → phát `w`,
     - có mã thanh → gán `tone` (dấu thanh **cuối cùng** thắng nếu có nhiều hơn một).
3. Sau khi hết âm tiết: nếu `tone` khác rỗng → phát ký tự thanh ở cuối (`s/f/r/x/j`).

Ví dụ (đúng theo code):

| Quốc ngữ | NFD | Telex sinh ra |
|---|---|---|
| `chào` | `c h a` + `U+0300` + `o` | `chaof` |
| `tiếng` | `t i e` + `U+0302` + `U+0301` + `n g` | `tieengs` |
| `người` | `n g u` + `U+031B` + `o` + `U+031B` + `U+0300` + `i` | `nguwowif` |
| `đất` | `đ a` + `U+0302` + `U+0301` + `t` | `ddaats` |
| `vietj` (gõ sai) | — | vẫn là token chữ → giữ nguyên `vietj` |

Hệ quả thiết kế có ảnh hưởng lớn về sau: mọi ký tự chữ cái **không phải** tiếng Việt (Hy Lạp, Cyrillic, CJK, chữ cái Latin mở rộng…) cũng được `output.append(char)` nguyên trạng. Do đó `char_vocabulary` phình lên 5.623 ký tự và khối lượng làm trơn tăng theo (phân tích ở 2.4 D4 và mục 5).

#### A4. Pass 1 — đếm trigram ký tự (`train_wikipedia.py:88-100`)

- Cấu trúc dữ liệu: `char_counts = defaultdict(lambda: defaultdict(Counter))` với khóa `char_counts[c1][c2][c3] = số lần bộ ba (c1, c2, c3) xuất hiện`; `char_context_totals[(c1, c2)] += 1`.
- Với mỗi câu có danh sách âm tiết `syllables`:
  ```python
  syllable_counts.update(syllables)                 # phục vụ từ vựng unigram (A5)
  text = "  " + " ".join(syllables) + " "           # 2 dấu cách đầu câu, 1 dấu cách cuối câu
  for position in range(len(text) - 2):
      context = (text[position], text[position + 1])
      char_counts[context[0]][context[1]][text[position + 2]] += 1
      char_context_totals[context] += 1
  ```
- Vì mỗi câu bắt đầu bằng `"  "` (hai dấu cách) nên trigram đầu câu có ngữ cảnh `(' ', ' ')` — đây là "điểm neo đầu câu"; cuối câu chỉ có một dấu cách nên không có điểm neo cuối đối xứng. N-gram ký tự **không vượt qua ranh giới câu**: câu sau lại bắt đầu bằng `"  "`.
- Tổng kết quả đo thật từ artifact: 37.297 ngữ cảnh bigram ký tự, 5.462 ký tự c1, `p('a' | 'c','h') = 0,1184`, `p('c' | ' ',' ') = 0,1182`.

#### A5. Từ vựng âm tiết và Pass 2 — n-gram ngữ cảnh (`train_wikipedia.py:102-136`)

1. `vocabulary = {syllable for syllable, _ in syllable_counts.most_common(8000)}` — chỉ 8.000 âm tiết phổ biến nhất (thực tế số đó xảy ra với ngưỡng `MAX_WORD_VOCABULARY = 8000`).
2. `word_unigrams = {s: syllable_counts[s] for s in vocabulary}`.
3. Duyệt lại từng câu; cắt thành các **đoạn (segment)** liên tiếp gồm toàn âm tiết thuộc `vocabulary`; âm tiết ngoài từ vựng làm đoạn hiện tại kết thúc (`train_wikipedia.py:128-134`). Nhờ vậy, n-gram không bao giờ "nhảy" qua một âm tiết lạ (thường là tên riêng, từ nước ngoài).
4. `count_segment(items)` với mỗi đoạn:
   ```python
   sequence = ["<BOS>", "<BOS>"] + items
   for position in range(2, len(sequence)):
       previous_two = (sequence[position - 2], sequence[position - 1])
       current = sequence[position]
       add_nested_count(word_bigrams, (sequence[position - 1], current))
       add_nested_count(word_trigrams, (*previous_two, current))
       bigram_context_totals[sequence[position - 1]] += 1
       trigram_context_totals[previous_two] += 1
   ```
   `add_nested_count(table, keys)` (`train_wikipedia.py:75-80`) đi dọc `keys[:-1]` bằng `setdefault(key, {})` rồi tăng `current[keys[-1]]`, tạo ra dict lồng nhiều lớp.
5. Hai token ảo `"<BOS>"` (begin of segment) được chèn ở đầu mỗi đoạn, sinh ra bigram `("<BOS>", first)` và trigram `("<BOS>", "<BOS>", first)`. Trong artifact hiện tại, `bigram_context_totals["<BOS>"] = 1.378.545` — **nghĩa là mọi first-token của mọi đoạn** đều được tính là "đi sau `<BOS>`". Tuy nhiên lúc suy luận, `history` chỉ đến từ `prev_words` của client (các âm tiết thật), **không bao giờ** chứa `"<BOS>"` → nhánh "đầu đoạn" của mô hình thực tế không được dùng (xem 2.4 D5).

#### A6. Cắt tỉa n-gram và tính lại tổng ngữ cảnh (`train_wikipedia.py:138-164`)

- Bigram: xóa mọi cặp có `count < MIN_BIGRAM_COUNT = 2`; ngữ cảnh nào còn rỗng thì xóa.
- Trigram: tương tự với `MIN_TRIGRAM_COUNT = 2`; xóa lớp giữa/lớp ngoài nếu rỗng.
- **Quan trọng:** `bigram_context_totals` và `trigram_context_totals` được **tính lại** từ các bảng đã cắt tỉa (`sum(following.values())`), nên tổng ngữ cảnh luôn khớp với tổng các count còn giữ. Đây là lý do có nhiều ngữ cảnh trigram có tổng rất nhỏ (đo thật: `('xin', 'chaof')` có tổng = 6).

#### A7. Đóng gói và ghi atomic (`train_wikipedia.py:166-199`)

- `char_vocabulary` = hợp của mọi ký tự xuất hiện ở bất kỳ vị trí nào trong `char_counts` (là `c1`, `c2`, hoặc `c3`) cộng thêm `" "`, sắp xếp bằng `sorted` → danh sách chuỗi ổn định.
- `plain_char_counts` chuyển `defaultdict`/`Counter` về `dict` thường để pickle gọn và portable.
- `model` dict đúng schema 1.4.1; `pickle.dump(model, model_file, protocol=pickle.HIGHEST_PROTOCOL)` vào tệp tạm `model_wikipedia.pkl.tmp`, sau đó `temporary_path.replace(model_path)` — thay thế **nguyên tử** trên cùng ổ đĩa, tránh để lại pickle ghi dở nếu tiến trình chết giữa chừng.
- In thời gian chạy tổng và đường dẫn đã lưu. Bộ đếm tiến độ chỉ in mỗi 100.000 câu (với 10.000 bài thường không đủ ngưỡng nên có thể không thấy log tiến độ nào).

### 2.2 Giai đoạn B — Nạp model khi import `ai_engine.py`

Toàn bộ phần nạp nằm ở cấp module (`ai_engine.py:1-78`) và chạy **một lần** khi Flask import `ai_engine`:

1. `MODEL_PATH = Path(__file__).resolve().with_name("model_wikipedia.pkl")` — luôn tìm cạnh `ai_engine.py`, không phụ thuộc thư mục làm việc.
2. `MODEL_REPO_ID = "tritrung28/keyboard-model"`, `MODEL_FILENAME = "model_wikipedia.pkl"`.
3. `ensure_model()` (`ai_engine.py:12-21`):
   - Nếu `MODEL_PATH.exists()` → trả về `MODEL_PATH` (không gọi mạng).
   - Ngược lại: in thông báo rồi `hf_hub_download(repo_id=..., filename=..., repo_type="model")`. Hàm này trả về đường dẫn trong **cache Hugging Face** (có thể nằm ngoài thư mục dự án); biến `MODEL_PATH` **không** được cập nhật.
   - Không pin `revision`/commit, không kiểm tra checksum.
4. `MODEL_TO_LOAD = ensure_model()`; mở tệp ở chế độ `"rb"` và `pickle.load(...)`.
5. Phân nhánh format ở mục 1.4.3: nhánh v2 gán `CHAR_COUNTS`, `CHAR_CONTEXT_TOTALS`, `CHAR_VOCABULARY_SIZE = len(char_vocabulary)` (= 5.623), `WORD_MODEL`.
6. Khối hằng số (`ai_engine.py:39-78`):
   - Hình học: `CANVAS_WIDTH=860.0`, `CANVAS_HEIGHT=340.0`, `KEY_WIDTH=74.0`, `KEY_HEIGHT=66.0`, `KEY_GAP=8.0`, `KEYBOARD_ROWS=("qwertyuiop","asdfghjkl","zxcvbnm")`.
   - Siêu tham số: `SPATIAL_SIGMA=15.0`, `TREMOR_TIME_MS=200.0`, `TREMOR_DISTANCE_MM=3.0`, `CANVAS_DPI=96.0`, `PX_PER_MM=96/25.4≈3,7795`, `CHAR_LM_WEIGHT=0.1`, `WORD_LM_WEIGHT=0.45`, `KNOWN_WORD_BONUS=0.5`, `BEAM_WIDTH=256`, `SMOOTHING_ALPHA=0.1`.
   - `WORD_UNIGRAM_TOTAL = sum(WORD_MODEL["unigrams"].values())` nếu có `WORD_MODEL` (đo được 19.165.886), ngược lại 0.
7. Tính sẵn `KEY_POSITIONS` (xem 2.4 D1) và `CHAR_KEYS = tuple("abcdefghijklmnopqrstuvwxyz")`.

**Hệ quả vận hành:** nếu `model_wikipedia.pkl` không tồn tại, lần khởi động server đầu tiên sẽ kích hoạt tải model (cần Internet); nếu tải thất bại, exception xảy ra ngay lúc import → Flask không chạy. Ngược lại, khi tệp đã có, không có lệnh gọi mạng nào.

### 2.3 Giai đoạn C — Endpoint `POST /api/decode` (`app.py:12-45`)

**Request (JSON):**

```json
{
  "touches": [
    {"x": 389, "y": 59, "t": 0, "key": "t", "group": 0},
    {"x": 471, "y": 59, "t": 200, "key": "y", "group": 1}
  ],
  "prev_words": ["xin"],
  "spatial_sigma": 15,
  "tremor_time_ms": 200,
  "tremor_distance_mm": 3.0
}
```

Chỉ `touches` là cần thiết; ba tham số sau và `prev_words` là tùy chọn (mặc định 15, 200, 3.0, `[]`).

**Luồng trong `decode()`:**

1. `started_at = perf_counter()` — bắt đầu đo thời gian ngay khi vào hàm.
2. `data = request.json`; `touches = data.get("touches", [])`.
3. Nếu `touches` rỗng → trả ngay `{"decoded_word": "", "candidates": [], "elapsed_ms": ...}`, **không** gọi engine.
4. Chuẩn hóa tham số bằng `max(lo, min(hi, float(...)))`: `spatial_sigma ∈ [5, 25]`, `tremor_time_ms ∈ [20, 1000]`, `tremor_distance_mm ∈ [0.5, 10]`. Giá trị client gửi vượt biên bị kẹp; chuỗi số (`"15"`) vẫn được `float()` ép kiểu.
5. `prev_words`: nếu không phải `list` → `[]`; engine lọc tiếp (chỉ nhận chuỗi khác rỗng, lower, lấy 2 phần tử cuối).
6. Gọi `viterbi_decode_with_candidates(touches, spatial_sigma=..., tremor_time_ms=..., tremor_distance_mm=..., prev_words=...)` → `(result, candidates)`.
7. Trả `{"decoded_word": result, "candidates": candidates, "elapsed_ms": (perf_counter() - started_at) * 1000}`.

**Điểm cần lưu ý (bám code):**

- **Không có `try/except`**: request không có JSON → `data` là `None` → `AttributeError` (HTTP 500); tham số không ép được sang `float` → `ValueError` (HTTP 500). Vì `debug=True`, Flask trả trang debug HTML chứ không phải JSON lỗi.
- `elapsed_ms` bao gồm cả đọc/parse JSON, clamp, gọi engine và dựng response (tính ngay trước khi `jsonify`). Không tính thời gian truyền mạng.
- Không có giới hạn số lượng `touches`; không kiểm tra `touches` là list; phần tử không phải dict sẽ lỗi khi `.get()`.
- `group` do client gửi lên nhưng server **không dùng**; `key` chỉ dùng theo mô tả ở 2.4 D2; `t` có fallback `timestamp_ms`, còn `x`, `y` không có fallback.
- Thứ tự khóa trong JSON trả về: `decoded_word`, `candidates`, `elapsed_ms`.

**Ví dụ chạy thật với đúng payload của README (`README.md:52-58`):**

```text
input : touches=[{x:389,y:59,t:0,key:"t"},{x:471,y:59,t:200,key:"y"}]
output: decoded_word = "ty"
        candidates = [ {"decoded_word":"ty","log_score":-4.0464},
                       {"decoded_word":"y","log_score":-11.7495},
                       {"decoded_word":"t","log_score":-12.1831} ]
```

Hai tọa độ (389, 59) và (471, 59) đúng là tâm phím `t` và `y` theo hình học ở 2.4 D1.

**Quy ước `prev_words`:** client gửi các **âm tiết Telex** đã giải mã gần nhất; engine chỉ giữ 2 phần tử cuối. Trong UI có hai biến độc lập dùng cùng quy ước: `liveAIContext` (chế độ AI trực tiếp) và `context` (màn hình so sánh).

### 2.4 Giai đoạn D — Bộ giải mã `_viterbi_decode` (`ai_engine.py:269-359`)

#### D1. Hình học bàn phím và `KEY_POSITIONS` (`ai_engine.py:39-64`)

- `total_height = 4*66 + 3*8 = 288`; `start_y = (340 - 288)/2 + 33 = 59`.
- Với mỗi hàng (`row_index` 0/1/2 ứng với `qwertyuiop`, `asdfghjkl`, `zxcvbnm`):
  - `extra_width = 1.5*74 = 111` **chỉ** cho hàng 2;
  - `item_count = len(row_keys) + (1 nếu extra_width > 0)`;
  - `row_width = len(row_keys)*74 + extra_width + (item_count-1)*8`;
  - `cursor_x = (860 - row_width)/2`; mỗi phím có tâm `cursor_x + 37`, sau đó `cursor_x += 82`; `center_y = 59 + row_index*74`.
- Dấu cách: `KEY_POSITIONS[" "] = (430, 59 + 3*74) = (430, 281)`.

Kết quả (khớp từng số với `keyboardPositions` của JS tại `templates/index.html:414-433`):

| Hàng | Tâm phím `(x, y)` |
|---|---|
| 0 | `q`(61,59) `w`(143,59) `e`(225,59) `r`(307,59) `t`(389,59) `y`(471,59) `u`(553,59) `i`(635,59) `o`(717,59) `p`(799,59) |
| 1 | `a`(102,133) `s`(184,133) `d`(266,133) `f`(348,133) `g`(430,133) `h`(512,133) `j`(594,133) `k`(676,133) `l`(758,133) |
| 2 | `z`(124,207) `x`(206,207) `c`(288,207) `v`(370,207) `b`(452,207) `n`(534,207) `m`(616,207) |
| phím dấu cách | `' '`(430,281) |

Ghi chú bám code: `extra_width` của hàng 2 chỉ được cộng vào `row_width` để tính căn giữa; **không có phím nào được đặt trong 111 px dư đó** nên hàng `zxcvbnm` trông lệch trái so với khoảng trống bên phải — JS lặp lại công thức này y hệt.

#### D2. Mô hình không gian `_spatial_candidates(touch, sigma=SPATIAL_SIGMA)` (`ai_engine.py:85-112`)

Trình tự xử lý một `touch`:

1. `key = str(touch.get("key", "")).lower()`; lấy `x = touch.get("x")`, `y = touch.get("y")`.
2. **Rẽ nhánh:** nếu `key` không thuộc 26 chữ cái (`CHAR_KEYS`) **hoặc** `x`/`y` không phải số hữu hạn (`_is_number`) → trả `[(key, 1.0)]`. Nghĩa là phím dấu cách, phím số, phím dấu câu hoặc touch thiếu toạ độ sẽ dùng **đúng nhãn `key`** với xác suất 1.
3. Nếu `sigma` không phải số hoặc `<= 0` → `ValueError`.
4. Với từng `candidate` trong 26 chữ cái: log-likelihood Gaussian 2D trên bàn phím, bỏ hằng số:
   ```text
   ll(c) = -log(2πσ²) - ((key_x - x)² + (key_y - y)²) / (2σ²)
   ```
5. Chuẩn hóa ổn định số học: trừ `max(ll)` trước khi `exp`, rồi chia cho tổng; trả về đủ 26 cặp `(c, p_c)` với tổng = 1.

**Bản chất toán học:** vì chuẩn hóa trên đúng 26 phím, số hạng `-log(2πσ²)` triệt tiêu; xác suất thực chất là một **softmax trên khoảng cách**:

```text
p(c | x, y) = exp(-d_c² / (2σ²)) / Σ_j exp(-d_j² / (2σ²)),   d_c = khoảng cách Euclid tới tâm phím c
```

Vì vậy `σ` chỉ điều khiển độ "sắc" tương đối; khoảng cách giữa các phím (82 px ngang, 74 px dọc) mới quyết định mức tự tin. Ví dụ đo thật:

| Touch | Kết quả `_spatial_candidates` (các ứng viên đứng đầu) |
|---|---|
| (389, 59) — đúng tâm `t` | `t = 0,9999991`; `r = 3,24e-7`; `y = 3,24e-7` |
| (760, 59) — lệch 2 px về phía `p` so với trung điểm `o`/`p` | `p = 0,6745`; `o = 0,3254`; `l = 1,02e-4` |
| (735, 59), `key="p"` — lệch 18 px khỏi tâm `o` | `o = 0,999768`; `p = 2,29e-4`; `l = 3,3e-6` |
| `{"x": 389, "y": 59}` (thiếu `key`) | `[('', 1.0)]` — chuỗi rỗng không thuộc `CHAR_KEYS` nên rơi nhánh "dùng nhãn" |
| `{"key": " ", "x": 430, "y": 281}` | `[(' ', 1.0)]` |
| `{"key": "T"}` (thiếu x, y) | `[('t', 1.0)]` |

**Hệ quả quan trọng:** khi touch có toạ độ hợp lệ và `key` là chữ cái, **nhãn `key` hoàn toàn bị bỏ qua** — chỉ toạ độ quyết định. Đó là cơ sở để nhánh "tích hợp" trong màn hình so sánh sửa được lỗi drift: Baseline nhận nhãn `observedKey` (có thể sai), còn Viterbi nhận toạ độ (gần phím đúng) nên có thể phục hồi ký tự đúng.

#### D3. Mô hình thời gian `tremor_probability(prev_touch, curr_touch, tremor_time_ms, tremor_distance_mm)` (`ai_engine.py:195-233`)

Trả về `{"EMIT": p, "SKIP": 1-p}`: xác suất lần chạm hiện tại là **một phím mới** (EMIT) hay **lần chạm lặp cần bỏ** (SKIP).

| Điều kiện | Kết quả |
|---|---|
| `prev_touch is None` (touch đầu tiên) | `EMIT 0.99`, `SKIP 0.01` |
| `tremor_time_ms <= 0` hoặc `tremor_distance_mm <= 0` | `ValueError` |
| Thiếu `t`/`timestamp_ms` hoặc thiếu `x`/`y` ở một trong hai touch | `EMIT 0.995`, `SKIP 0.005` |
| `dt` không thuộc `[0, tremor_time_ms)` **hoặc** `d_px >= tremor_distance_mm * PX_PER_MM` | `EMIT 0.995`, `SKIP 0.005` |
| Còn lại | công thức bên dưới |

```text
dt_ms        = t_curr - t_prev
d_px         = hypot(x_curr - x_prev, y_curr - y_prev)
threshold_px = tremor_distance_mm * (96 / 25.4)          # 3 mm → 11,3386 px
time_closeness     = 1 - dt_ms / tremor_time_ms          ∈ (0, 1]
distance_closeness = 1 - d_px  / threshold_px            ∈ (0, 1]
p_skip = 0.88 + 0.09 * (0.5*time_closeness + 0.5*distance_closeness)
EMIT   = 1 - p_skip
```

- `p_skip ∈ [0,88; 0,97]`: càng gần biên ngưỡng càng tiến về 0,88; trùng khít cả thời gian (`dt = 0`) lẫn vị trí (`d = 0`) thì đạt đúng 0,97.
- `dt < 0` (timestamp không đơn điệu) rơi vào nhánh nền `0.995/0.005`.
- Touch hiện tại được so với **touch liền trước trong danh sách gốc**, không phải với trạng thái đã giải mã; nếu có 3 lần chạm liên tiếp cùng chỗ thì cả lần 2 và lần 3 đều được chấm với lần ngay trước nó.
- Đơn vị: toạ độ tính bằng **pixel** trên canvas 860×340; quy đổi mm dùng DPI 96 (1 mm = 96/25.4 px). Đây là xấp xỉ như README đã ghi (`README.md:81`).

Ví dụ đo thật: `prev = (389, 59, t=600)`, `curr = (393, 61, t=660)` → `dt = 60 ms` (`time_closeness = 0,7`), `d_px = 4,4721` (`distance_closeness ≈ 0,6056`) → **`SKIP = 0,938751`, `EMIT = 0,061249`**.

#### D4. Mô hình ký tự `_char_probability(c1, c2, c3)` (`ai_engine.py:115-135`)

Ước lượng `P(c3 | c1, c2)` bằng trigram ký tự có **làm trơn add-α** (`α = SMOOTHING_ALPHA = 0.1`):

```text
p(c3 | c1, c2) = (count(c1, c2, c3) + α) / (total(c1, c2) + α * V)
```

- `total(c1, c2)` lấy từ `CHAR_CONTEXT_TOTALS.get((c1, c2))`. Nếu khóa không có, code thử cộng nhanh `sum(CHAR_COUNTS[c1][c2].values())`; nếu không tồn tại cả lớp `CHAR_COUNTS[c1][c2]` → trả `1e-5`.
- `V = CHAR_VOCABULARY_SIZE = len(char_vocabulary) = 5.623` (đọc từ artifact — **không** phải 26 hay 29).
- `count` lấy `CHAR_COUNTS[c1][c2][c3]`, thiếu khóa thì `0`.
- Nhánh legacy (`CHAR_CONTEXT_TOTALS` rỗng): trả trực tiếp `CHAR_COUNTS[c1][c2].get(c3, 1e-5)`.

**Số liệu đo thật từ artifact:**

| Truy vấn | Giá trị | Diễn giải |
|---|---|---|
| `total('c','h')` | 1.031.439 | mẫu số = 1.031.439 + 0,1·5.623 = 1.032.001,3 |
| `p('a' \| 'c','h')` | 0,118375 | cụm "cha…" rất phổ biến |
| `p('q' \| 'c','h')` | 1,851e-5 | `count('c','h','q')` = 19 |
| `p('z' \| 'c','h')` | 9,787e-6 | `count('c','h','z')` = 10 (lỗi gõ / tên ngoại lai trong Wikipedia) |
| `total('x','i')` | 18.774 | mẫu số = 18.774 + 562,3 = 19.336,3 |
| `p('n' \| 'x','i')` | 0,199009 | "xin…" |
| `p('z' \| 'x','i')` | 2,638e-4 | `count('x','i','z')` = 5 |
| `p('c' \| ' ',' ')` | 0,118209 | ngữ cảnh chỉ xuất hiện ở đầu câu (xem A4) |

Ghi chú đo được: trong artifact hiện tại **không** có chữ cái nào trong `a–z` mà `count('c','h', c) = 0` (nhỏ nhất là `z` = 10); nếu `count = 0` thì công thức cho đúng mức sàn `α/(total+αV) = 0,1/1.032.001,3 ≈ 9,69e-8`.

**Tác động của vocabulary 5.623 ký tự:** khối lượng làm trơn `α·V = 562,3` được cộng vào **mọi** mẫu số. Với ngữ cảnh phổ biến như `('c','h')` (≈ 1 triệu), ảnh hưởng không đáng kể (0,05%); với ngữ cảnh hiếm cỡ `('x','i')` (18.774) là ~2,9%; với ngữ cảnh rất hiếm (vài chục lần) thì mọi xác suất bị kéo về gần `α/(total+562,3)` — chẳng hạn `total = 30` cho mức sàn `0,1/592,3 ≈ 1,69e-4`, tức **cao hơn** xác suất thật của nhiều ký tự hiếm. Nếu `char_vocabulary` chỉ gồm `a–z` + dấu cách (V = 27) thì khối lượng làm trơn chỉ là 2,7 — nhỏ hơn ~200 lần. Đây là hệ quả trực tiếp của việc `train_wikipedia.py` không lọc bảng chữ cái khi Telex hoá (2.1 A3, A7).

#### D5. Mô hình ngôn ngữ âm tiết `_word_probability` và `_word_lm_score` (`ai_engine.py:138-192`)

`word` ở đây là một **âm tiết Telex**; `history` là danh sách âm tiết đứng trước (luồng vào chỉ tối đa 2 phần tử, nhưng bên trong `_word_probability` chỉ đọc `history[-1]` và `history[-2]`).

**Ba ước lượng thành phần** (`α = 0.1`, `V = vocabulary_size + 1 = 8.001`):

```text
p1(w)               = (count1(w) + α) / (WORD_UNIGRAM_TOTAL + α·V)
                    = (count1(w) + 0,1) / (19.165.886 + 800,1)
p2(w | prev)        = (count2(prev, w) + α) / (bigram_total(prev) + α·V)
p3(w | prev2,prev1) = (count3(prev2,prev1,w) + α) / (trigram_total((prev2,prev1)) + α·V)
```

- `count1` = `unigrams.get(word, 0)`; `count2`/`count3` đọc bằng `_nested_count()` — duyệt dict lồng an toàn, trả 0 nếu thiếu lớp/không phải số (`ai_engine.py:138-146`).
- `bigram_total(prev)` = `bigram_context_totals.get(prev, 0)`; `trigram_total` = `trigram_context_totals.get((prev2, prev1), 0)` (khóa tuple, khớp với phần huấn luyện ở A5).
- Nếu `history` không có `trigram_context_totals` (dữ liệu cũ) thì `.get(..., 0)` cho tổng 0 ⇒ `p3 = α/(α·V) = 1/V ≈ 1,25e-4` — không lỗi.

**Nội suy tuyến tính (không backoff, không Katz):**

| Lịch sử | `_word_probability` trả về |
|---|---|
| rỗng | `p1` |
| 1 âm tiết | `0,25·p1 + 0,75·p2` |
| ≥ 2 âm tiết | `0,15·p1 + 0,25·p2 + 0,60·p3` |

Ba ước lượng được dùng **độc lập** (không chuẩn hóa chéo giữa các bảng), rồi trộn theo trọng số cố định. Khi một ngữ cảnh chưa từng xuất hiện, `total = 0` nên thành phần tương ứng chỉ còn `α/(α·V) = 1/V` — tức trọng số tầng đó bị "pha loãng" chứ không rơi hẳn về tầng thấp hơn.

**Điểm số dùng trong giải mã** (`ai_engine.py:187-192`):

```text
_word_lm_score(history, w) = log(max(_word_probability(history, w), 1e-12))
                             + 0.5   nếu WORD_MODEL khác None và w ∈ unigrams   (KNOWN_WORD_BONUS)
```

**Ví dụ đo thật** (dùng cho ví dụ "xin chaof" ở 2.6):

| Gọi hàm | Kết quả | Cách tính |
|---|---|---|
| `_word_lm_score([], 'chaof')` | `-9,759766` | `p1 = (671+0,1)/19.166.686,1 = 3,501e-5`; `log = -10,2598`; cộng bonus `+0,5` |
| `_word_lm_score(['xin'], 'chaof')` | `-5,139134` | `p2 = (16+0,1)/(2.604+800,1) = 4,7287e-3`; `0,25·3,501e-5 + 0,75·4,7287e-3 = 3,5553e-3`; `log = -5,6391`; `+0,5` |
| `_word_lm_score([], 'zzz')` | `-19,071269` | `p1 = 0,1/19.166.686,1 = 5,217e-9`; `log = -19,0713`; **không** có bonus |
| `_word_lm_score(['xin','chaof'], 'laf')` | `-5,4117` | `_word_probability = 2,7077e-3` (nội suy đủ 3 tầng; `trigram_context_totals[('xin','chaof')] = 6`); `log = -5,9117`; `+0,5` |

Ghi chú: vì `KNOWN_WORD_BONUS = +0,5` chỉ áp dụng cho âm tiết có trong top-8000, khoảng cách giữa một âm tiết "biết" và một chuỗi rác cùng tần suất 0 là ~0,5 nats — tương đương hệ số nhân `e^0,5 ≈ 1,65` trong không gian xác suất.

**`<BOS>` không được dùng lúc suy luận:** `history` chỉ đến từ `prev_words` và phần `decoded` đã giải mã, hai nguồn đều không sinh ra chuỗi `"<BOS>"` ⇒ các ngữ cảnh đầu đoạn (`trigram_context_totals[("<BOS>","<BOS>")]` = 1.378.545 lần đếm) **không bao giờ** được truy vấn. Nói cách khác, tầng trigram chỉ hoạt động từ âm tiết thứ hai của đoạn trở đi.

#### D6. Vòng lặp beam và các chuyển trạng thái (`_viterbi_decode`, `ai_engine.py:269-359`)

**Trạng thái** của beam là cặp `(decoded, score)`:
- `decoded`: **chuỗi Telex** đã giải mã (có thể rỗng, có thể chứa dấu cách);
- `score`: tổng log-score tích lũy (luôn ≤ 0; càng lớn càng tốt).

**Chuẩn bị (`ai_engine.py:276-287`):**

```python
if not touches: return "", []
if spatial_sigma <= 0: raise ValueError(...)
log_skip_spatial_background = math.log(1.0 / len(CHAR_KEYS))        # log(1/26) ≈ -3,258
context_words = [str(w).lower() for w in (prev_words or []) if isinstance(w, str) and w][-2:]
beam = [("", 0.0)]
```

**Với từng touch thứ `index`:**

1. `candidates = _spatial_candidates(touch, sigma=spatial_sigma)` — 26 chữ cái, hoặc 1 nhãn duy nhất nếu là phím không phải chữ/thiếu toạ độ (D2).
2. `temporal = tremor_probability(touches[index-1] if index > 0 else None, touch, ...)` — luôn so với touch liền trước trong danh sách gốc (D3).
3. Sinh `next_beam` từ mọi `(decoded, score)` trong `beam`:

   **a. Nhánh SKIP** (coi touch này là lần chạm lặp, không phát ký tự):

   ```text
   (decoded, score + log(temporal["SKIP"]) + log(1/26))
   ```

   `log(1/26)` đóng vai trò "xác suất nền trên 26 phím" của một lần bỏ chạm — nhờ nó SKIP luôn bị phạt ít nhất ~3,26 nats, nên chỉ thắng khi `temporal["SKIP"]` rất cao và ký tự lặp lại là bất hợp lý theo mô hình ký tự.

   **b. Nhánh EMIT** cho từng `(candidate, p_spatial)`:

   ```text
   prev2  = decoded[-2:] nếu len(decoded) >= 2, ngược lại pad trái bằng dấu cách:
            (" " * (2 - len(decoded)) + decoded)
   p_char = _char_probability(prev2[0], prev2[1], candidate)
   emission = log(max(temporal["EMIT"], 1e-12))
            + log(max(p_spatial, 1e-12))
            + 0.1 * log(max(p_char, 1e-12))
   ```

   Hai dấu cách đầu chuỗi giả lập ngữ cảnh đầu câu `(' ', ' ')` — khớp đúng điểm neo mà quá trình huấn luyện tạo ra (A4). Nghĩa là khi `c` là ký tự đầu tiên, `p_char = p(c | ' ', ' ')`.

   **c. EMIT + "chốt từ"** — chỉ khi `candidate == " "` và `decoded` khác rỗng và không kết thúc bằng dấu cách (`ai_engine.py:322-328`):

   ```text
   completed_words = decoded.split()
   history = context_words + completed_words[:-1]
   emission += 0.45 * _word_lm_score(history, completed_words[-1])
   ```

   Tức là: cộng điểm mô hình ngôn ngữ **cho từ vừa được hoàn tất** tại thời điểm bấm dấu cách; `history` = 2 âm tiết ngữ cảnh từ `prev_words` + các từ đã xong trong chuỗi hiện tại trừ từ cuối. Dấu cách vẫn đi qua `_char_probability('…',' ', ' ')` như bình thường.

4. `next_beam.sort(key=score, reverse=True)` (Python sort ổn định; thứ tự sinh là SKIP trước rồi 26 candidate theo `CHAR_KEYS`), `beam = next_beam[:256]`.

**Kết thúc (`ai_engine.py:336-359`):**

```text
final_score(state):
  words = decoded.split()
  nếu words rỗng hoặc decoded kết thúc bằng dấu cách: trả score
  ngược lại: score + 0.45 * _word_lm_score(context_words + words[:-1], words[-1])
```

- Chấm điểm **âm tiết cuối còn dở** (chưa có dấu cách chốt) ở bước cuối.
- Gom trạng thái theo chuỗi `decoded` (giữ điểm cao nhất cho mỗi chuỗi), sắp xếp giảm dần và lấy **3 ứng viên đầu**:
  ```json
  {"decoded_word": "...", "log_score": -5.4719}
  ```
- Trả `(candidates[0]["decoded_word"], candidates)`; nếu không có beam nào thì danh sách rỗng và `candidates[0]` sẽ lỗi (không xảy ra trong thực tế vì mỗi bước luôn có ít nhất nhánh SKIP).

**Chi phí tính toán:** mỗi touch xử lý ≤ 256 trạng thái × (1 nhánh SKIP + ≤ 26 nhánh EMIT) ≈ **6.900 ứng viên**; mỗi ứng viên là 1 truy vấn dict 3 lớp (trigram ký tự) và có thể thêm truy vấn word LM khi ký tự là dấu cách. Chi phí tỉ lệ tuyến tính theo số touch; không có bộ nhớ đệm cắt nhánh (pruning) sớm theo điểm. Đo thử trên máy phát triển: 2 touch ≈ 2 ms; 5 touch ≈ 35–60 ms (lần đo đầu có thể ~120 ms do warm-up); 7–8 touch ≈ 60 ms. Các con số dao động theo máy; `elapsed_ms` mà API trả về là con số này + overhead JSON.

**Diễn giải cơ chế chống lỗi:**

- **Nhấn lặp:** khi touch kế tiếp nằm cùng chỗ/đủ gần, `SKIP ≈ 0,88–0,97` (log ≈ −0,13…−0,03) trong khi `EMIT ≈ 0,03–0,12` (log ≈ −3,5…−2,1). Với nhánh SKIP bị phạt thêm 3,26 (tổng ∼ −3,4) còn nhánh EMIT phải trả `log p_spatial` (≈ 0 nếu trúng tâm phím) cộng `0,1·log p_char` (thường −0,7…−2,5) ⇒ hai nhánh sát nhau, và quyết định rơi vào mô hình ký tự + word LM. Đo thật với chuỗi `chaof` bị chạm lặp phím `a`: `chaof` (−8,793) thắng `chaaof` (−13,401) ~4,6 nats.
- **Chạm lệch phím:** với touch tại x = 760, y = 59 (`key='p'`, lệch 2 px về phía `p` so với trung điểm), `p_spatial(p) = 0,6745` còn `p_spatial(o) = 0,3254` (chênh ~0,73 nat); phần còn lại do `p_char` (trigram ký tự) và word LM quyết định: `p('f' | 'a','o')` vs `p('f' | 'a','p')`, cộng thêm `_word_lm_score(..., 'chaof')` vs `_word_lm_score(..., 'chapf')`. Đo thật: `chaof` (−6,594) thắng `chapf` (−10,693).
- **Mất ký tự:** nhánh SKIP vẫn là một lựa chọn hợp lệ ngay cả khi touch không phải lần lặp, nên nếu mô hình ký tự phản đối mạnh một ký tự thừa, Viterbi có thể "bỏ" nó. Điều này giải thích vì sao top-3 thường có các biến thể thiếu ký tự (bảng ở D7).

#### D7. Ví dụ kết quả chạy thật của `_viterbi_decode`

Các touch dựng tại **đúng tâm phím** theo `KEY_POSITIONS`, `t = 0, 200, 400, … ms`, không có `prev_words` trừ khi ghi rõ, tham số mặc định (σ = 15, 200 ms, 3 mm).

| Đầu vào (chuỗi phím) | Top-3 `candidates` `(decoded_word, log_score)` | Ghi chú |
|---|---|---|
| `t`, `y` | `("ty", -4,046)`, `("y", -11,749)`, `("t", -12,183)` | đúng payload README |
| `chaof` | `("chaof", -5,472)`, `("haof", -12,803)`, `("chaf", -14,238)` | |
| `chaof` + `prev_words=["xin"]` | `("chaof", -3,392)`, `("chao", -12,742)`, `("haof", -13,117)` | word LM cứu `chaof` (+~2,08) và tách xa `chao` (thiếu phím thanh) |
| `chaof` + một touch `a` lặp (dt = 60 ms, d = 4,47 px) | `("chaof", -8,793)`, `("chaaof", -13,401)`, `("haof", -16,124)` | nhánh SKIP thắng |
| `chaof`, touch `o` khai `key="p"`, x = tâm `o` + 18 px | `("chaof", -5,472)` | nhãn `key` bị bỏ qua; 18 px < nửa bước phím (41 px) |
| `chaof`, touch thứ 4 tại (760, 59), `key="p"` (gần trung điểm `o`/`p`) | `("chaof", -6,594)`, `("chapf", -10,693)`, `("haof", -13,925)` | `p_spatial(p) = 0,6745`, `p_spatial(o) = 0,3254` |
| `vietj` | `("vietj", -9,836)`, `("vitj", -14,631)`, `("viet", -15,038)` | chuỗi gõ sai Telex vẫn được giữ |
| `tieengs` | `("tieengs", -3,819)`, `("tieens", -12,303)`, `("ieengs", -18,052)` | |
| `nguwowif` | `("nguwowif", -2,953)`, `("nguwowi", -14,032)`, `("guwowif", -17,576)` | |

Nhận xét rút ra từ các lần chạy trên:

1. Với dữ liệu sạch, top-1 cách top-2 **6–11 nats** (tỉ số xác suất `e^6…e^11`), tức mô hình rất tự tin; khi có nhiễu khoảng cách co còn 4,6–5,6 nats.
2. Các ứng viên 2, 3 thường là biến thể **mất ký tự** (bỏ nhầm một touch) hoặc **mất ký tự đầu** — hệ quả của việc nhánh SKIP luôn tồn tại, cộng với việc trigram ký tự phạt rất mạnh những bộ ba hiếm.
3. Word LM tạo bước nhảy rõ rệt: `chaof` với `prev_words=["xin"]` tăng ~2,08 nats; âm tiết ngoài top-8000 tụt xuống ~−19 vì không có `KNOWN_WORD_BONUS`.

---

### 2.5 Giai đoạn E — Giao diện `templates/index.html`

Một tệp 906 dòng, không dùng framework nào: HTML + CSS + **một IIFE JavaScript duy nhất** (`templates/index.html:155-903`) chứa toàn bộ logic phía client. Các khối chức năng:

| Khối | Dòng | Vai trò |
|---|---|---|
| Bộ gõ Telex: `reset`, `isV`, `glyph`, `tonePos`, `render`, `feed`, `redraw`, `insert`, `type`, `back`, `applyTelex` | 156-331 | Chuyển chuỗi phím Telex ↔ Quốc ngữ, quản lý trạng thái gõ |
| `displayDecodeDiagnostics`, `showDecodePending` | 183-211 | Đổ kết quả giải mã vào bảng top-3, `#decode-time`, `#candidate-word` |
| `resetAITouchBuffer`, `scheduleAIDecode`, `processAITouches` | 333-386 | Gom touch + debounce + gọi `/api/decode` + chèn kết quả (AI trực tiếp) |
| `keyboardPositions`, `nearestKeyboardKey`, `gaussianNoise`, `makeNoisyInput` | 414-510 | Toạ độ bàn phím theo mô hình, chọn phím gần nhất, sinh nhiễu lặp/lệch |
| `createPreviewKeyboard`, `animatePreviewKey`, `animateKeyboardTrace`, `reset…Trace` | 512-629 | Bàn phím xem trước và hoạt ảnh SVG (đường nối + điểm chạm) |
| `compareKeyboards` | 631-730 | Luồng so sánh Baseline vs Tích hợp |
| Bàn phím ảo (DOM), `paint`, các listener | 736-902 | 5 hàng phím, toggle Shift/VN/AI/Run tay, thanh trượt, sao chép/xóa |
| `spatialSettings` | 175-181 | Đọc 3 thanh trượt thành payload gửi API |

Thành phần HTML chính (`templates/index.html:90-153`): `<textarea id="out">` (inputmode="none" để chặn bàn phím ảo hệ thống), thanh công cụ `#status`, `#ai-mode`, `#tremor`, `#copy`, `#clear`; `<div id="kb">` là nơi JS dựng 5 hàng phím; khối `.help` in luật Telex; `<section class="compare">` chứa input, 5 thanh trượt, nút chạy, hai bàn phím xem trước `#baseline-preview` / `#integrated-preview`, hai ô kết quả `#baseline-output` / `#integrated-output` và bảng top-3 `#candidate-rows`.

#### E1. Bộ gõ Telex — mô hình trạng thái `W` (`templates/index.html:156-331`)

**Trạng thái** (`templates/index.html:168-173`):

```js
let vn = true, shift = 0, W, start, prevLen;
let aiMode = true, simulateTremor = true;
const reset = () => { W = {L: [], tone: 0, locked: false}; start = -1; prevLen = 0; };
```

- `W.L`: danh sách phần tử `{b, m, u}` — `b` = ký tự gốc, `m` = biến dạng (`''` | `'c'` mũ | `'b'` trăng | `'h'` râu | `'s'` gạch `đ`), `u` = cờ chữ hoa.
- `W.tone`: chỉ số thanh (`0` không dấu; `1…5` = sắc, huyền, hỏi, ngã, nặng qua `TK = {s:1, f:2, r:3, x:4, j:5}`).
- `W.locked`: khóa Telex — sau khi người dùng "gõ lặp để hủy dấu", mọi phím sau được đẩy thô cho tới lần `reset()`.
- `MAP` (`:160-163`) ánh xạ `(b, m) → ký tự hiển thị`: `a→a/â/ă`, `e→e/ê`, `o→o/ô/ơ`, `u→u/ư`, `i, y, d→d/đ`.
- `TONES` (`:164`) là 5 code point dấu kết hợp; `render()` ghép chúng rồi `.normalize('NFC')` khi hiển thị.

**`feed(key)`** (`:244-292`) — luật Telex, xét theo thứ tự:

1. `W.locked` → đẩy ký tự thô, dừng.
2. Phím thanh `s f r x j` hoặc `z`, khi trong từ đã có nguyên âm: `z` xóa thanh (hoặc đẩy `z` nếu không có thanh); bấm đúng phím thanh đang bật → bật `locked` và đẩy ký tự thô (ví dụ `ass → as`); còn lại chỉ đặt `W.tone`.
3. `dd → đ` (bấm `d` lần nữa khi đã là `đ` → hủy + `locked`).
4. `aa/ee/oo → â/ê/ô` (lần thứ ba → hủy + `locked`).
5. `w`: `uo → ươ` (bỏ qua `qu`); `a → ă` (kể cả `ua → ưa`); `o → ơ`; `u → ư`; `w` đơn độc → `ư`; bấm lại cùng biến dạng → hủy + `locked`.
6. Còn lại: đẩy ký tự thường.

**`tonePos(L)`** (`:220-232`) — vị trí đặt thanh (kiểu cũ "hòa, thủy"): bỏ `u` trong `qu`; bỏ `i` trong `gi`; ưu tiên nguyên âm cuối cùng **đã có biến dạng**; nếu chỉ 1 nguyên âm → nó; nếu ≥ 3 nguyên âm → nguyên âm giữa (`idx[1]`); nếu 2 nguyên âm → `idx[1]` khi có phụ âm cuối, ngược lại `idx[0]`.

**Đường vào văn bản:**

- `type(key)` (`:305-314`): nếu VN tắt hoặc `key` không phải `a-zA-Z` → `insert(key)` thô; nếu con trỏ đang chọn vùng → xóa vùng, `reset()`; nếu `start < 0` hoặc con trỏ không ở `start + prevLen` → `reset()` và đặt `start` mới; `feed(key)` rồi `redraw()`.
- `redraw()` (`:294-298`) ghi lại đúng vùng âm tiết đang gõ bằng `ta.setRangeText(render(), start, start + prevLen, 'end')`.
- `back()` (`:316-331`): xóa theo **phần tử Telex** nếu con trỏ ở cuối vùng đang gõ (và bỏ thanh nếu không còn nguyên âm), ngược lại xóa 1 ký tự.
- `insert(text)` (`:300-303`): chèn thô và `reset()`.

**`applyTelex(sequence)`** (`:388-412`) — chuyển **một chuỗi Telex thuần** sang Quốc ngữ: lưu `W`, `start`, `prevLen`; `reset()`; duyệt từng ký tự: dấu cách → `result += render() + ' '` rồi `reset()`; chữ cái → `feed(char)`; ký tự khác → `result += render() + char` rồi `reset()`; cuối cùng `result += render()`; khôi phục trạng thái cũ. Hàm này được dùng để hiển thị cột "Tiếng Việt" trong bảng top-3 và để chèn kết quả giải mã vào textarea.

> **Ghi chú kiến trúc:** "chuyển Telex" không phải hàm thuần túy mà là tác dụng phụ lên `W`; `applyTelex` phải save/restore thủ công. Nhờ vậy server không cần biết luật Telex — nó chỉ nói theo "ngôn ngữ" chuỗi Telex, còn hiển thị Quốc ngữ hoàn toàn ở client.

#### E2. Chế độ "AI trực tiếp" (`templates/index.html:333-386`, `782-882`)

**Trạng thái & nút điều khiển:**

- `aiMode = true` (nút `#ai-mode`, nhãn "AI: Bật"/"AI: Tắt", `:802-809`); khi đổi trạng thái thì `resetAITouchBuffer()`.
- `simulateTremor = true` (nút `#tremor`, nhãn "Run tay"/"Run tay: Tắt", `:811-816`).
- `paint()` (`:766-780`) cập nhật chữ trên phím, nhãn `#status` ("Đang gõ: Tiếng Việt (Telex + AI)" / "Đang gõ: Tiếng Anh").

**Xử lý một lần bấm phím ảo** (`kb.addEventListener('click', …)`, `:819-882`):

| Phím | Khi `aiMode` bật | Khi `aiMode` tắt |
|---|---|---|
| `shift` | xoay vòng `shift = (shift+1) % 3` (0 → 1 one-shot → 2 caps) | như trái |
| `vn` | đảo `vn`, `reset()`, `paint()` | như trái |
| `back` | `back()` (xóa theo phần tử Telex) | như trái |
| `enter` | `insert('\n')` + `resetAITouchBuffer()` | `insert('\n')` |
| `space` | `processAITouches(true)` — flush ngay, kèm dấu cách | `insert(' ')` |
| chữ cái | đẩy touch vào `touchBuffer` (mô tả dưới) | `type(charOf(k))` |
| số, dấu câu khác | rơi vào nhánh chung: vẫn tạo touch với `key = char` và toạ độ fallback | `type(charOf(k))` |

Ghi chú: ở cả hai nhánh, khi bấm phím chữ/dấu cách thì code chạy hoạt ảnh `animateKeyboardTrace` cho `#kb` và hai bàn phím xem trước, kể cả khi AI tắt (`:825-839`) — hoạt ảnh không phụ thuộc chế độ AI.

**Cách tạo touch khi AI bật** (`:850-872`):

```js
const group = nextTouchGroup++;
const keyPosition = keyboardPositions[char.toLowerCase()];
const x = keyPosition ? keyPosition.x : 430;      // fallback cho phím số/dấu câu
const y = keyPosition ? keyPosition.y : 281;
const timestamp = Date.now();
touchBuffer.push({x, y, t: timestamp, key: char, group});

if (simulateTremor && /^[a-z]$/i.test(char)) {
  setTimeout(() => {
    if (!touchBuffer.some(touch => touch.group === group)) return;   // đã flush
    const delay = 50 + Math.random() * 130;
    const radius = (0.2 + Math.random() * 2.2) * (96 / 25.4);         // 0,76–9,07 px
    const angle = Math.random() * 2 * Math.PI;
    touchBuffer.push({x: x + radius*Math.cos(angle), y: y + radius*Math.sin(angle),
                      t: timestamp + delay, key: char, group});
  }, 10);
}
scheduleAIDecode();
```

- Toạ độ luôn là **tâm phím chính xác** (touch gốc không có nhiễu vị trí) ⇒ ở chế độ AI trực tiếp **không mô phỏng drift**, chỉ mô phỏng nhấn lặp. Muốn kiểm chứng khả năng sửa lỗi lệch phím phải dùng khung so sánh (E3).
- `key: char` có thể là chữ **in hoa** khi Shift bật; server tự `lower()` trong `_spatial_candidates`.
- Touch lặp giữ nguyên `key: char` (nhãn gốc, không bị "quan sát lại" theo toạ độ như trong `makeNoisyInput`) — khác biệt này không ảnh hưởng vì engine bỏ qua `key` khi có toạ độ.
- `scheduleAIDecode()` (`:339-342`): `clearTimeout(aiTimer); aiTimer = setTimeout(() => processAITouches(false), 700)` — debounce 700 ms.
- Nếu người dùng bấm phím cách trong vòng 700 ms kể từ phím trước, timer bị hủy và `processAITouches(true)` chạy ngay với toàn bộ buffer.
- `setTimeout(…, 10)` để touch lặp được đẩy sau khi handler `click` kết thúc; điều kiện `touchBuffer.some(t => t.group === group)` đảm bảo không đẩy touch lặp vào buffer đã được flush.

**`processAITouches(addTrailingSpace)`** (`:344-386`):

1. Hủy timer; nếu buffer rỗng thì `insert(' ')` (khi `addTrailingSpace`) và thoát.
2. `submittedTouches = touchBuffer.slice().sort((a, b) => a.t - b.t)`; xóa buffer; `showDecodePending(...)` hiển thị chuỗi nhãn phím.
3. `fetch('/api/decode', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({touches: submittedTouches, prev_words: liveAIContext, ...spatialSettings()})})` — 3 tham số lấy từ thanh trượt `#spatial-sigma`, `#tremor-time`, `#tremor-distance`.
4. `if (!response.ok) throw new Error(...)`; nếu `fetch` lỗi: `touchBuffer = submittedTouches.concat(touchBuffer)` (trả lại dữ liệu để lần sau gửi tiếp) và `#status` = "Không thể giải mã AI".
5. Thành công: `displayDecodeDiagnostics(data)`;
   - nếu `addTrailingSpace`: `liveAIContext = liveAIContext.concat(decodedLive.trim().split(/\s+/).filter(Boolean)).slice(-2)`;
   - duyệt `decodedLive`: dấu cách → `insert(' ')`; chữ cái → `type(char)` (**chạy lại qua bộ gõ Telex** để hiển thị Quốc ngữ); ký tự khác → `insert(char)`;
   - nếu `addTrailingSpace` và `decodedLive` không kết thúc bằng dấu cách → `insert(' ')`.

**Hệ quả hành vi cần biết:**

- Kết quả giải mã được **chèn tích lũy** vào textarea chứ không hiển thị thay thế; vì chuỗi chèn lại đi qua `feed()`, một chuỗi như `chaof` sẽ hiện thành `chào`, còn chuỗi không theo luật Telex vẫn được render từng phần theo luật hiện có.
- Debounce 700 ms: gõ nhanh nhiều phím → một request; gõ chậm hơn 700 ms/phím → nhiều request, mỗi request chỉ giải mã một phần âm tiết và chèn ngay vào textarea (có thể chia nhỏ từ).
- `liveAIContext` chỉ cập nhật khi `addTrailingSpace = true` (tức khi bấm dấu cách), nên `prev_words` phản ánh các từ đã chốt.
- Chế độ AI trực tiếp **không** gọi `showDecodePending` trước khi chờ (chỉ gọi ngay trước `fetch`), và lỗi không được hiển thị trong bảng top-3 mà chỉ ở `#status`.

#### E3. Khung "So sánh Baseline và bàn phím tích hợp" (`templates/index.html:106-152`, `414-510`, `631-730`)

**Tham số mặc định trên giao diện** (`:109-120`): `#compare-input` = `xin chaof`; `#repeat-rate` = 25%; `#drift-rate` = 20%; `#spatial-sigma` = 15 px; `#tremor-time` = 200 ms; `#tremor-distance` = 3.0 mm.

**`makeNoisyInput(sequence, repeatRate, driftRate)`** (`:449-510`) — sinh **một** danh sách touch và một chuỗi nhiễu dùng chung cho cả hai nhánh:

- Thời gian quy ước: `t = keyIndex * 200` ms (không dùng `Date.now()`), `group` tăng dần theo từng ký tự.
- Dấu cách: đúng tâm `keyboardPositions[' ']`, `key = ' '`, **không bao giờ** bị lặp/lệch (nhánh `continue` ở `:459-466`).
- Ký tự không có trong `keyboardPositions` (số, dấu câu): fallback `(x, y) = (4.5, 3.2)`, `observedKey = char` gốc (`:468-469`, `:483`).
- **Quota lệch phím (drift)** (`:471-479`): `driftAccumulator += driftRate`; khi `>= 100` thì `-= 100` và cộng nhiễu Gauss 2D `N(0, (0,75·driftRate)²)` vào `(x, y)` của phím đó (`gaussianNoise`, Box–Muller, `:443-447`). Đây là **bộ tích lũy quota** (cứ ~`100/driftRate` phím thì có một lần lệch), không phải Bernoulli từng phím. Vì `σ_jitter = 0,75·driftRate` px tỉ lệ với tỉ lệ %, drift 20% cho σ = 15 px còn drift 100% cho σ = 75 px — hai khái niệm "tần suất" và "biên độ" bị gộp vào một thanh trượt.
- Kẹp toạ độ vào `[3, 857] × [3, 337]` (`:480-481`); `observedKey = nearestKeyboardKey(x, y)` — phím gần nhất trong **26 phím chữ** (không tính dấu cách; `:435-441`); `noisySequence += observedKey`; touch được ghi với `key: observedKey`.
- **Quota nhấn lặp (repeat)** (`:487-503`): `repeatAccumulator += repeatRate`; khi `>= 100` thì `-= 100`; nối thêm `observedKey` vào `noisySequence` và đẩy thêm một touch trùng với `duplicateDelay = 50 + rand·130` ms, `duplicateDistance = (0,2 + rand·2,2)·(96/25,4)` px (0,76–9,07 px), góc ngẫu nhiên `θ ∈ [0, 2π)`, toạ độ `(x + d·cosθ, y + d·sinθ)`, cùng `key = observedKey` và cùng `group`. Touch lặp **không** bị kẹp vào canvas và **không** làm thay đổi nhãn `key`.
- Trả `{touches, noisySequence}`; `noisySequence` là chuỗi "bàn phím nhận được" (đã gồm cả lặp và lệch).

**Ví dụ cơ chế quota** (input `xin chaof`, 9 ký tự, 8 ký tự là phím chữ):

| Tham số | Số lần drift | Số lần lặp |
|---|---|---|
| 25% / 20% (mặc định) | `8 × 20 = 160` → 1 lần (dùng 1 phím, dư 60) | `8 × 25 = 200` → 2 lần (dư 0) |
| 50% / 50% | `8 × 50 = 400` → 4 lần (dư 0) | 4 lần |
| 0% / 100% | `8 × 100 = 800` → 8 lần (mỗi phím) | 0 lần |

Lưu ý: bộ tích lũy không reset theo từ, nên phân bố lần lặp/lệch có thể rơi bất kỳ phím nào kể cả phím đầu/cuối âm tiết; và vì là quota xác định cộng nhiễu ngẫu nhiên, kết quả **khác nhau giữa các lần bấm** dù cùng tham số (do `Math.random()`).

**`compareKeyboards()`** (`:631-730`):

1. Đọc `input`, `repeatRate`, `driftRate`; nếu `input` rỗng → hiện nhắc "Hãy nhập chuỗi Telex cần thử." và dừng.
2. Khóa nút (`disabled`, "Đang xử lý..."), xóa hai ô kết quả và dòng `#decode-time`.
3. Sinh `{touches, noisySequence}`.
4. Duyệt **từng touch** theo nhịp `await new Promise(r => setTimeout(r, 220))` (`:686-712`):
   - tô sáng phím trên cả hai bàn phím xem trước (`animatePreviewKey`), vẽ đường nối tâm phím và chấm đỏ tại toạ độ thật (`animateKeyboardTrace`, SVG tự xóa sau 1.200 ms, `:563-629`); toạ độ touch được ánh xạ theo `coordinateWidth/Height = 860/340` sang kích thước thật của bàn phím xem trước;
   - `receivedSequence += touch.key`; **Baseline** cập nhật dần: `baselineOutput = applyTelex(receivedSequence)`;
   - trạng thái `#integrated-state` = "Chuỗi chạm nhận được: …";
   - nếu `touch.key === ' '` → `await decodeWord(wordTouches)` rồi xóa `wordTouches`, `resetPreviewTraces()`; ngược lại `wordTouches.push(touch)`.
5. `decodeWord(touchesForWord)` (`:663-684`): `inputWord = touchesForWord.map(t => t.key).join('')`; `showDecodePending(inputWord)`; gửi `/api/decode` với `prev_words: context` và `...spatialSettings()`; hiển thị bảng top-3 + thời gian; `decoded = data.decoded_word`; ghép vào kết quả tích hợp: `integratedSequence += (integratedSequence ? ' ' : '') + applyTelex(decoded)`; `context = context.concat(decoded.trim().split(/\s+/).filter(Boolean)).slice(-2)`.
6. Sau vòng lặp: nếu còn `wordTouches` thì `await decodeWord(wordTouches)`; **ghi đè** `baselineOutput = applyTelex(noisySequence)` để chốt đầu ra Baseline đầy đủ; trạng thái "Đã giải mã xong". Khối `finally` bật lại nút (`:726-729`).
7. Lỗi: `TypeError` (không kết nối được) → "Không kết nối được /api/decode. Hãy chạy Flask."; lỗi khác → `API giải mã lỗi: <message>` (`:721-725`).

**Vì sao đây là thí nghiệm có kiểm soát:** cả hai nhánh dùng **cùng** mảng `touches`; Baseline chỉ đọc `touch.key` (nhãn quan sát được, đã bị nhiễu), còn nhánh tích hợp gửi toàn bộ `(x, y, t, key)` cho engine — engine bỏ qua `key` khi có toạ độ (D2). Do đó khác biệt đầu ra chỉ có thể đến từ mô hình xác suất. Hai lưu ý phương pháp:

- Ranh giới "từ" gửi lên API được xác định bằng các touch có `key === ' '`; vì dấu cách không bao giờ bị lặp/lệch, số request `/api/decode` = số dấu cách + (1 nếu input không kết thúc bằng dấu cách). Mức nhiễu chỉ tác động **trong nội bộ** từng âm tiết.
- Baseline hiển thị `applyTelex(noisySequence)` — nghĩa là nếu chuỗi nhiễu tình cờ vẫn là Telex hợp lệ (ví dụ lặp phím thanh `s`), Baseline có thể tự "sửa" theo luật bỏ dấu của bộ gõ (`ass → as`); còn lặp phím chữ thì Baseline luôn giữ ký tự thừa.
- Nhịp 220 ms/touch khiến thời gian chạy mô phỏng dài (với 30 touch là ~6,6 s) và các lời gọi API chạy **tuần tự** (mỗi `decodeWord` được `await` trước khi sang touch kế) — không có song song hóa.

#### E4. Hiển thị, tham số và phần còn lại của UI

- `displayDecodeDiagnostics(data)` (`:183-205`): đổ 3 dòng của `#candidate-rows` với 4 cột `#`, "Tiếng Việt" (`applyTelex(decoded_word)`), "Telex" (`decoded_word`), "Log-Score" (`Number(...).toFixed(2)`); đặt `#candidate-word` = "Kết quả từ: …" và `#decode-time` = "Thời gian xử lý: … ms" (`Number(data.elapsed_ms).toFixed(2)`). Nếu thiếu ứng viên (ví dụ `candidates` rỗng) thì các dòng còn lại bị xóa trắng.
- `showDecodePending(word)` (`:207-211`): dòng trạng thái "Đang xử lý từ: …" / "Chưa có từ được xử lý".
- Các listener thanh trượt (`:785-800`) chỉ cập nhật nhãn `<output>`; **không** gửi request. `spatialSettings()` (`:175-181`) đọc giá trị thật lúc gửi.
- `charOf(k)` + `SHIFT_NUM` (`:760-764`): Shift biến chữ thường thành hoa và số thành ký hiệu; `shift` bị đặt lại sau một phím khi `shift === 1` (`:880`).
- **Bàn phím vật lý** (`:885-890`): `keydown` trên textarea — chặn `Backspace` (→ `back()`), chặn chữ cái `a-z` khi `vn` bật (→ `type(e.key)`), mọi ký tự khác gọi `reset()` (kết thúc âm tiết đang gõ); bỏ qua khi có `Ctrl/Meta/Alt` hoặc `isComposing`.
- `#clear` (`:892-898`) xóa textarea, `liveAIContext`, `reset()`, `resetAITouchBuffer()`; `#copy` (`:899-902`) dùng `navigator.clipboard.writeText`, fallback `ta.select()` + `document.execCommand('copy')`.
- Không có phần tử nào hiển thị **trạng thái kết nối server** hay **danh sách lỗi**; lỗi chỉ hiện qua dòng chữ trạng thái của `prompt`/`catch`.

#### E5. `templates/baseline.html` — trang Baseline độc lập

- 279 dòng; chứa **bản sao** gần như nguyên văn của bộ gõ Telex (`MAP`, `TONES`, `TK`, `tonePos`, `render`, `feed`, … tại `templates/baseline.html:66-201`) và bàn phím ảo, nhưng **không** có: `aiMode`, `touchBuffer`, `processAITouches`, `spatialSettings`, `displayDecodeDiagnostics`, `makeNoisyInput`, `compareKeyboards`, bảng top-3 hay thanh trượt tham số — tức **không có bất kỳ lời gọi `/api/decode` nào**.
- `app.py` **không có route nào** trả về tệp này và không tệp nào khác (kể cả `templates/index.html`) liên kết tới nó; chỉ `README.md:46` nhắc tên. Muốn xem phải mở tệp trực tiếp (hoặc thêm route thủ công).
- Chức năng "Baseline" thực sự đang được dùng nằm ở nhánh trái của `compareKeyboards()` trong `index.html` (E3); `baseline.html` là phần dư của phiên bản trước.

### 2.6 Một lượt chạy end-to-end tiêu biểu

**Kịch bản sạch:** nhập `xin chaof` trong khung so sánh, đặt `repeat-rate = 0%`, `drift-rate = 0%`, σ = 15, 200 ms, 3 mm.

| Bước | Nhánh Baseline | Nhánh tích hợp |
|---|---|---|
| `makeNoisyInput` | `noisySequence = "xin chaof"`, `t = 0, 200, …, 1600` ms, `key` = chính ký tự | dùng cùng `touches` |
| Touch 1–3 (`x,i,n`) | `baselineOutput` chạy `applyTelex("x")` → `"x"`, rồi `"xi"`, `"xin"` | `wordTouches = [x,i,n]` |
| Touch 4 (`' '`) | `applyTelex("xin ")` → `"xin "` | `decodeWord([x,i,n])`: `POST {touches, prev_words: []}` → `decoded_word = "xin"`; `integratedSequence = "xin"`; `context = ["xin"]` |
| Touch 5–9 (`c,h,a,o,f`) | chuỗi chạy dần `"xin c"` … `"xin chaof"` → hiển thị `"xin chào"` | `wordTouches = [c,h,a,o,f]` |
| Kết thúc vòng lặp | `applyTelex("xin chaof")` = `"xin chào"` | `decodeWord([c,h,a,o,f])`: `POST {touches, prev_words: ["xin"]}` → `decoded_word = "chaof"`; `applyTelex("chaof") = "chào"`; `integratedSequence = "xin chào"` |

Hai nhánh trùng kết quả vì không có nhiễu. Bảng top-3 của lần giải mã cuối hiển thị đúng dòng `chaof + prev_words=["xin"]` ở D7 (`chaof`, −3,39; `chao`, −12,74; `haof`, −13,12), kèm dòng `Thời gian xử lý: … ms` lấy từ `elapsed_ms`.

**Kịch bản có nhiễu (mặc định 25% / 20%):** `noisySequence` có thể khác hẳn chuỗi gốc (ví dụ `xinn chapf`), Baseline hiển thị `applyTelex(noisySequence)` — sai dấu hoặc dư ký tự, vì nó không có cơ chế bỏ ký tự thừa (trừ trường hợp phím thanh lặp bị luật Telex hủy dấu); nhánh tích hợp vẫn gửi từng cụm touch (phân tách bởi dấu cách) cho engine, nên top-1 thường trở lại `xin`, `chaof` nhờ ba lớp: SKIP (loại lần chạm lặp), softmax không gian (kéo về phím gần toạ độ) và word LM (ưu tiên âm tiết có trong từ vựng + ngữ cảnh). Vì `makeNoisyInput` dùng `Math.random()`, kết quả cụ thể đổi mỗi lần bấm.

### 2.7 Vòng đời một request (tuần tự)

```text
Client (templates/index.html)                       Server (app.py → ai_engine.py)
──────────────────────────────                      ───────────────────────────────
bấm phím chữ 'c','h','a','o','f' (AI bật)
  touchBuffer.push({x,y,t,key,group})
  (nếu simulateTremor) setTimeout 10ms → push touch lặp
  scheduleAIDecode() → chờ 700ms
  ── POST /api/decode ───────────────────────────►  started_at = perf_counter()
     {touches:[...], prev_words:[...],               data = request.json
      spatial_sigma, tremor_time_ms,                  touches = data.get('touches', [])
      tremor_distance_mm}                             clamp 3 tham số, lọc prev_words
                                                      viterbi_decode_with_candidates(...)
                                                        ├─ _spatial_candidates × N
                                                        ├─ tremor_probability × N
                                                        ├─ _char_probability (≤ 6900/touch)
                                                        └─ _word_lm_score khi gặp ' ' + final_score
  ◄── 200 {decoded_word, candidates[≤3], elapsed_ms}  jsonify(...)
  displayDecodeDiagnostics(data)
  với từng ký tự của decoded_word: type()/insert()
  (nếu addTrailingSpace) liveAIContext ← 2 âm tiết cuối
```

Ghi chú về mặt hiệu năng: mỗi lần gọi API là một lần giải mã **một cụm từ** (không có lưu trạng thái beam giữa các request); ngữ cảnh chỉ truyền qua `prev_words` (2 âm tiết). Vì vậy độ trễ cảm nhận = (thời gian gõ) + 700 ms debounce + thời gian 1 request + thời gian vẽ lại textarea.

---

## 3. Kiến thức nền tảng, Thuật toán & Kỹ thuật áp dụng

Phần này giải thích lý thuyết phía sau từng cơ chế đã mô tả ở mục 2, đối chiếu với con số/hằng số và đoạn code tương ứng.

### 3.1 Unicode, chuẩn hoá NFC/NFD và chữ Quốc ngữ

- Chữ Quốc ngữ có hai cách biểu diễn trên máy: **dựng sẵn (precomposed, NFC)** — `"à"` = `U+00E0` — và **tổ hợp (decomposed, NFD)** — `"a"` + `U+0300`. Dữ liệu Wikipedia thường ở NFC; muốn phân tích từng dấu thì phải `unicodedata.normalize("NFD", …)`.
- `train_wikipedia.py:33` normalize NFD để tách chữ gốc khỏi dấu kết hợp; `ai_engine.py` không cần normalize vì làm việc hoàn toàn trên ASCII; `templates/index.html:238` (và `templates/baseline.html:108`) ghép dấu tổ hợp rồi `.normalize('NFC')` khi render — nhờ vậy độ dài chuỗi trong textarea bằng tổng số glyph của các phần tử `W.L`.
- `đ` (`U+0111`) **không phân rã được** bằng NFD (không có dạng tổ hợp tương ứng) → phải xử lý riêng ở cả hai chiều: Telex hoá dùng `"dd"` (`train_wikipedia.py:38-40`); hiển thị dùng biến dạng `m='s'` trên `d` (`MAP.d.s = 'đ'`).
- Bộ dấu kết hợp được dùng: circumflex `U+0302` (â, ê, ô), breve `U+0306` (ă), horn `U+031B` (ơ, ư), 5 thanh `U+0301` sắc, `U+0300` huyền, `U+0309` hỏi, `U+0303` ngã, `U+0323` nặng. Bộ gõ trong dự án tái tạo đúng cấu trúc này: mỗi phần tử `{b, m}` = chữ gốc + biến dạng, còn thanh lưu một lần cho cả âm tiết trong `W.tone`.
- Ánh xạ Telex ↔ Quốc ngữ **không đơn ánh**: `s` vừa là phụ âm vừa là phím sắc; `w` vừa là phụ âm (từ ngoại lai) vừa là phím biến dạng (`aw→ă`, `ow→ơ`, `uw→ư`, `uo→ươ`); `z` là phím xóa dấu. Bộ gõ phân biệt bằng ngữ cảnh "trong từ đã có nguyên âm hay chưa" và cờ `W.locked` (E1).
- **Thứ tự gõ linh hoạt**: Telex cho phép thanh ở cuối (`chaof`, `tieengs`) hoặc xen giữa (`chsao`); cùng một chữ Quốc ngữ có thể ứng với nhiều chuỗi Telex. Model được huấn luyện trên chuẩn hoá "chữ cái … thanh ở cuối âm tiết", nên chuỗi gõ khác chuẩn có thể rơi khỏi từ vựng (mất `KNOWN_WORD_BONUS`, tụt ~9 nats) — đây là giới hạn của cả mô hình lẫn bộ chuyển đổi trong `train_wikipedia.py`.
- **Vị trí đặt dấu** kiểu cũ ("hòa", "thủy") được cài trong `tonePos` (E1); nó cũng là nơi duy nhất bộ gõ hiểu cấu trúc âm tiết (bỏ `u` trong `qu`, `i` trong `gi`).

### 3.2 Mô hình không gian: từ mật độ Gaussian tới softmax trên 26 phím

- Giả thiết sinh: nếu phím "thật" là `c` thì điểm chạm `(x, y)` có mật độ `N 2 chiều` quanh tâm phím `μ_c` với ma trận hiệp phương sai `σ²·I`:
  `p(x, y | c) = 1/(2πσ²) · exp(-d_c² / (2σ²))`, với `d_c = ‖(x, y) − μ_c‖`.
- Bayes với tiên nghiệm đều `P(c) = 1/26` cho 26 phím chữ: `p(c | x, y) ∝ exp(-d_c²/(2σ²))`. Chuẩn hoá lại chính là **softmax trên bình phương khoảng cách**, nghịch đảo nhiệt độ `1/(2σ²)`.
- Vì chuẩn hoá trên đúng 26 phím, hằng số `1/(2πσ²)` triệt tiêu. Code vẫn tính `-log(2πσ²)` rồi trừ `max(log_likelihood)` trước khi `exp` — đây là **log-sum-exp trick** để tránh underflow khi `σ` nhỏ (`ai_engine.py:100-112`).
- Kiểm chứng bằng số với `σ = 15 px` (bước phím 82 px ngang, 74 px dọc):

| Vị trí touch | Kết quả |
|---|---|
| Tâm `o` (717, 59) | `p(o) ≈ 0,999999` (phần dư ~1e-6 rải cho các phím kề) |
| Lệch 18 px khỏi tâm `o` (735, 59) | `p(o) = 0,999768`, `p(p) = 2,29e-4` |
| (760, 59) — cách `o` 43 px, cách `p` 39 px | `p(p) = 0,6745`, `p(o) = 0,3254` |
| Trung điểm chính xác giữa hai phím cùng hàng (41 px mỗi bên) | `0,5 / 0,5` cho hai phím đó |

- `σ` chi phối độ "mềm": `σ = 5 px` làm phân bố gần như cứng theo phím gần nhất; `σ = 25 px` (biên trên của thanh trượt) khiến tại trung điểm hai phím `exp(-41²/(2·625)) = 0,26` → vẫn 0,5/0,5 nhưng các phím kề khác có đóng góp đáng kể, làm tăng khả năng "nhảy" sang phím khác.
- Quy đổi độ dài: `PX_PER_MM = 96/25.4 ≈ 3,7795` dựa trên chuẩn CSS 96 px/inch. Đây là giả định thiết kế, không phải đại lượng đo từ thiết bị thật (README `:81` ghi rõ là xấp xỉ), nên các ngưỡng mm chỉ mang tính tương đối.
- Hàm `_spatial_candidates` **không** đưa tiên nghiệm tần suất ký tự tiếng Việt vào; tiên nghiệm đó chỉ xuất hiện gián tiếp qua trigram ký tự ở tầng sau.
- Phím không phải chữ cái (dấu cách, số, dấu câu) hoặc touch thiếu toạ độ đi nhánh `[(key, 1.0)]` — mô hình không gian không áp dụng cho chúng (D2).

### 3.3 Ước lượng xác suất có điều kiện và làm trơn add-α (Laplace)

- Ước lượng hợp lý cực đại (MLE) cho trigram: `p̂(c3 | c1, c2) = count(c1,c2,c3) / count(c1,c2)`. Với ngữ cảnh hiếm, MLE cho 0 cho hầu hết c3 → log(0) = −∞ phá hỏng giải mã.
- **Làm trơn add-α** (`α = 0,1`, `SMOOTHING_ALPHA`): `p(c3 | c1, c2) = (count + α)/(total + α·V)`. Tổng trên toàn bộ `V` ký tự bằng đúng 1 và không có xác suất 0.
- Với `V = 5.623`, khối lượng làm trơn `α·V = 562,3` bị cộng vào **mọi** ngữ cảnh. So sánh: nếu `V = 27` (chỉ `a–z` + dấu cách) thì `α·V = 2,7`. Khác biệt 200 lần là hệ quả của việc `char_vocabulary` chứa 5.596 ký tự ngoài bảng chữ tiếng Việt (phân tích ở A3, D4 và mục 5).
- Ngữ cảnh rất hiếm (`total = 30`) sẽ có mức sàn `α/(total + α·V) = 0,1/592,3 ≈ 1,69e-4` — tức xác suất dự đoán **chủ yếu là do làm trơn**, không phải dữ liệu. Với ngữ cảnh phổ biến (`total('c','h') = 1.031.439`) thì phần làm trơn chiếm ~0,05%, không đáng kể.
- Trên dữ liệu thật của dự án: `p('a'|'c','h') = 0,118375` (mẫu số `1.032.001,3`), `p('n'|'x','i') = 0,199009` (mẫu số `19.336,3`), `p('z'|'c','h') = 9,787e-6` (count = 10). Tất cả khớp công thức.
- Cùng công thức được dùng cho cả ba tầng âm tiết (uni/bi/tri) với `V = 8.001 = vocabulary_size + 1`; mẫu số unigram là `WORD_UNIGRAM_TOTAL + α·V = 19.165.886 + 800,1`.
- **Không** có backoff kiểu Katz và **không** có Kneser–Ney trong code; phương án được chọn là nội suy tuyến tính với trọng số cố định (3.4).

### 3.4 Mô hình n-gram: Markov, thưa thớt, cắt tỉa và nội suy

- Xác suất một chuỗi âm tiết `w_1…w_n` theo quy tắc chuỗi (chain rule): `P(w_1…w_n) = Π P(w_i | w_1…w_{i−1})`. Giả thiết Markov bậc `k` cắt ngữ cảnh còn `k` âm tiết gần nhất: unigram (k = 0), bigram (k = 1), trigram (k = 2).
- Sau khi cắt tỉa `count ≥ 2` (`train_wikipedia.py:138-164`), artifact còn: **8.000** unigram, **7.946** ngữ cảnh bigram, **447.694** ngữ cảnh trigram. Với `8.000` từ vựng, không gian cặp là `64.000.000` → dữ liệu cực kỳ thưa; đó là lý do phải có làm trơn và nội suy.
- **Token ảo `<BOS>`**: huấn luyện chèn hai `<BOS>` ở đầu mỗi đoạn để mô hình học phân bố "âm tiết đầu đoạn". Tuy nhiên lúc suy luận `history` không bao giờ chứa `<BOS>` (D5) → thống kê đầu đoạn **không được dùng**; mô hình chỉ "hoạt động" từ âm tiết thứ hai trở đi.
- **Đoạn (segment)**: n-gram không vượt qua âm tiết ngoài top-8000 (`train_wikipedia.py:128-134`) — vừa giới hạn ngữ cảnh vừa tạo nhiều đoạn ngắn, làm `<BOS>` xuất hiện dày hơn.
- **Nội suy tuyến tính** (Jelinek–Mercer với trọng số cố định):

| Lịch sử | Công thức |
|---|---|
| rỗng | `p1` |
| 1 âm tiết | `0,25·p1 + 0,75·p2` |
| ≥ 2 âm tiết | `0,15·p1 + 0,25·p2 + 0,60·p3` |

  So với backoff, nội suy không bao giờ trả 0 và không cần ngưỡng `total`; nhược điểm là trọng số không học từ dữ liệu (không phải EM/Jelinek–Mercer tối ưu) và mỗi tầng vẫn chịu ảnh hưởng của mức sàn `α/(α·V) = 1/V ≈ 1,25e-4` khi ngữ cảnh chưa từng gặp.
- **Perplexity và đánh giá**: repo không có tập kiểm định, không tính perplexity, không tách train/test — con số duy nhất về chất lượng là các log-score đo trực tiếp (D7). Đây là khoảng trống nếu muốn báo cáo học thuật đầy đủ.
- **Cắt tỉa theo count cố định** (`MIN_BIGRAM_COUNT = MIN_TRIGRAM_COUNT = 2`) là kỹ thuật đơn giản: loại n-gram chỉ xuất hiện một lần. Hệ quả: nhiều ngữ cảnh trigram còn tổng rất nhỏ (ví dụ `('xin','chaof')` tổng = 6), khiến `p3` gần như bằng mức sàn và tầng trigram mất tác dụng phạt ở những ngữ cảnh đó.

### 3.5 Kết hợp nhiều mô hình trong không gian log (log-linear scoring)

- Thay vì nhân xác suất, code cộng **log xác suất** — tương đương về toán học nhưng ổn định số học và tránh underflow:

```text
score(touch, c) = log EMIT_or_SKIP + log p_spatial(c) + 0,10·log p_char(c | c1,c2)
                  (+ 0,45·score_word_lm  khi c = ' '  hoặc ở bước final_score)
```

- Đây là mô hình **log-linear / trộn có trọng số**, không phải naive Bayes chuẩn hoá: tổng trọng số không bằng 1 và mỗi tầng là một "chuyên gia" cộng thêm thông tin.
- **Trọng số có ý nghĩa quyết định**:
  - `CHAR_LM_WEIGHT = 0,1`: trigram ký tự chỉ "phán xét" nhẹ. Nếu tăng lên 0,5 thì các bộ ba hiếm có thể bị phạt mạnh tới `0,5·log(9,7e-8) ≈ −8,1` nats, áp đảo cả mô hình không gian — hiện tại mức phạt tối đa do char LM chỉ khoảng `0,1·17 = 1,7` nats.
  - `WORD_LM_WEIGHT = 0,45`: mỗi âm tiết chốt từ đóng góp trung bình `0,45·(−5…−10) ≈ −2,3…−4,5` nats, đủ sức "kéo" Viterbi khỏi các chuỗi trông giống ký tự nhưng không phải âm tiết tiếng Việt.
  - `KNOWN_WORD_BONUS = +0,5` trên `_word_lm_score`, sau khi nhân 0,45 còn `+0,225` nats mỗi âm tiết có trong top-8000 — một ưu tiên nhẹ, không áp đặt.
- **Nhánh SKIP cũng là một giả thuyết xác suất**: `log SKIP + log(1/26)`. `log(1/26)` đóng vai trò xác suất nền "một lần chạm bất kỳ trên 26 phím", nên SKIP không bao giờ "miễn phí": muốn bỏ một lần chạm phải trả ít nhất ~3,26 nats, chỉ được bù lại khi `SKIP ≈ 0,97` (log ≈ −0,03) và ký tự nếu phát ra bị mô hình ký tự phản đối mạnh.
- **Bản chất xác suất**: nếu hiểu `score` theo nghĩa xác suất, tổng log ≈ log của một "xác suất giả" không chuẩn hoá trên chuỗi ký tự — nó dùng để **xếp hạng** chuỗi, không dùng để tính xác suất tuyệt đối. Điều này giải thích vì sao log-score có thể âm lớn (chuỗi dài càng âm) mà vẫn hợp lệ.

### 3.6 Beam search trên lưới (touch × ký tự) và so sánh với Viterbi

- **Bài toán**: cho `N` touch, tìm chuỗi ký tự Telex `d_1…d_m` (mỗi touch phát 0 hoặc 1 ký tự) tối đa hoá tổng điểm. Nếu duyệt vét cạn: mỗi touch có 1 (skip) + 26 (emit) lựa chọn → `27^N` đường đi; với `N = 8` đã là ~2,8e11.
- **Lập trình động**: điểm của một đường đi là tổng các "cạnh" cục bộ, phụ thuộc trạng thái (2 ký tự cuối của `decoded`, và 2 âm tiết ngữ cảnh). Đây chính là dạng có thể giải bằng Viterbi nếu trạng thái được nén gọn thành `(2 ký tự cuối, 2 âm tiết cuối)`.
- **Cách làm trong code**: giữ `beam` là danh sách `(decoded, score)` đầy đủ, mở rộng tất cả nhánh rồi **sắp xếp giảm dần và cắt còn 256** (`BEAM_WIDTH`) mỗi bước (`ai_engine.py:333-334`). Ưu điểm là đơn giản, tổng quát (dùng được `decoded.split()` cho word LM mà không cần trạng thái phụ); nhược điểm là **không tối ưu toàn cục** và còn có thể giữ **trùng lặp chuỗi** vì không gộp trạng thái trong vòng lặp (ví dụ `decoded="c"` + emit `h` và `decoded="ch"` + skip cùng cho `"ch"`), làm giảm đa dạng thực tế của 256 ô.
- **Độ phức tạp**: `O(N · B · (K + 1))` với `B = 256`, `K = 26` → tối đa ~6.900 ứng viên/touch; mỗi ứng viên là 1 phép tra dict trigram (O(1) trung bình) + làm trơn. Không có hàng đợi ưu tiên, không cắt nhánh sớm theo cận trên.
- **Vì sao vẫn đủ tốt**: với `N ≤ 8` (một âm tiết Telex dài nhất thường 7–9 phím) không gian chuỗi hợp lệ rất nhỏ (chỉ các tổ hợp "chữ cái + dấu" hợp lệ mới có điểm cao), nên beam 256 gần như chứa hết các đường đi cạnh tranh. Giao diện chỉ hiển thị top-3 sau khi gộp trùng và tính `final_score` (`ai_engine.py:336-359`).
- **Tie-break**: sort ổn định của Python + thứ tự sinh (SKIP trước, rồi 26 chữ cái theo thứ tự alphabet) ⇒ khi bằng điểm, phương án sinh trước (SKIP / chữ nhỏ hơn) được giữ.
- **Chi phí bộ nhớ**: `beam` giữ bản sao chuỗi `decoded` (O(N) ký tự mỗi chuỗi) → `256 × N` ký tự, không đáng kể so với ~447.694 ngữ cảnh trigram trong model (model ~34 MiB nằm thường trú trong RAM tiến trình Flask).

### 3.7 Mô phỏng lỗi: quota tích lũy, Box–Muller và lượng tử hoá phím

- **Bộ tích lũy quota thay cho Bernoulli**: `acc += rate; if (acc >= 100) { acc -= 100; trigger(); }` (`templates/index.html:471-478`, `:487-502`). Với `rate = 25` (%) thì sự kiện xảy ra **đều đặn** mỗi 4 phím chữ; `rate = 20` → mỗi 5 phím. So với tung đồng xu độc lập Bernoulli(0,25), cách này cho phương sai bằng 0 về vị trí (không có cụm ngẫu nhiên) ⇒ không mô phỏng được kiểu run "dồn cục" của người bệnh; bù lại, kết quả tái lập tốt hơn và số lần lỗi đúng bằng tỉ lệ × số phím. Ngoài ra cả hai bộ tích lũy **chỉ tăng ở phím chữ** (dấu cách `continue`), nên cường độ thực theo tổng số phím thấp hơn tỉ lệ danh nghĩa.
- **Biến đổi Box–Muller** (`gaussianNoise`, `:443-447`): `z = σ·sqrt(-2·ln u1)·cos(2π·u2)` với `u1, u2 ~ U(0,1)`; `u1` được kẹp `Math.max(u1, Number.EPSILON)` để tránh `ln 0`; chỉ dùng nhánh `cos` (mỗi lần gọi sinh một số Gauss độc lập, không tận dụng cặp `sin/cos`).
- **Lượng tử hoá phím**: nhiễu vị trí được cộng vào toạ độ liên tục, sau đó nhãn được lấy lại bằng `nearestKeyboardKey(x, y)` — tức bỏ qua **toàn bộ** thông tin toạ độ và biến nó thành một lỗi ký tự rời rạc, giống đúng cách một bàn phím thường hoạt động. Hệ quả: nhiễu nhỏ không làm đổi ký tự. Ranh giới "đổi phím" nằm ở nửa khoảng cách giữa hai tâm phím (≈41 px ngang, 37 px dọc).
- **Phân tích xác suất (ước lượng giải tích, không phải đo)**: với mặc định `driftRate = 20`, `σ = 0,75·20 = 15 px`; xác suất một lần jitter vượt 41 px theo phương ngang là `P(|N(0,15)| ≥ 41) = 2(1 − Φ(2,73)) ≈ 0,6%`. Vì quota chỉ tạo ~1 lần jitter/5 phím chữ, tỉ lệ đổi ký tự thực tế ở mặc định rất nhỏ. Với `driftRate = 100` (`σ = 75 px`) thì `P(|Δx| ≥ 41) ≈ 58%` — phần lớn phím sẽ đổi nhãn. Đây là lý do thanh trượt "tỷ lệ chạm lệch phím" vừa điều khiển **tần suất** vừa điều khiển **biên độ** lệch.
- **Thiết kế bao khớp giữa mô phỏng và bộ giải mã**: touch lặp được sinh với `delay = 50…180 ms < tremor_time_ms = 200 ms` và `distance = 0,76…9,07 px < tremor_distance_mm·PX_PER_MM = 11,34 px` ⇒ mọi touch lặp mô phỏng đều rơi vào vùng "run tay" cho `SKIP ≈ 0,89…0,96`. Nếu người dùng kéo thanh trượt xuống thấp hơn (ví dụ 50 ms hoặc 0,5 mm = 1,89 px) thì một phần touch lặp sẽ thoát khỏi vùng SKIP và bị giải mã như ký tự thật.
- **Tính tất định**: `t = keyIndex * 200` ms; `group` tăng dần; thứ tự touch là thứ tự sinh. Chỉ biên độ/góc lặp và jitter là ngẫu nhiên ⇒ không có seed, không tái lập được chính xác một lần chạy cụ thể (điểm cần sửa nếu muốn làm báo cáo định lượng).

### 3.8 Kỹ thuật web/JS được sử dụng

| Kỹ thuật | Vị trí | Ghi chú |
|---|---|---|
| Flask `render_template`, `jsonify`, `request.json` | `app.py` | Không dùng blueprint, không template kế thừa; chỉ 2 route |
| `fetch` + `async/await` + `try/catch/finally` | `:356-385`, `:663-729` | Kiểm tra `response.ok`; lỗi mạng phân biệt bằng `instanceof TypeError` |
| Debounce (700 ms) | `:339-342`, `:872` | Gộp nhiều lần chạm thành một request |
| State machine + closure trong IIFE | `:155-165` | Không framework, không module; mọi hàm chia sẻ biến `W`, `touchBuffer`, … |
| `textarea.setRangeText` | `:294-298`, `:300-303`, `:305-314` | Cho phép ghi đè vùng đang gõ mà vẫn giữ con trỏ; `inputmode="none"` trên textarea ngăn bàn phím ảo hệ thống |
| `keydown` trên textarea | `:885-890` | Đưa bàn phím vật lý qua cùng bộ gõ |
| Event delegation | `:818-822` | Một listener trên `#kb`, `e.target.closest('button')`; `pointerdown` + `preventDefault()` giữ focus |
| SVG động (`createElementNS`, `viewBox`) + CSS animation | `:547-629`, `:68-73` | Vẽ đoạn nối tâm phím và điểm chạm; tự xoá sau 1,2 s |
| Box–Muller trong JS | `:443-447` | Nhiễu Gauss cho mô phỏng |
| `navigator.clipboard` + fallback `execCommand` | `:899-902` | Tương thích trình duyệt cũ |

### 3.9 Kỹ thuật pipeline dữ liệu & tái lập

- **Huấn luyện ngoài luồng (offline batch)**: Flask không bao giờ huấn luyện; artefact là ảnh chụp tĩnh. Ưu: khởi động nhanh, hành vi ổn định; nhược: muốn cập nhật tri thức phải chạy lại script + khởi động lại server.
- **Hai pass trên cùng generator** (`iter_telex_sentences`) tránh phải lưu toàn bộ dữ liệu Telex hoá trong RAM (chỉ giữ bộ đếm) — đánh đổi là phải tải/duyệt dataset hai lần và gọi `vietnamese_syllable_to_telex` hai lần cho mỗi token.
- **Ghi nguyên tử**: ghi `.tmp` rồi `Path.replace()` (`train_wikipedia.py:191-196`) để không bao giờ để lại pickle dở dang nếu script bị ngắt — pattern đúng cho artefact dùng chung.
- **Đánh số format (`format_version`)**: `ai_engine.py` kiểm tra phiên bản để hỗ trợ cả pickle cũ (chỉ có char LM) và pickle v2 (có word LM). Đây là tiền đề để mở rộng schema mà không phá vỡ bản đang chạy.
- **Tự tải model**: `ensure_model()` gọi `hf_hub_download` khi thiếu tệp; không pin revision/không kiểm tra hash (xem mục 5).
- **Tính tất định**: script không dùng số ngẫu nhiên, mọi thứ đi theo thứ tự duyệt dataset và `most_common(8000)`; tuy nhiên dataset trên Hugging Face có thể được cập nhật mà không có version cố định trong artifact ⇒ không đảm bảo tái lập tuyệt đối theo thời gian.

---

## 4. Điểm mạnh

1. **Mô hình xác suất có nền tảng rõ ràng, không "hộp đen"**: bốn thành phần (không gian Gauss, thời gian EMIT/SKIP, trigram ký tự, n-gram âm tiết) đều là công thức đóng, tham số có tên và giá trị cụ thể; mọi log-score đều giải thích được bằng tay.
2. **Không phụ thuộc ML framework**: `ai_engine.py` chỉ dùng `math`, `pickle`, `pathlib`, `huggingface_hub`. Không NumPy, không PyTorch ⇒ cài nhanh, chạy nhẹ, không cần GPU, model ~34 MiB nằm gọn trong RAM.
3. **Khả năng kiểm chứng**: mỗi hàm của engine được thiết kế như một đơn vị thuần (trừ `_viterbi_decode`), có thể gọi trực tiếp bằng Python để tái tạo các con số trong tài liệu này (xem Phụ lục C). Không có trạng thái toàn cục biến đổi sau khi import.
4. **Ảo giác "AI" được đặt đúng chỗ**: engine chỉ suy luận, không hiển thị; phần chuyển Telex → Quốc ngữ do bộ gõ phía client làm (đúng chức năng của một bộ gõ). Nhờ vậy cùng một kết quả Telex có thể hiển thị nhất quán ở mọi chỗ trong UI.
5. **Đối xử tôn trọng tham số**: API clamp ba tham số về khoảng hợp lý (`app.py:24-29`), engine báo `ValueError` cho `sigma <= 0`, `tremor_* <= 0`, và có nhánh nền cho touch thiếu dữ liệu — không crash vì vài phần tử dữ liệu xấu.
6. **Có kịch bản so sánh có kiểm soát (Baseline vs Tích hợp)** ngay trong UI: dùng chung một mẫu chạm, hiển thị top-3 kèm log-score và thời gian xử lý — phục vụ trình diễn và giáo dục rất tốt.
7. **Minh bạch hiệu năng**: `elapsed_ms` trả về và hiển thị mỗi lần giải mã; thời gian đo cho thấy độ trễ thực tế ở mức chục mili-giây cho một âm tiết.
8. **UI không phụ thuộc mạng ngoài**: `index.html` là một tệp tự chứa (CSS + JS nội tuyến), tải xong là chạy; chỉ cần `/api/decode` hoạt động.
9. **Bộ gõ Telex cài đủ các luật thực dụng**: `dd`, nhân đôi nguyên âm, `w` cho ăn/ơ/ư, `uo→ươ`, phím thanh lặp để hủy, `z` xóa dấu, `tonePos` xử lý `qu`/`gi`, Shift 2 mức, bàn phím vật lý.
10. **Mô phỏng lỗi khớp thang đo với mô hình**: biên độ lặp (0,76–9,07 px) và thời gian lặp (50–180 ms) được chọn nằm trong ngưỡng run tay mặc định (3 mm/200 ms) — thể hiện thiết kế có chủ ý.
11. **Ghi artefact nguyên tử + có `format_version`**: nền tảng tốt cho quản lý phiên bản model.
12. **Tài liệu gốc `README.md` trung thực về giới hạn**: nêu rõ mô phỏng là tổng hợp, chưa hiệu chuẩn lâm sàng, DPI chỉ xấp xỉ.

---

## 5. Hạn chế, Edge cases & Giả định

### 5.1 Bảng tổng hợp hạn chế (bám code)

| # | Vấn đề | Hệ quả | Vị trí |
|---|---|---|---|
| 1 | `char_vocabulary` có 5.623 ký tự, chỉ 27 là `a–z` + dấu cách | `α·V = 562,3` phình mẫu số ~200 lần so với `V = 27`; ngữ cảnh hiếm bị kéo về mức sàn | `train_wikipedia.py:55-58`, `ai_engine.py:134` |
| 2 | Không lọc chữ cái khi Telex hoá | 5.596 ký tự ngoại lai (Hy Lạp, CJK, Cyrillic…) nằm trong từ vựng và bảng đếm | `train_wikipedia.py:26-60` |
| 3 | Model chỉ hiểu Telex chuẩn hoá (thanh ở cuối) | Kiểu gõ khác (thanh xen giữa, `w` thay `qu`, viết tắt) rơi khỏi từ vựng → ~−19 điểm | `ai_engine.py:187-192` |
| 4 | `<BOS>` không bao giờ được truy vấn lúc suy luận | 1.378.545 lượt đếm đầu đoạn vô dụng; không có tiên nghiệm đầu câu | `ai_engine.py:149-184`, `:282-286` |
| 5 | Không backoff/KN; trọng số nội suy cố định | Không thích nghi được giữa ngữ cảnh hiếm và dày | `ai_engine.py:170`, `:180-184` |
| 6 | Cắt tỉa `count ≥ 2` | Nhiều ngữ cảnh trigram có tổng rất nhỏ (ví dụ 6) → `p3` ≈ mức sàn | `train_wikipedia.py:138-164` |
| 7 | Từ vựng âm tiết chỉ top 8.000 | Âm tiết hiếm hợp lệ và mọi tên riêng bị phạt ~9 nats | `train_wikipedia.py:107` |
| 8 | Không có tập kiểm định, không perplexity, không tách train/test | Không có con số chất lượng tổng quát; trọng số chưa chứng minh là tối ưu | toàn repo |
| 9 | Beam 256 không gộp trạng thái trong vòng lặp | Trùng chuỗi làm giảm đa dạng; không tối ưu toàn cục | `ai_engine.py:333-334` |
| 10 | Không có tie-break tường minh | Bằng điểm thì phụ thuộc thứ tự sinh (SKIP trước, chữ `a→z`) | `ai_engine.py:300-331` |
| 11 | `_spatial_candidates` bỏ qua `key` khi có toạ độ | Nhãn phím chính xác bị vứt bỏ; nếu toạ độ sai thì không có cứu cánh | `ai_engine.py:87-104` |
| 12 | Touch có toạ độ nhưng thiếu `key` | Trả `[("", 1.0)]` — phát chuỗi rỗng với xác suất 1 (ký tự vô hình) | `ai_engine.py:87-96` |
| 13 | API không `try/except`, không kiểm tra kiểu | Body không JSON → 500; tham số không ép được `float` → 500; `touches` không phải list → 500 | `app.py:12-45` |
| 14 | Không giới hạn kích thước request | `touches` khổng lồ → CPU/RAM tăng tuyến tính (`N × 256 × 27`) | `app.py:15-40` |
| 15 | `debug=True`, cổng/host cố định, không WSGI | Chỉ dùng local; trang debug lộ mã nguồn nội bộ khi có lỗi | `app.py:47-49` |
| 16 | `pickle.load` tệp tải từ HF Hub, không pin revision/hash | Rủi ro chuỗi cung ứng, không tái lập | `ai_engine.py:12-25` |
| 17 | Hình học bàn phím nhân đôi Python & JS; `extra_width` hàng 2 không dùng | Sửa một bên dễ lệch bên kia; hàng `zxcvbnm` lệch trái 55,5 px | `ai_engine.py:39-64`, `templates/index.html:414-433` |
| 18 | Bộ gõ Telex nhân đôi; `baseline.html` chết (không route) | Bảo trì gấp đôi; trang thừa | `templates/baseline.html:66-201`, `app.py:8-10` |
| 19 | Toggle VN/EN không tác động nhánh AI | `vn=false` + `aiMode=true`: phím vẫn gọi API, kết quả chèn thô | `templates/index.html:841-874` |
| 20 | Debounce 700 ms cứng | Gõ chậm hơn 700 ms/phím → nhiều request, chèn từng phần âm tiết | `templates/index.html:339-342` |
| 21 | AI trực tiếp không mô phỏng drift | Chỉ thấy khả năng chống lặp; drift chỉ có ở khung so sánh | `templates/index.html:850-872` |
| 22 | Mô phỏng dùng quota xác định, không seed | Lỗi đều đặn (không "dồn cục"); không tái lập chính xác | `templates/index.html:449-510` |
| 23 | Hằng thời gian cứng: 200 ms/phím, 220 ms/touch hiển thị, 1.200 ms trace | Không cấu hình được; chạy so sánh dài | `:462`, `:711`, `:627` |
| 24 | Không logging/metrics/healthcheck | Không quan sát được lỗi/độ trễ khi hệ thống chạy thật | toàn repo |
| 25 | Ba nơi khai báo cùng bộ mặc định (15/200/3.0): `ai_engine`, `app.py`, HTML sliders | Nguy cơ lệch mặc định khi sửa | `ai_engine.py:66-71`, `app.py:24-29`, `templates/index.html:116-120` |

### 5.2 Edge cases hành vi chi tiết

- **Gõ `w` tiếng Anh**: vì `w` là phím chức năng, `feed` biến `w` đơn độc thành `ư`; để có chữ `w` thật phải bấm `ww` (bấm lần hai đổi phần tử `w:true` thành `w` thường + `locked`). Tương tự `s/f/r/x/j` sau nguyên âm luôn được hiểu là thanh, trừ khi bấm lặp để hủy (`ass → as`).
- **`locked` kéo dài**: sau khi hủy dấu, mọi ký tự sau trong cùng âm tiết đều được đẩy thô; chỉ `reset()` (dấu cách, dấu câu, mất focus/con trỏ, `insert()`) mới mở khóa.
- **Con trỏ giữa dòng**: `type()` kiểm tra `ta.selectionStart !== start + prevLen` để `reset()`. Nếu người dùng đặt con trỏ giữa một âm tiết đã render, việc gõ tiếp bắt đầu âm tiết mới tại đó — hành vi hợp lý nhưng không được hiển thị rõ cho người dùng.
- **Chuỗi Telex từ API chứa chữ hoa/dấu cách**: `applyTelex` xử lý ` ' ' ` và ký tự không phải chữ cái bằng cách render rồi reset; vì model luôn trả chữ thường, chữ hoa chỉ có thể đến từ `prev_words` do client gửi (đã `lower()`).
- **`t` không đơn điệu**: nếu client gửi touch có `t` giảm dần, `tremor_probability` trả `EMIT 0.995` (nhánh `dt < 0`) → không bao giờ SKIP; đồng thời `processAITouches` đã sort theo `t` trước khi gửi, còn `compareKeyboards` gửi theo thứ tự sinh. Hai luồng có quy ước khác nhau.
- **Touch trùng thời điểm**: `dt = 0` hợp lệ (`0 ≤ dt`), khoảng cách 0 → `p_skip = 0,97` — lần chạm thứ hai gần như chắc chắn bị bỏ.
- **Chuỗi nhiều dấu cách**: `decoded.split()` gộp mọi cụm dấu cách; `history` có thể chứa phần tử rỗng? Không — `split()` không sinh phần tử rỗng, nhưng `context_words` từ `prev_words` đã lọc `word` khác rỗng.
- **`touches` rỗng**: `app.py:17-22` trả `decoded_word: ""`, `candidates: []`; UI hiển thị "Không có từ được giải mã".
- **Ứng viên < 3**: nếu beam cuối có ít hơn 3 chuỗi phân biệt, `displayDecodeDiagnostics` xóa trắng các dòng còn lại (E4).
- **Âm tiết không có trong từ vựng**: `_word_lm_score` không cộng `KNOWN_WORD_BONUS` và `p1 = 5,2e-9` (log ≈ −19,05) ⇒ Viterbi có xu hướng bỏ bớt ký tự để rơi về âm tiết quen thuộc — đây là nguồn gốc của các ứng viên "mất ký tự" ở D7.
- **Đầu vào có số/dấu câu trong khung so sánh**: `makeNoisyInput` gán `(4.5, 3.2)` (góc trên-trái canvas) cho mọi ký tự không có trong bảng phím, và `observedKey = char`. `nearestKeyboardKey` không ảnh hưởng vì nhánh `!keyPosition` bỏ qua. Touch `key = '1'` → `_spatial_candidates` trả `[('1', 1.0)]`; char LM tra `('1')` gần như chắc chắn không có ngữ cảnh → `1e-5`/sàn, nên điểm rất thấp; kết quả giải mã thường làm mất ký tự này.

### 5.3 Rủi ro vận hành & bảo mật

- **`debug=True`** bật Werkzeug debugger và tự-reload: không được triển khai ngoài localhost. Hiện `app.run` không truyền `host`, nên Flask chỉ nghe `127.0.0.1` — an toàn hơn nhưng không thể truy cập từ điện thoại trong cùng LAN nếu không sửa.
- **Không có xác thực/CSRF**: bất kỳ trang nào mở trong trình duyệt cũng có thể POST tới `http://127.0.0.1:5000/api/decode` (CORS chặn đọc phản hồi, không chặn gửi); tác động chính là tiêu tốn CPU.
- **Không xác thực kiểu dữ liệu**: payload `{"touches": {"a": 1}}` → `TypeError` → 500; `{"touches": [1,2]}` → `AttributeError` khi `.get()` → 500. Nên có validate và trả 400 JSON.
- **Pickle từ mạng**: `pickle.load` thực thi mã tùy ý nếu tệp bị thay thế. Cần pin revision + SHA-256 hoặc chuyển sang định dạng dữ liệu thuần (JSON/NumPy `.npz`) nếu muốn an toàn.
- **Không có giới hạn đầu vào**: một `touches` dài `N` tốn `O(N·256·27)` phép tính (~tuyến tính, nhưng vài chục nghìn touch đủ làm treo worker đơn luồng).

### 5.4 Giả định phương pháp luận cần nêu khi báo cáo

1. Dữ liệu huấn luyện là 10.000 bài Wikipedia đầu tiên — thiên về văn phong bách khoa, nhiều tên riêng/nước ngoài; không đại diện cho chat/khẩu ngữ.
2. Mô hình ngôn ngữ mức "từ" thực chất là mức **âm tiết**; không có mô hình từ ghép hay ngữ pháp câu.
3. Mô phỏng lỗi là **quy tắc tổng hợp**: không có dữ liệu người tham gia, không hiệu chuẩn theo thang đo lâm sàng; hai tham số "tỉ lệ" vừa là tần suất vừa là biên độ (drift).
4. Chưa có đánh giá định lượng Baseline vs Tích hợp (không có bộ test, không có seed); mọi nhận định "AI tốt hơn" hiện dựa trên quan sát định tính và các ví dụ đơn lẻ (D7).
5. Quy đổi mm dùng 96 DPI lý thuyết, không đo trên thiết bị thật.

---

## 6. Hướng mở rộng

### 6.1 Mô hình & dữ liệu

1. **Lọc bảng chữ cái khi huấn luyện**: chỉ nhận `a–z` + dấu cách (hoặc chuẩn hoá Telex hợp lệ) ⇒ `char_vocabulary` về ~27, `α·V` giảm từ 562,3 xuống 2,7 — cải thiện trực tiếp chất lượng char LM ở ngữ cảnh hiếm mà không cần đổi thuật toán. Kèm theo: bỏ ký tự ngoại lai khỏi `char_counts`, `char_context_totals`.
2. **Chuẩn hoá Telex đầu vào trước khi giải mã**: một hàm "canonicalize Telex" (đưa thanh về cuối, ánh xạ `w`→`qu`, gộp `uo`+`w`) để người gõ kiểu khác vẫn rơi vào từ vựng.
3. **Dùng `<BOS>` khi suy luận**: khi `history` rỗng, gọi `_word_lm_score(["<BOS>"], w)` thay cho unigram; tương tự với `("<BOS>","<BOS>")` cho trigram đầu đoạn — tận dụng 1,38 triệu lượt đếm đang bỏ phí.
4. **Backoff/Kneser–Ney hoặc tối ưu trọng số nội suy** bằng EM/Jelinek–Mercer trên tập held-out; thêm n-gram bậc 4 cho char.
5. **Thêm mô hình từ (word-level) thật**: ghép âm tiết thành từ tiếng Việt (từ điển + tần suất) thay vì chỉ âm tiết; dùng `prev_words` như hiện tại nhưng ở mức từ.
6. **Tách train/validation/test + perplexity + WER/CER trên tập lỗi mô phỏng**; ghi metadata (tên dataset, revision, số bài, seed, phiên bản code) vào pickle.
7. **Mở rộng dữ liệu**: tăng số bài, thêm nguồn văn phong khẩu ngữ/mạng xã hội, lọc tên riêng nước ngoài.
8. **Xử lý tiếng Việt có dấu trực tiếp** (nếu muốn bỏ bước client-side): model trên chuỗi NFC, kèm bảng quy tắc Telex ở server.

### 6.2 Bộ giải mã & API

1. **Gộp trạng thái trùng trong beam** (dict `decoded → best_score` sau mỗi bước) để 256 ô luôn là 256 chuỗi phân biệt.
2. **Viterbi chính xác với trạng thái nén**: `(2 ký tự cuối, 2 âm tiết cuối)` — số trạng thái hữu hạn, cho kết quả tối ưu toàn cục thay vì beam cắt cụt.
3. **Kiểm tra đầu vào + trả lỗi JSON 400**; giới hạn `len(touches) ≤ N_max`; rate-limit; log `elapsed_ms` phía server.
4. **Đưa trọng số thành tham số API** (có thể kèm chế độ "tự động") để thí nghiệm ablation `CHAR_LM_WEIGHT`, `WORD_LM_WEIGHT`, `KNOWN_WORD_BONUS`.
5. **Pin model revision + SHA-256** khi tải từ HF Hub; hoặc đóng gói model trong image; trả rõ lỗi nếu hash sai.
6. **Dùng nhãn `key` như tiên nghiệm khi toạ độ không đáng tin** (ví dụ `key` tồn tại nhưng `x,y` nằm ngoài canvas, hoặc thêm cờ `trust_key`).
7. **Hỗ trợ mô hình bàn phím cấu hình được** (tâm phím + kích thước) để dùng chung giữa Python/JS và nhiều layout.
8. **Bộ nhớ đệm/giải mã theo lô** cho màn hình so sánh (gửi nhiều từ trong một request), giảm tổng thời gian.

### 6.3 Giao diện & đánh giá

1. **Tách bộ gõ Telex thành module dùng chung** (`static/telex.js`) cho `index.html` và `baseline.html`; hoặc xoá hẳn `baseline.html` nếu không còn dùng.
2. **Chế độ AI trực tiếp mô phỏng thêm drift** (hiện chỉ lặp) để nhất quán với khung so sánh.
3. **RNG có seed** (ví dụ mulberry32) + nút "chạy 100 lần" thống kê tỉ lệ đúng của Baseline vs Tích hợp → biến màn so sánh thành công cụ đánh giá thật.
4. **Hiển thị nhóm touch được gom**, đánh dấu touch bị SKIP, và giải thích log-score theo từng thành phần (spatial / char / word) — tăng tính giáo dục.
5. **Cấu hình tham số tập trung** (một JSON/config cho cả Python lẫn JS) để hết tình trạng 3 nơi khai báo mặc định.
6. **Vẽ lại geometry hàng `zxcvbnm`** đúng ý đồ (căn giữa theo 10 phím) hoặc bỏ `extra_width` không dùng.
7. **Sửa toggle VN/EN**: khi `vn=false` thì không gọi AI (hoặc gọi nhưng chèn thô đúng nghĩa EN).
8. **Accessibility & mobile**: phím có `aria-label`, hỗ trợ touch thật (`pointerdown` lấy toạ độ, áp dụng luôn cho màn hình so sánh), PWA.

### 6.4 Vận hành

1. Thay `app.run(debug=True)` bằng WSGI (waitress/gunicorn) + biến môi trường `HOST`/`PORT`; tắt debug mặc định.
2. Thêm `/healthz`, logging có cấu trúc, thống kê số request/độ trễ.
3. Docker/CI: cài requirements, tải model lúc build, chạy bộ test vàng (`pytest`) cho các ví dụ ở D7.
4. Kiểm tra tương thích pickle theo phiên bản Python; cân nhắc định dạng lưu trữ mới.

---

## 7. Phụ lục

### Phụ lục A — Bảng hằng số & cấu hình

**`ai_engine.py`**

| Hằng số | Giá trị | Ý nghĩa |
|---|---|---|
| `MODEL_REPO_ID` / `MODEL_FILENAME` | `tritrung28/keyboard-model` / `model_wikipedia.pkl` | Nguồn tải model khi thiếu tệp cục bộ |
| `CANVAS_WIDTH`, `CANVAS_HEIGHT` | 860.0, 340.0 | Hệ toạ độ mô hình (khớp canvas JS) |
| `KEY_WIDTH`, `KEY_HEIGHT`, `KEY_GAP` | 74.0, 66.0, 8.0 | Kích thước phím & khoảng cách |
| `KEYBOARD_ROWS` | `("qwertyuiop", "asdfghjkl", "zxcvbnm")` | Ba hàng phím chữ |
| `CHAR_KEYS` | 26 chữ cái thường | Tập phím cho mô hình không gian |
| `SPATIAL_SIGMA` | 15.0 (px) | Độ lệch chuẩn Gauss của mô hình không gian |
| `TREMOR_TIME_MS` | 200.0 (ms) | Ngưỡng thời gian "nhấn lặp" |
| `TREMOR_DISTANCE_MM` | 3.0 (mm) | Ngưỡng khoảng cách "nhấn lặp" |
| `CANVAS_DPI`, `PX_PER_MM` | 96.0, `96/25.4 ≈ 3.7795` | Quy đổi mm ↔ px |
| `CHAR_LM_WEIGHT` | 0.1 | Trọng số log xác suất trigram ký tự |
| `WORD_LM_WEIGHT` | 0.45 | Trọng số `_word_lm_score` (khi chốt từ & cuối chuỗi) |
| `KNOWN_WORD_BONUS` | 0.5 | Cộng thêm nếu âm tiết thuộc top-8000 |
| `BEAM_WIDTH` | 256 | Số trạng thái giữ lại mỗi bước |
| `SMOOTHING_ALPHA` | 0.1 | α của add-α cho cả char LM và word LM |
| `WORD_UNIGRAM_TOTAL` | 19.165.886 (tính từ model) | Tổng tần suất unigram |

**`train_wikipedia.py`**

| Hằng số | Giá trị |
|---|---|
| `VOWEL_MARKS` | `0302→circumflex`, `0306→breve`, `031b→horn`, `0301→s`, `0300→f`, `0309→r`, `0303→x`, `0323→j` |
| `TOKEN_RE` | `r"[^\W\d_]+"` (chữ cái Unicode, bỏ số/gạch dưới) |
| `SENTENCE_RE` | `r"[.!?;\n]+"` |
| `MAX_WORD_VOCABULARY` | 8000 |
| `MIN_BIGRAM_COUNT`, `MIN_TRIGRAM_COUNT` | 2, 2 |
| Dataset | `wikimedia/wikipedia`, config `20231101.vi`, split `train[:10000]` |
| Tệp đầu ra | `model_wikipedia.pkl` cạnh script (ghi qua `.tmp` rồi `replace`) |

**`app.py` — tham số & mặc định**

| Tham số | Mặc định | Khoảng clamp |
|---|---|---|
| `spatial_sigma` | 15.0 | `[5.0, 25.0]` |
| `tremor_time_ms` | 200.0 | `[20.0, 1000.0]` |
| `tremor_distance_mm` | 3.0 | `[0.5, 10.0]` |
| `prev_words` | `[]` | không phải list → `[]` |

**`templates/index.html` — thời gian & tham số UI**

| Mục | Giá trị |
|---|---|
| Debounce AI trực tiếp | 700 ms |
| Mốc thời gian mô phỏng | `keyIndex × 200` ms |
| Nhịp hoạt ảnh so sánh | 220 ms / touch |
| Thời gian sống của trace SVG | 1.200 ms; animation phím 180 ms |
| Touch lặp | delay `50 + U·130` ms; bán kính `(0,2 + U·2,2)` mm → `× 96/25.4` px |
| Jitter drift | `σ = 0,75 × driftRate` px; kẹp toạ độ `[3, 857] × [3, 337]` |
| Thanh trượt | repeat 0–100% (bước 5, mặc định 25); drift 0–100% (bước 5, mặc định 20); σ 5–25 px (mặc định 15); thời gian 50–500 ms (bước 10, mặc định 200); khoảng cách 0,5–10 mm (bước 0,5, mặc định 3) |
| Giá trị mặc định ô so sánh | `xin chaof` |

### Phụ lục B — Công thức tóm tắt

```text
Hình học:      start_y = 59; center_y = 59 + 74·hàng; bước phím 82 px; space = (430, 281)
Không gian:    p(c | x,y) = softmax_c(−d_c² / (2σ²)),   d_c = ‖(x,y) − μ_c‖
Thời gian:     p_skip = 0.88 + 0.09·(0.5·(1 − Δt/T) + 0.5·(1 − d/D))       (Δt < T, d < D)
               EMIT = 1 − p_skip;  mặc định khi không thỏa: EMIT 0.995; touch đầu: EMIT 0.99
               D = tremor_distance_mm · 96/25.4;  T = tremor_time_ms
Char LM:       p(c3 | c1,c2) = (count(c1,c2,c3) + α) / (total(c1,c2) + α·V),  V = 5623
Word unigram:  p1(w) = (count(w) + α) / (19,165,886 + α·8001)
Word bigram:   p2(w | a) = (count(a,w) + α) / (total(a) + α·8001)
Word trigram:  p3(w | a,b) = (count(a,b,w) + α) / (total(a,b) + α·8001)
Nội suy:       p = p1 (∅) | 0.25·p1 + 0.75·p2 (1) | 0.15·p1 + 0.25·p2 + 0.60·p3 (≥2)
Điểm từ:       s_word = log(max(p, 1e-12)) + 0.5·[w ∈ unigrams]
Điểm cạnh:     SKIP: log p_skip + log(1/26)
               EMIT: log p_emit + log p_spatial + 0.1·log p_char
                     (+ 0.45·s_word nếu c là dấu cách và vừa chốt một từ)
Kết thúc:      + 0.45·s_word cho âm tiết cuối nếu chuỗi không kết thúc bằng dấu cách
Trả về:        top-3 chuỗi phân biệt theo tổng log-score
```

### Phụ lục C — Lệnh chạy & kiểm chứng nhanh

```powershell
# 1) Cài đặt (nếu chưa có venv)
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2) (Tuỳ chọn) huấn luyện lại model — ghi đè model_wikipedia.pkl
.\venv\Scripts\python.exe train_wikipedia.py

# 3) Chạy server
.\venv\Scripts\python.exe app.py        # http://127.0.0.1:5000
```

```powershell
# 4) Gọi thử API bằng PowerShell
$body = @{ touches = @(@{x=389; y=59; t=0; key='t'}, @{x=471; y=59; t=200; key='y'}) } | ConvertTo-Json -Depth 4
Invoke-RestMethod -Uri 'http://127.0.0.1:5000/api/decode' -Method Post -ContentType 'application/json' -Body $body
```

```bash
# hoặc bằng curl (Git Bash / WSL)
curl -s -X POST http://127.0.0.1:5000/api/decode \
  -H "Content-Type: application/json" \
  -d '{"touches":[{"x":389,"y":59,"t":0,"key":"t"},{"x":471,"y":59,"t":200,"key":"y"}]}'
```

```python
# 5) Kiểm chứng nhanh các con số trong tài liệu (chạy trong thư mục gốc dự án)
import ai_engine as ae
print(ae.CHAR_VOCABULARY_SIZE, ae.WORD_UNIGRAM_TOTAL)          # 5623 19165886
print(ae.CHAR_CONTEXT_TOTALS[("c", "h")])                      # 1031439
print(ae._char_probability("c", "h", "a"))                     # 0.1183749...
print(ae.tremor_probability({"x":389,"y":59,"t":600},{"x":393,"y":61,"t":660}))
print(ae._word_lm_score([], "chaof"), ae._word_lm_score(["xin"], "chaof"))   # -9.7598 -5.1391
print(sorted(ae._spatial_candidates({"x":760,"y":59,"key":"p"}), key=lambda kv: -kv[1])[:3])
touches = [{"x":389,"y":59,"t":0,"key":"t"}, {"x":471,"y":59,"t":200,"key":"y"}]
print(ae.viterbi_decode_with_candidates(touches))
```

### Phụ lục D — Câu hỏi mở / điểm chưa có tài liệu gốc

1. **Vì sao không lọc bảng chữ cái khi Telex hoá** (dẫn tới `char_vocabulary` = 5.623)? Nhiều khả năng do `char.isalpha()` chấp nhận mọi chữ cái Unicode — nhưng tài liệu/README không nêu, nên chỉ có thể kết luận từ code.
2. **Vì sao `<BOS>` được huấn luyện nhưng không dùng lúc suy luận**? Nhiều khả năng do `prev_words` luôn là chuỗi rỗng ở thời điểm viết UI, rồi không cập nhật engine.
3. **Nguồn gốc các trọng số** (`CHAR_LM_WEIGHT = 0,1`, `WORD_LM_WEIGHT = 0,45`, `KNOWN_WORD_BONUS = 0,5`, nội suy 0,25/0,75 và 0,15/0,25/0,60): không có ghi chú trong code hay README.
4. **Nguồn gốc các hằng thời gian** (0,99/0,01 cho touch đầu; 0,995/0,005 cho nhánh nền; `0,88 + 0,09·…`): không có trích dẫn tham khảo.
5. **Ý đồ của `extra_width` hàng `zxcvbnm`**: được dùng để tính `row_width` nhưng không đặt phím nào trong vùng dư — có thể là ý định chừa chỗ cho phím Shift bên phải rồi bỏ dở.
6. **`templates/baseline.html`** còn được dùng không? README liệt kê nhưng `app.py` không route tới; nhiều khả năng là phiên bản cũ được giữ lại để tham khảo.
7. **Mục "Thêm `requirements.txt`" trong `README.md:94`** mâu thuẫn với việc tệp này đã tồn tại và đang được dùng.
8. **Đánh giá định lượng**: chưa có số liệu Baseline vs Tích hợp trên bộ test cố định — cần bổ sung nếu dùng cho báo cáo khoa học.
9. **Tương thích pickle**: model được ghi bằng `pickle.HIGHEST_PROTOCOL`; chưa có tài liệu về phiên bản Python tối thiểu để đọc lại được.
10. **README `:61` ghi "Mỗi lần chạm cần có `key`"** nhưng thực tế engine bỏ qua `key` khi có `x, y` và API không kiểm tra trường này; ngược lại touch thiếu `key` mà có toạ độ lại sinh ứng viên rỗng `""` (mục 5.2) — tài liệu và hành vi lệch nhau.
11. **README `:64` mô tả phản hồi chỉ có `{"decoded_word": "ty"}`**, trong khi API thực tế trả thêm `candidates` và `elapsed_ms` (`app.py:41-45`) — README chậm cập nhật so với code.

### Phụ lục E — Thuật ngữ

| Thuật ngữ | Nghĩa trong tài liệu |
|---|---|
| Telex | Phương pháp gõ tiếng Việt bằng chữ cái ASCII + phím chức năng (`aa`, `aw`, `s/f/r/x/j`, `z`) |
| Âm tiết / `syllable` / `word` | Đơn vị mà word LM mô hình hoá: một chuỗi Telex như `chaof`, `nguwowif` |
| EMIT / SKIP | Hai quyết định của mô hình thời gian: phát ký tự / bỏ lần chạm |
| Beam | Danh sách trạng thái `(decoded, score)` tốt nhất được giữ ở mỗi bước |
| Log-score | Tổng log xác suất tích luỹ (số âm; lớn hơn = tốt hơn) |
| Add-α | Làm trơn Laplace với α = 0,1 |
| `<BOS>` | Token ảo "begin of segment" dùng khi huấn luyện n-gram âm tiết |
| Drift / Repeat | Hai loại lỗi mô phỏng: lệch sang phím lân cận / nhấn lặp một phím |
| Baseline | Nhánh nhận trực tiếp `touch.key` rồi đưa qua bộ gõ Telex |
| Bàn phím tích hợp | Nhánh gửi `(x, y, t, key)` cho `/api/decode` (Viterbi + n-gram) |

---

*Tài liệu được viết dựa trên mã nguồn tại thời điểm tạo; mọi số liệu "đo thật" đều có thể tái tạo bằng các lệnh ở Phụ lục C.*

