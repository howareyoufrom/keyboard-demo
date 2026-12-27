"""Kiểm chứng độc lập Baseline Goodman + Viterbi với xu hướng giảm lỗi trong
bài báo Goodman et al. (2002) — "Language Modeling for Soft Keyboards".

Chạy từ thư mục gốc dự án:

    .\\venv\\Scripts\\python.exe verify_goodman_baseline.py

Script là công cụ kiểm chứng ĐỘC LẬP: chỉ đọc mã nguồn hiện có và **không**
sửa bất kỳ tệp nào của dự án. Thiết kế thực nghiệm A/B có kiểm soát:

- Cùng seed gốc (mặc định 42), 30 lượt chạy/điều kiện trên toàn bộ
  ``data/eval_cases.txt``, chỉ bật nhiễu lệch vị trí (repeat = 0%) với các
  mức lệch 10%, 20%, 30%.
- Hệ thống 1 — ``Raw tap``: mỗi cú chạm ``(x, y)`` lấy trực tiếp phím có tâm
  gần nhất trên toàn bộ layout ``ai_engine.KEY_POSITIONS`` (gồm cả phím
  cách); tắt Gaussian 2D, Char-trigram, Word N-gram và lọc rung tay.
- Hệ thống 2 — ``Baseline (Goodman + Viterbi)``: đúng cấu hình Baseline hiện
  có của dự án (``evaluate_comparison.decode_goodman_viterbi``: Gaussian 2D
  sigma = 15 px + Char-trigram + Word N-gram + beam search 256, KHÔNG cộng
  ``tremor_probability`` và KHÔNG có nhánh ``SKIP``).

Hai hệ thống nhận CÙNG một mẫu chạm ở mỗi trial (cùng seed scheme với
``evaluate_comparison.py``):

- Tổng số lỗi ký tự mỗi trial = tổng ``metrics.levenshtein`` trên cả 12 câu
  (cộng dồn, không chia, tránh chia cho 0 khi một câu đạt 0 lỗi).
- CER / Word accuracy / Exact match lấy trung bình trên 30 trial × 12 câu,
  cùng công thức và khoảng tin cậy 95% (1,96·SD/√N) như
  ``evaluate_comparison.py``.
- Error Reduction Factor (ERF) mỗi trial = lỗi Raw tap / lỗi Baseline, tổng
  hợp bằng geometric mean. Vì nhiều trial Baseline có thể đạt 0 lỗi nên báo
  cáo kèm: số trial 0 lỗi, geometric mean có smoothing +0,5 cho cả tử và mẫu,
  và tỉ số gộp ``sum(lỗi Raw) / sum(lỗi Baseline)`` trên toàn bộ 30 trial.

Kết quả ghi ra ``results/goodman_baseline_verification.csv`` (tổng hợp theo
mức lệch) và ``results/goodman_baseline_verification.json`` (kèm metadata và
đầu ra từng trial). Nhiễu vẫn là mô phỏng tổng hợp, không phải dữ liệu người
bệnh Parkinson; số liệu chỉ để đối chiếu xu hướng với bài báo Goodman 2002.
"""

import argparse
import csv
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import ai_engine
import evaluate_comparison as evaluation
import metrics
from simulation import make_noisy_input

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = SCRIPT_DIR / "data" / "eval_cases.txt"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"
DEFAULT_CSV_NAME = "goodman_baseline_verification.csv"
DEFAULT_JSON_NAME = "goodman_baseline_verification.json"
DEFAULT_DRIFTS = "10,20,30"
DEFAULT_TRIALS = evaluation.DEFAULT_TRIALS
DEFAULT_SEED = evaluation.DEFAULT_SEED
DEFAULT_SPATIAL_SIGMA = evaluation.DEFAULT_SPATIAL_SIGMA
REPEAT_RATE = 0.0  # chỉ bật nhiễu lệch vị trí, không nhấn lặp
ERF_SMOOTHING = 0.5
GOODMAN_LOW = 1.67
GOODMAN_HIGH = 1.87
GOODMAN_SOURCE = (
    "Goodman et al. (2002) — Language Modeling for Soft Keyboards"
)
SYSTEM_RAW = "Raw tap (phím tâm gần nhất)"
SYSTEM_BASELINE = evaluation.SYSTEM_BASELINE
UNDEFINED = "không xác định"


@dataclass(frozen=True)
class CaseResult:
    """Kết quả của một câu trong một trial cho cả hai hệ thống."""

    case_id: int
    target: str
    raw_output: str
    baseline_output: str
    raw_errors: int
    baseline_errors: int
    raw_cer: float
    baseline_cer: float
    raw_wer: float
    baseline_wer: float
    raw_word_accuracy: float
    baseline_word_accuracy: float
    raw_exact: bool
    baseline_exact: bool


@dataclass(frozen=True)
class TrialRecord:
    """Kết quả một lượt chạy trên toàn bộ bộ câu kiểm thử."""

    drift_rate: float
    repeat_rate: float
    trial: int
    seed: str
    cases: tuple
    raw_total_errors: int
    baseline_total_errors: int
    raw_cer_mean: float
    baseline_cer_mean: float
    raw_wer_mean: float
    baseline_wer_mean: float
    raw_word_accuracy_mean: float
    baseline_word_accuracy_mean: float
    raw_exact_cases: int
    baseline_exact_cases: int
    raw_elapsed_ms: float
    baseline_elapsed_ms: float
    raw_observed_mismatches: int

    @property
    def case_count(self):
        return len(self.cases)

    @property
    def erf(self):
        """ERF của trial = lỗi Raw tap / lỗi Baseline (None nếu mẫu = 0)."""
        if self.baseline_total_errors <= 0:
            return None
        return self.raw_total_errors / self.baseline_total_errors


def parse_drifts(raw):
    """Phân tích ``"10,20,30"`` thành danh sách mức lệch theo phần trăm."""
    drifts = []
    for chunk in str(raw).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            drift = float(chunk)
        except ValueError as error:
            raise ValueError(f"Mức lệch không phải số: {chunk!r}") from error
        if not 0.0 <= drift <= 100.0:
            raise ValueError(f"Mức lệch phải nằm trong [0, 100]: {chunk!r}")
        if drift not in drifts:
            drifts.append(drift)
    if not drifts:
        raise ValueError(
            "Cần ít nhất một mức lệch, ví dụ --drifts 10,20,30"
        )
    return drifts


def nearest_layout_key(x, y):
    """Phím có tâm gần ``(x, y)`` nhất trên toàn bộ ``KEY_POSITIONS``.

    Khác ``simulation.nearest_key`` (chỉ xét phím chữ), hàm này xét cả phím
    cách; nhờ vậy đầu ra khớp đúng chuỗi quan sát ``noisy_sequence`` mà
    ``simulation.make_noisy_input`` ghi nhận cho từng cú chạm (được đối chiếu
    lại trong ``evaluate_trial``).
    """
    nearest = ""
    nearest_distance = math.inf
    for key, (key_x, key_y) in ai_engine.KEY_POSITIONS.items():
        distance = math.hypot(key_x - x, key_y - y)
        if distance < nearest_distance:
            nearest = key
            nearest_distance = distance
    return nearest


def decode_raw_tap(touches):
    """Hệ thống 1: mỗi cú chạm phát đúng phím có tâm gần nhất, không mô hình."""
    return "".join(
        nearest_layout_key(touch["x"], touch["y"]) for touch in touches
    )


def decode_baseline_sentence(touches, spatial_sigma, context):
    """Hệ thống 2: Baseline Goodman + Viterbi trên cả câu, theo từng âm tiết.

    Dùng đúng ``evaluation.decode_goodman_viterbi`` (Gaussian 2D +
    Char-trigram + Word N-gram + beam 256, không nhánh ``SKIP``, không
    ``tremor_probability``) và cập nhật ngữ cảnh hai âm tiết như
    ``evaluation.evaluate_trial``.
    """
    words = []
    for group in evaluation.split_word_groups(touches):
        decoded, _ = evaluation.decode_goodman_viterbi(
            group, spatial_sigma=spatial_sigma, prev_words=context
        )
        context, decoded_parts = evaluation._update_context(context, decoded)
        words.extend(decoded_parts)
    return " ".join(words), context


def evaluate_trial(cases, drift_rate, trial_index, base_seed, spatial_sigma):
    """Chạy một trial: sinh mẫu nhiễu rồi chấm Raw tap và Baseline trên cùng mẫu.

    Seed từng câu trùng công thức với ``evaluate_comparison.evaluate_trial``
    (``f"{seed}-{case_id}-{repeat:g}-{drift:g}-{trial}"``), nên mẫu chạm của
    mỗi câu/trial tái lập được và trùng với bảng so sánh hiện có khi điều
    kiện trùng (ví dụ ``repeat=0, drift=20``).
    """
    case_results = []
    raw_elapsed_ms = 0.0
    baseline_elapsed_ms = 0.0
    raw_mismatches = 0

    for case in cases:
        # Mỗi câu là một lượt độc lập: ngữ cảnh hai âm tiết bắt đầu rỗng,
        # giống ``evaluate_comparison.evaluate_trial`` (mỗi dòng CSV là một
        # câu × trial, không mang ngữ cảnh sang câu kế tiếp).
        baseline_context = []
        seed = (
            f"{base_seed}-{case.case_id}-{REPEAT_RATE:g}-"
            f"{drift_rate:g}-{trial_index}"
        )
        rng = random.Random(seed)
        touches, noisy_sequence = make_noisy_input(
            case.text, REPEAT_RATE, drift_rate, rng
        )

        started_at = time.perf_counter()
        raw_output = decode_raw_tap(touches)
        raw_elapsed_ms += (time.perf_counter() - started_at) * 1000.0
        raw_mismatches += int(raw_output != noisy_sequence)

        started_at = time.perf_counter()
        baseline_output, baseline_context = decode_baseline_sentence(
            touches, spatial_sigma, baseline_context
        )
        baseline_elapsed_ms += (time.perf_counter() - started_at) * 1000.0

        case_results.append(CaseResult(
            case_id=case.case_id,
            target=case.text,
            raw_output=raw_output,
            baseline_output=baseline_output,
            raw_errors=metrics.levenshtein(case.text, raw_output),
            baseline_errors=metrics.levenshtein(
                case.text, baseline_output
            ),
            raw_cer=metrics.character_error_rate(case.text, raw_output),
            baseline_cer=metrics.character_error_rate(
                case.text, baseline_output
            ),
            raw_wer=metrics.word_error_rate(case.text, raw_output),
            baseline_wer=metrics.word_error_rate(case.text, baseline_output),
            raw_word_accuracy=metrics.word_accuracy(case.text, raw_output),
            baseline_word_accuracy=metrics.word_accuracy(
                case.text, baseline_output
            ),
            raw_exact=metrics.exact_match(case.text, raw_output),
            baseline_exact=metrics.exact_match(case.text, baseline_output),
        ))

    case_count = len(case_results)
    return TrialRecord(
        drift_rate=drift_rate,
        repeat_rate=REPEAT_RATE,
        trial=trial_index,
        seed=(
            f"{base_seed}-<case_id>-{REPEAT_RATE:g}-"
            f"{drift_rate:g}-{trial_index}"
        ),
        cases=tuple(case_results),
        raw_total_errors=sum(case.raw_errors for case in case_results),
        baseline_total_errors=sum(
            case.baseline_errors for case in case_results
        ),
        raw_cer_mean=statistics.fmean(
            case.raw_cer for case in case_results
        ) if case_count else 0.0,
        baseline_cer_mean=statistics.fmean(
            case.baseline_cer for case in case_results
        ) if case_count else 0.0,
        raw_wer_mean=statistics.fmean(
            case.raw_wer for case in case_results
        ) if case_count else 0.0,
        baseline_wer_mean=statistics.fmean(
            case.baseline_wer for case in case_results
        ) if case_count else 0.0,
        raw_word_accuracy_mean=statistics.fmean(
            case.raw_word_accuracy for case in case_results
        ) if case_count else 0.0,
        baseline_word_accuracy_mean=statistics.fmean(
            case.baseline_word_accuracy for case in case_results
        ) if case_count else 0.0,
        raw_exact_cases=sum(case.raw_exact for case in case_results),
        baseline_exact_cases=sum(case.baseline_exact for case in case_results),
        raw_elapsed_ms=raw_elapsed_ms,
        baseline_elapsed_ms=baseline_elapsed_ms,
        raw_observed_mismatches=raw_mismatches,
    )


def geometric_mean(values):
    """Trung bình nhân; trả về None nếu rỗng và 0.0 nếu có phần tử ≤ 0."""
    ordered = list(values)
    if not ordered:
        return None
    if any(value <= 0 for value in ordered):
        return 0.0
    return math.exp(statistics.fmean(math.log(value) for value in ordered))


def _primary_erf(row):
    """Chọn ERF chính: geometric mean, không có thì bản smoothing +0,5.

    Trả về ``(giá trị, tên_cách_tính)``; giá trị là None khi cả hai hệ thống
    đều 0 lỗi ở mọi trial (không có tín hiệu để tính tỉ lệ).
    """
    if row["erf_geomean"] is not None:
        return row["erf_geomean"], "geometric mean"
    if (
        row["raw_total_char_errors"] == 0
        and row["baseline_total_char_errors"] == 0
    ):
        return None, "geometric mean"
    return row["erf_geomean_smoothed"], "geometric mean (+0,5)"


def _goodman_verdict(value):
    """So sánh một giá trị ERF với khoảng 1,67–1,87 của Goodman (2002)."""
    if value is None:
        return UNDEFINED
    if value < GOODMAN_LOW:
        return f"thấp hơn {GOODMAN_LOW:.2f}"
    if value <= GOODMAN_HIGH:
        return f"trong khoảng {GOODMAN_LOW:.2f}–{GOODMAN_HIGH:.2f}"
    return f"cao hơn {GOODMAN_HIGH:.2f}"


def _goodman_note(row):
    """Ghi chú độ tin cậy của phép đối chiếu (mẫu số nhỏ, 0 lỗi...)."""
    if (
        row["raw_total_char_errors"] == 0
        and row["baseline_total_char_errors"] == 0
    ):
        return "cả hai hệ thống 0 lỗi — không có tín hiệu để tính tỉ lệ"
    if row["baseline_total_char_errors"] == 0:
        return (
            "Baseline 0 lỗi ở mọi trial — mẫu số bằng 0, "
            "chỉ còn ERF smoothing +0,5"
        )
    if row["baseline_total_char_errors"] < 10:
        return (
            f"mẫu số nhỏ ({row['baseline_total_char_errors']} lỗi Baseline "
            "trên toàn bộ trial) — ERF bất định cao"
        )
    return ""


def summarize_condition(records, drift_rate):
    """Gộp toàn bộ trial của một mức lệch thành một dòng tổng hợp."""
    trials = len(records)
    all_cases = [case for record in records for case in record.cases]
    words_per_trial = (
        sum(len(case.target.split()) for case in records[0].cases)
        if records else 0
    )
    chars_per_trial = (
        sum(len(case.target) for case in records[0].cases)
        if records else 0
    )
    total_chars = chars_per_trial * trials
    raw_total = sum(record.raw_total_errors for record in records)
    baseline_total = sum(
        record.baseline_total_errors for record in records
    )

    ratios = [record.erf for record in records if record.erf is not None]
    smoothed = [
        (record.raw_total_errors + ERF_SMOOTHING)
        / (record.baseline_total_errors + ERF_SMOOTHING)
        for record in records
    ]

    row = {
        "drift_rate_pct": drift_rate,
        "repeat_rate_pct": REPEAT_RATE,
        "trials": trials,
        "cases": len(all_cases),
        "words_per_trial": words_per_trial,
        "chars_per_trial": chars_per_trial,
    }
    for prefix, total_errors in (
        ("raw", raw_total),
        ("baseline", baseline_total),
    ):
        cer_mean, cer_ci = evaluation._mean_ci(
            [getattr(case, f"{prefix}_cer") for case in all_cases]
        )
        acc_mean, acc_ci = evaluation._mean_ci(
            [
                getattr(case, f"{prefix}_word_accuracy")
                for case in all_cases
            ]
        )
        exact_mean, exact_ci = evaluation._mean_ci(
            [
                1.0 if getattr(case, f"{prefix}_exact") else 0.0
                for case in all_cases
            ]
        )
        row[f"{prefix}_total_char_errors"] = total_errors
        row[f"{prefix}_char_errors_per_trial"] = (
            total_errors / trials if trials else 0.0
        )
        row[f"{prefix}_char_error_rate_pooled"] = (
            total_errors / total_chars if total_chars else 0.0
        )
        row[f"{prefix}_cer_mean"] = cer_mean
        row[f"{prefix}_cer_ci95"] = cer_ci
        row[f"{prefix}_word_accuracy_pct"] = acc_mean * 100.0
        row[f"{prefix}_word_accuracy_ci95"] = acc_ci * 100.0
        row[f"{prefix}_exact_match_pct"] = exact_mean * 100.0
        row[f"{prefix}_exact_match_ci95"] = exact_ci * 100.0

    erf_mean, erf_ci = evaluation._mean_ci(ratios)
    row.update({
        "erf_pooled": (
            raw_total / baseline_total if baseline_total > 0 else None
        ),
        "erf_geomean": geometric_mean(ratios),
        "erf_geomean_smoothed": geometric_mean(smoothed),
        "erf_arithmetic_mean": erf_mean if ratios else None,
        "erf_arithmetic_ci95": erf_ci if ratios else None,
        "erf_median": statistics.median(ratios) if ratios else None,
        "baseline_zero_error_trials": sum(
            1 for record in records if record.baseline_total_errors == 0
        ),
        "raw_zero_error_trials": sum(
            1 for record in records if record.raw_total_errors == 0
        ),
        "both_zero_error_trials": sum(
            1
            for record in records
            if record.raw_total_errors == 0
            and record.baseline_total_errors == 0
        ),
        "geomean_trials_used": len(ratios),
        "raw_ms_mean": (
            statistics.fmean(
                record.raw_elapsed_ms for record in records
            ) if trials else 0.0
        ),
        "baseline_ms_mean": (
            statistics.fmean(
                record.baseline_elapsed_ms for record in records
            ) if trials else 0.0
        ),
    })
    row["primary_erf"], row["primary_label"] = _primary_erf(row)
    row["goodman_verdict_pooled"] = _goodman_verdict(row["erf_pooled"])
    row["goodman_verdict_primary"] = _goodman_verdict(row["primary_erf"])
    row["goodman_note"] = _goodman_note(row)
    return row


def summarize(records, drifts):
    """Tổng hợp theo từng mức lệch, giữ thứ tự ``drifts`` truyền vào."""
    summary = []
    for drift_rate in drifts:
        subset = [
            record for record in records if record.drift_rate == drift_rate
        ]
        if subset:
            summary.append(summarize_condition(subset, drift_rate))
    return summary


SUMMARY_FIELDS = [
    "drift_rate_pct",
    "repeat_rate_pct",
    "trials",
    "cases",
    "words_per_trial",
    "chars_per_trial",
    "raw_total_char_errors",
    "raw_char_errors_per_trial",
    "raw_char_error_rate_pooled",
    "raw_cer_mean",
    "raw_cer_ci95",
    "raw_word_accuracy_pct",
    "raw_word_accuracy_ci95",
    "raw_exact_match_pct",
    "raw_exact_match_ci95",
    "baseline_total_char_errors",
    "baseline_char_errors_per_trial",
    "baseline_char_error_rate_pooled",
    "baseline_cer_mean",
    "baseline_cer_ci95",
    "baseline_word_accuracy_pct",
    "baseline_word_accuracy_ci95",
    "baseline_exact_match_pct",
    "baseline_exact_match_ci95",
    "erf_pooled",
    "erf_geomean",
    "erf_geomean_smoothed",
    "erf_arithmetic_mean",
    "erf_arithmetic_ci95",
    "erf_median",
    "baseline_zero_error_trials",
    "raw_zero_error_trials",
    "both_zero_error_trials",
    "geomean_trials_used",
    "raw_ms_mean",
    "baseline_ms_mean",
]

_INTEGER_FIELDS = {
    "trials",
    "cases",
    "words_per_trial",
    "chars_per_trial",
    "raw_total_char_errors",
    "baseline_total_char_errors",
    "baseline_zero_error_trials",
    "raw_zero_error_trials",
    "both_zero_error_trials",
    "geomean_trials_used",
}
_RATE_FIELDS = {"drift_rate_pct", "repeat_rate_pct"}
_CER_FIELDS = {
    "raw_cer_mean",
    "raw_cer_ci95",
    "baseline_cer_mean",
    "baseline_cer_ci95",
    "raw_char_error_rate_pooled",
    "baseline_char_error_rate_pooled",
    "raw_char_errors_per_trial",
    "baseline_char_errors_per_trial",
}
_PCT_FIELDS = {
    "raw_word_accuracy_pct",
    "raw_word_accuracy_ci95",
    "raw_exact_match_pct",
    "raw_exact_match_ci95",
    "baseline_word_accuracy_pct",
    "baseline_word_accuracy_ci95",
    "baseline_exact_match_pct",
    "baseline_exact_match_ci95",
}
_ERF_FIELDS = {
    "erf_pooled",
    "erf_geomean",
    "erf_geomean_smoothed",
    "erf_arithmetic_mean",
    "erf_arithmetic_ci95",
    "erf_median",
}
_MS_FIELDS = {"raw_ms_mean", "baseline_ms_mean"}


def _format_csv_value(field, value):
    """Định dạng một ô CSV; giá trị không xác định (None) ghi rỗng."""
    if value is None:
        return ""
    if field in _INTEGER_FIELDS:
        return str(int(value))
    if field in _RATE_FIELDS:
        return f"{value:g}"
    if field in _CER_FIELDS:
        return f"{value:.4f}"
    if field in _PCT_FIELDS:
        return f"{value:.2f}"
    if field in _ERF_FIELDS:
        return f"{value:.4f}"
    if field in _MS_FIELDS:
        return f"{value:.2f}"
    return str(value)


def write_summary_csv(path, summary):
    """Ghi bảng tổng hợp (mỗi mức lệch một dòng) ra CSV UTF-8 có BOM."""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                field: _format_csv_value(field, row.get(field))
                for field in SUMMARY_FIELDS
            })


def _case_to_dict(case):
    return {
        "case_id": case.case_id,
        "target": case.target,
        "raw_output": case.raw_output,
        "baseline_output": case.baseline_output,
        "raw_errors": case.raw_errors,
        "baseline_errors": case.baseline_errors,
        "raw_cer": round(case.raw_cer, 6),
        "baseline_cer": round(case.baseline_cer, 6),
        "raw_word_accuracy": round(case.raw_word_accuracy, 6),
        "baseline_word_accuracy": round(case.baseline_word_accuracy, 6),
        "raw_exact": case.raw_exact,
        "baseline_exact": case.baseline_exact,
    }


def _trial_to_dict(record):
    return {
        "drift_rate_pct": record.drift_rate,
        "repeat_rate_pct": record.repeat_rate,
        "trial": record.trial,
        "seed": record.seed,
        "raw_total_char_errors": record.raw_total_errors,
        "baseline_total_char_errors": record.baseline_total_errors,
        "erf": record.erf,
        "erf_smoothed": (
            (record.raw_total_errors + ERF_SMOOTHING)
            / (record.baseline_total_errors + ERF_SMOOTHING)
        ),
        "raw_cer_mean": round(record.raw_cer_mean, 6),
        "baseline_cer_mean": round(record.baseline_cer_mean, 6),
        "raw_word_accuracy_mean": round(
            record.raw_word_accuracy_mean, 6
        ),
        "baseline_word_accuracy_mean": round(
            record.baseline_word_accuracy_mean, 6
        ),
        "raw_exact_cases": record.raw_exact_cases,
        "baseline_exact_cases": record.baseline_exact_cases,
        "raw_elapsed_ms": round(record.raw_elapsed_ms, 3),
        "baseline_elapsed_ms": round(record.baseline_elapsed_ms, 3),
        "raw_observed_mismatches": record.raw_observed_mismatches,
        "cases": [_case_to_dict(case) for case in record.cases],
    }


def write_json(path, meta, summary, records):
    """Ghi metadata + bảng tổng hợp + từng trial/câu ra JSON để audit."""
    payload = {
        "meta": meta,
        "goodman_reference": {
            "citation": GOODMAN_SOURCE,
            "error_reduction_range": [GOODMAN_LOW, GOODMAN_HIGH],
            "erf_definition": "raw_errors / baseline_errors (từng trial)",
            "erf_smoothed_definition": (
                "(raw_errors + 0.5) / (baseline_errors + 0.5) "
                "(từng trial, smoothing hai phía)"
            ),
        },
        "summary": summary,
        "trials": [_trial_to_dict(record) for record in records],
    }
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _fmt_optional(value, digits):
    return UNDEFINED if value is None else f"{value:.{digits}f}"


def _fmt_pm(mean, half_width, digits):
    return f"{mean:.{digits}f} ± {half_width:.{digits}f}"


def render_condition_block(row):
    """Khối bảng chi tiết của một mức lệch."""
    cases_per_trial = (
        row["cases"] // row["trials"] if row["trials"] else 0
    )
    return [
        "-" * 100,
        f"Mức lệch {row['drift_rate_pct']:g}% "
        f"(repeat {row['repeat_rate_pct']:g}%) — {row['trials']} trial × "
        f"{cases_per_trial} câu = {row['cases']} lượt câu",
        "| Hệ thống | Tổng lỗi ký tự | Lỗi/trial | CER (TB ± CI95) "
        "| Word acc (%) | Exact match (%) | ms/trial |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| {SYSTEM_RAW} | {row['raw_total_char_errors']} "
        f"| {row['raw_char_errors_per_trial']:.3f} "
        f"| {_fmt_pm(row['raw_cer_mean'], row['raw_cer_ci95'], 4)} "
        f"| {_fmt_pm(row['raw_word_accuracy_pct'], row['raw_word_accuracy_ci95'], 2)} "
        f"| {_fmt_pm(row['raw_exact_match_pct'], row['raw_exact_match_ci95'], 2)} "
        f"| {row['raw_ms_mean']:.2f} |",
        f"| {SYSTEM_BASELINE} | {row['baseline_total_char_errors']} "
        f"| {row['baseline_char_errors_per_trial']:.3f} "
        f"| {_fmt_pm(row['baseline_cer_mean'], row['baseline_cer_ci95'], 4)} "
        f"| {_fmt_pm(row['baseline_word_accuracy_pct'], row['baseline_word_accuracy_ci95'], 2)} "
        f"| {_fmt_pm(row['baseline_exact_match_pct'], row['baseline_exact_match_ci95'], 2)} "
        f"| {row['baseline_ms_mean']:.2f} |",
        f"ERF: pooled = {_fmt_optional(row['erf_pooled'], 4)} "
        f"({row['raw_total_char_errors']}/{row['baseline_total_char_errors']})"
        f" | geometric mean = {_fmt_optional(row['erf_geomean'], 4)} "
        f"(dùng {row['geomean_trials_used']}/{row['trials']} trial "
        "có Baseline > 0)"
        f" | geometric mean (+0,5) = "
        f"{_fmt_optional(row['erf_geomean_smoothed'], 4)}",
        f"Trial 0 lỗi — Baseline: "
        f"{row['baseline_zero_error_trials']}/{row['trials']}"
        f" | Raw tap: {row['raw_zero_error_trials']}/{row['trials']}"
        f" | cả hai: {row['both_zero_error_trials']}/{row['trials']}",
        f"Đối chiếu Goodman {GOODMAN_LOW:.2f}–{GOODMAN_HIGH:.2f}: pooled → "
        f"{row['goodman_verdict_pooled']} | ERF chính "
        f"({row['primary_label']}) → {row['goodman_verdict_primary']}",
        *(["Ghi chú: " + row["goodman_note"]] if row["goodman_note"] else []),
    ]


def render_terminal(summary, meta):
    """Dựng toàn bộ nội dung in ra terminal."""
    mismatch_count = meta["raw_vs_observed_mismatches"]
    lines = [
        "=== KIỂM CHỨNG ĐỘC LẬP BASELINE GOODMAN + VITERBI ===",
        f"Thời điểm chạy       : {meta['timestamp']}",
        f"Seed gốc             : {meta['seed']}",
        f"Số trial / mức lệch  : {meta['trials_per_condition']}",
        f"Bộ câu kiểm thử      : {meta['cases']} câu — "
        f"{meta['words_per_trial']} âm tiết — "
        f"{meta['chars_per_trial']} ký tự (mỗi trial)",
        "Mức lệch thử nghiệm  : "
        + ", ".join(f"{drift:g}%" for drift in meta["drift_rates_pct"])
        + f" (repeat = {meta['repeat_rate_pct']:g}%, "
        "chỉ bật nhiễu lệch vị trí)",
        "Raw tap              : phím có tâm gần nhất trên toàn layout, tắt "
        "Gaussian 2D / Char-trigram / Word N-gram / lọc rung tay",
        "Baseline             : Gaussian 2D (sigma = "
        f"{meta['spatial_sigma']:g} px) + Char-trigram + Word N-gram + "
        f"beam {meta['beam_width']}, không SKIP / tremor_probability",
        f"Mô hình              : {meta['model_name']} — "
        f"{meta['model_size']:,} byte — "
        f"SHA-256 {meta['model_sha256'][:16]}…",
        "Tự kiểm chứng Raw tap: "
        + (
            "khớp 100% noisy_sequence của make_noisy_input (0 câu lệch)"
            if mismatch_count == 0
            else f"CẢNH BÁO {mismatch_count} câu lệch so với noisy_sequence "
            "của make_noisy_input"
        ),
    ]
    for row in summary:
        lines.append("")
        lines.extend(render_condition_block(row))
    lines.extend([
        "",
        "-" * 100,
        f"=== BẢNG ĐỐI CHIẾU GOODMAN ET AL. (2002): giảm lỗi "
        f"{GOODMAN_LOW:.2f}–{GOODMAN_HIGH:.2f} lần ===",
        "| Mức lệch | ERF pooled | ERF geometric mean | ERF geo-mean (+0,5) "
        "| Trial Baseline 0 lỗi | Đối chiếu (pooled) | Đối chiếu (ERF chính) "
        "| Ghi chú |",
        "|---:|---:|---:|---:|---:|---|---|---|",
    ])
    for row in summary:
        lines.append(
            f"| {row['drift_rate_pct']:g}% "
            f"| {_fmt_optional(row['erf_pooled'], 4)} "
            f"| {_fmt_optional(row['erf_geomean'], 4)} "
            f"| {_fmt_optional(row['erf_geomean_smoothed'], 4)} "
            f"| {row['baseline_zero_error_trials']}/{row['trials']} "
            f"| {row['goodman_verdict_pooled']} "
            f"| {row['goodman_verdict_primary']} "
            f"| {row['goodman_note'] or '—'} |"
        )
    lines.extend([
        "",
        "Ghi chú giải thích:",
        "- ERF mỗi trial = tổng lỗi ký tự Raw tap / tổng lỗi ký tự Baseline, "
        "tổng trên toàn bộ 12 câu của trial.",
        "- geometric mean chỉ tính trên các trial có Baseline > 0 lỗi; "
        "geometric mean (+0,5) = trung bình nhân của "
        "(raw + 0,5)/(baseline + 0,5) trên mọi trial.",
        "- pooled = tổng lỗi Raw tap / tổng lỗi Baseline trên toàn bộ trial "
        "của mức lệch.",
        "- CER / Word accuracy / Exact match là trung bình trên các lượt câu, "
        "± là khoảng tin cậy 95% (1,96·SD/√N) như evaluate_comparison.py.",
        "- ERF trên mẫu số nhỏ chỉ là chỉ dấu xu hướng, không phải kiểm định "
        "thống kê; nhiễu là mô phỏng tổng hợp, không đại diện người bệnh "
        "Parkinson.",
    ])
    return "\n".join(lines)


def run_verification(
    cases, drifts, trials, base_seed, spatial_sigma, progress=print
):
    """Chạy toàn bộ lưới mức lệch × trial, in tiến độ theo mức lệch."""
    records = []
    for index, drift_rate in enumerate(drifts, start=1):
        started_at = time.perf_counter()
        for trial_index in range(1, trials + 1):
            records.append(
                evaluate_trial(
                    cases, drift_rate, trial_index, base_seed, spatial_sigma
                )
            )
        progress(
            f"[{index}/{len(drifts)}] drift={drift_rate:g}%: xong {trials} "
            f"trial ({trials * len(cases)} lượt câu) trong "
            f"{time.perf_counter() - started_at:.1f}s"
        )
    return records


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Kiểm chứng độc lập Baseline Goodman + Viterbi với xu hướng giảm "
            "lỗi 1,67–1,87 lần trong Goodman et al. (2002): so sánh Raw tap "
            "với Baseline trên cùng mẫu chạm có seed, chỉ bật nhiễu lệch "
            "vị trí (repeat = 0%)."
        )
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="Tệp chuỗi Telex sạch (mặc định data/eval_cases.txt)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=f"Số lượt chạy cho mỗi mức lệch (mặc định {DEFAULT_TRIALS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed gốc (mặc định {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--drifts",
        default=DEFAULT_DRIFTS,
        help=(
            "Danh sách mức lệch vị trí (phần trăm), phân tách bằng dấu phẩy "
            f"(mặc định {DEFAULT_DRIFTS}); repeat luôn là 0%%"
        ),
    )
    parser.add_argument(
        "--spatial-sigma",
        type=float,
        default=DEFAULT_SPATIAL_SIGMA,
        help=(
            "spatial_sigma của Baseline, px "
            f"(mặc định {DEFAULT_SPATIAL_SIGMA:g})"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Thư mục kết quả (mặc định results/)",
    )
    return parser


def main(argv=None):
    evaluation._configure_console()
    args = build_parser().parse_args(argv)
    if args.trials < 1:
        raise SystemExit("--trials phải >= 1")
    if args.spatial_sigma <= 0:
        raise SystemExit("--spatial-sigma phải > 0")

    cases_path = evaluation._resolve(args.cases, DEFAULT_CASES_PATH)
    out_dir = evaluation._resolve(args.out, DEFAULT_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = evaluation.load_cases(cases_path)
    drifts = parse_drifts(args.drifts)
    print(
        "Kiểm chứng độc lập Baseline Goodman + Viterbi vs Raw tap: "
        f"{len(cases)} câu × {args.trials} trial × {len(drifts)} mức lệch "
        f"(repeat={REPEAT_RATE:g}%), seed={args.seed}"
    )
    records = run_verification(
        cases, drifts, args.trials, args.seed, args.spatial_sigma
    )
    summary = summarize(records, drifts)
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "trials_per_condition": args.trials,
        "cases": len(cases),
        "words_per_trial": sum(len(case.text.split()) for case in cases),
        "chars_per_trial": sum(len(case.text) for case in cases),
        "repeat_rate_pct": REPEAT_RATE,
        "drift_rates_pct": drifts,
        "spatial_sigma": args.spatial_sigma,
        "beam_width": ai_engine.BEAM_WIDTH,
        "erf_smoothing": ERF_SMOOTHING,
        "goodman_reference": {
            "citation": GOODMAN_SOURCE,
            "error_reduction_range": [GOODMAN_LOW, GOODMAN_HIGH],
        },
        "raw_vs_observed_mismatches": sum(
            record.raw_observed_mismatches for record in records
        ),
        **evaluation._model_metadata(),
    }

    csv_path = out_dir / DEFAULT_CSV_NAME
    json_path = out_dir / DEFAULT_JSON_NAME
    write_summary_csv(csv_path, summary)
    write_json(json_path, meta, summary, records)
    print(render_terminal(summary, meta))
    print(f"Đã ghi: {csv_path}")
    print(f"Đã ghi: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
