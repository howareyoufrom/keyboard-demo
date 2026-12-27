"""Đánh giá định lượng Baseline Goodman + Viterbi vs mô hình tích hợp có seed.

Chạy từ thư mục gốc dự án:

    .\\venv\\Scripts\\python.exe evaluate_comparison.py --trials 30 --seed 42

Mỗi trial sinh một mẫu chạm mô phỏng (cùng công thức với giao diện, có seed)
rồi cho cả hai hệ thống xử lý đúng mẫu chạm đó:

- ``Baseline (Goodman + Viterbi)``: dùng cùng Gaussian 2D, Char-trigram,
  Word N-gram và beam search như ``ai_engine`` nhưng **không** có nhánh ``SKIP``
  và **không** cộng ``tremor_probability`` (không lọc rung tay).
- ``Mô hình tích hợp (+ lọc rung tay)``: ``ai_engine.viterbi_decode_with_candidates``
  với đầy đủ nhánh ``SKIP`` và xác suất ``EMIT/SKIP``.

Chỉ số được tính trên chuỗi Telex sạch và ghi ra ``results/``.
"""

import argparse
import csv
import hashlib
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import ai_engine
from metrics import (
    character_error_rate,
    top_k_hit,
    word_accuracy,
    word_error_rate,
)
from simulation import make_noisy_input

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_PATH = SCRIPT_DIR / "data" / "eval_cases.txt"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results"
DEFAULT_CONDITIONS = "0:0,25:0,0:20,25:20,50:40"
DEFAULT_TRIALS = 30
DEFAULT_SEED = 42
DEFAULT_SPATIAL_SIGMA = 15.0
DEFAULT_TREMOR_TIME_MS = 200.0
DEFAULT_TREMOR_DISTANCE_MM = 3.0
CI95_Z = 1.96
SYSTEM_BASELINE = "Baseline (Goodman + Viterbi)"
SYSTEM_INTEGRATED = "Mô hình tích hợp (+ lọc rung tay)"
SYSTEM_FIELDS = (
    (SYSTEM_BASELINE, "baseline"),
    (SYSTEM_INTEGRATED, "integrated"),
)


@dataclass(frozen=True)
class EvalCase:
    case_id: int
    text: str


@dataclass(frozen=True)
class TrialResult:
    case_id: int
    target: str
    repeat_rate: float
    drift_rate: float
    trial: int
    seed: str
    baseline_output: str
    baseline_exact: bool
    baseline_cer: float
    baseline_wer: float
    baseline_top1_hits: int
    baseline_top3_hits: int
    baseline_elapsed_ms: float
    integrated_output: str
    integrated_exact: bool
    integrated_cer: float
    integrated_wer: float
    integrated_top1_hits: int
    integrated_top3_hits: int
    integrated_elapsed_ms: float
    words: int


def load_cases(path):
    """Đọc danh sách chuỗi Telex sạch, bỏ dòng trống và chú thích ``#``."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        cases.append(EvalCase(case_id=len(cases) + 1, text=text.lower()))
    if not cases:
        raise ValueError(f"Không có chuỗi kiểm thử nào trong {path}")
    return cases


def parse_conditions(raw):
    """Phân tích ``"repeat:drift,repeat:drift"`` thành danh sách cặp tỉ lệ phần trăm."""
    conditions = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(
                f"Điều kiện không hợp lệ: {chunk!r} (cần dạng repeat:drift)"
            )
        repeat_text, drift_text = chunk.split(":", 1)
        try:
            repeat_rate = float(repeat_text)
            drift_rate = float(drift_text)
        except ValueError as error:
            raise ValueError(f"Điều kiện không phải số: {chunk!r}") from error
        if not (0 <= repeat_rate <= 100 and 0 <= drift_rate <= 100):
            raise ValueError(f"Tỉ lệ phải nằm trong [0, 100]: {chunk!r}")
        conditions.append((repeat_rate, drift_rate))
    if not conditions:
        raise ValueError("Cần ít nhất một điều kiện repeat:drift")
    return conditions


def split_word_groups(touches):
    """Tách danh sách chạm thành từng nhóm âm tiết theo phím dấu cách."""
    groups = []
    current = []
    for touch in touches:
        if touch["key"] == " ":
            if current:
                groups.append(current)
            current = []
        else:
            current.append(touch)
    if current:
        groups.append(current)
    return groups


def decode_goodman_viterbi(
    touches,
    spatial_sigma=ai_engine.SPATIAL_SIGMA,
    prev_words=None,
    beam_width=ai_engine.BEAM_WIDTH,
):
    """Giải mã nền tảng Goodman + Viterbi: Gaussian 2D + Char-trigram + Word N-gram.

    Chỉ đọc hằng số, toạ độ phím và mô hình đã nạp của ``ai_engine``; dùng đúng
    beam search và trọng số của ``ai_engine._viterbi_decode`` nhưng **bỏ hẳn**
    nhánh ``SKIP`` và **không** cộng ``tremor_probability``. Vì mỗi lần chạm đều
    phát đúng một ký tự nên ký tự lặp (rung tay) được giữ nguyên trong đầu ra.

    Trả về ``(chuỗi_giải_mã, top_3_ứng_viên)`` giống
    ``ai_engine.viterbi_decode_with_candidates``.
    """
    if not touches:
        return "", []
    if spatial_sigma <= 0:
        raise ValueError("spatial_sigma must be greater than zero")

    context_words = [
        str(word).lower()
        for word in (prev_words or [])
        if isinstance(word, str) and word
    ][-2:]
    beam = [("", 0.0)]

    for touch in touches:
        candidates = ai_engine._spatial_candidates(touch, sigma=spatial_sigma)
        next_beam = []

        for decoded, score in beam:
            previous_two_chars = decoded[-2:] if len(decoded) >= 2 else (
                " " * (2 - len(decoded)) + decoded
            )

            for candidate, spatial_probability in candidates:
                language_probability = ai_engine._char_probability(
                    previous_two_chars[0],
                    previous_two_chars[1],
                    candidate,
                )
                emission_score = math.log(max(spatial_probability, 1e-12))
                emission_score += ai_engine.CHAR_LM_WEIGHT * math.log(
                    max(language_probability, 1e-12)
                )

                if candidate == " " and decoded and not decoded.endswith(" "):
                    completed_words = decoded.split()
                    if completed_words:
                        history = context_words + completed_words[:-1]
                        emission_score += (
                            ai_engine.WORD_LM_WEIGHT
                            * ai_engine._word_lm_score(
                                history, completed_words[-1]
                            )
                        )
                next_beam.append(
                    (decoded + candidate, score + emission_score)
                )

        next_beam.sort(key=lambda state: state[1], reverse=True)
        beam = next_beam[:beam_width]

    def final_score(state):
        decoded, score = state
        words = decoded.split()
        if not words or decoded.endswith(" "):
            return score
        return score + (
            ai_engine.WORD_LM_WEIGHT
            * ai_engine._word_lm_score(context_words + words[:-1], words[-1])
        )

    best_scores = {}
    for state in beam:
        decoded, _ = state
        score = final_score(state)
        if decoded not in best_scores or score > best_scores[decoded]:
            best_scores[decoded] = score
    candidates = sorted(
        (
            {"decoded_word": decoded, "log_score": score}
            for decoded, score in best_scores.items()
        ),
        key=lambda candidate: candidate["log_score"],
        reverse=True,
    )[:3]
    return candidates[0]["decoded_word"], candidates


def _update_context(context, decoded_text):
    """Cập nhật ngữ cảnh hai âm tiết gần nhất cho một hệ thống giải mã."""
    decoded_parts = str(decoded_text).strip().lower().split()
    return (context + decoded_parts)[-2:], decoded_parts


def evaluate_trial(case, repeat_rate, drift_rate, trial_index, base_seed, settings):
    """Chạy một trial: sinh mẫu chạm, chấm Baseline Goodman và mô hình tích hợp."""
    seed = (
        f"{base_seed}-{case.case_id}-{repeat_rate:g}-{drift_rate:g}-{trial_index}"
    )
    rng = random.Random(seed)
    touches, _ = make_noisy_input(case.text, repeat_rate, drift_rate, rng)

    target = case.text
    target_words = target.split()
    baseline_context = []
    integrated_context = []
    baseline_words = []
    integrated_words = []
    baseline_top1_hits = 0
    baseline_top3_hits = 0
    integrated_top1_hits = 0
    integrated_top3_hits = 0
    baseline_elapsed_ms = 0.0
    integrated_elapsed_ms = 0.0

    for index, group in enumerate(split_word_groups(touches)):
        started_at = time.perf_counter()
        baseline_decoded, baseline_candidates = decode_goodman_viterbi(
            group,
            spatial_sigma=settings["spatial_sigma"],
            prev_words=baseline_context,
        )
        baseline_elapsed_ms += (time.perf_counter() - started_at) * 1000.0
        baseline_context, baseline_parts = _update_context(
            baseline_context, baseline_decoded
        )
        baseline_words.extend(baseline_parts)

        started_at = time.perf_counter()
        integrated_decoded, integrated_candidates = (
            ai_engine.viterbi_decode_with_candidates(
                group,
                spatial_sigma=settings["spatial_sigma"],
                tremor_time_ms=settings["tremor_time_ms"],
                tremor_distance_mm=settings["tremor_distance_mm"],
                prev_words=integrated_context,
            )
        )
        integrated_elapsed_ms += (time.perf_counter() - started_at) * 1000.0
        integrated_context, integrated_parts = _update_context(
            integrated_context, integrated_decoded
        )
        integrated_words.extend(integrated_parts)

        if index < len(target_words):
            target_word = target_words[index]
            baseline_top1_hits += int(
                top_k_hit(baseline_candidates, target_word, 1)
            )
            baseline_top3_hits += int(
                top_k_hit(baseline_candidates, target_word, 3)
            )
            integrated_top1_hits += int(
                top_k_hit(integrated_candidates, target_word, 1)
            )
            integrated_top3_hits += int(
                top_k_hit(integrated_candidates, target_word, 3)
            )

    baseline_output = " ".join(baseline_words)
    integrated_output = " ".join(integrated_words)
    return TrialResult(
        case_id=case.case_id,
        target=target,
        repeat_rate=repeat_rate,
        drift_rate=drift_rate,
        trial=trial_index,
        seed=seed,
        baseline_output=baseline_output,
        baseline_exact=target == baseline_output,
        baseline_cer=character_error_rate(target, baseline_output),
        baseline_wer=word_error_rate(target, baseline_output),
        baseline_top1_hits=baseline_top1_hits,
        baseline_top3_hits=baseline_top3_hits,
        baseline_elapsed_ms=baseline_elapsed_ms,
        integrated_output=integrated_output,
        integrated_exact=target == integrated_output,
        integrated_cer=character_error_rate(target, integrated_output),
        integrated_wer=word_error_rate(target, integrated_output),
        integrated_top1_hits=integrated_top1_hits,
        integrated_top3_hits=integrated_top3_hits,
        integrated_elapsed_ms=integrated_elapsed_ms,
        words=len(target_words),
    )


def _mean_ci(values):
    """Trả về (trung bình, bán độ rộng khoảng tin cậy 95%)."""
    if not values:
        return 0.0, 0.0
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, CI95_Z * statistics.stdev(values) / math.sqrt(len(values))


def _percentile(values, percentile):
    """Phân vị theo cách bậc thang (đủ dùng cho p95 của thời gian)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(percentile / 100.0 * len(ordered)) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def summarize(results, conditions):
    """Gộp kết quả theo (repeat, drift, hệ thống) thành các dòng tổng hợp."""
    summary = []
    for repeat_rate, drift_rate in conditions:
        subset = [
            result
            for result in results
            if result.repeat_rate == repeat_rate
            and result.drift_rate == drift_rate
        ]
        if not subset:
            continue

        for system, prefix in SYSTEM_FIELDS:
            exact_values = [
                1.0 if getattr(result, f"{prefix}_exact") else 0.0
                for result in subset
            ]
            accuracy_values = [
                word_accuracy(
                    result.target, getattr(result, f"{prefix}_output")
                )
                for result in subset
            ]
            cer_values = [
                getattr(result, f"{prefix}_cer") for result in subset
            ]
            wer_values = [
                getattr(result, f"{prefix}_wer") for result in subset
            ]
            top1_values = [
                getattr(result, f"{prefix}_top1_hits") / result.words
                for result in subset
                if result.words
            ]
            top3_values = [
                getattr(result, f"{prefix}_top3_hits") / result.words
                for result in subset
                if result.words
            ]
            ms_values = [
                getattr(result, f"{prefix}_elapsed_ms") / result.words
                for result in subset
                if result.words
            ]

            exact_mean, exact_ci = _mean_ci(exact_values)
            accuracy_mean, accuracy_ci = _mean_ci(accuracy_values)
            cer_mean, cer_ci = _mean_ci(cer_values)
            wer_mean, wer_ci = _mean_ci(wer_values)
            top1_mean, _ = _mean_ci(top1_values)
            top3_mean, _ = _mean_ci(top3_values)
            ms_mean, _ = _mean_ci(ms_values)

            summary.append({
                "repeat_rate": repeat_rate,
                "drift_rate": drift_rate,
                "system": system,
                "trials": len(subset),
                "exact_match_pct": exact_mean * 100.0,
                "exact_match_ci95": exact_ci * 100.0,
                "word_accuracy_pct": accuracy_mean * 100.0,
                "word_accuracy_ci95": accuracy_ci * 100.0,
                "cer_mean": cer_mean,
                "cer_ci95": cer_ci,
                "wer_mean": wer_mean,
                "wer_ci95": wer_ci,
                "top1_pct": top1_mean * 100.0 if top1_values else None,
                "top3_pct": top3_mean * 100.0 if top3_values else None,
                "ms_per_word_mean": ms_mean if ms_values else None,
                "ms_per_word_p95": (
                    _percentile(ms_values, 95) if ms_values else None
                ),
            })
    return summary


TRIAL_FIELDS = [
    "case_id",
    "target",
    "repeat_rate",
    "drift_rate",
    "trial",
    "seed",
    "baseline_output",
    "baseline_exact",
    "baseline_cer",
    "baseline_wer",
    "baseline_top1_hits",
    "baseline_top3_hits",
    "baseline_elapsed_ms",
    "integrated_output",
    "integrated_exact",
    "integrated_cer",
    "integrated_wer",
    "integrated_top1_hits",
    "integrated_top3_hits",
    "integrated_elapsed_ms",
    "words",
]

SUMMARY_FIELDS = [
    "repeat_rate",
    "drift_rate",
    "system",
    "trials",
    "exact_match_pct",
    "exact_match_ci95",
    "word_accuracy_pct",
    "word_accuracy_ci95",
    "cer_mean",
    "cer_ci95",
    "wer_mean",
    "wer_ci95",
    "top1_pct",
    "top3_pct",
    "ms_per_word_mean",
    "ms_per_word_p95",
]


def write_trials_csv(path, results):
    """Ghi kết quả từng trial ra CSV (UTF-8 có BOM để mở bằng Excel)."""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "case_id": result.case_id,
                "target": result.target,
                "repeat_rate": f"{result.repeat_rate:g}",
                "drift_rate": f"{result.drift_rate:g}",
                "trial": result.trial,
                "seed": result.seed,
                "baseline_output": result.baseline_output,
                "baseline_exact": int(result.baseline_exact),
                "baseline_cer": f"{result.baseline_cer:.4f}",
                "baseline_wer": f"{result.baseline_wer:.4f}",
                "baseline_top1_hits": result.baseline_top1_hits,
                "baseline_top3_hits": result.baseline_top3_hits,
                "baseline_elapsed_ms": f"{result.baseline_elapsed_ms:.2f}",
                "integrated_output": result.integrated_output,
                "integrated_exact": int(result.integrated_exact),
                "integrated_cer": f"{result.integrated_cer:.4f}",
                "integrated_wer": f"{result.integrated_wer:.4f}",
                "integrated_top1_hits": result.integrated_top1_hits,
                "integrated_top3_hits": result.integrated_top3_hits,
                "integrated_elapsed_ms": f"{result.integrated_elapsed_ms:.2f}",
                "words": result.words,
            })


def write_summary_csv(path, summary):
    """Ghi bảng tổng hợp theo điều kiện × hệ thống ra CSV."""
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in summary:
            formatted = {
                "repeat_rate": f"{row['repeat_rate']:g}",
                "drift_rate": f"{row['drift_rate']:g}",
                "system": row["system"],
                "trials": row["trials"],
            }
            for field in (
                "exact_match_pct",
                "exact_match_ci95",
                "word_accuracy_pct",
                "word_accuracy_ci95",
                "top1_pct",
                "top3_pct",
            ):
                value = row[field]
                formatted[field] = "" if value is None else f"{value:.2f}"
            for field in ("cer_mean", "cer_ci95", "wer_mean", "wer_ci95"):
                formatted[field] = f"{row[field]:.4f}"
            for field in ("ms_per_word_mean", "ms_per_word_p95"):
                value = row[field]
                formatted[field] = "" if value is None else f"{value:.2f}"
            writer.writerow(formatted)


def _format_plus_minus(mean, half_width, digits):
    return f"{mean:.{digits}f} ± {half_width:.{digits}f}"


def _format_number(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def render_markdown(summary, meta):
    """Sinh bảng markdown kèm metadata để dán vào báo cáo."""
    lines = [
        "# Kết quả so sánh Baseline (Goodman + Viterbi) và mô hình tích hợp",
        "",
        f"- Thời điểm chạy: {meta['timestamp']}",
        f"- Seed gốc: {meta['seed']}",
        f"- Số trial mỗi điều kiện: {meta['trials']}",
        f"- Số chuỗi kiểm thử: {meta['cases']} ({meta['words']} âm tiết)",
        "- Tham số: "
        f"spatial_sigma={meta['spatial_sigma']:g} px, "
        f"tremor_time_ms={meta['tremor_time_ms']:g} ms, "
        f"tremor_distance_mm={meta['tremor_distance_mm']:g} mm",
        "- Mô hình: "
        f"{meta['model_name']} — {meta['model_size']:,} byte — "
        f"SHA-256 `{meta['model_sha256'][:16]}…`",
        "- Ghi chú: Baseline dùng chung Gaussian 2D, Char-trigram, Word N-gram và "
        "beam search với mô hình tích hợp nhưng bỏ nhánh SKIP và không cộng "
        "tremor_probability (không lọc rung tay); chỉ số tính trên chuỗi Telex "
        "sạch; dấu ± là khoảng tin cậy 95% (1,96·SD/√N) trên các trial.",
        "",
        "| Nhấn lặp (%) | Chạm lệch (%) | Hệ thống | Exact match (%) "
        "| Word accuracy (%) | CER | WER | Top-1 (%) | Top-3 (%) | ms/âm tiết |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        label = row["system"]
        lines.append(
            "| "
            + " | ".join([
                f"{row['repeat_rate']:g}",
                f"{row['drift_rate']:g}",
                label,
                _format_plus_minus(
                    row["exact_match_pct"], row["exact_match_ci95"], 1
                ),
                _format_plus_minus(
                    row["word_accuracy_pct"], row["word_accuracy_ci95"], 1
                ),
                _format_plus_minus(row["cer_mean"], row["cer_ci95"], 3),
                _format_plus_minus(row["wer_mean"], row["wer_ci95"], 3),
                _format_number(row["top1_pct"], 1),
                _format_number(row["top3_pct"], 1),
                _format_number(row["ms_per_word_mean"], 1),
            ])
            + " |"
        )

    lines.extend([
        "",
        "## Giải thích chỉ số",
        "",
        "- **Baseline (Goodman + Viterbi)**: Gaussian 2D + Char-trigram + Word "
        "N-gram + beam search, không có nhánh SKIP và không cộng "
        "`tremor_probability`, nên không lọc được lần chạm lặp.",
        "- **Mô hình tích hợp (+ lọc rung tay)**: cùng mô hình ngôn ngữ/không "
        "gian, thêm xác suất `EMIT/SKIP` theo thời gian và khoảng cách chạm để "
        "bỏ lần chạm lặp.",
        "- **Exact match**: tỉ lệ trial có chuỗi Telex đầu ra khớp hoàn toàn "
        "chuỗi Telex sạch.",
        "- **Word accuracy** = max(0, 1 − WER): tỉ lệ âm tiết đúng.",
        "- **CER / WER**: khoảng cách sửa đổi (Levenshtein) mức ký tự / âm tiết "
        "chia cho độ dài chuỗi đích; càng nhỏ càng tốt.",
        "- **Top-1 / Top-3**: tỉ lệ âm tiết đích có mặt trong 1 hoặc 3 ứng viên "
        "đầu tiên của bộ giải mã (tính cho cả hai hệ thống).",
        "- **ms/âm tiết**: thời gian gọi bộ giải mã trung bình mỗi âm tiết "
        "(tính cho cả hai hệ thống); giá trị p95 nằm trong "
        "`comparison_summary.csv`.",
        "",
        "## Giới hạn",
        "",
        "- Lỗi nhấn lặp và chạm lệch được sinh bằng quy tắc tổng hợp, chưa hiệu "
        "chuẩn từ người tham gia và không đại diện lâm sàng cho bệnh Parkinson.",
        "- Baseline không lọc rung tay theo thiết kế, nên ở các điều kiện có "
        "nhấn lặp điểm số của nó là cận dưới của cơ chế Goodman + Viterbi thuần.",
        "- Hai hệ thống được so sánh trên cùng một mẫu chạm ở mỗi trial; seed cố "
        "định giúp chạy lại cho đúng các số liệu này.",
    ])
    return "\n".join(lines)


def _model_metadata():
    """Lấy tên, kích thước và SHA-256 của tệp model đã nạp."""
    model_path = Path(getattr(ai_engine, "MODEL_TO_LOAD", ai_engine.MODEL_PATH))
    hasher = hashlib.sha256()
    with model_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return {
        "model_name": model_path.name,
        "model_size": model_path.stat().st_size,
        "model_sha256": hasher.hexdigest(),
    }


def run_evaluation(cases, conditions, trials, base_seed, settings, progress=print):
    """Chạy toàn bộ lưới điều kiện × chuỗi × trial, in tiến độ theo điều kiện."""
    results = []
    for condition_index, (repeat_rate, drift_rate) in enumerate(
        conditions, start=1
    ):
        condition_started = time.perf_counter()
        for case in cases:
            for trial_index in range(1, trials + 1):
                results.append(
                    evaluate_trial(
                        case,
                        repeat_rate,
                        drift_rate,
                        trial_index,
                        base_seed,
                        settings,
                    )
                )
        progress(
            f"[{condition_index}/{len(conditions)}] "
            f"repeat={repeat_rate:g}% drift={drift_rate:g}%: "
            f"xong {len(cases) * trials} trial trong "
            f"{time.perf_counter() - condition_started:.1f}s"
        )
    return results


def _resolve(path_text, default):
    if path_text is None:
        return default
    path = Path(path_text)
    return path if path.is_absolute() else SCRIPT_DIR / path


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Đánh giá định lượng Baseline (Goodman + Viterbi) vs mô hình tích "
            "hợp (+ lọc rung tay) trên dữ liệu mô phỏng có seed."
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
        help=f"Số lần chạy cho mỗi chuỗi × điều kiện (mặc định {DEFAULT_TRIALS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed gốc (mặc định {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--conditions",
        default=DEFAULT_CONDITIONS,
        help=(
            "Danh sách repeat:drift (phần trăm), phân tách bằng dấu phẩy "
            f"(mặc định {DEFAULT_CONDITIONS})"
        ),
    )
    parser.add_argument(
        "--spatial-sigma",
        type=float,
        default=DEFAULT_SPATIAL_SIGMA,
        help=f"spatial_sigma tính bằng px (mặc định {DEFAULT_SPATIAL_SIGMA:g})",
    )
    parser.add_argument(
        "--tremor-time",
        type=float,
        default=DEFAULT_TREMOR_TIME_MS,
        help=(
            "tremor_time_ms (mặc định "
            f"{DEFAULT_TREMOR_TIME_MS:g})"
        ),
    )
    parser.add_argument(
        "--tremor-distance",
        type=float,
        default=DEFAULT_TREMOR_DISTANCE_MM,
        help=(
            "tremor_distance_mm (mặc định "
            f"{DEFAULT_TREMOR_DISTANCE_MM:g})"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Thư mục kết quả (mặc định results/)",
    )
    return parser


def _configure_console():
    """Tránh lỗi mã hoá khi in tiếng Việt ra console/pipe dùng codepage cũ."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv=None):
    _configure_console()
    args = build_parser().parse_args(argv)
    if args.trials < 1:
        raise SystemExit("--trials phải >= 1")

    cases_path = _resolve(args.cases, DEFAULT_CASES_PATH)
    out_dir = _resolve(args.out, DEFAULT_OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases(cases_path)
    conditions = parse_conditions(args.conditions)
    settings = {
        "spatial_sigma": args.spatial_sigma,
        "tremor_time_ms": args.tremor_time,
        "tremor_distance_mm": args.tremor_distance,
    }

    print(
        f"Đánh giá {len(cases)} chuỗi × {len(conditions)} điều kiện × "
        f"{args.trials} trial, seed={args.seed}"
    )
    results = run_evaluation(
        cases, conditions, args.trials, args.seed, settings
    )
    summary = summarize(results, conditions)
    meta = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "trials": args.trials,
        "cases": len(cases),
        "words": sum(len(case.text.split()) for case in cases),
        **settings,
        **_model_metadata(),
    }

    trials_path = out_dir / "comparison_trials.csv"
    summary_path = out_dir / "comparison_summary.csv"
    table_path = out_dir / "comparison_table.md"
    write_trials_csv(trials_path, results)
    write_summary_csv(summary_path, summary)
    markdown = render_markdown(summary, meta)
    table_path.write_text(markdown + "\n", encoding="utf-8")

    print(markdown)
    print(f"Đã ghi: {trials_path}")
    print(f"Đã ghi: {summary_path}")
    print(f"Đã ghi: {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
