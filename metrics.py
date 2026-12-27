"""Chỉ số đánh giá cho chuỗi Telex: Levenshtein, CER, WER, exact match, top-k."""


def levenshtein(source, target):
    """Khoảng cách sửa đổi (chèn/xoá/thay) giữa hai dãy ký tự hoặc danh sách."""
    source_items = list(source)
    target_items = list(target)
    if not source_items:
        return len(target_items)
    if not target_items:
        return len(source_items)

    previous = list(range(len(target_items) + 1))
    for i, source_item in enumerate(source_items, start=1):
        current = [i]
        for j, target_item in enumerate(target_items, start=1):
            deletion = previous[j] + 1
            insertion = current[j - 1] + 1
            substitution = previous[j - 1] + (source_item != target_item)
            current.append(min(deletion, insertion, substitution))
        previous = current
    return previous[-1]


def exact_match(target, output):
    """Đầu ra có khớp hoàn toàn chuỗi đích hay không."""
    return target == output


def character_error_rate(target, output):
    """CER = khoảng cách sửa đổi mức ký tự / độ dài chuỗi đích."""
    if not target:
        return 0.0 if not output else 1.0
    return levenshtein(target, output) / len(target)


def word_error_rate(target, output):
    """WER = khoảng cách sửa đổi mức âm tiết / số âm tiết của chuỗi đích."""
    target_words = target.split()
    output_words = output.split()
    if not target_words:
        return 0.0 if not output_words else 1.0
    return levenshtein(target_words, output_words) / len(target_words)


def word_accuracy(target, output):
    """Tỉ lệ âm tiết đúng = 1 − WER, kẹp trong đoạn [0, 1]."""
    return max(0.0, 1.0 - word_error_rate(target, output))


def top_k_hit(candidates, target_word, k=1):
    """Âm tiết đích có nằm trong ``k`` ứng viên Viterbi đầu tiên hay không."""
    for candidate in list(candidates)[:k]:
        if candidate.get("decoded_word", "") == target_word:
            return True
    return False
