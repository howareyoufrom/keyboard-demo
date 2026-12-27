"""Mô phỏng lỗi nhấn lặp / chạm lệch trên bàn phím ảo, có seed để tái lập.

Đây là bản port trung thực của ``makeNoisyInput`` trong ``templates/index.html``
(cùng hình học ``KEY_POSITIONS`` của ``ai_engine``), chỉ thay ``Math.random()``
bằng ``random.Random`` nhận seed từ bên ngoài. Nếu sửa công thức mô phỏng ở một
bên, phải sửa cả bên còn lại để số liệu đánh giá còn khớp giao diện.
"""

import math

from ai_engine import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    KEY_POSITIONS,
    PX_PER_MM,
)

TIMING_STEP_MS = 200
EDGE_MARGIN_PX = 3.0
FALLBACK_X = 4.5
FALLBACK_Y = 3.2
MIN_RANDOM = 2.220446049250313e-16  # Number.EPSILON trong JavaScript

# Giữ đúng thứ tự chèn của KEY_POSITIONS (giống Object.entries bên JS) để
# trường hợp hoà khoảng cách cho cùng một phím.
NOISEABLE_KEYS = tuple(key for key in KEY_POSITIONS if key != " ")


def gaussian_noise(rng, sigma):
    """Sinh nhiễu Gauss bằng Box–Muller, tương đương ``gaussianNoise`` bên JS."""
    u1 = max(rng.random(), MIN_RANDOM)
    u2 = rng.random()
    return sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def nearest_key(x, y):
    """Phím chữ gần toạ độ (x, y) nhất, tương đương ``nearestKeyboardKey``."""
    nearest = ""
    nearest_distance = math.inf
    for key in NOISEABLE_KEYS:
        key_x, key_y = KEY_POSITIONS[key]
        distance = math.hypot(key_x - x, key_y - y)
        if distance < nearest_distance:
            nearest = key
            nearest_distance = distance
    return nearest


def make_noisy_input(sequence, repeat_rate, drift_rate, rng):
    """Sinh danh sách chạm và chuỗi phím quan sát được từ chuỗi Telex sạch.

    ``repeat_rate`` / ``drift_rate`` theo phần trăm (0–100), giống hai thanh trượt
    trong giao diện: cứ cộng dồn đủ 100 thì phát sinh một lần lặp / một lần lệch.
    Trả về ``(touches, noisy_sequence)``.
    """
    touches = []
    noisy_sequence = []
    group = 0
    key_index = 0
    repeat_accumulator = 0.0
    drift_accumulator = 0.0

    for char in sequence:
        key = char.lower()
        if key == " ":
            space_x, space_y = KEY_POSITIONS[" "]
            noisy_sequence.append(" ")
            touches.append({
                "x": space_x,
                "y": space_y,
                "t": key_index * TIMING_STEP_MS,
                "key": " ",
                "group": group,
            })
            group += 1
            key_index += 1
            continue

        key_position = KEY_POSITIONS.get(key)
        x = key_position[0] if key_position else FALLBACK_X
        y = key_position[1] if key_position else FALLBACK_Y

        if key_position:
            drift_accumulator += drift_rate
            if drift_accumulator >= 100:
                drift_accumulator -= 100
                jitter_sigma = drift_rate * 0.75
                x += gaussian_noise(rng, jitter_sigma)
                y += gaussian_noise(rng, jitter_sigma)

        x = max(EDGE_MARGIN_PX, min(CANVAS_WIDTH - EDGE_MARGIN_PX, x))
        y = max(EDGE_MARGIN_PX, min(CANVAS_HEIGHT - EDGE_MARGIN_PX, y))

        observed_key = nearest_key(x, y) if key_position else char
        noisy_sequence.append(observed_key)
        touches.append({
            "x": x,
            "y": y,
            "t": key_index * TIMING_STEP_MS,
            "key": observed_key,
            "group": group,
        })

        if key_position:
            repeat_accumulator += repeat_rate
            if repeat_accumulator >= 100:
                repeat_accumulator -= 100
                noisy_sequence.append(observed_key)
                # Cùng thứ tự gọi rng như JS: delay, distance, angle.
                duplicate_delay = 50 + rng.random() * 130
                duplicate_distance = (0.2 + rng.random() * 2.2) * PX_PER_MM
                angle = rng.random() * 2 * math.pi
                touches.append({
                    "x": x + duplicate_distance * math.cos(angle),
                    "y": y + duplicate_distance * math.sin(angle),
                    "t": key_index * TIMING_STEP_MS + duplicate_delay,
                    "key": observed_key,
                    "group": group,
                })

        group += 1
        key_index += 1

    return touches, "".join(noisy_sequence)
