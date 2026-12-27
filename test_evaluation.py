"""Kiểm thử cho bộ đánh giá Baseline (Goodman + Viterbi) vs mô hình tích hợp.

Chạy từ thư mục gốc dự án:

    .\\venv\\Scripts\\python.exe -m unittest test_evaluation -v
"""

import random
import tempfile
import unittest
from pathlib import Path

import ai_engine
import evaluate_comparison as evaluation
import metrics
from simulation import make_noisy_input, nearest_key

SETTINGS = {
    "spatial_sigma": 15.0,
    "tremor_time_ms": 200.0,
    "tremor_distance_mm": 3.0,
}


class MetricsTests(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(metrics.levenshtein("", ""), 0)
        self.assertEqual(metrics.levenshtein("abc", "abc"), 0)
        self.assertEqual(metrics.levenshtein("chaof", "chaf"), 1)
        self.assertEqual(metrics.levenshtein("xin", ""), 3)
        self.assertEqual(metrics.levenshtein(["a", "b"], ["b", "a"]), 2)

    def test_exact_match(self):
        self.assertTrue(metrics.exact_match("xin chaof", "xin chaof"))
        self.assertFalse(metrics.exact_match("xin chaof", "xin chao"))

    def test_character_error_rate(self):
        self.assertAlmostEqual(metrics.character_error_rate("chaof", "chaof"), 0.0)
        self.assertAlmostEqual(metrics.character_error_rate("chaof", "chaf"), 0.2)
        self.assertAlmostEqual(metrics.character_error_rate("", ""), 0.0)
        self.assertAlmostEqual(metrics.character_error_rate("", "x"), 1.0)

    def test_word_error_rate(self):
        self.assertAlmostEqual(
            metrics.word_error_rate("xin chaof", "xin chaof"), 0.0
        )
        self.assertAlmostEqual(
            metrics.word_error_rate("xin chaof", "xin chao"), 0.5
        )
        self.assertAlmostEqual(
            metrics.word_error_rate("xin chaof", "chaof"), 0.5
        )

    def test_word_accuracy_is_clamped(self):
        self.assertAlmostEqual(
            metrics.word_accuracy("xin chaof", "xin chaof"), 1.0
        )
        self.assertGreaterEqual(
            metrics.word_accuracy("chaof", "chaof chaof chaof"), 0.0
        )

    def test_top_k_hit(self):
        candidates = [
            {"decoded_word": "chaof"},
            {"decoded_word": "chao"},
            {"decoded_word": "chaor"},
        ]
        self.assertTrue(metrics.top_k_hit(candidates, "chaof", 1))
        self.assertFalse(metrics.top_k_hit(candidates, "chao", 1))
        self.assertTrue(metrics.top_k_hit(candidates, "chao", 2))
        self.assertTrue(metrics.top_k_hit(candidates, "chaor", 3))
        self.assertFalse(metrics.top_k_hit(candidates, "khac", 3))


class SimulationTests(unittest.TestCase):
    def test_no_noise_returns_key_centers(self):
        touches, noisy = make_noisy_input("xin chaof", 0, 0, random.Random(7))
        self.assertEqual(noisy, "xin chaof")
        self.assertEqual(len(touches), len("xin chaof"))
        for touch in touches:
            expected_x, expected_y = ai_engine.KEY_POSITIONS[touch["key"]]
            self.assertAlmostEqual(touch["x"], expected_x)
            self.assertAlmostEqual(touch["y"], expected_y)

    def test_same_seed_is_reproducible(self):
        first = make_noisy_input("chamj lawpj", 50, 40, random.Random("seed"))
        second = make_noisy_input("chamj lawpj", 50, 40, random.Random("seed"))
        other = make_noisy_input("chamj lawpj", 50, 40, random.Random("seed2"))
        self.assertEqual(first, second)
        self.assertNotEqual(first[0], other[0])

    def test_repeat_rate_adds_duplicate_touches(self):
        touches, noisy = make_noisy_input("aaaa", 100, 0, random.Random(1))
        self.assertEqual(len(touches), 8)
        self.assertEqual(noisy, "aaaaaaaa")

    def test_drift_rate_respects_canvas_bounds(self):
        touches, noisy = make_noisy_input("chaof", 0, 100, random.Random(3))
        self.assertEqual(len(touches), len("chaof"))
        for touch in touches:
            self.assertIn(touch["key"], ai_engine.KEY_POSITIONS)
            self.assertGreaterEqual(touch["x"], 0.0)
            self.assertLessEqual(touch["x"], ai_engine.CANVAS_WIDTH)
            self.assertGreaterEqual(touch["y"], 0.0)
            self.assertLessEqual(touch["y"], ai_engine.CANVAS_HEIGHT)
            self.assertGreaterEqual(touch["t"], 0)

    def test_nearest_key_at_key_center(self):
        for key in ("a", "z", "p"):
            x, y = ai_engine.KEY_POSITIONS[key]
            self.assertEqual(nearest_key(x, y), key)


class EvaluationTests(unittest.TestCase):
    def test_parse_conditions(self):
        self.assertEqual(
            evaluation.parse_conditions("0:0, 25:20"),
            [(0.0, 0.0), (25.0, 20.0)],
        )
        with self.assertRaises(ValueError):
            evaluation.parse_conditions("25")
        with self.assertRaises(ValueError):
            evaluation.parse_conditions("150:0")
        with self.assertRaises(ValueError):
            evaluation.parse_conditions("  ")

    def test_load_cases_skips_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.txt"
            path.write_text("# chú thích\n\nXin Chaof\n", encoding="utf-8")
            cases = evaluation.load_cases(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].text, "xin chaof")

    def test_pipeline_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases_path = Path(tmp) / "cases.txt"
            cases_path.write_text("xin chaof\n", encoding="utf-8")
            cases = evaluation.load_cases(cases_path)
            conditions = [(0.0, 0.0)]
            results = evaluation.run_evaluation(
                cases,
                conditions,
                trials=1,
                base_seed=42,
                settings=SETTINGS,
                progress=lambda message: None,
            )
            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertTrue(result.baseline_exact)
            self.assertTrue(result.integrated_exact)
            self.assertEqual(result.words, 2)
            self.assertEqual(result.baseline_top1_hits, 2)
            self.assertEqual(result.baseline_top3_hits, 2)
            self.assertEqual(result.integrated_top1_hits, 2)
            self.assertEqual(result.integrated_top3_hits, 2)
            self.assertGreaterEqual(result.baseline_elapsed_ms, 0.0)
            self.assertGreaterEqual(result.integrated_elapsed_ms, 0.0)

            summary = evaluation.summarize(results, conditions)
            self.assertEqual(
                [row["system"] for row in summary],
                [
                    evaluation.SYSTEM_BASELINE,
                    evaluation.SYSTEM_INTEGRATED,
                ],
            )
            baseline_row = summary[0]
            integrated_row = summary[1]
            for row in (baseline_row, integrated_row):
                self.assertAlmostEqual(row["exact_match_pct"], 100.0)
                self.assertAlmostEqual(row["top1_pct"], 100.0)
                self.assertAlmostEqual(row["top3_pct"], 100.0)
                self.assertIsNotNone(row["ms_per_word_mean"])
                self.assertIsNotNone(row["ms_per_word_p95"])

            meta = {
                "timestamp": "test",
                "seed": 42,
                "trials": 1,
                "cases": 1,
                "words": 2,
                **SETTINGS,
                "model_name": "model.pkl",
                "model_size": 123,
                "model_sha256": "0" * 64,
            }
            markdown = evaluation.render_markdown(summary, meta)
            self.assertIn(
                f"| {evaluation.SYSTEM_BASELINE} |", markdown
            )
            self.assertIn(
                f"| {evaluation.SYSTEM_INTEGRATED} |", markdown
            )

            evaluation.write_trials_csv(Path(tmp) / "trials.csv", results)
            evaluation.write_summary_csv(Path(tmp) / "summary.csv", summary)
            self.assertTrue((Path(tmp) / "trials.csv").exists())
            self.assertTrue((Path(tmp) / "summary.csv").exists())


class EngineIntegrationTests(unittest.TestCase):
    def test_viterbi_ignores_close_duplicate_touch(self):
        positions = ai_engine.KEY_POSITIONS
        clean = [
            {
                "x": positions[key][0],
                "y": positions[key][1],
                "t": time_ms,
                "key": key,
                "group": 0,
            }
            for key, time_ms in zip("chao", (0, 200, 400, 800))
        ]
        duplicate = {
            "x": positions["a"][0],
            "y": positions["a"][1],
            "t": 460,
            "key": "a",
            "group": 0,
        }
        decoded_clean = ai_engine.viterbi_decode(clean)
        decoded_duplicated = ai_engine.viterbi_decode(
            clean[:3] + [duplicate] + clean[3:]
        )
        self.assertEqual(decoded_clean, "chao")
        self.assertEqual(decoded_duplicated, decoded_clean)


class GoodmanBaselineTests(unittest.TestCase):
    @staticmethod
    def _touches(keys, interval_ms=200):
        positions = ai_engine.KEY_POSITIONS
        return [
            {
                "x": positions[key][0],
                "y": positions[key][1],
                "t": index * interval_ms,
                "key": key,
                "group": 0,
            }
            for index, key in enumerate(keys)
        ]

    def test_duplicate_touch_is_kept(self):
        clean = self._touches("chao")
        duplicate = {
            "x": ai_engine.KEY_POSITIONS["a"][0],
            "y": ai_engine.KEY_POSITIONS["a"][1],
            "t": 460,
            "key": "a",
            "group": 0,
        }
        touches = clean[:3] + [duplicate] + clean[3:]

        baseline_output, baseline_candidates = (
            evaluation.decode_goodman_viterbi(touches)
        )
        integrated_output = ai_engine.viterbi_decode(clean)

        self.assertEqual(baseline_output, "chaao")
        self.assertEqual(len(baseline_output), len(touches))
        self.assertEqual(baseline_candidates[0]["decoded_word"], "chaao")
        self.assertEqual(integrated_output, "chao")

    def test_clean_input_matches_integrated_decoder(self):
        touches = self._touches("chaof")
        baseline_output, baseline_candidates = (
            evaluation.decode_goodman_viterbi(touches)
        )
        integrated_output, integrated_candidates = (
            ai_engine.viterbi_decode_with_candidates(
                touches, spatial_sigma=ai_engine.SPATIAL_SIGMA
            )
        )

        self.assertEqual(baseline_output, integrated_output)
        self.assertEqual(baseline_candidates[0]["decoded_word"], baseline_output)
        self.assertEqual(
            integrated_candidates[0]["decoded_word"], integrated_output
        )
        # Chỉ top-1 trùng tuyệt đối: nhánh SKIP của mô hình tích hợp nạp thêm
        # trạng thái ngắn hơn vào beam nên các ứng viên hạng 2–3 có thể khác.
        self.assertEqual(len(baseline_candidates), 3)
        for candidate in baseline_candidates:
            self.assertIn("log_score", candidate)
            self.assertIsInstance(candidate["log_score"], float)

    def test_space_key_and_empty_touches(self):
        self.assertEqual(evaluation.decode_goodman_viterbi([]), ("", []))
        decoded, candidates = evaluation.decode_goodman_viterbi(
            self._touches("xin chaof")
        )
        self.assertEqual(decoded, "xin chaof")
        self.assertEqual(candidates[0]["decoded_word"], "xin chaof")
        self.assertLessEqual(len(candidates), 3)

    def test_invalid_sigma_raises(self):
        with self.assertRaises(ValueError):
            evaluation.decode_goodman_viterbi(
                self._touches("chao"), spatial_sigma=0.0
            )

    def test_trial_keeps_duplicates_only_in_baseline(self):
        case = evaluation.EvalCase(case_id=1, text="xin chaof")
        result = evaluation.evaluate_trial(
            case, 100.0, 0.0, 1, 42, SETTINGS
        )

        self.assertFalse(result.baseline_exact)
        self.assertEqual(result.baseline_top1_hits, 0)
        self.assertTrue(result.integrated_exact)
        self.assertEqual(result.integrated_top1_hits, result.words)
        self.assertLess(result.baseline_cer, 5.0)


if __name__ == "__main__":
    unittest.main()
