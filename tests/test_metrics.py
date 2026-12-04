"""指标打点与 runner 的测试（不需要 pandas）。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from engine.metrics import RecordingEngine, RunMetrics, Timer
from engine.mock import MockEngine
from interfaces import GenerationResult
from run_experiments import EXPERIMENTS, binary_metrics


def make_results(n_ok=3, n_fail=1, prompt=100, cached=60):
    out = [
        GenerationResult(ok=True, data={"match": True}, prompt_tokens=prompt,
                         cached_tokens=cached, e2e_ms=10.0 + i)
        for i in range(n_ok)
    ]
    out += [
        GenerationResult(ok=False, error="boom", prompt_tokens=0, cached_tokens=0, e2e_ms=0.0)
        for _ in range(n_fail)
    ]
    return out


class TestRunMetrics(unittest.TestCase):
    def test_accumulates(self):
        m = RunMetrics(name="Exp2", config={"use_ggr": False})
        m.add(make_results(n_ok=3, n_fail=1))
        m.wall_s = 2.0
        m.n_rows = 100
        self.assertEqual(m.n_requests, 4)
        self.assertEqual(m.n_ok, 3)
        self.assertEqual(m.n_failed, 1)
        self.assertEqual(m.prompt_tokens, 300)
        self.assertEqual(m.cached_tokens, 180)
        self.assertEqual(m.new_tokens, 120)
        self.assertAlmostEqual(m.hit_rate, 0.6)
        self.assertAlmostEqual(m.rows_per_s, 50.0)

    def test_zero_safe(self):
        m = RunMetrics(name="empty")
        self.assertEqual(m.hit_rate, 0.0)
        self.assertEqual(m.rows_per_s, 0.0)
        self.assertEqual(m.new_tokens, 0)

    def test_latency_stats(self):
        m = RunMetrics(name="lat")
        m.add(make_results(n_ok=3, n_fail=0))
        stats = m.latency_stats
        self.assertEqual(stats["mean_ms"], 11.0)
        self.assertEqual(stats["max_ms"], 12.0)
        self.assertLessEqual(stats["p50_ms"], stats["p95_ms"])

    def test_to_dict_is_json_serializable(self):
        m = RunMetrics(name="x", config={"a": 1})
        m.add(make_results())
        m.wall_s = 1.5
        payload = json.loads(json.dumps(m.to_dict(), ensure_ascii=False))
        self.assertEqual(payload["name"], "x")
        self.assertIn("hit_rate", payload)

    def test_write_jsonl_appends(self):
        m = RunMetrics(name="line1")
        m.add(make_results())
        # 注意：不要用 tempfile.TemporaryDirectory —— Windows 沙箱下 TEMP 里的文件可能删不掉
        path = Path("_test_results.jsonl")
        try:
            if path.exists():
                path.unlink()
            m.write(path)
            m.write(path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["name"], "line1")
        finally:
            path.unlink(missing_ok=True)


class TestRecordingEngine(unittest.TestCase):
    def test_records_all_results(self):
        rec = RecordingEngine(MockEngine())
        rec.generate(["a", "b", "c"], {"type": "object", "properties": {"match": {"type": "boolean"}}})
        self.assertEqual(len(rec.results), 3)
        self.assertTrue(all(r.ok for r in rec.results))

    def test_passthrough_health(self):
        rec = RecordingEngine(MockEngine())
        self.assertIsInstance(rec.health(), bool)


class TestTimer(unittest.TestCase):
    def test_measures(self):
        with Timer() as t:
            sum(range(1000))
        self.assertGreater(t.elapsed, 0.0)


class TestBinaryMetrics(unittest.TestCase):
    def test_perfect(self):
        m = binary_metrics([True, False, True], [True, False, True])
        self.assertEqual(m["f1"], 1.0)
        self.assertEqual(m["accuracy"], 1.0)

    def test_all_wrong(self):
        m = binary_metrics([False, True], [True, False])
        self.assertEqual(m["tp"], 0)
        self.assertEqual(m["f1"], 0.0)

    def test_counts(self):
        m = binary_metrics([True, True, False, False], [True, False, True, False])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 0.5)


class TestExperimentTable(unittest.TestCase):
    def test_four_configs(self):
        self.assertEqual(sorted(EXPERIMENTS), [1, 2, 3, 4])
        self.assertFalse(EXPERIMENTS[2]["use_ggr"])
        self.assertTrue(EXPERIMENTS[3]["use_ggr"])
        self.assertTrue(EXPERIMENTS[4]["use_cascade"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

