"""成员 C（Cascade 级联路由与校准）单元测试。

运行方式（无 GPU、零深度学习依赖即可全绿）::

    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from cascade.calibration import (
    calibrate_lotus_hoeffding,
    calibrate_thresholds,
    cross_validate_calibration,
    evaluate_dual_threshold,
    sweep_tradeoff_curve,
)
from cascade.router import CascadeRouter, cascade_route, resolve_thresholds
from cascade.sample_data import DEFAULT_PREDICATE, get_builtin_eval_rows
from cascade.scorer import MockScorer, extract_text
from engine.mock import MockEngine
from interfaces import RouteResult
from ops.sem_filter import sem_filter

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_PANDAS = False


class FixedScorer:
    """确定性假打分器，便于精确断言双阈值切分。"""

    name = "fixed-scorer"

    def __init__(self, fixed_scores: Sequence[float]) -> None:
        self._scores = list(fixed_scores)
        self.calls = 0

    def score(self, texts: Sequence[str], query: str) -> list[float]:
        self.calls += 1
        return list(self._scores[: len(texts)])


class TestCascadeRouter(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            {"review_text": "Terrible broken product, refund now"},   # 0.95 -> 高置信 True
            {"review_text": "Maybe okay, not sure"},                  # 0.55 -> 不确定 -> LLM
            {"review_text": "Mixed feelings about shipping"},         # 0.45 -> 不确定 -> LLM
            {"review_text": "Excellent masterpiece, love it!"},       # 0.05 -> 高置信 False
        ]
        self.fixed_scores = [0.95, 0.55, 0.45, 0.05]

    def test_interface_contract_and_dual_threshold(self):
        router = CascadeRouter(scorer=FixedScorer(self.fixed_scores))
        res = router(self.rows, "是否负面评价", threshold=0.8)  # 对称双阈值 (0.2, 0.8)

        self.assertIsInstance(res, RouteResult)
        self.assertEqual(res.confident_mask, (True, False, False, True))
        self.assertEqual(res.values, ({"match": True}, None, None, {"match": False}))
        self.assertEqual(res.rest_idx, (1, 2))
        self.assertIsNotNone(router.last_stats)
        self.assertEqual(router.last_stats.n_confident_pos, 1)
        self.assertEqual(router.last_stats.n_confident_neg, 1)
        self.assertEqual(router.last_stats.n_routed_to_llm, 2)
        self.assertAlmostEqual(router.last_stats.llm_reduction_rate, 0.5)

    def test_does_not_mutate_input_rows(self):
        snapshot = copy.deepcopy(self.rows)
        router = CascadeRouter(scorer=MockScorer())
        _ = router(self.rows, "是否负面评价", 0.7)
        self.assertEqual(self.rows, snapshot)

    def test_asymmetric_calibrated_thresholds(self):
        router = CascadeRouter(
            scorer=FixedScorer(self.fixed_scores),
            tau_low=0.48,
            tau_high=0.90,
        )
        res = router(self.rows, "是否负面评价", threshold=0.7)
        # 0.95 >= 0.90 -> True; 0.55 -> LLM; 0.45 <= 0.48 -> False; 0.05 <= 0.48 -> False
        self.assertEqual(res.confident_mask, (True, False, True, True))
        self.assertEqual(res.values, ({"match": True}, None, {"match": False}, {"match": False}))
        self.assertEqual(res.rest_idx, (1,))

    def test_threshold_extremes_and_validation(self):
        router = CascadeRouter(scorer=FixedScorer(self.fixed_scores))
        # threshold=1.0 -> 全部交大模型
        all_llm = router(self.rows, "q", threshold=1.0)
        self.assertEqual(all_llm.confident_mask, (False, False, False, False))
        self.assertEqual(all_llm.rest_idx, (0, 1, 2, 3))

        # threshold=0.5 -> 拒绝执行：tau_low == tau_high 会静默跳过全部大模型复核
        with self.assertRaises(ValueError):
            router(self.rows, "q", threshold=0.5)
        with self.assertRaises(ValueError):
            router(self.rows, "q", threshold=0.3)

        # threshold=0.6 仍然可用，且 rest_idx 与 mask 自洽
        some = router(self.rows, "q", threshold=0.6)
        self.assertEqual(len(some.rest_idx), sum(1 for m in some.confident_mask if not m))

        with self.assertRaises(ValueError):
            resolve_thresholds(1.5)
        with self.assertRaises(ValueError):
            resolve_thresholds(0.7, tau_low=0.8, tau_high=0.2)
        # 显式双阈值也不允许退化（lo == hi → 0 次大模型调用）
        with self.assertRaises(ValueError):
            resolve_thresholds(0.7, tau_low=0.48, tau_high=0.48)

    def test_empty_rows(self):
        router = CascadeRouter(scorer=MockScorer())
        res = router([], "是否负面", 0.7)
        self.assertEqual(res.confident_mask, ())
        self.assertEqual(res.values, ())
        self.assertEqual(res.rest_idx, ())

    def test_fallback_text_column_and_context(self):
        row = {"category": "数码", "review": "物流太慢了"}
        text = extract_text(row, text_col="review_text", context_cols=("category",))
        self.assertIn("category: 数码", text)
        self.assertIn("物流太慢了", text)

    def test_score_cache_avoids_recompute(self):
        scorer = FixedScorer(self.fixed_scores)
        router = CascadeRouter(scorer=scorer, enable_cache=True)
        router(self.rows, "q", 0.8)
        router(self.rows, "q", 0.7)
        self.assertEqual(scorer.calls, 1)

    def test_config_save_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cascade_cfg.json"
            router = CascadeRouter(
                scorer=FixedScorer(self.fixed_scores),
                text_col="review_text",
                tau_low=0.25,
                tau_high=0.82,
            )
            router.save_config(cfg_path, metadata={"note": "unit-test"})
            loaded = CascadeRouter.from_config(cfg_path, scorer=FixedScorer(self.fixed_scores))
            self.assertAlmostEqual(loaded.tau_low, 0.25)
            self.assertAlmostEqual(loaded.tau_high, 0.82)
            self.assertEqual(loaded.text_col, "review_text")

    def test_config_marks_unguaranteed_calibration(self):
        """guaranteed=False 的配置在加载时必须告警，避免被静默使用。"""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cascade_cfg.json"
            router = CascadeRouter(
                scorer=FixedScorer(self.fixed_scores),
                tau_low=0.25,
                tau_high=0.82,
                guaranteed=False,
            )
            router.save_config(cfg_path)
            with self.assertWarns(RuntimeWarning):
                loaded = CascadeRouter.from_config(
                    cfg_path, scorer=FixedScorer(self.fixed_scores)
                )
            self.assertIs(loaded.guaranteed, False)

    def test_functional_cascade_route_api(self):
        res = cascade_route(self.rows, "是否负面", 0.7, scorer=FixedScorer(self.fixed_scores))
        self.assertIsInstance(res, RouteResult)
        self.assertEqual(len(res.confident_mask), len(self.rows))


class TestCalibration(unittest.TestCase):
    def setUp(self) -> None:
        # 构造分离度良好的 200 条模拟分布：100 条正样本偏高分，100 条负样本偏低分，中间混杂少数边界
        self.scores: list[float] = []
        self.labels: list[bool] = []
        for i in range(100):
            # 正样本：85 条落在 [0.75, 0.99]，15 条落在 [0.40, 0.70]
            s = 0.75 + (i / 85.0) * 0.24 if i < 85 else 0.40 + ((i - 85) / 15.0) * 0.30
            self.scores.append(round(min(0.99, s), 4))
            self.labels.append(True)
        for i in range(100):
            # 负样本：85 条落在 [0.01, 0.25]，15 条落在 [0.30, 0.60]
            s = 0.01 + (i / 85.0) * 0.24 if i < 85 else 0.30 + ((i - 85) / 15.0) * 0.30
            self.scores.append(round(max(0.01, s), 4))
            self.labels.append(False)

    def test_evaluate_dual_threshold(self):
        pt = evaluate_dual_threshold(self.scores, self.labels, tau_low=0.28, tau_high=0.72)
        self.assertAlmostEqual(pt.f1, 1.0)
        self.assertAlmostEqual(pt.accuracy, 1.0)
        self.assertLess(pt.oracle_call_rate, 0.20)  # 超过 80% 由代理模型直接解决

    def test_calibrate_thresholds_meets_f1_budget(self):
        cal = calibrate_thresholds(self.scores, self.labels, max_f1_drop=0.01)
        self.assertLessEqual(cal.point.f1_drop, 0.01 + 1e-9)
        self.assertLess(cal.point.oracle_call_rate, 0.25)
        self.assertLessEqual(cal.tau_low, cal.tau_high)

    def test_lotus_hoeffding_calibration_on_large_sample(self):
        # 重复 3 倍至 600 条，模拟成员 D 的 500–1000 条标准评测集
        big_scores = self.scores * 3
        big_labels = self.labels * 3
        cal = calibrate_lotus_hoeffding(big_scores, big_labels, alpha=0.03, delta=0.05)
        self.assertTrue(cal.meta["statistical_guarantee_met"])
        self.assertLess(cal.point.oracle_call_rate, 0.25)
        self.assertGreaterEqual(cal.point.accuracy, 0.98)
        self.assertLessEqual(cal.meta["error_rate_ucb"], 0.03 + 1e-9)

    def test_tradeoff_curve_is_monotonic_pareto(self):
        curve = sweep_tradeoff_curve(self.scores, self.labels)
        self.assertGreaterEqual(len(curve), 2)
        # 按 oracle_call_rate 升序且 F1 单调非减
        for a, b in zip(curve, curve[1:]):
            self.assertLessEqual(a.oracle_call_rate, b.oracle_call_rate + 1e-9)
            self.assertLessEqual(a.f1, b.f1 + 1e-9)
        self.assertAlmostEqual(curve[-1].oracle_call_rate, 1.0)

    def test_cross_validate_calibration(self):
        cv = cross_validate_calibration(self.scores, self.labels, n_folds=5, max_f1_drop=0.02)
        self.assertEqual(cv.n_folds, 5)
        self.assertEqual(len(cv.folds), 5)
        self.assertGreaterEqual(cv.mean_f1, 0.97)
        self.assertLess(cv.mean_oracle_call_rate, 0.25)

    def test_separate_oracle_and_ground_truth(self):
        # 模拟大模型（oracle）本身有 5% 噪声的场景
        noisy_oracle = list(self.labels)
        for i in range(0, len(noisy_oracle), 20):
            noisy_oracle[i] = not noisy_oracle[i]
        pt = evaluate_dual_threshold(
            self.scores, noisy_oracle, tau_low=0.28, tau_high=0.72, ground_truth=self.labels
        )
        self.assertGreaterEqual(pt.accuracy, 0.95)
        self.assertLess(pt.oracle_call_rate, 0.20)

    def test_builtin_sample_data_schema(self):
        rows = get_builtin_eval_rows()
        self.assertEqual(len(rows), 80)
        required = {"parent_asin", "main_category", "store", "categories", "review_text", "sentiment"}
        for r in rows:
            self.assertTrue(required.issubset(r.keys()))
            self.assertIn(r["sentiment"], ("positive", "negative"))
        n_neg = sum(1 for r in rows if r["sentiment"] == "negative")
        self.assertEqual(n_neg, 40)


@unittest.skipUnless(HAS_PANDAS, "需要 pandas")
class TestIntegrationWithSemFilter(unittest.TestCase):
    def test_sem_filter_with_cascade_and_ggr(self):
        from baselines.reorder_baseline import sort_by_context

        rows = get_builtin_eval_rows()[:16]
        df = pd.DataFrame(rows)
        router = CascadeRouter(scorer=MockScorer(), text_col="review_text")
        engine = MockEngine()

        mask = sem_filter(
            df,
            "review_text",
            DEFAULT_PREDICATE,
            context_cols=("main_category", "store"),
            engine=engine,
            reorderer=sort_by_context,
            router=router,
            use_ggr=True,
            use_cascade=True,
            cascade_threshold=0.75,
            return_mask=True,
        )

        self.assertEqual(len(mask), len(df))
        self.assertIsNotNone(router.last_stats)
        # 引擎实际调用次数必须精确等于路由器下放给大模型的样本数
        self.assertEqual(engine.calls, router.last_stats.n_routed_to_llm)
        self.assertLess(engine.calls, len(df))


if __name__ == "__main__":
    unittest.main(verbosity=2)
