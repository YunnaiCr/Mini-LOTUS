"""成员 B（GGR 重排模块）单元测试。

运行方式::

    python -m unittest tests.test_ggr -v
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import copy
import time
import unittest

from baselines.reorder_baseline import sort_by_context
from engine.metrics import RecordingEngine
from engine.mock import MockEngine
from ggr import (
    analyze_table,
    compute_phc,
    discover_fd_rules,
    expand_fd_rules,
    ggr_reorder,
    ggr_reorder_full,
    make_ggr_reorderer,
    recommend_column_order,
)
from ggr.eval import (
    evaluate_strategies,
    format_report,
    make_cross_group_dataset,
    make_ecommerce_dataset,
)
from interfaces import PromptSpec, ReorderPlan, validate_reorder_plan
from ops.prompts import PrefixStats, build_prompts
from ops.sem_filter import make_filter_spec, sem_filter

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_PANDAS = False


SMALL_ROWS = [
    {"category": "数码", "product": "A耳机", "review": "物流太慢了"},
    {"category": "家居", "product": "C牙刷", "review": "刷头松动"},
    {"category": "数码", "product": "A耳机", "review": "音质不错"},
    {"category": "数码", "product": "B键盘", "review": "手感不错"},
    {"category": "家居", "product": "C牙刷", "review": "续航一般"},
]


class TestGGRContract(unittest.TestCase):
    """契约与边界条件测试（对应 docs/接口说明.md 自测清单）。"""

    def test_stage1_returns_valid_plan_with_none_field_order(self):
        snapshot = copy.deepcopy(SMALL_ROWS)
        plan = ggr_reorder(SMALL_ROWS, ["category", "product", "review"])
        self.assertIsInstance(plan, ReorderPlan)
        self.assertIsNone(plan.field_order)
        validate_reorder_plan(plan, len(SMALL_ROWS))
        # 严禁修改输入 rows
        self.assertEqual(SMALL_ROWS, snapshot)

    def test_full_mode_returns_valid_per_row_field_order(self):
        cols = ["category", "product", "review"]
        snapshot = copy.deepcopy(SMALL_ROWS)
        plan = ggr_reorder(SMALL_ROWS, cols, enable_field_reorder=True)
        self.assertIsInstance(plan, ReorderPlan)
        validate_reorder_plan(plan, len(SMALL_ROWS))
        self.assertIsNotNone(plan.field_order)
        assert plan.field_order is not None
        self.assertEqual(len(plan.field_order), len(SMALL_ROWS))
        for fields in plan.field_order:
            self.assertEqual(sorted(fields), sorted(cols))
        self.assertEqual(SMALL_ROWS, snapshot)

    def test_empty_and_single_row_edges(self):
        empty_fixed = ggr_reorder([], ["a", "b"])
        self.assertEqual(empty_fixed, ReorderPlan(row_order=(), field_order=None))

        empty_full = ggr_reorder([], ["a", "b"], enable_field_reorder=True)
        self.assertEqual(empty_full, ReorderPlan(row_order=(), field_order=()))

        one_fixed = ggr_reorder([{"a": 1, "b": 2}], ["a", "b"])
        self.assertEqual(one_fixed, ReorderPlan(row_order=(0,), field_order=None))

        one_full = ggr_reorder([{"a": 1, "b": 2}], ["a", "b"], enable_field_reorder=True)
        self.assertEqual(one_full, ReorderPlan(row_order=(0,), field_order=(("a", "b"),)))

    def test_empty_cols_and_none_values(self):
        rows = [
            {"a": None, "b": "x"},
            {"a": "v1", "b": None},
            {"a": None, "b": "y"},
        ]
        p_empty = ggr_reorder(rows, [])
        validate_reorder_plan(p_empty, len(rows))

        p_fixed = ggr_reorder(rows, ["a", "b"])
        validate_reorder_plan(p_fixed, len(rows))

        p_full = ggr_reorder(rows, ["a", "b"], enable_field_reorder=True)
        validate_reorder_plan(p_full, len(rows))

    def test_deterministic_output(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=80, seed=11)
        cols = list(spec.default_order())
        p1 = ggr_reorder(rows, cols, fd, enable_field_reorder=True)
        p2 = ggr_reorder(rows, cols, fd, enable_field_reorder=True)
        self.assertEqual(p1, p2)


class TestStatsAndFD(unittest.TestCase):
    """表特征统计、自动 FD 发现与推荐全局列序测试。"""

    def test_analyze_table_and_unique_column_zero_score(self):
        stats = analyze_table(SMALL_ROWS, ["category", "product", "review"])
        by_name = {s.name: s for s in stats}
        self.assertEqual(by_name["category"].cardinality, 2)
        self.assertEqual(by_name["product"].cardinality, 3)
        self.assertEqual(by_name["review"].cardinality, 5)
        self.assertEqual(by_name["review"].estimated_hit_score, 0.0)
        self.assertGreater(by_name["category"].estimated_hit_score, 0.0)

    def test_expand_fd_rules_transitive_and_cycle_safe(self):
        fd = {"a": ["b"], "b": ["c"], "c": ["a", "missing"]}
        closure = expand_fd_rules(fd, ["a", "b", "c", "d"])
        self.assertEqual(closure["a"], ("b", "c"))
        self.assertEqual(closure["b"], ("c", "a"))
        self.assertEqual(closure["c"], ("a", "b"))
        self.assertNotIn("d", closure)

    def test_discover_fd_rules_on_ecommerce(self):
        rows, spec, _ = make_ecommerce_dataset(n_rows=120, seed=3)
        cols = list(spec.default_order())
        discovered = discover_fd_rules(rows, cols, min_confidence=1.0)
        self.assertIn("parent_asin", discovered)
        self.assertIn("store", discovered["parent_asin"])
        self.assertIn("main_category", discovered["parent_asin"])
        self.assertIn("product_desc", discovered["parent_asin"])
        # 高基数唯一评论列不能被误判为决定列
        self.assertNotIn("review_text", discovered)

    def test_recommend_column_order_puts_unique_text_last(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=100, seed=5)
        cols = ["review_text", "store", "parent_asin", "product_desc", "main_category"]
        rec = recommend_column_order(rows, cols, fd_rules=fd)
        self.assertEqual(sorted(rec), sorted(cols))
        self.assertEqual(rec[-1], "review_text")


class TestGGRAlgorithm(unittest.TestCase):
    """MLSys 2025 论文算法性质与增益验证。"""

    def test_grouped_rows_beat_original_on_ecommerce(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=150, seed=42)
        cols = list(spec.default_order())

        phc_orig = compute_phc(rows, cols, None)
        plan_fixed = ggr_reorder(rows, cols, fd, enable_field_reorder=False)
        plan_full = ggr_reorder(rows, cols, fd, enable_field_reorder=True)

        phc_fixed = compute_phc(rows, cols, plan_fixed)
        phc_full = compute_phc(rows, cols, plan_full)

        self.assertGreater(phc_fixed, phc_orig)
        self.assertGreater(phc_full, phc_orig)

        # 验证字符级前缀复用率也显著提升
        ps_orig, ps_fixed, ps_full = PrefixStats(), PrefixStats(), PrefixStats()
        ps_orig.add_many(build_prompts(rows, spec, None))
        ps_fixed.add_many(build_prompts(rows, spec, plan_fixed))
        ps_full.add_many(build_prompts(rows, spec, plan_full))
        self.assertGreater(ps_fixed.hit_rate, ps_orig.hit_rate)
        self.assertGreater(ps_full.hit_rate, ps_orig.hit_rate)

    def test_dynamic_field_reorder_beats_fixed_order_on_fig1b_scenario(self):
        """论文 Figure 1b 场景：非重叠多维共享下，GGR-Full 必须显著优于任何固定列序。"""
        rows, spec, _ = make_cross_group_dataset(group_size=25, seed=7)
        cols = list(spec.default_order())

        plan_base = sort_by_context(rows, cols)
        plan_fixed = ggr_reorder(rows, cols, enable_field_reorder=False)
        plan_full = ggr_reorder(
            rows,
            cols,
            enable_field_reorder=True,
            max_row_depth=None,
            max_col_depth=2,
        )

        phc_base = compute_phc(rows, cols, plan_base)
        phc_fixed = compute_phc(rows, cols, plan_fixed)
        phc_full = compute_phc(rows, cols, plan_full)

        # 理论 3 维非重叠共享，动态列重排 PHC 应大幅超过固定列序（接近 2.5x–3x）
        self.assertGreater(phc_full, phc_base * 2.0)
        self.assertGreater(phc_full, phc_fixed * 2.0)

        ps_fixed, ps_full = PrefixStats(), PrefixStats()
        ps_fixed.add_many(build_prompts(rows, spec, plan_fixed))
        ps_full.add_many(build_prompts(rows, spec, plan_full))
        self.assertGreater(ps_full.hit_rate, ps_fixed.hit_rate)

    def test_fd_bundles_dependent_columns_together(self):
        rows = [
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t1", "rev": "r1"},
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t2", "rev": "r2"},
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t3", "rev": "r3"},
            {"id": "P2", "desc": "短描述", "tag": "t1", "rev": "r4"},
        ]
        fd = {"id": ["desc"]}
        plan = ggr_reorder(
            rows,
            ["tag", "id", "desc", "rev"],
            fd_rules=fd,
            enable_field_reorder=True,
        )
        assert plan.field_order is not None
        # 前三条必为 P1 组，且 id 与 desc 紧邻排在最前
        self.assertEqual(set(plan.row_order[:3]), {0, 1, 2})
        for pos in range(3):
            self.assertEqual(plan.field_order[pos][:2], ("id", "desc"))

    def test_noisy_fd_is_safely_ignored_when_violated(self):
        rows = [
            {"a": "SAME", "b": "VAL_1", "c": "r1"},
            {"a": "SAME", "b": "VAL_2", "c": "r2"},
            {"a": "OTHER", "b": "VAL_1", "c": "r3"},
        ]
        # 故意传入不成立的伪 FD：a -> b，不应崩溃且能产出合法调度
        plan = ggr_reorder(
            rows,
            ["a", "b", "c"],
            fd_rules={"a": ["b"]},
            enable_field_reorder=True,
        )
        validate_reorder_plan(plan, len(rows))

    def test_early_stopping_fallback_still_valid_and_effective(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=100, seed=9)
        cols = list(spec.default_order())
        plan_early = ggr_reorder(
            rows,
            cols,
            fd,
            enable_field_reorder=True,
            max_row_depth=1,
            max_col_depth=1,
            early_stop_threshold=10**12,  # 强制立即触发兜底
        )
        validate_reorder_plan(plan_early, len(rows))
        self.assertGreater(
            compute_phc(rows, cols, plan_early),
            compute_phc(rows, cols, None),
        )

    def test_large_table_no_recursion_error_and_fast(self):
        """3000 行不限行深度时不应触发 RecursionError，且耗时应在合理范围内。"""
        rows, spec, fd = make_ecommerce_dataset(n_rows=3000, seed=1)
        cols = list(spec.default_order())
        t0 = time.perf_counter()
        plan = ggr_reorder(
            rows,
            cols,
            fd,
            enable_field_reorder=True,
            max_row_depth=None,
            max_col_depth=2,
        )
        elapsed = time.perf_counter() - t0
        validate_reorder_plan(plan, len(rows))
        self.assertLess(elapsed, 5.0)


@unittest.skipUnless(HAS_PANDAS, "需要 pandas")
class TestGGRIntegration(unittest.TestCase):
    """与 A 的 sem_filter + MockEngine + eval 端到端联调测试。"""

    def test_sem_filter_semantics_unchanged_with_ggr_fixed(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=60, seed=21)
        df = pd.DataFrame(rows)

        rec_plain = RecordingEngine(MockEngine(latency_ms=0.0))
        mask_plain = sem_filter(
            df,
            "review_text",
            "是否负面",
            spec=spec,
            engine=rec_plain,
            use_ggr=False,
            return_mask=True,
        )

        rec_ggr = RecordingEngine(MockEngine(latency_ms=0.0))
        mask_ggr = sem_filter(
            df,
            "review_text",
            "是否负面",
            spec=spec,
            engine=rec_ggr,
            use_ggr=True,
            reorderer=make_ggr_reorderer(fd_rules=fd, enable_field_reorder=False),
            return_mask=True,
        )

        # 阶段一固定列序重排：只改发送顺序，不改 prompt 文本，结果 mask 必须 100% 一致
        self.assertEqual(list(mask_plain), list(mask_ggr))
        # 且缓存命中 token 数显著上升
        cached_plain = sum(r.cached_tokens for r in rec_plain.results)
        cached_ggr = sum(r.cached_tokens for r in rec_ggr.results)
        self.assertGreater(cached_ggr, cached_plain)

    def test_sem_filter_accepts_ggr_reorder_full(self):
        rows, spec, _ = make_cross_group_dataset(group_size=10, seed=3)
        df = pd.DataFrame(rows)
        rec = RecordingEngine(MockEngine(latency_ms=0.0))
        mask = sem_filter(
            df,
            "question",
            "是否支持陈述",
            spec=spec,
            engine=rec,
            use_ggr=True,
            reorderer=ggr_reorder_full,
            return_mask=True,
        )
        self.assertEqual(len(mask), len(df))
        self.assertEqual(len(rec.results), len(df))
        self.assertTrue(all(r.ok for r in rec.results))

    def test_eval_pipeline_runs_end_to_end(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=60, seed=8)
        results = evaluate_strategies(rows, spec, fd_rules=fd)
        self.assertEqual(len(results), 5)
        report = format_report("单元测试场景", rows, spec, results, fd_rules=fd)
        self.assertIn("GGR-Full", report)
        self.assertIn("推荐全局列序", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
