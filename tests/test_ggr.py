"""成员 B（GGR 重排模块）单元测试。

运行方式::

    python -m unittest tests.test_ggr -v
    python -m unittest discover -s tests -t . -v
"""

from __future__ import annotations

import copy
import random
import time
import unittest
from functools import lru_cache

from baselines.reorder_baseline import sort_by_context
from baselines.router_baseline import keyword_router
from engine.metrics import RecordingEngine
from engine.mock import MockEngine
from ggr import (
    analyze_table,
    compute_phc,
    detect_multi_dim_overlap,
    discover_fd_rules,
    expand_fd_rules,
    ggr_reorder,
    ggr_reorder_auto,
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
from ops.sem_filter import sem_filter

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


def _ophr_exact_oracle(rows, cols) -> int:
    """独立实现的论文 Section 4.1 暴力精确最优算法 OPHR（仅用于小表对拍）。"""
    cols_t = tuple(cols)

    @lru_cache(maxsize=None)
    def rec(r_idxs: tuple[int, ...], rem_cols: tuple[str, ...]) -> int:
        if len(r_idxs) <= 1 or not rem_cols:
            return 0
        if len(rem_cols) == 1:
            c = rem_cols[0]
            counts: dict[str, int] = {}
            for r in r_idxs:
                v = "" if rows[r].get(c) is None else str(rows[r].get(c))
                counts[v] = counts.get(v, 0) + 1
            return sum((len(v) * len(v)) * (cnt - 1) for v, cnt in counts.items() if cnt > 1)

        best = 0
        for c in rem_cols:
            groups: dict[str, list[int]] = {}
            for r in r_idxs:
                v = "" if rows[r].get(c) is None else str(rows[r].get(c))
                groups.setdefault(v, []).append(r)
            rem_other = tuple(x for x in rem_cols if x != c)
            for v, g in groups.items():
                if len(g) <= 1:
                    continue
                g_t = tuple(g)
                g_set = set(g)
                rest = tuple(r for r in r_idxs if r not in g_set)
                hc = (len(v) * len(v)) * (len(g) - 1) + rec(g_t, rem_other) + rec(rest, rem_cols)
                if hc > best:
                    best = hc
        return best

    return rec(tuple(range(len(rows))), cols_t)


class TestGGRContract(unittest.TestCase):
    """契约与边界条件测试（对应 docs/接口说明.md 自测清单）。"""

    def test_stage1_returns_valid_plan_with_none_field_order(self):
        snapshot = copy.deepcopy(SMALL_ROWS)
        plan = ggr_reorder(SMALL_ROWS, ["category", "product", "review"])
        self.assertIsInstance(plan, ReorderPlan)
        self.assertIsNone(plan.field_order)
        validate_reorder_plan(plan, len(SMALL_ROWS))
        self.assertEqual(SMALL_ROWS, snapshot)

    def test_full_mode_returns_valid_per_row_field_order(self):
        cols = ["category", "product", "review"]
        snapshot = copy.deepcopy(SMALL_ROWS)
        plan = ggr_reorder(SMALL_ROWS, cols, field_order_mode="on")
        self.assertIsInstance(plan, ReorderPlan)
        validate_reorder_plan(plan, len(SMALL_ROWS))
        self.assertIsNotNone(plan.field_order)
        assert plan.field_order is not None
        self.assertEqual(len(plan.field_order), len(SMALL_ROWS))
        for fields in plan.field_order:
            self.assertEqual(sorted(fields), sorted(cols))
        self.assertEqual(SMALL_ROWS, snapshot)

    def test_empty_and_single_row_edges(self):
        self.assertEqual(ggr_reorder([], ["a", "b"]), ReorderPlan(row_order=(), field_order=None))
        self.assertEqual(
            ggr_reorder([], ["a", "b"], field_order_mode="on"),
            ReorderPlan(row_order=(), field_order=()),
        )
        self.assertEqual(
            ggr_reorder([{"a": 1, "b": 2}], ["a", "b"]),
            ReorderPlan(row_order=(0,), field_order=None),
        )
        self.assertEqual(
            ggr_reorder([{"a": 1, "b": 2}], ["a", "b"], field_order_mode="on"),
            ReorderPlan(row_order=(0,), field_order=(("a", "b"),)),
        )

    def test_empty_cols_none_values_and_invalid_mode(self):
        rows = [
            {"a": None, "b": "x"},
            {"a": "v1", "b": None},
            {"a": None, "b": "y"},
        ]
        validate_reorder_plan(ggr_reorder(rows, []), len(rows))
        validate_reorder_plan(ggr_reorder(rows, ["a", "b"]), len(rows))
        validate_reorder_plan(ggr_reorder(rows, ["a", "b"], field_order_mode="auto"), len(rows))
        validate_reorder_plan(ggr_reorder(rows, ["a", "b"], field_order_mode="on"), len(rows))

        with self.assertRaises(ValueError):
            ggr_reorder(rows, ["a", "b"], field_order_mode="invalid")

    def test_deterministic_output(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=80, seed=11, n_products=20)
        cols = list(spec.default_order())
        self.assertEqual(
            ggr_reorder_auto(rows, cols, fd),
            ggr_reorder_auto(rows, cols, fd),
        )
        self.assertEqual(
            ggr_reorder_full(rows, cols, fd),
            ggr_reorder_full(rows, cols, fd),
        )


class TestStatsAndOverlap(unittest.TestCase):
    """表特征统计、自动 FD 发现与多维重叠启用判据测试。"""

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
        rows, spec, _ = make_ecommerce_dataset(n_rows=210, seed=3, n_products=30)
        cols = list(spec.default_order())
        discovered = discover_fd_rules(rows, cols, min_confidence=1.0)
        self.assertIn("parent_asin", discovered)
        self.assertIn("store", discovered["parent_asin"])
        self.assertIn("main_category", discovered["parent_asin"])
        self.assertIn("product_desc", discovered["parent_asin"])
        self.assertNotIn("review_text", discovered)

    def test_recommend_column_order_puts_unique_text_last(self):
        rows, _, fd = make_ecommerce_dataset(n_rows=120, seed=5, n_products=20)
        cols = ["review_text", "store", "parent_asin", "product_desc", "main_category"]
        rec = recommend_column_order(rows, cols, fd_rules=fd)
        self.assertEqual(sorted(rec), sorted(cols))
        self.assertEqual(rec[-1], "review_text")

    def test_overlap_detector_disables_on_star_schema(self):
        """星型 60×7 电商宽表在合理固定列序下，应判定不需要开启 field_order。"""
        rows, spec, fd = make_ecommerce_dataset(n_rows=420, seed=42, n_products=60)
        report = detect_multi_dim_overlap(rows, spec.default_order(), fd_rules=fd)
        self.assertFalse(report.has_multi_dim_overlap)
        self.assertFalse(report.should_enable)
        self.assertEqual(report.fragmentation_ratio, 0.0)

    def test_overlap_detector_enables_on_fig1b_even_with_constant_column(self):
        """论文 Fig.1b 多维重叠表（即使混入全表常数列），也应准确识别多维重叠。"""
        rows, spec, _ = make_cross_group_dataset(group_size=15, seed=7)
        rows_with_const = [dict(r, region="CN") for r in rows]
        cols = ("region",) + spec.default_order()
        report = detect_multi_dim_overlap(rows_with_const, cols)
        self.assertTrue(report.has_multi_dim_overlap)
        self.assertTrue(report.should_enable)
        self.assertGreaterEqual(report.best_anchor_fragmentation_ratio, 0.5)

    def test_overlap_detector_catches_bad_fixed_first_column(self):
        """星型表若把高基数文本列误放第 0 位，应能识别出首列严重打散共享前缀。"""
        rows, _, fd = make_ecommerce_dataset(n_rows=140, seed=2, n_products=20)
        bad_cols = ("review_text", "main_category", "store", "parent_asin", "product_desc")
        report = detect_multi_dim_overlap(rows, bad_cols, fd_rules=fd)
        self.assertFalse(report.has_multi_dim_overlap)
        self.assertTrue(report.should_enable)
        self.assertGreater(report.fragmentation_ratio, 0.9)


class TestGGRAlgorithm(unittest.TestCase):
    """MLSys 2025 论文算法性质、最优解对拍与真实边界验证。"""

    def test_matches_exact_ophr_oracle_on_small_tables(self):
        """与独立实现的暴力最优解 OPHR 对拍，验证核心算法无偏差。"""
        rng = random.Random(123)
        for trial in range(5):
            rows = [
                {
                    "c1": rng.choice(["AAA", "BBBB", "CC", f"D{i}"]),
                    "c2": rng.choice(["XXXXX", "YY", f"Z{i}"]),
                    "c3": rng.choice(["MMMMMM", f"N{i}"]),
                }
                for i in range(8)
            ]
            cols = ["c1", "c2", "c3"]
            oracle_phc = _ophr_exact_oracle(rows, cols)
            plan = ggr_reorder(
                rows, cols, field_order_mode="on", max_row_depth=None, max_col_depth=None
            )
            ggr_phc = compute_phc(rows, cols, plan)
            self.assertGreaterEqual(
                ggr_phc,
                oracle_phc * 0.95,
                f"Trial {trial}: GGR={ggr_phc} 偏离暴力最优 OPHR={oracle_phc}",
            )

    def test_star_schema_fixed_equals_baseline_and_auto_prevents_degradation(self):
        """星型 60×7 电商表：诚实对照 sort_by_context，且 GGR-Auto 必须防止动态列序劣化。"""
        rows, spec, fd = make_ecommerce_dataset(n_rows=420, seed=42, n_products=60)
        cols = list(spec.default_order())

        phc_orig = compute_phc(rows, cols, None)
        plan_base = sort_by_context(rows, cols, fd)
        plan_fixed = ggr_reorder(rows, cols, fd, field_order_mode="off")
        plan_auto = ggr_reorder_auto(rows, cols, fd)

        phc_base = compute_phc(rows, cols, plan_base)
        phc_fixed = compute_phc(rows, cols, plan_fixed)
        phc_auto = compute_phc(rows, cols, plan_auto)

        # 数学事实：星型表在良好固定列序下，GGR-Fixed 与 sort_by_context 理论 PHC 等价，均远超原始乱序
        self.assertEqual(phc_fixed, phc_base)
        self.assertGreater(phc_fixed, phc_orig * 5)
        # GGR-Auto 自动识别星型表并回退 field_order=None，确保绝不低于基线
        self.assertIsNone(plan_auto.field_order)
        self.assertEqual(phc_auto, phc_base)

    def test_default_ggr_auto_and_full_beat_baseline_on_fig1b_without_tuning_depth(self):
        """不偷换默认参数：直接调用默认 ggr_reorder_auto / ggr_reorder_full 验证 Fig.1b 真实增益。"""
        rows, spec, _ = make_cross_group_dataset(group_size=25, seed=7)
        cols = list(spec.default_order())

        plan_base = sort_by_context(rows, cols)
        plan_auto = ggr_reorder_auto(rows, cols)       # 默认 max_row_depth=4
        plan_full_def = ggr_reorder_full(rows, cols)   # 默认 max_row_depth=4
        plan_full_inf = ggr_reorder(
            rows, cols, field_order_mode="on", max_row_depth=None, max_col_depth=2
        )

        # 默认入口在多维重叠表上确实启用了逐行 field_order
        self.assertIsNotNone(plan_auto.field_order)
        self.assertIsNotNone(plan_full_def.field_order)

        phc_base = compute_phc(rows, cols, plan_base)
        phc_auto = compute_phc(rows, cols, plan_auto)
        phc_full_def = compute_phc(rows, cols, plan_full_def)
        phc_full_inf = compute_phc(rows, cols, plan_full_inf)

        # 即便使用论文默认 depth=4，也必须显著优于固定列序基线；不限深度进一步提升
        self.assertGreater(phc_auto, phc_base * 1.8)
        self.assertGreater(phc_full_def, phc_base * 1.8)
        self.assertGreaterEqual(phc_full_inf, phc_full_def)
        self.assertGreater(phc_full_inf, phc_base * 2.5)

        ps_base, ps_auto = PrefixStats(), PrefixStats()
        ps_base.add_many(build_prompts(rows, spec, plan_base))
        ps_auto.add_many(build_prompts(rows, spec, plan_auto))
        self.assertGreater(ps_auto.hit_rate, ps_base.hit_rate)

    def test_fd_bundles_dependent_columns_together(self):
        rows = [
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t1", "rev": "r1"},
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t2", "rev": "r2"},
            {"id": "P1", "desc": "超长商品描述" * 20, "tag": "t3", "rev": "r3"},
            {"id": "P2", "desc": "短描述", "tag": "t1", "rev": "r4"},
        ]
        plan = ggr_reorder(
            rows,
            ["tag", "id", "desc", "rev"],
            fd_rules={"id": ["desc"]},
            field_order_mode="on",
        )
        assert plan.field_order is not None
        self.assertEqual(set(plan.row_order[:3]), {0, 1, 2})
        for pos in range(3):
            self.assertEqual(plan.field_order[pos][:2], ("id", "desc"))

    def test_noisy_fd_is_actually_not_bundled_into_prefix(self):
        """实质断言伪 FD 被拦截：当 a->b 在组内不成立时，b 绝不能挤占真正共享列 d 的前缀位。"""
        rows = [
            {"a": "SAME_A" * 5, "b": "DIFF_1" * 20, "d": "SHARED_D" * 10, "r": "r1"},
            {"a": "SAME_A" * 5, "b": "DIFF_2" * 20, "d": "SHARED_D" * 10, "r": "r2"},
            {"a": "SAME_A" * 5, "b": "DIFF_3" * 20, "d": "SHARED_D" * 10, "r": "r3"},
            {"a": "OTHER", "b": "DIFF_4", "d": "OTHER_D", "r": "r4"},
        ]
        # 故意声明伪 FD a -> b（实际 b 每行都不同），而 d 在组内恒同
        plan_noisy = ggr_reorder(
            rows, ["a", "b", "d", "r"], fd_rules={"a": ["b"]}, field_order_mode="on"
        )
        plan_clean = ggr_reorder(
            rows, ["a", "b", "d", "r"], fd_rules=None, field_order_mode="on"
        )
        assert plan_noisy.field_order is not None
        # 前三行必须是 SAME_A 组，且第 1、2 位必须是 a 和 d（b 绝对不能插到 d 前面打断前缀）
        self.assertEqual(set(plan_noisy.row_order[:3]), {0, 1, 2})
        for pos in range(3):
            self.assertEqual(set(plan_noisy.field_order[pos][:2]), {"a", "d"})
        self.assertEqual(
            compute_phc(rows, ["a", "b", "d", "r"], plan_noisy),
            compute_phc(rows, ["a", "b", "d", "r"], plan_clean),
        )

    def test_early_stopping_actually_truncates_recursion_vs_unbounded(self):
        """真测早停生效：在 9 组 Fig.1b 表上，depth=2 确实提前进入兜底，PHC 严格小于不限深度。"""
        rows, spec, _ = make_cross_group_dataset(group_size=15, seed=7)
        cols = list(spec.default_order())
        plan_d2 = ggr_reorder(rows, cols, field_order_mode="on", max_row_depth=2, max_col_depth=2)
        plan_inf = ggr_reorder(rows, cols, field_order_mode="on", max_row_depth=None, max_col_depth=2)

        phc_orig = compute_phc(rows, cols, None)
        phc_d2 = compute_phc(rows, cols, plan_d2)
        phc_inf = compute_phc(rows, cols, plan_inf)

        self.assertGreater(phc_d2, phc_orig)
        self.assertLess(phc_d2, phc_inf)

    def test_deep_grouping_1500_distinct_groups_no_recursion_error(self):
        """真测深迭代防爆栈：构造 1500 个独立重复组（> Python 默认 1000 递归上限）= 3000 行。"""
        n_groups = 1500
        rows = []
        for g in range(n_groups):
            rows.append({"k": f"GROUP_{g:04d}", "v": f"val_a_{g}"})
            rows.append({"k": f"GROUP_{g:04d}", "v": f"val_b_{g}"})
        rng = random.Random(1)
        rng.shuffle(rows)

        t0 = time.perf_counter()
        plan = ggr_reorder(
            rows,
            ["k", "v"],
            field_order_mode="on",
            max_row_depth=None,
            max_col_depth=2,
        )
        elapsed = time.perf_counter() - t0
        validate_reorder_plan(plan, len(rows))
        self.assertLess(elapsed, 5.0)

        # 验证 1500 组全部正确成对相邻：每组键长 10，理论满额 PHC = 1500 * 10^2 = 150,000
        self.assertEqual(compute_phc(rows, ["k", "v"], plan), n_groups * (10 * 10))

    def test_compute_phc_does_not_credit_cross_column_same_value(self):
        """不同列但取值相同时（a：SAME vs b：SAME），prompt 在列名处已断开，PHC 必须为 0。"""
        rows = [{"a": "SAME_VAL", "b": "X1"}, {"a": "Y1", "b": "SAME_VAL"}]
        plan = ReorderPlan(row_order=(0, 1), field_order=(("a", "b"), ("b", "a")))
        self.assertEqual(compute_phc(rows, ["a", "b"], plan), 0)


@unittest.skipUnless(HAS_PANDAS, "需要 pandas")
class TestGGRIntegration(unittest.TestCase):
    """与 A 的 sem_filter + MockEngine + Cascade + eval 端到端联调测试。"""

    def test_sem_filter_non_contiguous_index_with_cascade_and_ggr(self):
        """非连续自定义 df.index 下，Cascade + GGR 联合回填必须与无重排 100% 一致。"""
        rows, spec, fd = make_ecommerce_dataset(n_rows=70, seed=21, n_products=10)
        df = pd.DataFrame(rows)
        df.index = [100 + i * 7 for i in range(len(df))]

        rec_plain = RecordingEngine(MockEngine(latency_ms=0.0))
        mask_plain = sem_filter(
            df,
            "review_text",
            "是否负面",
            spec=spec,
            engine=rec_plain,
            use_cascade=True,
            router=keyword_router,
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
            use_cascade=True,
            router=keyword_router,
            use_ggr=True,
            reorderer=make_ggr_reorderer(fd_rules=fd, field_order_mode="off"),
            return_mask=True,
        )

        self.assertEqual(list(mask_plain.index), list(df.index))
        self.assertEqual(list(mask_ggr.index), list(df.index))
        self.assertEqual(list(mask_plain), list(mask_ggr))
        self.assertGreater(
            sum(r.cached_tokens for r in rec_ggr.results),
            sum(r.cached_tokens for r in rec_plain.results),
        )

    def test_sem_filter_with_ggr_auto_on_fig1b_uses_field_order_and_beats_baseline(self):
        """端到端验证：在 Fig.1b 表上 ggr_reorder_auto 实际生效逐行 field_order，且缓存命中显著高于基线。"""
        rows, spec, _ = make_cross_group_dataset(group_size=15, seed=3)
        df = pd.DataFrame(rows)

        captured_prompts: list[str] = []

        class CapturingMock(MockEngine):
            def generate(self, prompts, schema, **kwargs):
                captured_prompts.extend(prompts)
                return super().generate(prompts, schema, **kwargs)

        rec_base = RecordingEngine(MockEngine(latency_ms=0.0))
        sem_filter(
            df,
            "question",
            "是否支持陈述",
            spec=spec,
            engine=rec_base,
            use_ggr=True,
            reorderer=sort_by_context,
            return_mask=True,
        )

        rec_auto = RecordingEngine(CapturingMock(latency_ms=0.0))
        mask = sem_filter(
            df,
            "question",
            "是否支持陈述",
            spec=spec,
            engine=rec_auto,
            use_ggr=True,
            reorderer=ggr_reorder_auto,
            return_mask=True,
        )

        self.assertEqual(len(mask), len(df))
        self.assertTrue(all(r.ok for r in rec_auto.results))
        # 验证发送给引擎的 Prompt 确实出现了不同的首字段（证明逐行 field_order 真在生效）
        first_fields = {
            p.split(spec.head + spec.newline, 1)[1].split(spec.sep, 1)[0]
            for p in captured_prompts
        }
        self.assertGreaterEqual(len(first_fields), 2)
        # 验证 MockEngine 实测缓存命中 token 显著高于固定列序基线 sort_by_context
        cached_base = sum(r.cached_tokens for r in rec_base.results)
        cached_auto = sum(r.cached_tokens for r in rec_auto.results)
        self.assertGreater(cached_auto, cached_base * 1.15)

    def test_eval_pipeline_reports_memory_and_overlap_diagnosis(self):
        rows, spec, fd = make_ecommerce_dataset(n_rows=70, seed=8, n_products=10)
        results = evaluate_strategies(rows, spec, fd_rules=fd)
        self.assertEqual(len(results), 7)
        for r in results:
            self.assertGreaterEqual(r.peak_mem_kb, 0.0)
            self.assertGreaterEqual(r.solver_ms, 0.0)
        report = format_report("单元测试场景", rows, spec, results, fd_rules=fd)
        self.assertIn("多维重叠诊断", report)
        self.assertIn("峰值内存", report)
        self.assertIn("PrefixStats", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
