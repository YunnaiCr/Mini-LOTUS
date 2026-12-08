"""语义算子测试（需要 pandas；无 pandas 时自动跳过）。"""

from __future__ import annotations

import unittest

from engine.mock import MockEngine
from interfaces import ReorderPlan, RouteResult
from ops.sem_agg import build_agg_prompt, sem_agg
from ops.sem_filter import FILTER_SCHEMA, make_filter_spec, sem_filter

try:
    import pandas as pd

    HAS_PANDAS = True
except ImportError:  # pragma: no cover
    HAS_PANDAS = False

ROWS = [
    {"category": "数码", "product": "A耳机", "review": "物流太慢了，等了一周"},
    {"category": "数码", "product": "A耳机", "review": "音质不错，续航也好"},
    {"category": "数码", "product": "B键盘", "review": "键帽有毛刺，做工一般"},
    {"category": "家居", "product": "C牙刷", "review": "刷头松动，质量差"},
    {"category": "家居", "product": "C牙刷", "review": "物流很慢"},
]


class ReverseReorderer:
    """测试用重排器：把顺序完全反过来。"""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, rows, cols, fd_rules=None):
        self.calls += 1
        return ReorderPlan(row_order=tuple(reversed(range(len(rows)))))


class HalfRouter:
    """测试用级联：偶数行直接给结果，奇数行交大模型。"""

    def __init__(self, value: bool = True) -> None:
        self.value = value

    def __call__(self, rows, query, threshold):
        mask = tuple(i % 2 == 0 for i in range(len(rows)))
        values = tuple({"match": self.value} if m else None for m in mask)
        rest = tuple(i for i, m in enumerate(mask) if not m)
        return RouteResult(confident_mask=mask, values=values, rest_idx=rest)


@unittest.skipUnless(HAS_PANDAS, "需要 pandas")
class TestSemFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(ROWS)

    def test_returns_subset_and_keeps_index(self):
        engine = MockEngine()
        spec = make_filter_spec("评论是否在抱怨物流", text_col="review",
                                context_cols=("category", "product"))
        out = sem_filter(self.df, "review", "评论是否在抱怨物流", spec=spec, engine=engine)
        self.assertIsInstance(out, pd.DataFrame)
        self.assertLessEqual(len(out), len(self.df))
        # 返回的行必须来自原表（索引是子集）
        self.assertTrue(set(out.index).issubset(set(self.df.index)))

    def test_mask_length_and_dtype(self):
        engine = MockEngine()
        mask = sem_filter(self.df, "review", "是否抱怨", engine=engine, return_mask=True)
        self.assertEqual(len(mask), len(self.df))
        self.assertEqual(mask.dtype, bool)
        self.assertEqual(list(mask.index), list(self.df.index))

    def test_order_does_not_change_result(self):
        """重排只影响发送顺序，不能影响哪些行被选中。"""
        spec = make_filter_spec("是否抱怨", text_col="review",
                                context_cols=("category", "product"))
        plain = sem_filter(self.df, "review", "是否抱怨", spec=spec, engine=MockEngine(),
                           return_mask=True)
        reordered = sem_filter(self.df, "review", "是否抱怨", spec=spec, engine=MockEngine(),
                               reorderer=ReverseReorderer(), use_ggr=True, return_mask=True)
        self.assertEqual(list(plain), list(reordered))

    def test_ggr_is_actually_used(self):
        reorderer = ReverseReorderer()
        sem_filter(self.df, "review", "是否抱怨", engine=MockEngine(),
                   reorderer=reorderer, use_ggr=True)
        self.assertEqual(reorderer.calls, 1)

    def test_ggr_requires_reorderer(self):
        with self.assertRaises(ValueError):
            sem_filter(self.df, "review", "是否抱怨", engine=MockEngine(), use_ggr=True)

    def test_cascade_skips_engine_calls(self):
        engine = MockEngine()
        out = sem_filter(self.df, "review", "是否抱怨", engine=engine,
                         router=HalfRouter(True), use_cascade=True)
        # 5 行中 3 行由级联直接决定，只应调用引擎 2 次
        self.assertEqual(engine.calls, 2)
        self.assertEqual(len(out), 3)  # 三行 match=True

    def test_cascade_requires_router(self):
        with self.assertRaises(ValueError):
            sem_filter(self.df, "review", "是否抱怨", engine=MockEngine(), use_cascade=True)

    def test_both_switches_together(self):
        engine = MockEngine()
        out = sem_filter(self.df, "review", "是否抱怨", engine=engine,
                         router=HalfRouter(False), reorderer=ReverseReorderer(),
                         use_cascade=True, use_ggr=True)
        self.assertEqual(engine.calls, 2)
        self.assertEqual(len(out), 0)  # 级联全给 False，剩余行由 Mock 决定

    def test_empty_frame(self):
        empty = self.df.iloc[0:0]
        out = sem_filter(empty, "review", "是否抱怨", engine=MockEngine())
        self.assertEqual(len(out), 0)


class TestFilterSpec(unittest.TestCase):
    def test_prompt_contains_predicate_and_rules(self):
        spec = make_filter_spec("是否在抱怨物流", text_col="review",
                                context_cols=("category",))
        # 默认口径：问题放在 tail（读完数据后再问），head 只留角色与输出格式
        self.assertIn("是否在抱怨物流", spec.tail)
        self.assertTrue(spec.tail.rstrip().endswith("JSON："))
        self.assertTrue(spec.head.endswith("内容。"))
        self.assertEqual(spec.default_order(), ("category", "review"))

    def test_contains_mode_keeps_legacy_head_question(self):
        spec = make_filter_spec("是否在抱怨物流", text_col="review", mode="contains")
        self.assertIn("是否在抱怨物流", spec.head)
        self.assertIn("只要数据中出现", spec.head)

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            make_filter_spec("x", text_col="review", mode="nope")


@unittest.skipUnless(HAS_PANDAS, "需要 pandas")
class TestSemAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(ROWS)

    def test_one_row_per_group(self):
        out = sem_agg(self.df, "review", "总结优缺点", group_key="product", engine=MockEngine())
        self.assertEqual(len(out), self.df["product"].nunique())
        self.assertIn("product", out.columns)
        self.assertIn("result", out.columns)
        self.assertIn("ok", out.columns)
        self.assertTrue(out["ok"].all())
        self.assertTrue(all(isinstance(r, dict) for r in out["result"]))

    def test_without_group_key(self):
        out = sem_agg(self.df, "review", "总结优缺点", engine=MockEngine())
        self.assertEqual(len(out), 1)
        self.assertTrue(out.iloc[0]["ok"])

    def test_multi_group_key(self):
        out = sem_agg(self.df, "review", "总结", group_key=["category", "product"],
                      engine=MockEngine())
        self.assertEqual(len(out), 3)
        self.assertIn("category", out.columns)

    def test_prompt_layout(self):
        prompt = build_agg_prompt("总结优缺点", ["评论一", "评论二"],
                                  context={"product": "A耳机"})
        self.assertIn("总结优缺点", prompt)
        self.assertIn("product：A耳机", prompt)
        # 条目必须在最后
        self.assertLess(prompt.index("product："), prompt.index("1. 评论一"))

    def test_truncates_long_input(self):
        prompt = build_agg_prompt("总结", ["x" * 100] * 10, max_items=3)
        self.assertIn("1.", prompt)
        self.assertNotIn("4. ", prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)

