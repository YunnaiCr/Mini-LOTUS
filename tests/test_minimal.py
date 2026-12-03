"""最小闭环自测：模板结构 + MockEngine + 调度重排。

运行方式（不需要 GPU，也不需要 pandas）::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

from engine.mock import MockEngine
from engine.validate import SchemaError, validate
from interfaces import PromptSpec, ReorderPlan, validate_reorder_plan
from ops.prompts import PrefixStats, build_prompt, build_prompts

HEAD = (
    "你是电商评论分析器。判断评论的情感倾向并抽取抱怨类别。\n"
    "输出严格 JSON，字段 sentiment（positive/negative/neutral）与 complaints"
    "（数组，元素取自 logistics/quality/price）。只输出 JSON。"
)

SPEC = PromptSpec(
    head=HEAD,
    context_cols=("category", "product"),
    variable_cols=("review",),
    tail="\nJSON：",
)

SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["positive", "negative", "neutral"]},
        "complaints": {
            "type": "array",
            "items": {"type": "string", "enum": ["logistics", "quality", "price"]},
        },
    },
    "required": ["sentiment", "complaints"],
    "additionalProperties": False,
}

ROWS = [
    {"category": "数码", "product": "A耳机", "review": "物流太慢了"},
    {"category": "数码", "product": "A耳机", "review": "音质还行但续航虚标"},
    {"category": "数码", "product": "B键盘", "review": "手感不错"},
    {"category": "家居", "product": "C牙刷", "review": "刷头松动"},
]


class TestPrompt(unittest.TestCase):
    def test_structure(self):
        p = build_prompt(ROWS[0], SPEC)
        self.assertTrue(p.startswith(HEAD))
        self.assertIn("category：数码", p)
        self.assertIn("product：A耳机", p)
        self.assertTrue(p.endswith("JSON："))
        # 变量必须排在最后
        self.assertLess(p.index("category："), p.index("review："))

    def test_fixed_head_is_byte_identical(self):
        """同一商品的相邻两行，公共前缀必须等于"固定头 + 上下文"。"""
        p1 = build_prompt(ROWS[0], SPEC)
        p2 = build_prompt(ROWS[1], SPEC)
        shared = len(p1) - len("review：物流太慢了") - len("JSON：")
        self.assertEqual(p1[:shared], p2[:shared])

    def test_missing_column(self):
        with self.assertRaises(KeyError):
            build_prompt({"category": "数码"}, SPEC)

    def test_field_order_override(self):
        """Q4 预留位：显式给定字段顺序时必须生效。"""
        p = build_prompt(ROWS[0], SPEC, field_order=("review", "product", "category"))
        self.assertLess(p.index("review："), p.index("product："))
        self.assertLess(p.index("product："), p.index("category："))

    def test_build_prompts_follows_plan(self):
        plan = ReorderPlan(row_order=(3, 2, 1, 0))
        validate_reorder_plan(plan, len(ROWS))
        prompts = build_prompts(ROWS, SPEC, plan)
        self.assertIn("C牙刷", prompts[0])
        self.assertIn("A耳机", prompts[-1])

    def test_bad_plan(self):
        with self.assertRaises(ValueError):
            validate_reorder_plan(ReorderPlan(row_order=(0, 0, 1, 2)), len(ROWS))


class TestPrefixStats(unittest.TestCase):
    def test_grouped_beats_shuffled(self):
        grouped = build_prompts(ROWS, SPEC)  # 原顺序：按 category/product 排好
        shuffled_idx = (0, 2, 1, 3)
        shuffled = build_prompts(ROWS, SPEC, ReorderPlan(row_order=shuffled_idx))

        g, s = PrefixStats(), PrefixStats()
        g.add_many(grouped)
        s.add_many(shuffled)
        self.assertGreater(g.hit_rate, s.hit_rate)


class TestMockEngine(unittest.TestCase):
    def test_valid_and_deterministic(self):
        engine = MockEngine()
        prompts = build_prompts(ROWS, SPEC)
        r1 = engine.generate(prompts, SCHEMA)
        r2 = engine.generate(prompts, SCHEMA)
        self.assertEqual(len(r1), len(prompts))
        for res in r1:
            self.assertTrue(res.ok, res.error)
            validate(res.data, SCHEMA)
            self.assertIn(res.data["sentiment"], SCHEMA["properties"]["sentiment"]["enum"])
        self.assertEqual([r.data for r in r1], [r.data for r in r2])

    def test_adjacent_prefix_is_credited(self):
        """相邻同前缀的两条请求，第二条应命中一部分（模拟缓存的下界）。"""
        engine = MockEngine()
        prompts = build_prompts(ROWS, SPEC)
        res = engine.generate(prompts[:2], SCHEMA)
        self.assertEqual(res[0].cached_tokens, 0)
        self.assertGreater(res[1].cached_tokens, 0)
        self.assertGreater(res[1].new_tokens, 0)

    def test_failure_injection(self):
        engine = MockEngine(fail_every=2)
        res = engine.generate(build_prompts(ROWS, SPEC), SCHEMA)
        self.assertTrue(res[0].ok)
        self.assertFalse(res[1].ok)
        self.assertTrue(res[2].ok)


class TestValidate(unittest.TestCase):
    def test_reject_bad_enum(self):
        with self.assertRaises(SchemaError):
            validate({"sentiment": "great", "complaints": []}, SCHEMA)

    def test_reject_extra_field(self):
        with self.assertRaises(SchemaError):
            validate({"sentiment": "positive", "complaints": [], "x": 1}, SCHEMA)

    def test_reject_missing_required(self):
        with self.assertRaises(SchemaError):
            validate({"sentiment": "positive"}, SCHEMA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
