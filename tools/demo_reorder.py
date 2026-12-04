"""最小演示：重排到底改变了什么、没改变什么。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from interfaces import PromptSpec, ReorderPlan  # noqa: E402
from ops.prompts import build_prompts  # noqa: E402

SPEC = PromptSpec(head="判断情感，输出JSON", context_cols=("product",), variable_cols=("review",))

rows = [
    {"product": "A耳机", "review": "物流太慢"},
    {"product": "A耳机", "review": "音质不错"},
    {"product": "B键盘", "review": "手感不错"},
]

print("=" * 60)
print("原始表（3 行，谁也不动它）")
for i, r in enumerate(rows):
    print(f"  第{i}行  {r['product']} / {r['review']}")

print("=" * 60)
print("B 的算法只输出这个：ReorderPlan(row_order=(0, 1, 2))")
plan = ReorderPlan(row_order=(0, 1, 2))
print("  →", plan)
print("  注意：它里面只有 3 个整数，没有任何数据")

print("=" * 60)
print("A 按这个顺序拼出来的 prompt（先发第 0、1、2 行）")
for n, p in enumerate(build_prompts(rows, SPEC, plan), 1):
    print(f"  请求{n}: {p.splitlines()[-2]}")

print("=" * 60)
print("现在 B 换个顺序：ReorderPlan(row_order=(2, 1, 0))")
plan2 = ReorderPlan(row_order=(2, 1, 0))
for n, p in enumerate(build_prompts(rows, SPEC, plan2), 1):
    print(f"  请求{n}: {p.splitlines()[-2]}")

print("=" * 60)
print("再检查原始表有没有变：")
for i, r in enumerate(rows):
    print(f"  第{i}行  {r['product']} / {r['review']}")
print("\n结论：数据一模一样，只有『先发哪条』变了。")
