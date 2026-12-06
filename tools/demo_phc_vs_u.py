"""对比：单列口径 U(c) 与整方案口径 PHC。"""

import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ggr import compute_phc  # noqa: E402
from interfaces import ReorderPlan  # noqa: E402

# 来源 A 下有 4 行，其中「问题类型」两两成对
rows = [
    {"来源": "A", "问题类型": "x"},
    {"来源": "A", "问题类型": "x"},
    {"来源": "A", "问题类型": "y"},
    {"来源": "A", "问题类型": "y"},
    {"来源": "B", "问题类型": "x"},
    {"来源": "B", "问题类型": "x"},
]
cols = ["来源", "问题类型"]


def single_col_u(vals):
    """Σ len² × (次数-1)"""
    return sum(len(v) ** 2 * (n - 1) for v, n in Counter(vals).items())


print("表：")
for i, r in enumerate(rows):
    print(f"  [{i}] {r['来源']} / {r['问题类型']}")

print(f"\n单列口径 U(来源) = {single_col_u([r['来源'] for r in rows])}")
print(f"单列口径 U(问题类型) = {single_col_u([r['问题类型'] for r in rows])}")

plan = ReorderPlan(row_order=(0, 1, 2, 3, 4, 5))
print(f"\n按「来源 → 问题类型」排好后的 PHC = {compute_phc(rows, cols, plan)}")

print("\n逐对比对：")
for i in range(1, len(rows)):
    a, b = rows[i - 1], rows[i]
    hit = ""
    if a["来源"] == b["来源"]:
        hit += "来源✓"
        if a["问题类型"] == b["问题类型"]:
            hit += " 问题类型✓"
        else:
            hit += " 问题类型✗"
    else:
        hit = "来源✗ → 直接断"
    print(f"  行{i - 1} vs 行{i}: {hit}")

