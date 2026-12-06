"""论文 Fig.1b 场景：三列各有各的连续块，且互相错开。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ggr import compute_phc, ggr_reorder  # noqa: E402

COLOR = {"来源": "蓝", "问题类型": "绿", "语言": "黄"}

rows = []
# 第 1-3 行：只有「来源」相同
for i in range(3):
    rows.append({"来源": "官方文档", "问题类型": f"话题{i}", "语言": f"语言{i}"})
# 第 4-6 行：只有「问题类型」相同
for i in range(3):
    rows.append({"来源": f"某博客{i}", "问题类型": "安装问题", "语言": f"语言{i}"})
# 第 7-9 行：只有「语言」相同
for i in range(3):
    rows.append({"来源": f"某博客{i}", "问题类型": f"话题{i}", "语言": "Python"})

cols = ["来源", "问题类型", "语言"]

print("表（9 行 × 3 列）：")
print(f"{'行':<4}{'来源':<12}{'问题类型':<12}{'语言':<10}")
print("-" * 42)
for i, r in enumerate(rows):
    block = "① 来源块" if i < 3 else ("② 问题块" if i < 6 else "③ 语言块")
    print(f"[{i}] {r['来源']:<12}{r['问题类型']:<12}{r['语言']:<10} {block}")

print("\n固定列序（来源 → 问题类型 → 语言）逐行比对：")
for i in range(1, len(rows)):
    prev, cur = rows[i - 1], rows[i]
    if cur["来源"] != prev["来源"]:
        tail = ""
        if cur["问题类型"] == prev["问题类型"]:
            tail = "（后面「问题类型」其实相同，但已经断了）"
        elif cur["语言"] == prev["语言"]:
            tail = "（后面「语言」其实相同，但已经断了）"
        print(f"  行{i}: 第 1 列「来源」不同 → 命中 0 {tail}")
    else:
        print(f"  行{i}: 第 1 列「来源」相同 → 命中")

fixed_phc = compute_phc(rows, cols)
plan_off = ggr_reorder(rows, cols)
plan_on = ggr_reorder(rows, cols, field_order_mode="on")
on_phc = compute_phc(rows, cols, plan_on)

print(f"\n固定列序 PHC      = {fixed_phc:,}")
print(f"GGR(off) PHC      = {compute_phc(rows, cols, plan_off):,}")
print(f"GGR(on)  PHC      = {on_phc:,}   提升 {on_phc / max(fixed_phc, 1):.1f}×")

print("\nGGR 给每一行选的列顺序：")
for pos, (idx, fields) in enumerate(zip(plan_on.row_order, plan_on.field_order or ())):
    print(f"  第{pos + 1}条 [原行{idx}] {' → '.join(fields)}")

