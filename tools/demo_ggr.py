"""最小演示：B 的 GGR 到底做了什么。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ggr import analyze_table, ggr_reorder, ggr_reorder_auto  # noqa: E402

rows = [
    {"category": "数码", "product": "A耳机", "review": "r1"},
    {"category": "家居", "product": "C牙刷", "review": "r1"},
    {"category": "数码", "product": "A耳机", "review": "r2"},
    {"category": "数码", "product": "B键盘", "review": "r1"},
    {"category": "家居", "product": "C牙刷", "review": "r2"},
    {"category": "数码", "product": "B键盘", "review": "r2"},
    {"category": "家居", "product": "D台灯", "review": "r1"},
    {"category": "数码", "product": "A耳机", "review": "r3"},
]
cols = ["category", "product", "review"]

print("原始行序：")
for i, r in enumerate(rows):
    print(f"  [{i}] {r['category']} / {r['product']} / {r['review']}")

print("\n① 表特征统计 analyze_table()：")
for s in analyze_table(rows, cols):
    print(f"  {s.name:<10} 基数={s.cardinality:<3} 平均长度={s.avg_len:>5.1f} 唯一率={s.uniqueness_ratio:.2f}")

plan = ggr_reorder(rows, cols)
print(f"\n② GGR 给出的发送顺序：{plan.row_order}")
print("   按这个顺序读表：")
for pos, i in enumerate(plan.row_order):
    r = rows[i]
    print(f"  第{pos + 1}条: {r['category']} / {r['product']} / {r['review']}")

auto = ggr_reorder_auto(rows, cols)
print(f"\n③ auto 模式：field_order={'None（这张表不需要列重排）' if auto.field_order is None else '已启用'}")

plan2 = ggr_reorder(rows, ["review", "product", "category"])
print(f"\n④ 故意把 review 放第一列，GGR 会给什么顺序：{plan2.row_order}")
