"""证明：ReorderPlan 对象从头到尾是同一个（同一个内存地址），没有拷贝。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from interfaces import ReorderPlan  # noqa: E402


# ---------- 这段是 B 的文件（b_ggr.py）---------- #
def b_ggr_reorder(rows):
    plan = ReorderPlan(row_order=(2, 0, 1))      # B 创建对象
    print(f"  [B 的文件]     创建 plan, 地址={hex(id(plan))}, 内容={plan}")
    return plan                                   # 返回给调用者


# ---------- 这段是 A 的文件（ops/sem_filter.py）---------- #
def a_sem_filter(rows, reorderer):
    plan = reorderer(rows)                        # A 收到 B 返回的对象
    print(f"  [A 的文件]     收到 plan, 地址={hex(id(plan))}")
    print(f"  [A 的文件]     读字段 plan.row_order = {plan.row_order}")
    build_prompts(rows, plan)                     # 继续往下传
    return plan


# ---------- 这段也是 A 的文件（ops/prompts.py）---------- #
def build_prompts(rows, plan):
    print(f"  [build_prompts] 收到 plan, 地址={hex(id(plan))}")
    for i in plan.row_order:
        print(f"  [build_prompts] 按顺序取第 {i} 行: {rows[i]}")


rows = [
    {"product": "A耳机", "review": "物流太慢"},
    {"product": "A耳机", "review": "音质不错"},
    {"product": "B键盘", "review": "手感不错"},
]

print("调用链：用户 → a_sem_filter → b_ggr_reorder → 返回 → build_prompts")
a_sem_filter(rows, b_ggr_reorder)
