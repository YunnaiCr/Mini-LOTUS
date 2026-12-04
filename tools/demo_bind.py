"""演示：B 的函数是怎么变成 A 里的 reorderer 的。"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from interfaces import ReorderPlan  # noqa: E402


# ========== B 的文件 b_ggr.py ==========
def ggr_reorder(rows, cols=None):
    print(f"  >>> 进入 B 的函数 ggr_reorder，参数 rows 有 {len(rows)} 行")
    plan = ReorderPlan(row_order=(2, 0, 1))
    print(f"  <<< B 返回 ReorderPlan(row_order=(2, 0, 1))")
    return plan


# ========== A 的文件 ops/sem_filter.py ==========
def sem_filter(rows, reorderer):
    print(f"A: 我收到的 reorderer 是 «{reorderer.__name__}» 这个函数")
    print("A: 现在调用它 →")
    plan = reorderer(rows)          # ← 跳进 B 的函数，返回值赋给 plan
    print(f"A: 调用返回了，plan = {plan}")
    print(f"A: 读字段 plan.row_order = {plan.row_order}")
    return plan


# ========== 用户代码（实验脚本）==========
rows = [{"review": "物流太慢"}, {"review": "音质不错"}, {"review": "手感不错"}]

print("用户: sem_filter(rows, reorderer=ggr_reorder)")
print("用户:       ^^^^^^^^^^^^^^^^^^^^^^ 把 B 的函数当参数传进去\n")
sem_filter(rows, ggr_reorder)
