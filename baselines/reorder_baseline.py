"""占位重排器（baseline）——仅用于打通 Exp3 的链路。

**这不是成员 B 的交付物。** 它只是"按上下文列排序"的最朴素实现，
用来在 B 的 GGR 完成之前，让 Exp3 能跑出数字、验证整条流水线。

B 完成后替换方式（A 的代码一行都不用改）::

    sem_filter(..., use_ggr=True, reorderer=ggr_reorder)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from interfaces import ReorderPlan

__all__ = ["sort_by_context"]


def sort_by_context(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    fd_rules: Mapping[str, Sequence[str]] | None = None,
) -> ReorderPlan:
    """按 ``cols`` 的取值做字典序排序（低基数在前时效果最好）。

    Args:
        rows: 行数据。
        cols: 排序依据的列（顺序即优先级）。
        fd_rules: 未使用；保留接口兼容。

    Returns:
        ReorderPlan。
    """
    def key(i: int) -> tuple:
        return tuple(str(rows[i].get(c, "")) for c in cols) + (i,)

    order = sorted(range(len(rows)), key=key)
    return ReorderPlan(row_order=tuple(order))
