"""prompt 拼装：A 的核心设计点（备忘录 Q3a）。

关键约束（来自 GGR 论文式 (2)）：前缀命中从第 1 个字符起、遇首个不匹配即停。
因此固定内容必须在最前，且逐字节一致；变化内容（高基数列）必须放在最后。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from interfaces import PromptSpec, ReorderPlan

__all__ = ["build_prompt", "build_prompts", "common_prefix_len", "PrefixStats"]


def build_prompt(
    row: Mapping[str, Any],
    spec: PromptSpec,
    field_order: Sequence[str] | None = None,
) -> str:
    """把一行数据按三段式模板拼成 prompt 字符串。

    Args:
        row: 一行数据（列名 -> 值）。
        spec: 模板配置。
        field_order: 本行的字段顺序；``None`` 表示使用 ``spec`` 的默认顺序。
            对应论文的逐行字段重排（Q4），第一阶段恒为 ``None``。

    Returns:
        prompt 字符串：``head + 换行 + 各字段 + tail``。

    Raises:
        KeyError: 行数据缺少字段。
    """
    cols = tuple(field_order) if field_order is not None else spec.default_order()

    if field_order is not None:
        spec.validate_row(row)
        unknown = [c for c in cols if c not in row]
        if unknown:
            raise KeyError(f"field_order 中的字段不存在于行数据: {unknown}")

    body = spec.newline.join(f"{c}{spec.sep}{row[c]}" for c in cols)
    return f"{spec.head}{spec.newline}{body}{spec.tail}"


def build_prompts(
    rows: Sequence[Mapping[str, Any]],
    spec: PromptSpec,
    plan: ReorderPlan | None = None,
) -> list[str]:
    """按调度计划批量拼装 prompt。

    Args:
        rows: 全部行数据（顺序为 0..n-1）。
        spec: 模板配置。
        plan: B 给出的调度；``None`` 表示保持原始顺序与默认列序。

    Returns:
        按发送顺序排列的 prompt 列表。
    """
    if plan is None:
        return [build_prompt(row, spec) for row in rows]

    from interfaces import validate_reorder_plan

    validate_reorder_plan(plan, len(rows))
    return [
        build_prompt(rows[idx], spec, plan.fields_for(pos))
        for pos, idx in enumerate(plan.row_order)
    ]


def common_prefix_len(a: str, b: str) -> int:
    """两个字符串的公共前缀长度（字符数）。"""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


class PrefixStats:
    """前缀复用统计——B 的理论评估指标，不需要 GPU 就能算。

    对应论文的 PHC/PHR：相邻两条请求共享的前缀长度（这里用字符数，
    正式实验可换成 token 数并做平方加权）。
    """

    def __init__(self) -> None:
        self.pairs = 0
        self.total_prefix = 0
        self.total_len = 0

    def add(self, prev: str, cur: str) -> None:
        cp = common_prefix_len(prev, cur)
        self.pairs += 1
        self.total_prefix += cp
        self.total_len += len(cur)

    def add_many(self, prompts: Sequence[str]) -> None:
        for prev, cur in zip(prompts, prompts[1:]):
            self.add(prev, cur)

    @property
    def hit_rate(self) -> float:
        return self.total_prefix / self.total_len if self.total_len else 0.0

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (
            f"PrefixStats(pairs={self.pairs}, mean_prefix={self.total_prefix / max(self.pairs, 1):.1f}, "
            f"hit_rate={self.hit_rate:.3f})"
        )
