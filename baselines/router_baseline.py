"""占位级联器（baseline）——仅用于打通 Exp4 的链路。

**这不是成员 C 的交付物。** 用关键词规则做一个"便宜但粗糙"的分流：
明显正面/明显负面的直接定，其余交大模型。

C 完成后替换方式（A 的代码一行都不用改）::

    sem_filter(..., use_cascade=True, router=cascade_route)
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from interfaces import RouteResult

__all__ = ["keyword_router"]

_NEGATIVE = (
    "terrible", "awful", "waste", "broken", "disappointed", "poor",
    "defective", "stopped working", "returned", "refund", "garbage",
    "worst", "useless", "cheap", "cracked", "damaged",
)
_POSITIVE = (
    "great", "excellent", "perfect", "love", "highly recommend",
    "works well", "very happy", "amazing", "best",
)


def keyword_router(
    rows: Sequence[Mapping[str, Any]],
    query: str,
    threshold: float,
    *,
    text_col: str = "review_text",
) -> RouteResult:
    """关键词规则分流；``threshold`` 未使用（保留签名兼容）。

    Args:
        rows: 行数据。
        query: 谓词（本基线不使用）。
        threshold: 阈值（本基线不使用）。
        text_col: 文本列名。

    Returns:
        RouteResult；命中关键词的行直接给结果，其余交大模型。
    """
    mask: list[bool] = []
    values: list[dict[str, Any] | None] = []
    rest: list[int] = []

    for i, row in enumerate(rows):
        text = str(row.get(text_col, "") or "").lower()
        has_neg = any(w in text for w in _NEGATIVE)
        has_pos = any(w in text for w in _POSITIVE)

        if has_neg and not has_pos:
            mask.append(True)
            values.append({"match": True})
        elif has_pos and not has_neg:
            mask.append(True)
            values.append({"match": False})
        else:
            mask.append(False)
            values.append(None)
            rest.append(i)

    return RouteResult(
        confident_mask=tuple(mask),
        values=tuple(values),
        rest_idx=tuple(rest),
    )
