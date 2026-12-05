"""表特征统计与函数依赖（FD）辅助模块（成员 B）。

职责
----
1. 统计宽表各列的基数（cardinality）、平均字符长度、唯一率以及基于
   MLSys 2025 论文 Section 4.2.2 的表统计预期前缀贡献分；
2. 根据统计特征与函数依赖，为阶段一的固定列序（``PromptSpec.context_cols``）
   推荐最优全局列顺序；
3. 提供可选的自动函数依赖发现（当调用方未传入 ``fd_rules`` 时辅助发现强依赖）
   与 FD 传递闭包展开工具。

约定：所有函数均为纯读操作，绝不修改传入的 ``rows``，且仅依赖 Python 标准库。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

__all__ = [
    "ColumnStats",
    "cell_to_str",
    "analyze_table",
    "expand_fd_rules",
    "discover_fd_rules",
    "recommend_column_order",
]


def cell_to_str(value: Any) -> str:
    """将单元格取值标准化为字符串；``None`` 统一为空串。"""
    if value is None:
        return ""
    return str(value)


@dataclass(frozen=True)
class ColumnStats:
    """单列统计摘要。

    Attributes:
        name: 列名。
        n_rows: 总行数。
        cardinality: 去重后的不同取值数量（nunique）。
        avg_len: 字符串平均长度。
        avg_len_sq: 字符串长度平方的均值（与论文式 (2) 平方加权口径一致）。
        uniqueness_ratio: 唯一率 ``cardinality / n_rows``。
        estimated_hit_score: 基于表统计的预期前缀命中分
            ``avg_len_sq * max(n_rows - cardinality, 0)``。
            当列中每行取值均唯一时（如自由文本评论列），该值为 0，天然沉底。
    """

    name: str
    n_rows: int
    cardinality: int
    avg_len: float
    avg_len_sq: float
    uniqueness_ratio: float
    estimated_hit_score: float


def analyze_table(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
) -> list[ColumnStats]:
    """统计指定各列的基数、长度与预期前缀贡献。

    Args:
        rows: 行数据（只读，不修改）。
        cols: 待统计的列名列表。

    Returns:
        与 ``cols`` 顺序对应的 :class:`ColumnStats` 列表。
    """
    n = len(rows)
    stats: list[ColumnStats] = []

    for col in cols:
        if n == 0:
            stats.append(
                ColumnStats(
                    name=col,
                    n_rows=0,
                    cardinality=0,
                    avg_len=0.0,
                    avg_len_sq=0.0,
                    uniqueness_ratio=0.0,
                    estimated_hit_score=0.0,
                )
            )
            continue

        distinct: set[str] = set()
        total_len = 0
        total_len_sq = 0
        for row in rows:
            s = cell_to_str(row.get(col))
            distinct.add(s)
            length = len(s)
            total_len += length
            total_len_sq += length * length

        card = len(distinct)
        avg_len = total_len / n
        avg_len_sq = total_len_sq / n
        repeated_rows = max(n - card, 0)
        score = avg_len_sq * repeated_rows

        stats.append(
            ColumnStats(
                name=col,
                n_rows=n,
                cardinality=card,
                avg_len=avg_len,
                avg_len_sq=avg_len_sq,
                uniqueness_ratio=card / n,
                estimated_hit_score=score,
            )
        )

    return stats


def expand_fd_rules(
    fd_rules: Mapping[str, Sequence[str]] | None,
    available_cols: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """计算函数依赖在当前可用列集合内的传递闭包（防环、去重、保序）。

    例如若 ``fd_rules = {"parent_asin": ["store"], "store": ["main_category"]}``，
    则 ``parent_asin`` 的闭包为 ``("store", "main_category")``。
    仅保留存在于 ``available_cols`` 中且不等于自身的列。
    """
    if not fd_rules:
        return {}

    avail_set = set(available_cols)
    closure: dict[str, tuple[str, ...]] = {}

    for src in available_cols:
        if src not in fd_rules:
            continue
        visited: list[str] = []
        seen: set[str] = {src}
        queue: list[str] = list(fd_rules.get(src, ()))
        idx = 0
        while idx < len(queue):
            dst = queue[idx]
            idx += 1
            if dst in seen:
                continue
            seen.add(dst)
            if dst in avail_set:
                visited.append(dst)
            for nxt in fd_rules.get(dst, ()):
                if nxt not in seen:
                    queue.append(nxt)
        if visited:
            closure[src] = tuple(visited)

    return closure


def discover_fd_rules(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    *,
    min_confidence: float = 1.0,
    max_uniqueness: float = 0.95,
) -> dict[str, list[str]]:
    """从数据样本中自动发现单列函数依赖 ``c1 -> c2``。

    判定标准：
      * ``c1`` 不能是几乎每行唯一的列（``uniqueness_ratio <= max_uniqueness`` 且
        ``cardinality < n_rows``），避免把自由文本或主键误判为“决定一切”的列；
      * ``c1`` 不能是全表只有 1 个常数值的退化列（除非 ``c2`` 也是常数，此时无意义）；
      * 对 ``c1`` 的每个取值分组，统计组内 ``c2`` 众数占比；全表加权一致率
        ``>= min_confidence`` 时认为 ``c1 -> c2`` 成立。

    Args:
        rows: 行数据（只读）。
        cols: 候选列名。
        min_confidence: 最小一致率，默认 ``1.0``（严格函数依赖）。
        max_uniqueness: 决定列 ``c1`` 允许的最大唯一率，默认 ``0.95``。

    Returns:
        ``{determinant_col: [dependent_col, ...]}`` 字典。
    """
    n = len(rows)
    if n <= 1 or len(cols) <= 1:
        return {}

    col_values: dict[str, list[str]] = {
        c: [cell_to_str(row.get(c)) for row in rows] for c in cols
    }
    cardinalities: dict[str, int] = {c: len(set(vals)) for c, vals in col_values.items()}

    discovered: dict[str, list[str]] = {}
    for c1 in cols:
        card1 = cardinalities[c1]
        if card1 <= 1 or card1 >= n or (card1 / n) > max_uniqueness:
            continue

        groups: dict[str, list[int]] = defaultdict(list)
        for i, v in enumerate(col_values[c1]):
            groups[v].append(i)

        dependents: list[str] = []
        for c2 in cols:
            if c2 == c1:
                continue
            card2 = cardinalities[c2]
            # 若 c2 的基数高于 c1，则严格 FD (min_confidence=1.0) 绝不可能成立
            if min_confidence >= 1.0 and card2 > card1:
                continue

            vals2 = col_values[c2]
            if min_confidence >= 1.0:
                is_fd = True
                for idxs in groups.values():
                    first = vals2[idxs[0]]
                    for i in idxs[1:]:
                        if vals2[i] != first:
                            is_fd = False
                            break
                    if not is_fd:
                        break
                if is_fd:
                    dependents.append(c2)
            else:
                consistent = 0
                for idxs in groups.values():
                    counts = Counter(vals2[i] for i in idxs)
                    consistent += counts.most_common(1)[0][1]
                if consistent / n >= min_confidence:
                    dependents.append(c2)

        if dependents:
            discovered[c1] = dependents

    return discovered


def recommend_column_order(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    *,
    fd_rules: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """根据表统计与函数依赖推荐全局固定列序（用于配置 ``PromptSpec.context_cols``）。

    策略（对齐 MLSys 2025 Section 4.2.2）：
      1. 计算每列的基础预期前缀收益 ``estimated_hit_score``；
      2. 若存在函数依赖 ``c -> inferred``，计算捆绑收益（选中 ``c`` 时连带命中的收益），
         将高收益/低基数列排在前面，并将依赖列紧跟在其决定列之后；
      3. 预期收益为 0 的高基数唯一列（如评论正文）严格排在最后，并保持原相对顺序。
    """
    unique_cols = list(dict.fromkeys(cols))
    if len(unique_cols) <= 1 or len(rows) <= 1:
        return tuple(unique_cols)

    stats_list = analyze_table(rows, unique_cols)
    stats_map = {s.name: s for s in stats_list}
    fd_closure = expand_fd_rules(fd_rules, unique_cols)

    # 原始位置用于稳定平局打破
    orig_pos = {c: i for i, c in enumerate(unique_cols)}

    def effective_score(col: str, remaining: set[str]) -> tuple[float, int, int]:
        s = stats_map[col]
        if s.estimated_hit_score <= 0.0:
            return (0.0, -s.cardinality, -orig_pos[col])
        inferred = [d for d in fd_closure.get(col, ()) if d in remaining]
        bundled = s.estimated_hit_score + sum(
            stats_map[d].estimated_hit_score for d in inferred
        )
        # 收益越高越靠前；同收益时基数越低越靠前
        return (bundled, -s.cardinality, -orig_pos[col])

    remaining = set(unique_cols)
    ordered: list[str] = []

    while remaining:
        # 先选出仍有重复收益的列
        candidates = [c for c in unique_cols if c in remaining]
        best = max(candidates, key=lambda c: effective_score(c, remaining))
        if stats_map[best].estimated_hit_score <= 0.0:
            # 剩余全为无复用收益的高基数列，按原相对顺序追加到末尾
            for c in unique_cols:
                if c in remaining:
                    ordered.append(c)
            break

        ordered.append(best)
        remaining.remove(best)
        # 若存在 FD 依赖列，紧跟其后排入（按单列收益降序）
        inferred = [d for d in fd_closure.get(best, ()) if d in remaining]
        inferred.sort(
            key=lambda d: (
                stats_map[d].estimated_hit_score,
                -stats_map[d].cardinality,
                -orig_pos[d],
            ),
            reverse=True,
        )
        for d in inferred:
            ordered.append(d)
            remaining.remove(d)

    return tuple(ordered)
