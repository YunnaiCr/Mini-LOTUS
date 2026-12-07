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
    "OverlapReport",
    "cell_to_str",
    "analyze_table",
    "expand_fd_rules",
    "discover_fd_rules",
    "recommend_column_order",
    "detect_multi_dim_overlap",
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


@dataclass(frozen=True)
class OverlapReport:
    """多维重叠结构诊断报告，用于判断表是否适合开启逐行 ``field_order``。

    核心数学指标——**跨桶碎片化 PHC（fragmented_phc）**：
    选定固定列序的首列 ``anchor_col`` 后，对于任意其他列 ``c``，比较：
      * ``U(c)``：若将 ``c`` 单独置于首列时的精确单列 PHC（平方加权）；
      * ``W(c | anchor)``：按 ``anchor_col`` 分桶后，各桶内 ``c`` 仍能保留的精确 PHC。
    差值 ``U(c) - W(c | anchor)`` 即固定列序因 ``anchor_col`` 切分而打散的共享收益：
      * 在星型/层级宽表（如 ``main_category <- store <- parent_asin``）中，
        子实体严格落入同一父桶，碎片化占比 ``fragmentation_ratio ≈ 0``，不应开启 ``field_order``；
      * 在多维部分重叠表（论文 Fig. 1b / RAG 多证据列）中，不同列的共享块互相打散，
        ``fragmentation_ratio`` 显著高于阈值，适合开启逐行 ``field_order``。
    """

    anchor_col: str | None
    best_anchor_col: str | None
    anchor_phc: int
    fragmented_phc: int
    fragmentation_ratio: float
    best_anchor_fragmentation_ratio: float
    has_multi_dim_overlap: bool
    should_enable: bool
    reason: str


def _exact_single_col_phc(values: Sequence[str]) -> int:
    counts = Counter(values)
    return sum((len(v) * len(v)) * (cnt - 1) for v, cnt in counts.items() if cnt > 1)


def _fragmented_phc_under_anchor(
    anchor_vals: Sequence[str],
    other_cols: Sequence[str],
    col_values: Mapping[str, Sequence[str]],
) -> tuple[int, int, float]:
    """计算以 ``anchor_vals`` 作为固定首列时，其余列被拆散的精确 PHC 总量与占比。

    分母取 **所有列的理论收益之并** = 锚点自身 + 各列分桶后保留 + 各列被打散，
    即 ``ratio = 损失 / 总盘子``。若分母只取 ``anchor + frag``（早期实现），
    在"长字段几乎全保留"的星型表上会严重虚高（实测 71% vs 真实 0.04%）。
    """
    anchor_phc = _exact_single_col_phc(anchor_vals)
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, av in enumerate(anchor_vals):
        buckets[av].append(i)

    total_frag = 0
    total_within = 0
    for c in other_cols:
        vals = col_values[c]
        full_phc = _exact_single_col_phc(vals)
        if full_phc == 0:
            continue
        within_phc = 0
        for idxs in buckets.values():
            if len(idxs) <= 1:
                continue
            sub_counts = Counter(vals[i] for i in idxs)
            within_phc += sum(
                (len(v) * len(v)) * (cnt - 1) for v, cnt in sub_counts.items() if cnt > 1
            )
        total_within += within_phc
        total_frag += max(full_phc - within_phc, 0)

    denom = anchor_phc + total_within + total_frag
    ratio = total_frag / denom if denom > 0 else 0.0
    return anchor_phc, total_frag, ratio


def detect_multi_dim_overlap(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    *,
    fd_rules: Mapping[str, Sequence[str]] | None = None,
    min_fragmentation_ratio: float = 0.15,
) -> OverlapReport:
    """检测输入宽表是否具有“多维部分重叠”特征，决定是否启用逐行 ``field_order``。

    判据说明：
      1. 计算给定固定列序首列 ``cols[0]`` 下的跨桶碎片化占比 ``fragmentation_ratio``；
      2. 同时以表统计推荐的最佳单列作为最优锚点，计算 ``best_anchor_fragmentation_ratio``：
         * 若连最优固定锚点下碎片化占比仍 ``>= min_fragmentation_ratio``，说明表存在
           论文 Fig. 1b 型**多维部分重叠**，任何固定列序都有显著损失，建议开启 ``field_order``；
         * 若最优固定锚点下碎片化占比极低（星型/层级宽表），但给定 ``cols[0]`` 严重失配
           （例如把高基数文本列误放第 0 位导致 ``fragmentation_ratio >= min_fragmentation_ratio``），
           同样允许启用 ``field_order`` 以修正列序；
         * 若两者均低于阈值，说明当前固定列序已能完整捕获共享前缀，应保持 ``field_order=None``。
    """
    unique_cols = tuple(dict.fromkeys(cols))
    n = len(rows)
    if n <= 1 or len(unique_cols) <= 1:
        return OverlapReport(
            anchor_col=unique_cols[0] if unique_cols else None,
            best_anchor_col=unique_cols[0] if unique_cols else None,
            anchor_phc=0,
            fragmented_phc=0,
            fragmentation_ratio=0.0,
            best_anchor_fragmentation_ratio=0.0,
            has_multi_dim_overlap=False,
            should_enable=False,
            reason="行数或列数不足（<=1），无需动态列重排",
        )

    col_values: dict[str, list[str]] = {
        c: [cell_to_str(row.get(c)) for row in rows] for c in unique_cols
    }

    # 全表只有 1 个常数值的列不会切分任何行，先剔除以避免掩盖后续列间的多维重叠
    non_const_cols = [c for c in unique_cols if len(set(col_values[c])) > 1]
    if len(non_const_cols) <= 1:
        return OverlapReport(
            anchor_col=unique_cols[0],
            best_anchor_col=unique_cols[0],
            anchor_phc=0,
            fragmented_phc=0,
            fragmentation_ratio=0.0,
            best_anchor_fragmentation_ratio=0.0,
            has_multi_dim_overlap=False,
            should_enable=False,
            reason="非常数列不足 2 列，固定列序已最优，无需动态列重排",
        )

    # 给定固定列序的第一个非常数列作为锚点，计算跨桶碎片化
    given_anchor = non_const_cols[0]
    other_given = [c for c in non_const_cols if c != given_anchor]
    anchor_phc, frag_phc, frag_ratio = _fragmented_phc_under_anchor(
        col_values[given_anchor], other_given, col_values
    )

    # 在所有具备重复收益的非常数列中，找能使跨桶碎片化最小的“最优固定首列”（对应星型表的根层级列）
    single_phcs = {c: _exact_single_col_phc(col_values[c]) for c in non_const_cols}
    reusable_cols = [c for c in non_const_cols if single_phcs[c] > 0]
    if not reusable_cols:
        return OverlapReport(
            anchor_col=given_anchor,
            best_anchor_col=given_anchor,
            anchor_phc=0,
            fragmented_phc=0,
            fragmentation_ratio=0.0,
            best_anchor_fragmentation_ratio=0.0,
            has_multi_dim_overlap=False,
            should_enable=False,
            reason="所有非常数列均无重复取值，不存在可复用的前缀",
        )

    best_anchor = given_anchor
    best_ratio = frag_ratio
    for cand in reusable_cols:
        others = [c for c in non_const_cols if c != cand]
        _, _, r = _fragmented_phc_under_anchor(col_values[cand], others, col_values)
        if r < best_ratio:
            best_ratio = r
            best_anchor = cand

    has_overlap = best_ratio >= min_fragmentation_ratio
    if has_overlap:
        should_enable = True
        reason = (
            f"检测到多维部分重叠（即便以最优首列 {best_anchor!r} 固定排序，"
            f"仍有 {best_ratio:.1%} >= {min_fragmentation_ratio:.0%} 的跨列共享收益被打散），"
            "建议开启逐行 field_order"
        )
    elif frag_ratio >= min_fragmentation_ratio:
        should_enable = True
        reason = (
            f"当前固定首列 {given_anchor!r} 打散了 {frag_ratio:.1%} 的共享收益"
            f"（最优首列应为 {best_anchor!r}，碎片化仅 {best_ratio:.1%}），"
            "允许通过 field_order 纠偏"
        )
    else:
        should_enable = False
        reason = (
            f"星型/层级兼容结构（当前首列 {given_anchor!r} 跨列打散率仅 {frag_ratio:.1%} "
            f"< {min_fragmentation_ratio:.0%}），固定列序已足够，不建议开启 field_order"
        )

    return OverlapReport(
        anchor_col=given_anchor,
        best_anchor_col=best_anchor,
        anchor_phc=anchor_phc,
        fragmented_phc=frag_phc,
        fragmentation_ratio=round(frag_ratio, 4),
        best_anchor_fragmentation_ratio=round(best_ratio, 4),
        has_multi_dim_overlap=has_overlap,
        should_enable=should_enable,
        reason=reason,
    )

