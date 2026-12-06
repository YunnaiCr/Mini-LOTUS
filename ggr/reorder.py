"""GGR（Greedy Group Recursion）数据重排算法核心实现（成员 B）。

理论依据
--------
复现 UC Berkeley MLSys 2025 论文：
*Optimizing LLM Queries in Relational Data Analytics Workloads* (arXiv:2403.05821v2)

核心机制
--------
1. **PHC 目标函数（式 1–2）**：连续且精确匹配的单元格前缀，按长度平方加权，
   刻画 Transformer prefill 阶段 $O(L^2)$ 的计算节省；
2. **GGR 贪心分组递归（Algorithm 1）**：每步贪心选取 `HITCOUNT` 最大的
   ``(值 v, 列 c)`` 及其函数依赖列 ``inferred_cols``，将表拆分为：
   * ``T_B = T[R_v, cols \\ b_cols]``（含 ``v`` 的行，前置 ``b_cols`` 后递归其余列）
   * ``T_A = T[rows \\ R_v, cols]``（不含 ``v`` 的其余行，迭代继续分组）
   （注：原论文 Algorithm 1 第 29 行存在 ``L_A`` / ``L_B`` 互换的印刷笔误，
   本实现严格对照论文 Figure 2 修正，并将 ``T_A`` 尾递归改为迭代循环以杜绝深栈风险。）
3. **函数依赖剪枝（Section 4.2.1）**：利用 ``fd_rules`` 传递闭包，将决定列与其
   在当前组内取值一致的依赖列一并前置，减少搜索维度；
4. **表统计早停与兜底（Section 4.2.2 & 6.5）**：支持行/列递归深度上限与
   ``HITCOUNT`` 阈值早停；早停后按子表统计信息确定固定列序并分组排序；
5. **双模式无缝兼容仓库契约**：
   * 第一阶段默认 ``enable_field_reorder=False``：返回 ``field_order=None``，
     严格遵守 ``docs/接口说明.md`` 阶段一约定，针对固定列序做前缀树分组与高收益组优先调度；
   * 完整论文模式 ``enable_field_reorder=True``：输出逐行动态 ``field_order``，
     完整释放 MLSys 2025 论文的逐行字段重排能力，与 ``ops/prompts.py`` 无缝衔接。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

from interfaces import ReorderPlan, validate_reorder_plan
from ggr.stats import (
    cell_to_str,
    detect_multi_dim_overlap,
    discover_fd_rules,
    expand_fd_rules,
)

__all__ = [
    "ggr_reorder",
    "ggr_reorder_auto",
    "ggr_reorder_full",
    "make_ggr_reorderer",
    "compute_phc",
]


def _build_matrices(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    *,
    length_mode: str = "value",
    sep_len: int = 1,
) -> tuple[dict[str, list[str]], dict[str, list[int]]]:
    """预提取字符串矩阵与长度平方矩阵（只读，绝不修改 rows）。"""
    if length_mode not in ("value", "kv"):
        raise ValueError(f"不支持的 length_mode: {length_mode!r}，应为 'value' 或 'kv'")

    vals: dict[str, list[str]] = {}
    lens_sq: dict[str, list[int]] = {}
    for c in cols:
        c_vals: list[str] = []
        c_lens_sq: list[int] = []
        prefix_extra = len(c) + sep_len if length_mode == "kv" else 0
        for row in rows:
            s = cell_to_str(row.get(c))
            c_vals.append(s)
            length = len(s) + prefix_extra
            c_lens_sq.append(length * length)
        vals[c] = c_vals
        lens_sq[c] = c_lens_sq
    return vals, lens_sq


def _fixed_order_trie_sort(
    row_ids: list[int],
    cols: Sequence[str],
    col_idx: int,
    vals: Mapping[str, list[str]],
    lens_sq: Mapping[str, list[int]],
    fd_closure: Mapping[str, tuple[str, ...]],
    bound_cols: set[str],
) -> list[int]:
    """固定列序下的最优前缀分组排序（高前缀收益组优先）。

    严格按 ``cols[col_idx:]`` 逐层聚桶，保证任何共享相同前缀的行 100% 连续；
    在同一层内按 GGR 的 HITCOUNT 收益降序排列各桶（大收益/长前缀组优先），
    优化 RadixAttention / LRU 缓存局部性，时间复杂度 O(n * m)。
    """
    if len(row_ids) <= 1 or col_idx >= len(cols):
        return row_ids

    col = cols[col_idx]
    # 若该列已被前序列通过严格 FD 决定，在当前桶内理论同值，可直接验证并跳过冗余分桶
    c_vals = vals[col]
    c_lens_sq = lens_sq[col]

    if col in bound_cols:
        first_v = c_vals[row_ids[0]]
        if all(c_vals[r] == first_v for r in row_ids[1:]):
            return _fixed_order_trie_sort(
                row_ids, cols, col_idx + 1, vals, lens_sq, fd_closure, bound_cols
            )

    buckets: dict[str, list[int]] = defaultdict(list)
    for r in row_ids:
        buckets[c_vals[r]].append(r)

    # 若当前列所有值全不重复（唯一列），固定列序下后续列无法形成前缀复用，保持原相对顺序即可
    if len(buckets) == len(row_ids):
        return row_ids

    # 桶排序键：HITCOUNT 收益降序 → 桶大小降序 → 桶内最小原行号升序（保证确定性）
    def bucket_sort_key(bucket: list[int]) -> tuple[int, int, int]:
        size = len(bucket)
        hc = c_lens_sq[bucket[0]] * (size - 1) if size > 1 else 0
        return (-hc, -size, bucket[0])

    ordered_buckets = sorted(buckets.values(), key=bucket_sort_key)

    next_bound = bound_cols
    inferred = fd_closure.get(col)
    if inferred:
        next_bound = bound_cols | set(inferred)

    result: list[int] = []
    for bucket in ordered_buckets:
        if len(bucket) <= 1:
            result.extend(bucket)
        else:
            result.extend(
                _fixed_order_trie_sort(
                    bucket, cols, col_idx + 1, vals, lens_sq, fd_closure, next_bound
                )
            )
    return result


def _fallback_column_order_for_subtable(
    row_ids: Sequence[int],
    rem_cols: Sequence[str],
    vals: Mapping[str, list[str]],
    lens_sq: Mapping[str, list[int]],
    fd_closure: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """早停兜底（论文 Section 4.2.2）：用子表统计确定固定列序。"""
    n_sub = len(row_ids)
    if len(rem_cols) <= 1 or n_sub <= 1:
        return tuple(rem_cols)

    rem_set = set(rem_cols)
    orig_pos = {c: i for i, c in enumerate(rem_cols)}

    # 计算子表每列的统计预期贡献：avg(len^2) * (n_sub - cardinality)
    scores: dict[str, float] = {}
    cards: dict[str, int] = {}
    for c in rem_cols:
        c_vals = vals[c]
        c_lsq = lens_sq[c]
        distinct: set[str] = set()
        sum_lsq = 0
        for r in row_ids:
            distinct.add(c_vals[r])
            sum_lsq += c_lsq[r]
        card = len(distinct)
        cards[c] = card
        repeated = max(n_sub - card, 0)
        scores[c] = (sum_lsq / n_sub) * repeated

    remaining = set(rem_set)
    ordered: list[str] = []
    while remaining:
        candidates = [c for c in rem_cols if c in remaining]

        def col_key(c: str) -> tuple[float, int, int]:
            base = scores[c]
            if base <= 0.0:
                return (0.0, -cards[c], -orig_pos[c])
            inferred = [d for d in fd_closure.get(c, ()) if d in remaining]
            bundled = base + sum(scores[d] for d in inferred)
            return (bundled, -cards[c], -orig_pos[c])

        best = max(candidates, key=col_key)
        if scores[best] <= 0.0:
            for c in rem_cols:
                if c in remaining:
                    ordered.append(c)
            break

        # 将 best 与其 FD 依赖列作为一个团块，按子表基数升序排列（低基数放外层以保护跨组边界前缀）
        inferred = [d for d in fd_closure.get(best, ()) if d in remaining]
        bundle = [best, *inferred]
        bundle.sort(key=lambda c: (cards[c], -scores[c], orig_pos[c]))
        for c in bundle:
            ordered.append(c)
            remaining.remove(c)

    return tuple(ordered)


def _fallback_reorder_subtable(
    row_ids: list[int],
    rem_cols: Sequence[str],
    vals: Mapping[str, list[str]],
    lens_sq: Mapping[str, list[int]],
    fd_closure: Mapping[str, tuple[str, ...]],
) -> list[tuple[int, tuple[str, ...]]]:
    """早停后的子表兜底：表统计固定列序 + 前缀树分组排序。"""
    fixed_cols = _fallback_column_order_for_subtable(
        row_ids, rem_cols, vals, lens_sq, fd_closure
    )
    sorted_rows = _fixed_order_trie_sort(
        row_ids, fixed_cols, 0, vals, lens_sq, fd_closure, set()
    )
    return [(r, fixed_cols) for r in sorted_rows]


def _ggr_recursive_dynamic(
    row_ids: list[int],
    rem_cols: tuple[str, ...],
    vals: Mapping[str, list[str]],
    lens_sq: Mapping[str, list[int]],
    fd_closure: Mapping[str, tuple[str, ...]],
    global_cards: Mapping[str, int],
    *,
    col_depth: int,
    max_row_depth: int | None,
    max_col_depth: int | None,
    early_stop_threshold: float | None,
) -> list[tuple[int, tuple[str, ...]]]:
    """完整 GGR 递归分组（Algorithm 1，将行方向尾递归转为迭代以防深栈）。

    返回 ``[(orig_row_idx, local_field_order), ...]``。
    """
    if not row_ids:
        return []
    if len(row_ids) == 1:
        return [(row_ids[0], rem_cols)]
    if not rem_cols:
        return [(r, ()) for r in row_ids]
    if len(rem_cols) == 1:
        c = rem_cols[0]
        sorted_rows = _fixed_order_trie_sort(
            row_ids, rem_cols, 0, vals, lens_sq, fd_closure, set()
        )
        return [(r, (c,)) for r in sorted_rows]

    # 列递归深度达到上限 → 表统计兜底
    if max_col_depth is not None and col_depth >= max_col_depth:
        return _fallback_reorder_subtable(row_ids, rem_cols, vals, lens_sq, fd_closure)

    rem_cols_set = set(rem_cols)
    # 预先筛选每个列在当前剩余列集里的 FD 候选依赖列
    local_fds: dict[str, tuple[str, ...]] = {
        c: tuple(d for d in fd_closure.get(c, ()) if d in rem_cols_set and d != c)
        for c in rem_cols
    }

    output: list[tuple[int, tuple[str, ...]]] = []
    cur_rows = row_ids
    row_depth = 0

    while len(cur_rows) > 1:
        # 行递归深度达到上限 → 剩余行走表统计兜底
        if max_row_depth is not None and row_depth >= max_row_depth:
            output.extend(
                _fallback_reorder_subtable(cur_rows, rem_cols, vals, lens_sq, fd_closure)
            )
            cur_rows = []
            break

        # ---- 扫描当前子表，贪心找 HITCOUNT 最大的 (v, c) ----
        best_hc = 0.0
        best_col_idx = -1
        best_rows: list[int] = []
        best_cols: tuple[str, ...] = ()

        for col_idx, c in enumerate(rem_cols):
            c_vals = vals[c]
            c_lsq = lens_sq[c]
            groups: dict[str, list[int]] = defaultdict(list)
            for r in cur_rows:
                groups[c_vals[r]].append(r)

            inferred_candidates = local_fds[c]

            for r_list in groups.values():
                group_size = len(r_list)
                if group_size <= 1:
                    continue

                # 主列贡献（式 2 平方加权）
                tot_len_sq = float(c_lsq[r_list[0]])
                active_cols: list[str] = [c]

                # 验证并捆绑在当前组内取值一致的函数依赖列（同时兼容严格与近似 FD）
                for dep in inferred_candidates:
                    dep_vals = vals[dep]
                    first_dep = dep_vals[r_list[0]]
                    if all(dep_vals[r] == first_dep for r in r_list[1:]):
                        active_cols.append(dep)
                        tot_len_sq += float(lens_sq[dep][r_list[0]])

                hc = tot_len_sq * (group_size - 1)
                # 确定性平局打破：优先高 HC，其次大组，其次最小原行号，其次原列顺序
                if hc > best_hc or (
                    hc == best_hc
                    and hc > 0.0
                    and (
                        group_size > len(best_rows)
                        or (
                            group_size == len(best_rows)
                            and (
                                r_list[0] < best_rows[0]
                                or (r_list[0] == best_rows[0] and col_idx < best_col_idx)
                            )
                        )
                    )
                ):
                    best_hc = hc
                    best_col_idx = col_idx
                    best_rows = r_list
                    best_cols = tuple(active_cols)

        # 无正收益或低于早停阈值 → 兜底处理剩余行
        if best_hc <= 0.0 or (
            early_stop_threshold is not None and best_hc < early_stop_threshold
        ):
            output.extend(
                _fallback_reorder_subtable(cur_rows, rem_cols, vals, lens_sq, fd_closure)
            )
            cur_rows = []
            break

        # ---- 拆分 T_B（含 b_v 的行，去除 b_cols）与 T_A（剩余行）----
        # 组内捆绑列均为常量，按全局基数升序排列可在不改变组内 PHC 的前提下提升跨组边界命中
        col_orig_pos = {c: i for i, c in enumerate(rem_cols)}
        ordered_best_cols = tuple(
            sorted(best_cols, key=lambda c: (global_cards.get(c, 0), col_orig_pos[c]))
        )
        best_cols_set = set(ordered_best_cols)
        sub_rem_cols = tuple(c for c in rem_cols if c not in best_cols_set)

        sub_b = _ggr_recursive_dynamic(
            best_rows,
            sub_rem_cols,
            vals,
            lens_sq,
            fd_closure,
            global_cards,
            col_depth=col_depth + 1,
            max_row_depth=max_row_depth,
            max_col_depth=max_col_depth,
            early_stop_threshold=early_stop_threshold,
        )
        # 修正论文 Algorithm 1 第 29 行笔误：前置 ordered_best_cols 到 T_B（即 R_v 行）
        for r, sub_fields in sub_b:
            output.append((r, ordered_best_cols + sub_fields))

        in_group_set = set(best_rows)
        cur_rows = [r for r in cur_rows if r not in in_group_set]
        row_depth += 1

    if len(cur_rows) == 1:
        output.append((cur_rows[0], rem_cols))

    return output


def ggr_reorder(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    fd_rules: Mapping[str, Sequence[str]] | None = None,
    *,
    enable_field_reorder: bool = False,
    field_order_mode: str | None = None,
    min_overlap_ratio: float = 0.15,
    min_field_reorder_gain: float = 0.02,
    auto_discover_fd: bool = False,
    max_row_depth: int | None = 4,
    max_col_depth: int | None = 2,
    early_stop_threshold: float | None = None,
    length_mode: str = "value",
) -> ReorderPlan:
    """GGR 数据重排主入口（严格实现 :class:`interfaces.Reorderer` 协议）。

    Args:
        rows: 表行数据（0..n-1，只读不修改）。
        cols: 参与重排的字段名。
        fd_rules: 函数依赖字典，如 ``{"parent_asin": ["categories", "store"]}``。
        enable_field_reorder: 向后兼容的布尔开关；当 ``field_order_mode`` 为 ``None`` 时，
            ``False`` 等价于 ``"off"``（默认，遵守阶段一 ``field_order=None`` 约定），
            ``True`` 等价于 ``"on"``。
        field_order_mode: 逐行字段重排模式，可选：
            * ``"off"``（默认）：阶段一固定列序模式，返回 ``field_order=None``；
            * ``"auto"``：先通过 :func:`ggr.stats.detect_multi_dim_overlap` 检测多维重叠，
              若判定为星型/层级结构直接走固定列序；若检测到多维重叠则跑动态列重排，
              并用 :func:`compute_phc` 对拍，仅当相对固定列序增益达到
              ``min_field_reorder_gain`` 时才启用 ``field_order``，避免星型表劣化；
            * ``"on"``：强制运行完整 MLSys 2025 Algorithm 1 逐行动态列重排（用于消融实验）。
        min_overlap_ratio: ``"auto"`` 模式下触发动态列重排的最小跨列碎片化占比，默认 ``0.15``。
        min_field_reorder_gain: ``"auto"`` 模式下启用 ``field_order`` 所需的最小 PHC 相对增益，
            默认 ``0.02``（即至少提升 2% 才开启，否则安全回退为 ``field_order=None``）。
        auto_discover_fd: 当 ``fd_rules`` 为 ``None`` 时，是否自动从数据中发现严格 FD。
        max_row_depth: 行方向递归（分组）上限（论文 6.5 节默认 4）；``None`` 不限制。
        max_col_depth: 列方向递归上限（论文 6.5 节默认 2）；``None`` 不限制。
        early_stop_threshold: HITCOUNT 早停阈值（论文大表实验用 100_000）；
            默认 ``None`` 表示仅依赖深度与零收益早停，对中小表更友好。
        length_mode: 长度口径，``"value"``（严格按论文单元格值长度）或
            ``"kv"``（含列名与分隔符长度）。

    Returns:
        合法的 :class:`interfaces.ReorderPlan`。
    """
    if field_order_mode is None:
        mode = "on" if enable_field_reorder else "off"
    else:
        if field_order_mode not in ("off", "auto", "on"):
            raise ValueError(
                f"不支持的 field_order_mode: {field_order_mode!r}，应为 'off' / 'auto' / 'on'"
            )
        mode = field_order_mode

    n = len(rows)
    unique_cols = tuple(dict.fromkeys(cols))

    if n == 0:
        return ReorderPlan(
            row_order=(),
            field_order=() if mode == "on" else None,
        )

    if n == 1:
        return ReorderPlan(
            row_order=(0,),
            field_order=(unique_cols,) if mode == "on" else None,
        )

    if not unique_cols:
        return ReorderPlan(
            row_order=tuple(range(n)),
            field_order=tuple(() for _ in range(n)) if mode == "on" else None,
        )

    effective_fd = fd_rules
    if effective_fd is None and auto_discover_fd:
        effective_fd = discover_fd_rules(rows, unique_cols, min_confidence=1.0)

    fd_closure = expand_fd_rules(effective_fd, unique_cols)
    vals, lens_sq = _build_matrices(rows, unique_cols, length_mode=length_mode)
    all_row_ids = list(range(n))

    def _run_fixed() -> ReorderPlan:
        ordered_rows = _fixed_order_trie_sort(
            all_row_ids, unique_cols, 0, vals, lens_sq, fd_closure, set()
        )
        plan = ReorderPlan(row_order=tuple(ordered_rows), field_order=None)
        validate_reorder_plan(plan, n)
        return plan

    def _run_dynamic() -> ReorderPlan:
        global_cards: dict[str, int] = {c: len(set(vals[c])) for c in unique_cols}
        scheduled = _ggr_recursive_dynamic(
            all_row_ids,
            unique_cols,
            vals,
            lens_sq,
            fd_closure,
            global_cards,
            col_depth=0,
            max_row_depth=max_row_depth,
            max_col_depth=max_col_depth,
            early_stop_threshold=early_stop_threshold,
        )
        plan = ReorderPlan(
            row_order=tuple(r for r, _ in scheduled),
            field_order=tuple(f for _, f in scheduled),
        )
        validate_reorder_plan(plan, n)
        return plan

    if mode == "off":
        return _run_fixed()

    if mode == "on":
        return _run_dynamic()

    # mode == "auto": 先查表结构是否具备多维重叠，再以精确 PHC 增益作为防劣化闸门
    report = detect_multi_dim_overlap(
        rows,
        unique_cols,
        fd_rules=effective_fd,
        min_fragmentation_ratio=min_overlap_ratio,
    )
    fixed_plan = _run_fixed()
    if not report.should_enable:
        return fixed_plan

    dynamic_plan = _run_dynamic()
    phc_fixed = compute_phc(rows, unique_cols, fixed_plan, length_mode=length_mode)
    phc_dynamic = compute_phc(rows, unique_cols, dynamic_plan, length_mode=length_mode)
    if phc_fixed == 0:
        return dynamic_plan if phc_dynamic > 0 else fixed_plan
    if phc_dynamic >= phc_fixed * (1.0 + min_field_reorder_gain):
        return dynamic_plan
    return fixed_plan


def ggr_reorder_auto(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    fd_rules: Mapping[str, Sequence[str]] | None = None,
) -> ReorderPlan:
    """快捷入口：带多维重叠判据与防劣化回退的自适应 GGR 重排。

    在星型/层级宽表上自动保持 ``field_order=None``（零劣化）；
    在多维部分重叠表（论文 Fig. 1b）上自动启用逐行 ``field_order``。
    """
    return ggr_reorder(
        rows,
        cols,
        fd_rules,
        field_order_mode="auto",
        auto_discover_fd=True,
    )


def ggr_reorder_full(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    fd_rules: Mapping[str, Sequence[str]] | None = None,
) -> ReorderPlan:
    """快捷入口：强制开启完整 MLSys 2025 GGR（逐行动态列重排 + 自动 FD 发现，论文默认 depth=4/2）。

    注意：在纯星型/层级结构宽表上，强制开启逐行 ``field_order`` 可能因跨商品边界切换
    导致 PHC 略低于最优固定列序；生产/集成场景推荐使用 :func:`ggr_reorder_auto`。
    """
    return ggr_reorder(
        rows,
        cols,
        fd_rules,
        field_order_mode="on",
        auto_discover_fd=True,
    )


def make_ggr_reorderer(
    *,
    fd_rules: Mapping[str, Sequence[str]] | None = None,
    enable_field_reorder: bool = False,
    field_order_mode: str | None = None,
    min_overlap_ratio: float = 0.15,
    min_field_reorder_gain: float = 0.02,
    auto_discover_fd: bool = False,
    max_row_depth: int | None = 4,
    max_col_depth: int | None = 2,
    early_stop_threshold: float | None = None,
    length_mode: str = "value",
) -> Callable[
    [Sequence[Mapping[str, Any]], Sequence[str], Mapping[str, Sequence[str]] | None],
    ReorderPlan,
]:
    """构造可绑定配置的重排器，方便直接传给 ``sem_filter(..., reorderer=...)``。"""

    def _reorder(
        rows: Sequence[Mapping[str, Any]],
        cols: Sequence[str],
        call_fd_rules: Mapping[str, Sequence[str]] | None = None,
    ) -> ReorderPlan:
        merged_fd = call_fd_rules if call_fd_rules is not None else fd_rules
        return ggr_reorder(
            rows,
            cols,
            merged_fd,
            enable_field_reorder=enable_field_reorder,
            field_order_mode=field_order_mode,
            min_overlap_ratio=min_overlap_ratio,
            min_field_reorder_gain=min_field_reorder_gain,
            auto_discover_fd=auto_discover_fd,
            max_row_depth=max_row_depth,
            max_col_depth=max_col_depth,
            early_stop_threshold=early_stop_threshold,
            length_mode=length_mode,
        )

    return _reorder


def compute_phc(
    rows: Sequence[Mapping[str, Any]],
    cols: Sequence[str],
    plan: ReorderPlan | None = None,
    *,
    length_mode: str = "value",
    sep_len: int = 1,
) -> int:
    """严格按 MLSys 2025 论文式 (1)–(2) 计算调度的平方加权前缀命中数（PHC）。

    相邻两条请求 ``pos - 1`` 与 ``pos`` 从第 0 个字段起逐位比对：
    必须**列名与单元格值同时精确一致**（因为 prompt 按 ``列名：值`` 拼装）才算命中，
    遇首个不匹配即止，命中列的贡献为 ``len^2``。

    口径说明（与 :class:`ops.prompts.PrefixStats` 的区别，切勿直接混比）
    ------------------------------------------------------------------
    * 本函数（``compute_phc``）：**论文算法目标口径**——仅统计表格单元格级的连续精确匹配，
      按长度**平方加权**（反映 Transformer prefill 阶段 $O(L^2)$ 理论计算量），
      且**不包含** ``PromptSpec.head`` 固定头，也不允许单元格内部子串部分命中；
    * :class:`ops.prompts.PrefixStats`：**工程字符级前缀复用口径**——对拼装后的完整 Prompt
      字符串做逐字符最长公共前缀统计，采用**线性字符数**且**包含** ``PromptSpec.head``
      固定头，用于估算近似 Token 级的 Prefix Cache 命中率（PHR）。
    """
    n = len(rows)
    if n <= 1:
        return 0

    default_cols = tuple(cols)
    if plan is None:
        row_order = tuple(range(n))
        field_order = None
    else:
        validate_reorder_plan(plan, n)
        row_order = plan.row_order
        field_order = plan.field_order

    def row_tokens(pos: int) -> list[tuple[str, str, int]]:
        r_idx = row_order[pos]
        row = rows[r_idx]
        f_cols = field_order[pos] if field_order is not None else default_cols
        items: list[tuple[str, str, int]] = []
        for c in f_cols:
            s = cell_to_str(row.get(c))
            length = len(s) + (len(c) + sep_len if length_mode == "kv" else 0)
            items.append((c, s, length * length))
        return items

    total_phc = 0
    prev = row_tokens(0)
    for pos in range(1, n):
        cur = row_tokens(pos)
        limit = min(len(prev), len(cur))
        for f in range(limit):
            if cur[f][0] == prev[f][0] and cur[f][1] == prev[f][1]:
                total_phc += cur[f][2]
            else:
                break
        prev = cur

    return total_phc
