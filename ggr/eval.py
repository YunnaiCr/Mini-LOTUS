"""GGR 离线效果评估与消融对比脚本（成员 B，无 GPU 可运行）。

功能
----
对比以下策略在理论前缀复用率（PHR）、论文平方加权前缀命中数（PHC）、
MockEngine 模拟缓存命中率以及 Solver 耗时上的差异：
  1. Original（原始行序 + 默认列序）
  2. Random（随机打乱行序）
  3. Baseline（A 提供的 ``sort_by_context`` 字典序基线）
  4. GGR-Fixed（阶段一固定列序模式，``field_order=None``）
  5. GGR-Full（完整 MLSys 2025 Algorithm 1，逐行动态列序 + FD 合并）

用法
----
::

    # 直接运行内置两个典型场景（电商 Join 宽表 + 论文 Figure 1b 交叉共享场景）
    python -m ggr.eval

    # 在真实宽表 parquet / csv 上做特征统计与对比
    python -m ggr.eval --data path/to/wide.parquet --limit 1000 \
        --cols main_category,store,categories,parent_asin,review_text --text-col review_text
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from baselines.reorder_baseline import sort_by_context
from engine.mock import MockEngine
from ggr.reorder import compute_phc, ggr_reorder
from ggr.stats import (
    analyze_table,
    discover_fd_rules,
    recommend_column_order,
)
from interfaces import PromptSpec, ReorderPlan
from ops.prompts import PrefixStats, build_prompts
from ops.sem_filter import FILTER_SCHEMA, make_filter_spec

__all__ = [
    "StrategyResult",
    "evaluate_strategies",
    "make_ecommerce_dataset",
    "make_cross_group_dataset",
    "format_report",
]


@dataclass(frozen=True)
class StrategyResult:
    """单个重排策略的离线评测指标。"""

    name: str
    n_rows: int
    solver_ms: float
    phc: int
    phr_total: float
    mean_prefix_chars: float
    extra_shared_chars: float
    mock_prompt_tokens: int
    mock_cached_tokens: int
    mock_new_tokens: int
    mock_cache_hit_rate: float


def make_ecommerce_dataset(
    n_rows: int = 400,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], PromptSpec, dict[str, list[str]]]:
    """合成电商多表 Join 宽表（模拟 Amazon Products / Video Games 场景）。

    特点：
      * 具备真实的多表 Join 函数依赖：
        ``parent_asin -> [main_category, store, categories, product_desc]``；
      * 原始行序按时间随机混排，前缀复用很差；
      * ``product_desc`` 是商品共享的长文本描述（~180 字符），属于高价值前缀字段；
      * ``review_text`` 是每行不同的用户评论（高基数变量列）。
    """
    rng = random.Random(seed)
    categories_pool = [
        ("Video Games", "Action|RPG|Console"),
        ("Video Games", "Accessory|Controller|PC"),
        ("Electronics", "Audio|Headphones|Wireless"),
        ("Electronics", "Keyboard|Mechanical|Office"),
    ]
    stores = [f"OfficialStore_{i:02d}" for i in range(1, 9)]

    # 20 个商品实体（每个商品有固定的类目、店铺和长描述）
    products: list[dict[str, str]] = []
    for pid in range(1, 21):
        main_cat, cat_path = categories_pool[pid % len(categories_pool)]
        store = stores[pid % len(stores)]
        desc = (
            f"商品SKU-{pid:03d} 官方旗舰版，适用于{main_cat}核心场景，"
            f"支持多设备兼容与三年质保服务，采用低延迟主控芯片与高耐久机身工艺，"
            f"内含完整配件与中文说明书，由{store}提供原厂售后支持。"
        )
        products.append(
            {
                "parent_asin": f"B00PROD{pid:04d}",
                "main_category": main_cat,
                "store": store,
                "categories": cat_path,
                "product_desc": desc,
            }
        )

    # 模拟长尾热度分布（Zipf-like：热门商品评论多，冷门商品评论少）
    weights = [1.0 / (i + 1) ** 0.8 for i in range(len(products))]
    complaints = [
        "物流太慢等了一周才到，包装还破损了。",
        "音质和做工都很一般，完全不值这个价钱。",
        "用了三天就断连，客服态度敷衍，准备退货。",
        "整体体验非常棒，性价比高，配送也很快！",
        "手感扎实，续航给力，已经推荐给朋友购买。",
        "说明书不太清楚，但实际使用下来还算稳定。",
    ]

    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        prod = rng.choices(products, weights=weights, k=1)[0]
        row = dict(prod)
        row["review_text"] = (
            f"[评论#{i:04d}] {complaints[i % len(complaints)]} "
            f"补充细节：订单尾号{rng.randint(1000, 9999)}，使用天数{rng.randint(1, 60)}天。"
        )
        rows.append(row)

    # 故意把默认模板列序设为与常见数据库表结构一致但并非最优的顺序
    spec = make_filter_spec(
        "这条评论是否在表达负面评价（对商品或服务的整体不满）",
        text_col="review_text",
        context_cols=("main_category", "store", "categories", "parent_asin", "product_desc"),
    )
    fd_rules = {
        "parent_asin": ["main_category", "store", "categories", "product_desc"],
    }
    return rows, spec, fd_rules


def make_cross_group_dataset(
    group_size: int = 40,
    seed: int = 7,
) -> tuple[list[dict[str, Any]], PromptSpec, dict[str, list[str]]]:
    """合成非重叠多维共享宽表（复现论文 Figure 1b & RAG 多上下文场景）。

    3 个上下文列 ``ctx_1 / ctx_2 / ctx_3`` 各自包含 3 个高频共享长段落块，
    且不同列的共享块落在不同行子集上（非重叠）。
    根据论文 Section 3.2 定理：任何固定列序最多只能捕获其中 1 列的共享块，
    而 GGR 的逐行动态列重排能同时捕获所有 3 列的共享块（~3× 提升）。
    """
    rng = random.Random(seed)
    n_groups_per_col = 3
    rows: list[dict[str, Any]] = []
    uid = 0

    for target_col in range(3):
        for g in range(n_groups_per_col):
            shared_doc = (
                f"[知识库文档-维度{target_col + 1}-主题{g + 1}] "
                + ("该段落为多条查询共同检索到的背景证据文本，包含核心实体定义、时间线与事实依据。" * 4)
            )
            for _ in range(group_size):
                uid += 1
                row: dict[str, Any] = {
                    "ctx_1": f"独立证据A-{uid:05d}-随机片段{rng.randint(100, 999)}",
                    "ctx_2": f"独立证据B-{uid:05d}-随机片段{rng.randint(100, 999)}",
                    "ctx_3": f"独立证据C-{uid:05d}-随机片段{rng.randint(100, 999)}",
                    "question": f"问题#{uid:05d}：请判断上述证据是否支持该陈述？",
                }
                row[f"ctx_{target_col + 1}"] = shared_doc
                rows.append(row)

    rng.shuffle(rows)
    spec = make_filter_spec(
        "给定上下文证据是否支持问题中的陈述",
        text_col="question",
        context_cols=("ctx_1", "ctx_2", "ctx_3"),
    )
    return rows, spec, {}


def _eval_one(
    name: str,
    rows: Sequence[Mapping[str, Any]],
    spec: PromptSpec,
    plan_fn: Callable[[], ReorderPlan | None],
) -> StrategyResult:
    cols = spec.default_order()

    t0 = time.perf_counter()
    plan = plan_fn()
    solver_ms = (time.perf_counter() - t0) * 1000.0

    prompts = build_prompts(rows, spec, plan)
    ps = PrefixStats()
    ps.add_many(prompts)

    head_len = len(spec.head) + len(spec.newline)
    mean_prefix = ps.total_prefix / max(ps.pairs, 1)
    extra_shared = max(mean_prefix - head_len, 0.0)

    phc = compute_phc(rows, cols, plan, length_mode="value")

    engine = MockEngine(latency_ms=0.0, simulate_cache=True)
    gen_results = engine.generate(prompts, FILTER_SCHEMA)
    prompt_tokens = sum(r.prompt_tokens for r in gen_results)
    cached_tokens = sum(r.cached_tokens for r in gen_results)
    new_tokens = sum(r.new_tokens for r in gen_results)
    mock_hit_rate = cached_tokens / prompt_tokens if prompt_tokens else 0.0

    return StrategyResult(
        name=name,
        n_rows=len(rows),
        solver_ms=round(solver_ms, 2),
        phc=phc,
        phr_total=round(ps.hit_rate, 4),
        mean_prefix_chars=round(mean_prefix, 1),
        extra_shared_chars=round(extra_shared, 1),
        mock_prompt_tokens=prompt_tokens,
        mock_cached_tokens=cached_tokens,
        mock_new_tokens=new_tokens,
        mock_cache_hit_rate=round(mock_hit_rate, 4),
    )


def evaluate_strategies(
    rows: Sequence[Mapping[str, Any]],
    spec: PromptSpec,
    *,
    fd_rules: Mapping[str, Sequence[str]] | None = None,
    seed: int = 42,
    max_row_depth: int | None = None,
    max_col_depth: int | None = 2,
) -> list[StrategyResult]:
    """在同一宽表上对比 5 种调度策略并返回评测结果列表。"""
    cols = list(spec.default_order())
    n = len(rows)

    rng = random.Random(seed)
    rand_order = list(range(n))
    rng.shuffle(rand_order)
    rand_plan = ReorderPlan(row_order=tuple(rand_order))

    strategies: list[tuple[str, Callable[[], ReorderPlan | None]]] = [
        ("Original (原始顺序)", lambda: None),
        ("Random (随机打乱)", lambda: rand_plan),
        ("Baseline (sort_by_context)", lambda: sort_by_context(rows, cols, fd_rules)),
        (
            "GGR-Fixed (阶段一固定列序)",
            lambda: ggr_reorder(rows, cols, fd_rules, enable_field_reorder=False),
        ),
        (
            "GGR-Full (论文动态列序+FD)",
            lambda: ggr_reorder(
                rows,
                cols,
                fd_rules,
                enable_field_reorder=True,
                auto_discover_fd=(fd_rules is None),
                max_row_depth=max_row_depth,
                max_col_depth=max_col_depth,
            ),
        ),
    ]

    return [_eval_one(name, rows, spec, fn) for name, fn in strategies]


def format_report(
    title: str,
    rows: Sequence[Mapping[str, Any]],
    spec: PromptSpec,
    results: Sequence[StrategyResult],
    *,
    fd_rules: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """将表特征统计、FD 信息与策略对比格式化为易读的 Markdown / 控制台报告。"""
    cols = list(spec.default_order())
    stats = analyze_table(rows, cols)
    auto_fd = discover_fd_rules(rows, cols)
    rec_cols = recommend_column_order(rows, cols, fd_rules=fd_rules or auto_fd)

    lines: list[str] = []
    lines.append("=" * 96)
    lines.append(f"场景：{title}  （行数={len(rows)}，列数={len(cols)}）")
    lines.append("=" * 96)

    lines.append("\n[1] 表特征统计")
    lines.append(f"{'列名':<18} {'基数(nunique)':>14} {'唯一率':>9} {'平均长度':>10} {'预期收益分':>16}")
    lines.append("-" * 72)
    for s in stats:
        lines.append(
            f"{s.name:<18} {s.cardinality:>14d} {s.uniqueness_ratio:>8.1%} "
            f"{s.avg_len:>10.1f} {s.estimated_hit_score:>16,.0f}"
        )
    lines.append(f"  显式 FD 规则 : {dict(fd_rules) if fd_rules else '{}'}")
    lines.append(f"  自动发现 FD  : {auto_fd}")
    lines.append(f"  推荐全局列序 : {rec_cols}")

    lines.append("\n[2] 重排策略对比")
    header = (
        f"{'策略':<28} {'Solver(ms)':>10} {'PHC(式2)':>14} "
        f"{'PHR(字符)':>10} {'额外共享(字)':>12} {'Mock命中率':>10} {'Mock新算Tok':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for r in results:
        lines.append(
            f"{r.name:<28} {r.solver_ms:>10.2f} {r.phc:>14,d} "
            f"{r.phr_total:>9.1%} {r.extra_shared_chars:>12.1f} "
            f"{r.mock_cache_hit_rate:>9.1%} {r.mock_new_tokens:>12,d}"
        )

    orig = results[0]
    full = results[-1]
    if orig.phc > 0:
        phc_gain = f"{full.phc / orig.phc:.2f}x"
    else:
        phc_gain = "∞ (基线为 0)"
    tok_drop = (
        (orig.mock_new_tokens - full.mock_new_tokens) / orig.mock_new_tokens
        if orig.mock_new_tokens
        else 0.0
    )
    lines.append(
        f"\n摘要：GGR-Full 相对原始顺序 → PHC 提升 {phc_gain}，"
        f"MockEngine 新算 Prefill Token 降低 {tok_drop:.1%}，"
        f"Solver 耗时仅 {full.solver_ms:.2f} ms。"
    )
    return "\n".join(lines)


def _load_external_data(
    path: str,
    limit: int,
    cols: Sequence[str],
    text_col: str,
) -> tuple[list[dict[str, Any]], PromptSpec]:
    import pandas as pd

    p = Path(path).expanduser()
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p).head(limit)
    else:
        df = pd.read_parquet(p).head(limit)

    valid_cols = [c for c in cols if c in df.columns]
    if text_col not in valid_cols and text_col in df.columns:
        valid_cols.append(text_col)
    context_cols = tuple(c for c in valid_cols if c != text_col)
    rows = df[valid_cols].to_dict("records")
    spec = make_filter_spec(
        "这条记录是否满足目标分析条件",
        text_col=text_col,
        context_cols=context_cols,
    )
    return rows, spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GGR 离线前缀复用与消融对比脚本")
    parser.add_argument("--data", help="可选：真实宽表 parquet/csv 路径")
    parser.add_argument("--limit", type=int, default=400, help="评测行数上限")
    parser.add_argument(
        "--cols",
        default="main_category,store,categories,parent_asin,review_text",
        help="逗号分隔的参与列（仅 --data 模式生效）",
    )
    parser.add_argument("--text-col", default="review_text", help="高基数文本列名")
    parser.add_argument("--json-out", help="可选：将对比指标导出为 JSON 文件")
    args = parser.parse_args(argv)

    all_records: dict[str, Any] = {}

    if args.data:
        col_list = [c.strip() for c in args.cols.split(",") if c.strip()]
        rows, spec = _load_external_data(args.data, args.limit, col_list, args.text_col)
        results = evaluate_strategies(rows, spec, fd_rules=None)
        print(format_report(f"真实宽表 ({args.data})", rows, spec, results))
        all_records["external"] = [asdict(r) for r in results]
    else:
        rows1, spec1, fd1 = make_ecommerce_dataset(n_rows=args.limit)
        res1 = evaluate_strategies(rows1, spec1, fd_rules=fd1)
        print(
            format_report(
                "电商多表 Join 宽表（Amazon Products 风格）",
                rows1,
                spec1,
                res1,
                fd_rules=fd1,
            )
        )
        print()

        rows2, spec2, fd2 = make_cross_group_dataset(group_size=max(args.limit // 9, 10))
        res2 = evaluate_strategies(rows2, spec2, fd_rules=fd2)
        print(
            format_report(
                "非重叠多维共享宽表（复现论文 Figure 1b / RAG）",
                rows2,
                spec2,
                res2,
                fd_rules=fd2,
            )
        )
        all_records["ecommerce_join"] = [asdict(r) for r in res1]
        all_records["cross_group_fig1b"] = [asdict(r) for r in res2]

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(all_records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n评测结果已写入：{out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
