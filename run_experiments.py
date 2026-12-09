"""Exp1–4 一键运行（A10）。

四个配置（每次只加一个变量）::

    Exp1  关缓存 + 不重排 + 不级联     ← 需要 --disable-radix-cache 的服务
    Exp2  开缓存 + 不重排 + 不级联
    Exp3  开缓存 + 重排   + 不级联
    Exp4  开缓存 + 重排   + 级联

用法::

    # 离线自测（MockEngine，秒出）
    python run_experiments.py --exp 2 --mock --limit 50

    # 真实引擎
    python run_experiments.py --exp 3 --data ~/yn_workspace/data/amazon-vg/wide.parquet \
        --limit 400 --concurrency 8 --out results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from baselines.reorder_baseline import sort_by_context
from baselines.router_baseline import keyword_router
from cascade import CascadeRouter, MockScorer, SmallLLMScorer
from engine.client import SGLangClient, SGLangConfig
from engine.metrics import RecordingEngine, RunMetrics, Timer
from engine.mock import MockEngine
from ggr import ggr_reorder, ggr_reorder_full
from ops.sem_filter import make_filter_spec, sem_filter

ROUTERS = ("cascade", "keyword", "mock")

REORDERERS = {"ggr": ggr_reorder, "ggr-full": ggr_reorder_full, "baseline": sort_by_context}

DEFAULT_PREDICATE = "这条评论是否在表达负面评价（对商品或服务的整体不满）"

EXPERIMENTS: dict[int, dict[str, Any]] = {
    1: {
        "name": "Exp1 baseline",
        "use_ggr": False,
        "use_cascade": False,
        "flush_cache": False,
        "note": "需用 --disable-radix-cache 启动的服务",
    },
    2: {
        "name": "Exp2 +SGLang cache",
        "use_ggr": False,
        "use_cascade": False,
        "flush_cache": True,
        "note": "开缓存、原始顺序",
    },
    3: {
        "name": "Exp3 +GGR reorder",
        "use_ggr": True,
        "use_cascade": False,
        "flush_cache": True,
        "note": "GGR 行重排（成员 B，--reorderer baseline 可对照）",
    },
    4: {
        "name": "Exp4 +GGR +Cascade",
        "use_ggr": True,
        "use_cascade": True,
        "flush_cache": True,
        "note": "GGR 行重排 + 代理级联（成员 C，--router keyword 可对照）",
    },
}


def binary_metrics(pred: Sequence[bool], truth: Sequence[bool]) -> dict[str, Any]:
    """二分类指标（positive 类 = 谓词命中）。"""
    tp = sum(1 for p, t in zip(pred, truth) if p and t)
    fp = sum(1 for p, t in zip(pred, truth) if p and not t)
    fn = sum(1 for p, t in zip(pred, truth) if not p and t)
    tn = sum(1 for p, t in zip(pred, truth) if not p and not t)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(pred), 1)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def build_engine(args: argparse.Namespace):
    if args.mock:
        return MockEngine()
    return SGLangClient(
        SGLangConfig(base_url=args.base_url, max_new_tokens=args.max_new_tokens)
    )


def build_router(args: argparse.Namespace, text_col: str):
    """构造级联路由器（C 的模块）。

    ``--router cascade``（默认）用 7B 作代理、``--proxy-url`` 指向代理服务；
    代理与兜底是同一个服务时，节省的只是"送给引擎的请求数"，
    真实部署应把 ``--proxy-url`` 指到更小的模型。
    """
    if args.router == "keyword":
        return keyword_router
    if args.router == "mock":
        return CascadeRouter(scorer=MockScorer(), text_col=text_col)
    scorer = SmallLLMScorer(
        args.proxy_model,
        backend="sglang",
        base_url=args.proxy_url,
        batch_size=16,
        tokenizer_path=args.proxy_tokenizer,
    )
    if args.cascade_config:
        return CascadeRouter.from_config(args.cascade_config, scorer=scorer)
    return CascadeRouter(scorer=scorer, text_col=text_col)


def run(
    exp: int,
    df: Any,
    *,
    engine: Any,
    col: str = "review_text",
    predicate: str = DEFAULT_PREDICATE,
    context_cols: Sequence[str] = (),
    concurrency: int = 8,
    max_new_tokens: int = 16,
    truth_col: str | None = "sentiment",
    truth_value: str = "negative",
    reorderer: str = "ggr",
    router: Any | None = None,
) -> RunMetrics:
    """跑一个实验配置，返回该次的指标。

    Args:
        reorderer: ``"ggr"``（成员 B 的算法）或 ``"baseline"``（朴素排序占位）。
        router: 级联路由器（成员 C 的 ``CascadeRouter`` 或 ``keyword_router`` 基线）；
            Exp4 需要它，其它配置忽略。
    """
    cfg = EXPERIMENTS[exp]
    rec = RecordingEngine(engine)
    if reorderer not in REORDERERS:
        raise ValueError(f"未知的 reorderer: {reorderer!r}，可选 {sorted(REORDERERS)}")
    reorder_fn = REORDERERS[reorderer]
    if cfg["use_cascade"] and router is None:
        raise ValueError("Exp4 需要级联路由器，请用 --router 指定")

    if cfg["flush_cache"] and hasattr(engine, "flush_cache"):
        engine.flush_cache()

    spec = make_filter_spec(predicate, text_col=col, context_cols=tuple(context_cols))
    metrics = RunMetrics(
        name=cfg["name"],
        config={
            "exp": exp,
            "use_ggr": cfg["use_ggr"],
            "use_cascade": cfg["use_cascade"],
            "reorderer": reorderer if cfg["use_ggr"] else None,
            "concurrency": concurrency,
            "max_new_tokens": max_new_tokens,
            "n_rows": len(df),
            "predicate": predicate,
            "truth_col": truth_col,
            "truth_value": truth_value,
            "truth_caveat": (
                "accuracy/precision/recall/F1 均相对数据列 "
                f"{truth_col!r} == {truth_value!r} 计算，"
                "不等价于人工标注准确率；若该列由星级等廉价代理派生，"
                "跨模型比较会被标签噪声影响。"
            ),
        },
    )

    with Timer() as timer:
        mask = sem_filter(
            df, col, predicate,
            spec=spec,
            engine=rec,
            use_ggr=cfg["use_ggr"],
            reorderer=reorder_fn if cfg["use_ggr"] else None,
            use_cascade=cfg["use_cascade"],
            router=router,
            concurrency=concurrency,
            max_new_tokens=max_new_tokens,
            return_mask=True,
        )

    metrics.wall_s = timer.elapsed
    metrics.n_rows = len(df)
    metrics.add(rec.results)

    # 级联路由统计（C 的 CascadeRouter 会记录 last_stats）
    stats = getattr(router, "last_stats", None)
    if cfg["use_cascade"] and stats is not None:
        metrics.config["router"] = getattr(router, "name", type(router).__name__)
        metrics.config["route"] = stats.to_dict()

    if truth_col and truth_col in getattr(df, "columns", []):
        truth = [bool(v) for v in df[truth_col].eq(truth_value).tolist()]
        metrics.accuracy = binary_metrics([bool(v) for v in mask.tolist()], truth)

    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exp1–4 一键运行")
    parser.add_argument("--exp", type=int, choices=sorted(EXPERIMENTS), default=None)
    parser.add_argument("--data", help="宽表 parquet 路径（--mock 时可不填）")
    parser.add_argument("--mock", action="store_true", help="用 MockEngine 离线自测")
    parser.add_argument("--limit", type=int, default=400, help="取前 N 行")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--col", default="review_text")
    parser.add_argument("--predicate", default=DEFAULT_PREDICATE)
    parser.add_argument("--context-cols", default="main_category,store,categories")
    parser.add_argument("--truth-col", default="sentiment")
    parser.add_argument("--truth-value", default="negative")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--reorderer", choices=sorted(REORDERERS), default="ggr",
                        help="Exp3/4 使用的重排器：ggr（成员 B）或 baseline（朴素排序）")
    parser.add_argument("--router", choices=ROUTERS, default="cascade",
                        help="Exp4 使用的级联路由器：cascade（成员 C）/keyword（基线）/mock")
    parser.add_argument("--proxy-url", default="http://127.0.0.1:30000",
                        help="代理模型服务地址；与 --base-url 相同则代理即兜底模型")
    parser.add_argument("--proxy-model", default="Qwen2.5-7B-Instruct",
                        help="代理模型名（仅用于日志/配置记录）")
    parser.add_argument("--proxy-tokenizer", default=None,
                        help="代理模型的 tokenizer.json（SGLang 的 logprob 无 token 文本，需按 id 匹配）")
    parser.add_argument("--cascade-config", default=None,
                        help="校准后的阈值 JSON（C 的 save_config 产物）")
    parser.add_argument("--out", default="results.jsonl", help="JSONL 输出路径")
    parser.add_argument("--list", action="store_true", help="只列出四个实验配置")
    args = parser.parse_args(argv)

    if args.list:
        for k, v in EXPERIMENTS.items():
            print(f"Exp{k}: {v['name']:<24} ggr={v['use_ggr']!s:<5} "
                  f"cascade={v['use_cascade']!s:<5} {v['note']}")
        return 0

    if args.exp is None:
        parser.error("必须指定 --exp（或先用 --list 看配置）")

    import pandas as pd  # 延迟导入

    if args.mock:
        rows = [
            {"parent_asin": f"P{i % 5:02d}", "main_category": "数码" if i % 2 else "家居",
             "store": f"S{i % 3}", "categories": "C1|C2",
             "review_text": ("logistics was terrible " if i % 4 == 0 else "great product ") * 20,
             "sentiment": "negative" if i % 4 == 0 else "positive"}
            for i in range(args.limit)
        ]
        df = pd.DataFrame(rows)
    else:
        if not args.data:
            parser.error("非 --mock 模式必须提供 --data")
        path = Path(args.data).expanduser()
        df = pd.read_parquet(path).head(args.limit)

    context_cols = tuple(c for c in args.context_cols.split(",") if c)
    if not args.mock:
        context_cols = tuple(c for c in context_cols if c in df.columns)

    engine = build_engine(args)
    if not args.mock and not engine.health():
        print(f"服务不可用：{args.base_url}")
        return 1

    router = None
    if EXPERIMENTS[args.exp]["use_cascade"]:
        router = build_router(args, args.col)
        print(f"级联路由器：{args.router}（代理 {args.proxy_url}）", file=sys.stderr)

    metrics = run(
        args.exp, df,
        engine=engine,
        col=args.col,
        predicate=args.predicate,
        context_cols=context_cols,
        concurrency=args.concurrency,
        max_new_tokens=args.max_new_tokens,
        truth_col=args.truth_col,
        truth_value=args.truth_value,
        reorderer=args.reorderer,
        router=router,
    )
    record = metrics.to_dict()
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        metrics.write(args.out)
        print(f"\n已追加到 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


