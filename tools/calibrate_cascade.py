"""成员 C 阈值校准与权衡曲线一键实验脚本。

功能
----
1. 支持加载成员 D 的标准评测集（``.parquet`` / ``.csv`` / ``.jsonl``），
   或在评测集到位前使用 ``--builtin-sample`` 跑内置 80 条电商评论开发集。
2. 支持切换代理模型（``mock`` / ``reranker`` / ``small-llm`` / ``embedding``），
   缓存分数并输出推理吞吐（rows/s）。
3. 运行三种对比：
   * 成员 A 的 ``keyword_router`` 占位基线
   * 对称单阈值级联（``tau_low = 1 - tau_high``）
   * 非对称双阈值级联（经验最优搜索 + LOTUS Hoeffding 统计保证校准）
4. 可选保存校准配置文件（``--save-config``），并绘制论文级图表（``--plot-dir``）：
   * ``tradeoff_curve.png``：大模型调用比例 vs. F1 / Accuracy 权衡曲线
   * ``score_distribution.png``：正/负样本代理分数分布 + 最优双阈值切分线

用法示例
--------
::

    # 1. 无 GPU 快速自测（内置样本 + MockScorer）
    python tools/calibrate_cascade.py --builtin-sample --scorer mock --plot-dir outputs/cascade_mock

    # 2. RTX 4070 GPU 实测多语言 Cross-Encoder
    python tools/calibrate_cascade.py --builtin-sample --scorer reranker --plot-dir outputs/cascade_reranker --save-config outputs/cascade_config.json

    # 3. 接入成员 D 的正式评测集
    python tools/calibrate_cascade.py --data data/eval_1000.parquet --scorer reranker --max-f1-drop 0.01 --plot-dir outputs/cascade_eval --save-config outputs/cascade_config.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# 确保直接运行 `python tools/calibrate_cascade.py` 时可导入仓库根目录模块
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from baselines.router_baseline import keyword_router
from cascade.calibration import (
    calibrate_lotus_hoeffding,
    calibrate_thresholds,
    compute_binary_metrics,
    cross_validate_calibration,
    sweep_tradeoff_curve,
)
from cascade.router import CascadeRouter
from cascade.sample_data import DEFAULT_PREDICATE, get_builtin_eval_rows
from cascade.scorer import (
    EmbeddingScorer,
    MockScorer,
    ProxyScorer,
    RerankerScorer,
    SmallLLMScorer,
)


def load_eval_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """支持从 .parquet / .csv / .jsonl 加载评测集为 list[dict]。"""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
                    if limit is not None and len(rows) >= limit:
                        break
        return rows
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[:limit] if limit is not None else rows
    if suffix == ".parquet":
        import pandas as pd

        df = pd.read_parquet(path)
        if limit is not None:
            df = df.head(limit)
        return df.to_dict("records")
    raise ValueError(f"不支持的文件格式: {suffix}（请提供 .parquet / .csv / .jsonl）")


def parse_truth_labels(
    rows: Sequence[dict[str, Any]],
    truth_col: str,
    truth_value: str,
) -> list[bool]:
    labels: list[bool] = []
    target = truth_value.strip().lower()
    for row in rows:
        if truth_col not in row:
            raise KeyError(f"数据缺少真值列 '{truth_col}'，现有列: {list(row.keys())}")
        val = row[truth_col]
        if isinstance(val, bool):
            labels.append(val)
        elif isinstance(val, (int, float)) and target in ("1", "true"):
            labels.append(bool(val))
        else:
            labels.append(str(val).strip().lower() == target)
    return labels


def build_scorer(args: argparse.Namespace) -> ProxyScorer:
    if args.scorer == "mock":
        return MockScorer()
    if args.scorer == "reranker":
        return RerankerScorer(
            model_name=args.model or "BAAI/bge-reranker-v2-m3",
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_only,
        )
    if args.scorer == "small-llm":
        return SmallLLMScorer(
            model_name=args.model or "Qwen/Qwen2.5-1.5B-Instruct",
            backend=args.llm_backend,
            base_url=args.base_url,
            device=args.device,
            batch_size=args.batch_size,
            local_files_only=args.local_only,
        )
    if args.scorer == "embedding":
        return EmbeddingScorer(
            model_name=args.model or "BAAI/bge-m3",
            device=args.device,
            batch_size=args.batch_size,
        )
    raise ValueError(f"未知 scorer: {args.scorer}")


def eval_keyword_baseline(
    rows: Sequence[dict[str, Any]],
    labels: Sequence[bool],
    text_col: str,
) -> dict[str, Any]:
    """评估成员 A 的 keyword_router 占位基线（高置信走关键词，其余走 Oracle）。"""
    res = keyword_router(rows, "", 0.7, text_col=text_col)
    pred: list[bool] = []
    for mask_i, val, truth_i in zip(res.confident_mask, res.values, labels):
        if mask_i and isinstance(val, dict) and "match" in val:
            pred.append(bool(val["match"]))
        else:
            pred.append(bool(truth_i))
    m = compute_binary_metrics(pred, labels)
    n = len(rows)
    oracle_rate = len(res.rest_idx) / n if n else 0.0
    return {
        "oracle_call_rate": round(oracle_rate, 4),
        "llm_reduction_rate": round(1.0 - oracle_rate, 4),
        "f1": round(m["f1"], 4),
        "accuracy": round(m["accuracy"], 4),
        "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4),
    }


def save_plots(
    plot_dir: Path,
    *,
    scorer_name: str,
    scores: Sequence[float],
    labels: Sequence[bool],
    dual_curve: Sequence[Any],
    sym_curve: Sequence[Any],
    best_cal: Any,
    kw_baseline: dict[str, Any],
) -> list[Path]:
    """绘制权衡曲线图与分数分布直方图（需要 matplotlib）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    # 兼容 Windows / Linux 常见中文字体，若缺失则回退英文标签
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # ---- 图 1：大模型调用比例 vs. F1 / Accuracy 权衡曲线 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    dx = [p.oracle_call_rate * 100 for p in dual_curve]
    dy_f1 = [p.f1 * 100 for p in dual_curve]
    dy_acc = [p.accuracy * 100 for p in dual_curve]
    sx = [p.oracle_call_rate * 100 for p in sym_curve]
    sy_f1 = [p.f1 * 100 for p in sym_curve]

    ax.plot(dx, dy_f1, marker="o", linewidth=2.2, label="Dual-Threshold Cascade (F1)")
    ax.plot(dx, dy_acc, linestyle="--", marker="s", markersize=4, alpha=0.8,
            label="Dual-Threshold Cascade (Acc)")
    ax.plot(sx, sy_f1, linestyle=":", marker="^", markersize=4, alpha=0.85,
            label="Symmetric Single-Threshold (F1)")

    # 标注关键词基线点
    ax.scatter(
        [kw_baseline["oracle_call_rate"] * 100],
        [kw_baseline["f1"] * 100],
        color="#d62728",
        marker="X",
        s=95,
        zorder=5,
        label=f"Keyword Baseline (call={kw_baseline['oracle_call_rate']*100:.1f}%, F1={kw_baseline['f1']*100:.1f}%)",
    )
    # 标注校准最优点
    ax.scatter(
        [best_cal.point.oracle_call_rate * 100],
        [best_cal.point.f1 * 100],
        color="#2ca02c",
        marker="*",
        s=150,
        zorder=6,
        label=(
            f"Calibrated Point (tau=[{best_cal.tau_low:.2f}, {best_cal.tau_high:.2f}], "
            f"call={best_cal.point.oracle_call_rate*100:.1f}%, F1={best_cal.point.f1*100:.1f}%)"
        ),
    )

    ax.set_xlabel("LLM Oracle Call Rate (%)  [Lower = Faster & Cheaper]")
    ax.set_ylabel("End-to-End Metric (%)")
    ax.set_title(f"Cascade Trade-off Curve ({scorer_name})")
    ax.set_xlim(-2, 102)
    ax.set_ylim(max(0, min(dy_f1 + [kw_baseline["f1"] * 100]) - 8), 102)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    p1 = plot_dir / "tradeoff_curve.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # ---- 图 2：正/负样本代理分数分布 + 双阈值切分线 ----
    pos_scores = [s for s, y in zip(scores, labels) if y]
    neg_scores = [s for s, y in zip(scores, labels) if not y]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
    bins = [i / 20.0 for i in range(21)]
    ax.hist(neg_scores, bins=bins, alpha=0.6, color="#1f77b4", label=f"Negative (match=False, n={len(neg_scores)})")
    ax.hist(pos_scores, bins=bins, alpha=0.6, color="#ff7f0e", label=f"Positive (match=True, n={len(pos_scores)})")
    ax.axvline(best_cal.tau_low, color="#1f77b4", linestyle="--", linewidth=2,
               label=f"tau_low = {best_cal.tau_low:.2f} (<= direct False)")
    ax.axvline(best_cal.tau_high, color="#d62728", linestyle="--", linewidth=2,
               label=f"tau_high = {best_cal.tau_high:.2f} (>= direct True)")
    ax.axvspan(best_cal.tau_low, best_cal.tau_high, color="#aaaaaa", alpha=0.18,
               label="Uncertain Zone -> Route to LLM")

    ax.set_xlabel("Proxy Model Confidence Score")
    ax.set_ylabel("Sample Count")
    ax.set_title(f"Proxy Score Distribution & Dual Thresholds ({scorer_name})")
    ax.set_xlim(0.0, 1.0)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1.28)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0)
    fig.tight_layout()
    p2 = plot_dir / "score_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    return saved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成员 C 级联阈值校准与权衡曲线工具")
    parser.add_argument("--data", type=str, default=None, help="评测集路径 (.parquet/.csv/.jsonl)")
    parser.add_argument("--builtin-sample", action="store_true", help="使用内置 80 条双语电商评论开发集")
    parser.add_argument("--limit", type=int, default=None, help="最多读取前 N 条")
    parser.add_argument("--text-col", default="review_text")
    parser.add_argument("--truth-col", default="sentiment")
    parser.add_argument("--truth-value", default="negative")
    parser.add_argument(
        "--oracle-col",
        default=None,
        help="可选：大模型全量预测列名（如 Exp2 输出）；省略时默认以真值列作 Oracle",
    )
    parser.add_argument("--oracle-value", default="true", help="oracle-col 命中值（布尔列自动识别）")
    parser.add_argument("--cv-folds", type=int, default=5, help="K-Fold 泛化交叉验证折数（0 表示关闭）")
    parser.add_argument("--predicate", default=DEFAULT_PREDICATE)
    parser.add_argument(
        "--scorer",
        choices=("mock", "reranker", "small-llm", "embedding"),
        default="mock",
        help="代理模型类型",
    )
    parser.add_argument("--model", default=None, help="覆盖默认 HuggingFace 模型名称或本地路径")
    parser.add_argument("--llm-backend", choices=("hf", "sglang"), default="hf")
    parser.add_argument("--base-url", default="http://127.0.0.1:30001", help="small-llm sglang 服务地址")
    parser.add_argument("--device", default=None, help="推理设备，如 cuda / cpu（默认自动检测）")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--local-only", action="store_true", help="仅从本地缓存加载模型")
    parser.add_argument("--max-f1-drop", type=float, default=0.02, help="允许的最大 F1 损失（默认 0.02）")
    parser.add_argument("--alpha", type=float, default=0.05, help="LOTUS Hoeffding 目标错误率上界")
    parser.add_argument("--delta", type=float, default=0.05, help="LOTUS Hoeffding 失败概率")
    parser.add_argument("--save-config", type=str, default=None, help="保存校准后的 CascadeRouter 配置 JSON")
    parser.add_argument("--plot-dir", type=str, default=None, help="输出权衡曲线图与分布图的目录")
    parser.add_argument("--out-json", type=str, default=None, help="导出完整实验汇总 JSON")
    args = parser.parse_args(argv)

    if args.builtin_sample:
        rows = get_builtin_eval_rows()
        if args.limit is not None:
            rows = rows[: args.limit]
    elif args.data:
        rows = load_eval_rows(Path(args.data).expanduser(), limit=args.limit)
    else:
        parser.error("请指定 --data <评测集路径> 或 --builtin-sample")

    truth_labels = parse_truth_labels(rows, args.truth_col, args.truth_value)
    oracle_labels = (
        parse_truth_labels(rows, args.oracle_col, args.oracle_value)
        if args.oracle_col
        else truth_labels
    )
    scorer = build_scorer(args)
    router = CascadeRouter(scorer=scorer, text_col=args.text_col)

    t0 = time.perf_counter()
    scores = router.score_rows(rows, args.predicate)
    score_s = time.perf_counter() - t0
    rows_per_s = len(rows) / score_s if score_s > 0 else 0.0

    # 1) 关键词占位基线
    kw_res = eval_keyword_baseline(rows, truth_labels, args.text_col)

    # 2) 经验最优双阈值校准 & 对称单阈值校准
    dual_cal = calibrate_thresholds(
        scores, oracle_labels, ground_truth=truth_labels,
        max_f1_drop=args.max_f1_drop, symmetric=False,
    )
    sym_cal = calibrate_thresholds(
        scores, oracle_labels, ground_truth=truth_labels,
        max_f1_drop=args.max_f1_drop, symmetric=True,
    )

    # 3) LOTUS 统计保证校准
    hoeffding_cal = calibrate_lotus_hoeffding(scores, oracle_labels, alpha=args.alpha, delta=args.delta)

    # 4) K-Fold 无偏泛化交叉验证（防过拟合）
    cv_dual = (
        cross_validate_calibration(
            scores, oracle_labels, ground_truth=truth_labels,
            n_folds=args.cv_folds, max_f1_drop=args.max_f1_drop, symmetric=False,
        )
        if args.cv_folds >= 2 and len(rows) >= args.cv_folds
        else None
    )

    # 5) 权衡曲线（Pareto 前沿）
    dual_curve = sweep_tradeoff_curve(scores, oracle_labels, ground_truth=truth_labels, symmetric=False)
    sym_curve = sweep_tradeoff_curve(scores, oracle_labels, ground_truth=truth_labels, symmetric=True)

    summary: dict[str, Any] = {
        "scorer": scorer.name,
        "n_rows": len(rows),
        "n_positive": sum(truth_labels),
        "n_negative": len(truth_labels) - sum(truth_labels),
        "score_time_s": round(score_s, 4),
        "proxy_rows_per_s": round(rows_per_s, 1),
        "keyword_baseline": kw_res,
        "calibration_dual": dual_cal.to_dict(),
        "calibration_symmetric": sym_cal.to_dict(),
        "calibration_lotus_hoeffding": hoeffding_cal.to_dict(),
        "cross_validation_dual": cv_dual.to_dict() if cv_dual is not None else None,
        "tradeoff_curve_dual": [p.to_dict() for p in dual_curve],
        "tradeoff_curve_symmetric": [p.to_dict() for p in sym_curve],
    }

    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("tradeoff_curve")},
                     ensure_ascii=False, indent=2))

    if args.save_config:
        router.tau_low = dual_cal.tau_low
        router.tau_high = dual_cal.tau_high
        router.save_config(
            args.save_config,
            metadata={
                "predicate": args.predicate,
                "max_f1_drop": args.max_f1_drop,
                "expected_oracle_call_rate": round(dual_cal.point.oracle_call_rate, 4),
                "expected_f1": round(dual_cal.point.f1, 4),
            },
        )
        print(f"\n[已保存校准配置] {args.save_config}")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[已保存实验结果] {out_p}")

    if args.plot_dir:
        paths = save_plots(
            Path(args.plot_dir),
            scorer_name=scorer.name,
            scores=scores,
            labels=truth_labels,
            dual_curve=dual_curve,
            sym_curve=sym_curve,
            best_cal=dual_cal,
            kw_baseline=kw_res,
        )
        for p in paths:
            print(f"[已生成图表] {p}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
