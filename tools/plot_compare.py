"""生成两张多方案横向对比核心图（可直接用于课程报告与答辩 PPT）。

用法::

    python tools/plot_compare.py ^
        --qwen out/cascade_qwen1.5b_chat_summary.json ^
        --reranker out/cascade_reranker_summary.json ^
        --qwen-dist out/cascade_qwen1.5b_chat/score_distribution.png ^
        --reranker-dist out/cascade_reranker/score_distribution.png ^
        --out-dir out/cascade_compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence


def make_compare_plots(
    qwen_json: Path,
    reranker_json: Path,
    qwen_dist_png: Path,
    reranker_dist_png: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

    qwen = json.loads(qwen_json.read_text(encoding="utf-8"))
    rerank = json.loads(reranker_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 图 1：四大方案同图 Trade-off 权衡曲线对比 ----
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=180)

    qx = [p["oracle_call_rate"] * 100 for p in qwen["tradeoff_curve_dual"]]
    qy = [p["f1"] * 100 for p in qwen["tradeoff_curve_dual"]]
    qsx = [p["oracle_call_rate"] * 100 for p in qwen["tradeoff_curve_symmetric"]]
    qsy = [p["f1"] * 100 for p in qwen["tradeoff_curve_symmetric"]]
    rx = [p["oracle_call_rate"] * 100 for p in rerank["tradeoff_curve_dual"]]
    ry = [p["f1"] * 100 for p in rerank["tradeoff_curve_dual"]]
    kw = qwen["keyword_baseline"]
    cal_q = qwen["calibration_dual"]["point"]

    ax.plot(
        qx, qy, color="#1f77b4", marker="o", markersize=4.5, linewidth=2.6,
        label="Qwen2.5-1.5B + 非对称双阈值（主力方案）",
    )
    ax.plot(
        qsx, qsy, color="#2ca02c", linestyle="--", marker="^", markersize=4.5,
        linewidth=1.8, alpha=0.85, label="Qwen2.5-1.5B + 对称单阈值（消融对比）",
    )
    ax.plot(
        rx, ry, color="#ff7f0e", linestyle="-.", marker="s", markersize=4.0,
        linewidth=2.0, alpha=0.9, label="bge-reranker-v2-m3 + 双阈值（检索模型对比）",
    )

    kw_call = kw["oracle_call_rate"] * 100
    kw_f1 = kw["f1"] * 100
    ax.scatter(
        [kw_call], [kw_f1], color="#d62728", marker="X", s=140, zorder=6,
        label=f"Keyword 关键词基线（调用 {kw_call:.1f}%, F1={kw_f1:.1f}%）",
    )

    best_call = cal_q["oracle_call_rate"] * 100
    best_f1 = cal_q["f1"] * 100
    ax.scatter(
        [best_call], [best_f1], color="#1f77b4", edgecolors="black",
        marker="*", s=250, zorder=7,
        label=f"最佳校准点（调用 {best_call:.1f}%, F1={best_f1:.1f}%）",
    )

    # 2% F1 损失参考线
    ax.axhline(98.0, color="#888888", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.text(58.0, 96.6, "目标底线：F1 ≥ 98%（损失 ≤ 2%）", fontsize=8.5, color="#555555")

    ax.annotate(
        f"仅需 {best_call:.1f}% 大模型调用\n（削减 {100 - best_call:.1f}%！）F1={best_f1:.1f}%",
        xy=(best_call, best_f1), xytext=(best_call + 7, best_f1 - 8.5),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.6),
        fontsize=9, fontweight="bold", color="#1f77b4",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eef6ff", ec="#1f77b4", alpha=0.95),
    )

    # 找第一个 F1 达到 100% 的点
    zero_loss = next((p for p in qwen["tradeoff_curve_dual"] if p["f1"] >= 0.9999), None)
    if zero_loss is not None and zero_loss["oracle_call_rate"] < 0.95:
        zl_x = zero_loss["oracle_call_rate"] * 100
        ax.annotate(
            f"调用 {zl_x:.1f}% 即达\n100% 零损失",
            xy=(zl_x, 100.0), xytext=(zl_x + 10, 93.2),
            arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2),
            fontsize=8.5, color="#333333",
        )

    ax.annotate(
        "越往左上角越好\n（省钱又准）",
        xy=(2.5, 94.8), xytext=(1.0, 81.5),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2, ls="--"),
        fontsize=8.5, color="#444444",
    )

    ax.set_xlabel("大模型调用比例 LLM Oracle Call Rate (%)   [越往左 = 越快越省算力]", fontsize=10.5)
    ax.set_ylabel("端到端 F1 分数 (%)   [越往上 = 越准]", fontsize=10.5)
    ax.set_title("图 1：不同级联方案的「成本/速度 vs. 准确率」核心权衡曲线对比", fontsize=12, fontweight="bold")
    ax.set_xlim(-2, 102)
    ax.set_ylim(64, 102.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    fig.tight_layout()
    f1 = out_dir / "fig1_tradeoff_compare.png"
    fig.savefig(f1)
    plt.close(fig)

    # ---- 图 2：代理分数分布左右直观对比 ----
    img_r = mpimg.imread(str(reranker_dist_png))
    img_q = mpimg.imread(str(qwen_dist_png))

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8), dpi=180)
    axes[0].imshow(img_r)
    axes[0].axis("off")
    axes[0].set_title(
        "(a) 检索模型 bge-reranker-v2-m3\n分数全挤在 0 附近，正负样本无法切开",
        fontsize=10.5, fontweight="bold", color="#c0392b", pad=10,
    )

    axes[1].imshow(img_q)
    axes[1].axis("off")
    axes[1].set_title(
        "(b) 小参数 LLM Qwen2.5-1.5B\n完美 U 型双峰：两端小模型直接出答案，中间难例交大模型",
        fontsize=10.5, fontweight="bold", color="#1f77b4", pad=10,
    )

    fig.suptitle(
        "图 2：为什么 Qwen2.5-1.5B 能砍掉 82.5% 大模型调用而 Reranker 不行？——代理模型打分分布对比",
        fontsize=12.5, fontweight="bold", y=0.97,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    f2 = out_dir / "fig2_score_dist_compare.png"
    fig.savefig(f2)
    plt.close(fig)

    return f1, f2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成成员 C 核心多方案对比图")
    parser.add_argument("--qwen", default="out/cascade_qwen1.5b_chat_summary.json")
    parser.add_argument("--reranker", default="out/cascade_reranker_summary.json")
    parser.add_argument("--qwen-dist", default="out/cascade_qwen1.5b_chat/score_distribution.png")
    parser.add_argument("--reranker-dist", default="out/cascade_reranker/score_distribution.png")
    parser.add_argument("--out-dir", default="out/cascade_compare")
    args = parser.parse_args(argv)

    f1, f2 = make_compare_plots(
        Path(args.qwen),
        Path(args.reranker),
        Path(args.qwen_dist),
        Path(args.reranker_dist),
        Path(args.out_dir),
    )
    print(f"[已生成] {f1}")
    print(f"[已生成] {f2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
