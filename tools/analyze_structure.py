"""对比"星型表"与"交叉表"两种结构下 GGR 的收益（真实数据）。

用法::

    python tools/analyze_structure.py \
        --data ~/yn_workspace/data/amazon-vg/cross_3k.parquet \
        --star main_category,store,categories,product_info,review_text \
        --cross user_id,main_category,store,categories,product_info,review_text

输出：两种结构下
    1. 当前实现的碎片化率
    2. 修正分母后的碎片化率（损失 ÷ 所有列理论收益）
    3. 固定列序 vs 逐行列重排的 PHC 与增益
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections import Counter, defaultdict

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ggr import compute_phc, ggr_reorder  # noqa: E402
from ggr.stats import detect_multi_dim_overlap  # noqa: E402


def single_col_u(vals) -> int:
    return sum(len(v) ** 2 * (n - 1) for v, n in Counter(vals).items())


def corrected_ratio(rows, cols) -> float:
    """损失 ÷（锚点 + 保留 + 打散），分母等于所有列的理论收益之和。"""
    vals = {c: [str(r[c]) for r in rows] for c in cols}
    anchor = cols[0]
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(vals[anchor]):
        buckets[v].append(i)

    anchor_u = single_col_u(vals[anchor])
    lost = kept = 0
    for c in cols[1:]:
        within = sum(
            sum(len(x) ** 2 * (n - 1) for x, n in Counter(vals[c][i] for i in idx).items())
            for idx in buckets.values()
        )
        lost += single_col_u(vals[c]) - within
        kept += within
    total = anchor_u + kept + lost
    return lost / total if total else 0.0


def report(name: str, rows, cols: list[str]) -> None:
    rep = detect_multi_dim_overlap(rows, cols)
    off = ggr_reorder(rows, cols, field_order_mode="off")
    on = ggr_reorder(rows, cols, field_order_mode="on")
    phc_off = compute_phc(rows, cols, off)
    phc_on = compute_phc(rows, cols, on)
    gain = phc_on / phc_off - 1 if phc_off else 0.0

    print(f"\n=== {name} ===")
    print(f"  列: {cols}")
    print(f"  碎片化率(当前实现) = {rep.fragmentation_ratio:.1%}"
          f"   should_enable={rep.should_enable}")
    print(f"  碎片化率(修正分母) = {corrected_ratio(rows, cols):.1%}")
    print(f"  PHC 固定={phc_off:,}  动态={phc_on:,}  增益={gain:.1%}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="星型 vs 交叉结构的 GGR 收益对比")
    parser.add_argument("--data", required=True, help="parquet 文件")
    parser.add_argument("--star", required=True, help="星型视角的列，逗号分隔")
    parser.add_argument("--cross", required=True, help="交叉视角的列，逗号分隔")
    parser.add_argument("--limit", type=int, default=3000)
    args = parser.parse_args(argv)

    df = pd.read_parquet(args.data).head(args.limit)
    rows = df.to_dict("records")
    print(f"数据 {args.data}  行数={len(rows):,}")

    report("星型视角", rows, [c for c in args.star.split(",") if c])
    report("交叉视角", rows, [c for c in args.cross.split(",") if c])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
