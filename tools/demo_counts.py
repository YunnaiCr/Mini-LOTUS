"""把 detect_multi_dim_overlap 的算术一步步打出来，看清"桶"是什么。"""

import pathlib
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

rows = []
for i in range(3):
    rows.append({"来源": "官方文档", "问题类型": f"话题{i}", "语言": f"语言{i}"})
for i in range(3):
    rows.append({"来源": f"某博客{i}", "问题类型": "安装问题", "语言": f"语言{i}"})
for i in range(3):
    rows.append({"来源": f"某博客{i}", "问题类型": f"话题{i}", "语言": "Python"})

cols = ["来源", "问题类型", "语言"]
values = {c: [r[c] for r in rows] for c in cols}


def single_phc(vals):
    """单列放第一位、排好序时的 PHC = Σ len² × (次数-1)。"""
    return sum(len(v) ** 2 * (n - 1) for v, n in Counter(vals).items())


print("① 每列扫一遍，得到『值 → 出现次数』（和行序无关）")
for c in cols:
    cnt = Counter(values[c])
    detail = ", ".join(f"{v}×{n}(len={len(v)})" for v, n in cnt.items())
    print(f"  {c:<6} {detail}")
    print(f"         单列 PHC = {single_phc(values[c])}")

print("\n② 以「来源」为锚点分桶（把它们按值归堆）")
buckets = defaultdict(list)
for i, v in enumerate(values["来源"]):
    buckets[v].append(i)
for v, idxs in buckets.items():
    print(f"  {v}: 行号 {idxs}")

print("\n③ 在每个桶里重新数其它列的次数（这一步才需要再扫一遍）")
for c in ("问题类型", "语言"):
    full = single_phc(values[c])
    within = 0
    print(f"  {c}（单独放最前能赚 {full}）：")
    for v, idxs in buckets.items():
        sub = Counter(values[c][i] for i in idxs)
        got = sum(len(x) ** 2 * (n - 1) for x, n in sub.items())
        within += got
        print(f"    桶 {v:<6} 内计数 {dict(sub)} → 桶内还能赚 {got}")
    frag = full - within
    print(f"    → 被锚点打散 {frag}（原来 {full}，现在只剩 {within}）\n")

anchor_phc = single_phc(values["来源"])
total_frag = sum(single_phc(values[c]) - sum(
    sum(len(x) ** 2 * (n - 1) for x, n in Counter(values[c][i] for i in idxs).items())
    for idxs in buckets.values()
) for c in ("问题类型", "语言"))
ratio = total_frag / (anchor_phc + total_frag)
print(f"④ 碎片化率 = {total_frag} / ({anchor_phc} + {total_frag}) = {ratio:.1%}")

from ggr.stats import detect_multi_dim_overlap  # noqa: E402

report = detect_multi_dim_overlap(rows, cols)
print(f"⑤ 工具给出的结果：{report.fragmentation_ratio:.1%}，should_enable={report.should_enable}")
